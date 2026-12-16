"""Build a private, static results site from verified Castle study receipts."""

import argparse
import datetime
import hashlib
import html
import json
import shutil
import sqlite3
from collections import Counter
from pathlib import Path

from castle_harness.candidates import CandidateRepo, canonical
from castle_harness.evolution import read, save
from castle_harness.pilot import file_hash, load_episode
from castle_harness.sail import Ledger
from castle_harness.tools import TOOL_SCHEMAS

ROUNDS = ["Base", "Round 1", "Round 2"]


def attempted_assets(response):
    text = response.strip()
    if text.startswith("```") and text.endswith("```"):
        text = text.partition("\n")[2].rsplit("```", 1)[0]
    try:
        bundles = json.loads(text)
    except ValueError:
        return None
    if not isinstance(bundles, dict) or not all(
        isinstance(bundles.get(key), dict) for key in ("skills", "tools")
    ):
        return None
    reserved = {schema["function"]["name"] for schema in TOOL_SCHEMAS}
    return dict(
        skills=sorted(bundles["skills"]),
        tools=sorted(bundles["tools"]),
        reserved_names=sorted(reserved.intersection(bundles["tools"])),
    )


def reflection_record(directory, repo, proposal, config):
    # Match the frozen reflector's content-addressed request using its verified parent episodes.
    sha = proposal["parent"]
    parent = repo.load(sha)
    feedback = []
    for task in proposal["targets"]:
        row, actions = load_episode(
            directory / "episodes" / sha / task,
            {"commit": sha, "target": task, "config": config},
        )
        feedback.append(
            dict(
                parts=row["parts"],
                passed=row["passed"],
                parts_correct=row["parts_correct"],
                diagnostics=row["per_part_errors"],
                actions=actions,
            )
        )
    payload = canonical(
        {
            "parent": {"skills": parent.skills, "tools": parent.tools},
            "evidence": feedback,
        }
    )
    key = hashlib.sha256(payload.encode()).hexdigest()
    path = directory / "reflections" / (key + ".json")
    return {
        "request_sha256": key,
        "receipt_sha256": file_hash(path),
        "attempted": attempted_assets(read(path)["content"]),
    }


def verify_probe(probe, proposals, traces):
    matches = any(
        proposal["proposed"] == probe["commit"]
        and proposal["parent"] == probe["parent"]
        and probe["target"] in proposal["targets"]
        for proposal in proposals
    )
    if (
        not matches
        or traces.get(probe["parent"], {}).get(probe["target"]) != probe["trace_sha256"]
    ):
        raise ValueError(
            "probe identity differs from the measured proposal and source episode"
        )


def count_tools(trace):
    counts = Counter()
    with trace.open() as stream:
        for line in stream:
            counts.update(
                call["name"] for call in json.loads(line).get("tool_calls", [])
            )
    return dict(counts)


def activity(targets, rows, calls):
    observed = [task for task in targets if task in rows]
    moves = [calls[task].get("move_part", 0) for task in observed]
    return dict(
        completed=len(observed),
        targets_with_moves=sum(value > 0 for value in moves),
        move_requests=sum(moves),
        parts_correct=sum(rows[t]["parts_correct"] for t in observed),
        parts=sum(rows[t]["parts"] for t in observed),
        token_stops=sum(
            rows[t]["budget_exhausted"] == "total_tokens" for t in observed
        ),
    )


def compare(targets, commits, rows):
    output = []
    for index, commit in enumerate(commits):
        observed = rows.get(commit, {})
        complete = [t for t in targets if t in observed]
        passed = sum(observed[t]["passed"] for t in complete)
        base = rows.get(commits[0], {})
        pairs = [t for t in complete if t in base]
        output.append(
            dict(
                commit=commit,
                completed=len(complete),
                passed=passed,
                rate=passed / len(targets) if len(complete) == len(targets) else None,
                wins=[
                    t for t in pairs if observed[t]["passed"] and not base[t]["passed"]
                ],
                losses=[
                    t for t in pairs if base[t]["passed"] and not observed[t]["passed"]
                ],
                shared_with=commits.index(commit)
                if commit in commits[:index]
                else None,
            )
        )
    return output


def collect(directory):
    manifest = read(directory / "manifest.json")
    repo = CandidateRepo(directory / "git")
    frozen = directory / "checkpoints.json"
    rounds = read(frozen)["rounds"] if frozen.exists() else []
    commits = [manifest["base"]] + [r["selected"] for r in rounds]
    rows, traces, tool_counts = {}, {}, {}
    config = file_hash(directory / "manifest.json")
    for path in sorted((directory / "episodes").glob("*/*/receipt.json")):
        sha, task = path.parent.parent.name, path.parent.name
        if task not in manifest["targets"] or (
            task in manifest["test"] and not frozen.exists()
        ):
            continue
        row, _ = load_episode(
            path.parent, {"commit": sha, "target": task, "config": config}
        )
        if task != row["target_id"] or type(row["passed"]) is not bool:
            raise ValueError("invalid normalized outcome")
        rows.setdefault(sha, {})[task] = {
            k: row[k]
            for k in (
                "passed",
                "parts",
                "parts_correct",
                "failure_category",
                "n_tool_calls",
                "sim_steps",
                "input_tokens",
                "output_tokens",
                "wall_s",
                "budget_exhausted",
            )
        }
        traces.setdefault(sha, {})[task] = read(path)["trace_sha256"]
        tool_counts.setdefault(sha, {})[task] = count_tools(
            path.parent / "episode.jsonl"
        )
    for r in rounds:
        r["diff"] = repo.git(
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            r["parent"],
            r["proposed"],
            "--",
            "evolved",
        )
    proposals = [read(path) for path in sorted(directory.glob("proposal-*.json"))]
    for proposal in proposals:
        proposal["reflection"] = reflection_record(directory, repo, proposal, config)
        proposal["files"] = repo.git(
            "diff",
            "--name-status",
            "--no-renames",
            proposal["parent"],
            proposal["proposed"],
            "--",
            "evolved",
        ).splitlines()
    probe_path = directory / "tool-probe-round2.json"
    probe = read(probe_path) if probe_path.exists() else None
    if probe:
        verify_probe(probe, proposals, traces)
    with sqlite3.connect(directory / "gpu.sqlite") as db:
        gpu = db.execute(
            "SELECT coalesce(sum(seconds),0) FROM jobs WHERE status <> 'reserved'"
        ).fetchone()[0]
    return dict(
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        manifest=manifest,
        proposals=proposals,
        tool_probe=probe,
        rounds=rounds,
        checkpoints=commits,
        rows=rows,
        tool_counts=tool_counts,
        heldout_activity=[
            activity(manifest["test"], rows.get(sha, {}), tool_counts.get(sha, {}))
            for sha in commits
        ],
        trace_hashes=traces,
        summary=compare(manifest["test"], commits, rows),
        billing=Ledger(directory / "sail.sqlite", 20, 6500).summary(),
        gpu_seconds_completed=gpu,
    )


def escape(value):
    return html.escape(str(value), quote=True)


def outcome(row):
    if not row:
        return '<span class="pending">Pending</span>'
    label, color = ("Pass", "pass") if row["passed"] else ("Fail", "fail")
    return f'<span class="{color}">{label}</span> <small>{row["parts_correct"]}/{row["parts"]} parts</small>'


def render(directory, destination):
    data = collect(directory)
    manifest, rows = data["manifest"], data["rows"]
    destination.mkdir(parents=True, exist_ok=True)
    save(destination / "study.json", data)
    summary = []
    for i, label in enumerate(ROUNDS):
        if i >= len(data["summary"]):
            summary.append(
                f"<article><h3>{label}</h3><b>Pending</b><p>Awaiting checkpoint selection.</p></article>"
            )
            continue
        r = data["summary"][i]
        rate = "Pending" if r["rate"] is None else f"{r['rate']:.0%}"
        detail = f"{r['passed']} passed · {r['completed']}/10 completed"
        if r["shared_with"] is not None:
            previous = ROUNDS[r["shared_with"]]
            rate = f"{previous} retained"
            detail = f"Uses the same {r['completed']} completed episodes as {previous}."
        summary.append(
            f"<article><h3>{label}</h3><b>{rate}</b><p>{detail}</p><code>{escape(r['commit'][:12])}</code></article>"
        )
    table = []
    for task in manifest["test"]:
        cells = [outcome(rows.get(sha, {}).get(task)) for sha in data["checkpoints"]]
        cells += ['<span class="pending">Pending</span>'] * (3 - len(cells))
        table.append(
            "<tr><th>"
            + escape(task)
            + "</th><td>"
            + str(manifest["targets"][task]["parts"])
            + "</td><td>"
            + "</td><td>".join(cells)
            + "</td></tr>"
        )
    actions = []
    for label, counts in zip(ROUNDS, data["heldout_activity"]):
        n = counts["completed"]
        if n:
            actions.append(
                f"<tr><th>{label}</th><td>{counts['targets_with_moves']}/{n}</td>"
                f"<td>{counts['move_requests']}</td><td>{counts['parts_correct']}/{counts['parts']}</td>"
                f"<td>{counts['token_stops']}/{n}</td></tr>"
            )
    history = []
    for i, r in enumerate(data["rounds"], 1):
        s = data["summary"][i]
        diff = escape(r["diff"] or "The proposal produced no file changes.")
        diagnostic = escape(r["diagnostic"] or "")
        batch_rows = []
        for task in r["targets"]:
            before = rows.get(r["parent"], {}).get(task)
            after = rows.get(r["proposed"], {}).get(task)
            batch_rows.append(
                f"<tr><th>{escape(task)}</th><td>{outcome(before)}</td><td>{outcome(after)}</td></tr>"
            )
        comparison = ""
        if r["proposed"] != r["parent"]:
            targets = r["targets"]
            scores_and_moves = []
            for sha in (r["parent"], r["proposed"]):
                score = sum(
                    float(rows[sha][t]["passed"])
                    + 0.1 * rows[sha][t]["parts_correct"] / rows[sha][t]["parts"]
                    for t in targets
                )
                moves = sum(
                    data["tool_counts"][sha][t].get("move_part", 0) for t in targets
                )
                scores_and_moves.append((score, moves))
            (parent_score, parent_moves), (child_score, child_moves) = scores_and_moves
            candidate = CandidateRepo(directory / "git").load(r["proposed"])
            counts = Counter()
            for task in targets:
                counts.update(data["tool_counts"][r["proposed"]][task])
            tool_calls = ", ".join(
                f"<code>{escape(name)}</code> × {counts[name]}"
                for name in sorted(candidate.tools)
            )
            comparison = (
                f"<p>The parent scored {parent_score:.4f} across the five development targets and requested "
                f"{parent_moves} placements. The proposal scored {child_score:.4f} and requested {child_moves} placements. "
                + (
                    f"The actor’s calls to the generated tools were {tool_calls}."
                    if tool_calls
                    else ""
                )
                + "</p>"
            )
        status = (
            "Admitted to GEPA’s candidate pool"
            if r["accepted"]
            else "Rejected on the development minibatch"
        )
        scores = ", ".join(f"{value:.4f}" for value in r["validation_scores"])
        history.append(
            f'<section class="revision"><h3>Round {i}</h3><p>{status}. {diagnostic}</p>'
            f"<p>Parent <code>{r['parent'][:12]}</code> · Proposal <code>{r['proposed'][:12]}</code>"
            f" · Selected <code>{r['selected'][:12]}</code></p>"
            f"<p>The mean validation scores in pool order, starting with the base, were {scores}. "
            f"The selected checkpoint has {len(s['wins'])} paired wins and "
            f"{len(s['losses'])} paired losses against the base on completed held-out targets.</p>"
            f"{comparison}<details><summary>Five development comparisons</summary><table><thead><tr><th>Task</th>"
            f"<th>Parent</th><th>Proposal</th></tr></thead><tbody>{''.join(batch_rows)}</tbody></table></details>"
            f"<details><summary>Inspect the Git diff</summary>"
            f"<pre>{diff}</pre></details></section>"
        )
    if not history and not data["proposals"]:
        history.append(
            "<p>GEPA is collecting the parent’s development trajectories for its first proposal.</p>"
        )
    changes = []
    for proposal in data["proposals"]:
        paths = [f"<code>{escape(change)}</code>" for change in proposal["files"]]
        files = ", ".join(paths) if paths else "No files changed."
        assets = proposal["reflection"]["attempted"]
        attempt = ""
        if assets:
            skills = (
                ", ".join(f"<code>{escape(s)}</code>" for s in assets["skills"])
                or "none"
            )
            tools = (
                ", ".join(f"<code>{escape(s)}</code>" for s in assets["tools"])
                or "none"
            )
            attempt = f"The proposed skill bundle listed {skills}. The tool bundle listed {tools}. "
            if assets["reserved_names"]:
                names = ", ".join(
                    f"<code>{escape(s)}</code>" for s in assets["reserved_names"]
                )
                attempt += f"The proposal tried to redefine {names}, a built-in action. The controller rejected the complete bundle. "
        changes.append(
            f"<p><strong>Proposal {proposal['round']}</strong> · "
            f"<code>{escape(proposal['proposed'][:12])}</code><br>{attempt}{files}</p>"
        )
    if changes and not history:
        history.append(
            "<p>The controller is evaluating proposals before freezing the two checkpoints.</p>"
        )
    probe = data["tool_probe"]
    if probe:
        result = "; ".join(probe["place_all_error"]) or "completed"
        history.append(
            f"<h3>Running the generated tools in isolation</h3><p>Using the saved views and part list "
            f"from {escape(probe['target'])}, <code>analyze_targets</code> returned "
            f"{escape(probe['box_count'])} boxes and <code>plan_placements</code> returned "
            f"{escape(probe['plan_count'])} placements. With a one-entry plan, <code>place_all</code> "
            f"returned <code>{escape(result)}</code>. Generated Python can propose moves. Only the "
            f"actor can issue a physical <code>move_part</code> call.</p>"
        )

    # Use a real reviewed episode with a target drawing and auditable tool counts.
    sample = max(
        (
            (sha, t)
            for t in manifest["test"]
            for sha in reversed(data["checkpoints"])
            if t in rows.get(sha, {})
        ),
        key=lambda pair: data["tool_counts"][pair[0]][pair[1]].get("move_part", 0),
        default=None,
    )
    if sample is None:
        sample = next(((sha, t) for sha, rs in rows.items() for t in rs), None)
    worked = "<p>Awaiting a completed episode.</p>"
    if sample:
        sha, task = sample
        folder = directory / "episodes" / sha / task
        row = rows[sha][task]
        counts = data["tool_counts"][sha][task]
        images = []
        for view in ("top", "front", "side"):
            name = f"target_{view}.png"
            shutil.copyfile(folder / "images" / name, destination / name)
            images.append(
                f'<figure><img src="{name}" alt="{view} drawing of Castle target {task}"><figcaption>{view.title()} view</figcaption></figure>'
            )
        split = "held-out" if task in manifest["test"] else "development"
        worked = f'<h3>{task} · {split} episode</h3><div class="views">{"".join(images)}</div><p>{outcome(row)}. '
        worked += f"The actor issued {row['n_tool_calls']} tool calls and the simulator took {row['sim_steps']:,} steps. "
        if split == "held-out":
            worked += "This episode had the most move requests among the completed held-out rollouts. "
        if counts.get("move_part"):
            with (folder / "episode.jsonl").open() as stream:
                successful_moves = sum(
                    item["result"].get("ok") is True
                    for line in stream
                    for item in json.loads(line).get("tool_results", [])
                    if item["name"] == "move_part"
                )
            worked += f"{successful_moves} of {counts['move_part']} move calls returned <code>ok</code>. "
        worked += (
            f"Outcome category: <code>{escape(row['failure_category'])}</code>.</p><p>"
        )
        worked += (
            ", ".join(
                f"<code>{escape(k)}</code> × {v}" for k, v in sorted(counts.items())
            )
            + "</p>"
        )
    billing = data["billing"]
    base = manifest["base"]
    development_tasks = manifest["train"] + manifest["validation"]
    base_rows = rows.get(base, {})
    observed = [task for task in development_tasks if task in base_rows]
    baseline = activity(observed, base_rows, data["tool_counts"].get(base, {}))
    baseline_passes = sum(base_rows[task]["passed"] for task in observed)
    base_progress = (
        f"On {len(observed)} completed development and validation structures, the base "
        f"passed {baseline_passes}. It requested {baseline['move_requests']} placements "
        f"across {baseline['targets_with_moves']} structures and finished with "
        f"{baseline['parts_correct']} of {baseline['parts']} parts correct. "
        f"{baseline['token_stops']} episodes stopped at the token limit."
        if observed
        else "The first development episode is pending."
    )
    values = {
        "asof": escape(data["generated_utc"]),
        "development": str(
            sum(
                t in manifest["train"] + manifest["validation"]
                for rs in rows.values()
                for t in rs
            )
        ),
        "cards": "".join(summary),
        "base_progress": base_progress,
        "table": "".join(table),
        "actions": "".join(actions)
        or '<tr><td colspan="5">Awaiting held-out episodes.</td></tr>',
        "history": "".join(changes + history),
        "worked": worked,
        "base": manifest["base"],
        "model": escape(manifest["model"]),
        "cost": f"${billing['settled_nusd'] / 1e9:.4f}",
        "requests": str(billing["calls"]),
        "hours": f"{data['gpu_seconds_completed'] / 3600:.2f}",
        "reserved": f"${billing['reserved_nusd'] / 1e9:.4f}",
    }
    template = (Path(__file__).with_name("report.html")).read_text()
    checkpoints = data["checkpoints"]
    values["selection_note"] = (
        "<p><strong>Both rounds retained the base harness.</strong> Each column therefore "
        "uses the same physical rollout on a given held-out structure.</p>"
        if len(checkpoints) == 3 and len(set(checkpoints)) == 1
        else ""
    )
    targets = manifest["test"]
    final_activity = data["heldout_activity"][0]
    if final_activity["completed"] == len(targets):
        no_move_token_stops = sum(
            base_rows[t]["budget_exhausted"] == "total_tokens"
            and data["tool_counts"][base][t].get("move_part", 0) == 0
            for t in targets
        )
        values["selection_note"] += (
            f"<p>The checker credited {final_activity['parts_correct']} of {final_activity['parts']} parts "
            f"in the base rollouts. On {no_move_token_stops} of {len(targets)} structures the actor reached "
            f"its token limit before requesting a placement.</p>"
        )
    for key, value in values.items():
        template = template.replace("{{" + key + "}}", value)
    (destination / "index.html").write_text(template)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    render(args.run, args.destination)
