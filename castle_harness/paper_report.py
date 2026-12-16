"""Audit physical episode receipts and render the nine-task Castle report."""

import argparse
import json
import sqlite3
from html import escape
from pathlib import Path

from castle_harness.candidates import CandidateRepo
from castle_harness.continual import episode_digest
from castle_harness.evolution import read, save
from castle_harness.frontier import TASKS
from castle_harness.paper_study import read_case
from castle_harness.pilot import file_hash


def summarize(rows, tasks, orders):
    orders = list(map(str, orders))
    base = next(iter(rows.values()))
    totals, recovered, lost = {}, {}, {}
    coverage = {o: set() for o in orders}
    for revision, data in rows.items():
        complete = all(set(data.get(o, {})) == set(tasks) for o in orders)
        totals[revision] = (
            sum(sum(data[o].values()) for o in orders) if complete else None
        )
        recovered[revision], lost[revision] = {}, {}
        for o in orders:
            values = data.get(o, {})
            coverage[o].update(t for t, p in values.items() if p)
            recovered[revision][o] = [
                t
                for t in tasks
                if base.get(o, {}).get(t) is False and values.get(t) is True
            ]
            lost[revision][o] = [
                t
                for t in tasks
                if base.get(o, {}).get(t) is True and values.get(t) is False
            ]
    complete = [sha for sha, score in totals.items() if score is not None]
    return dict(
        scores=totals,
        best=max(complete, key=totals.get, default=None),
        coverage={o: len(v) for o, v in coverage.items()},
        recoveries=recovered,
        regressions=lost,
    )


def candidate_result(score, verified, total):
    if score is None:
        return f"{verified} of {total} episodes verified. Success rate pending."
    return f"{score}/{total} passed ({100 * score / total:.1f}%)"


def execution_evidence(directory):
    """Summarize completed retries and measured parallelism without publishing PIDs."""
    superseded = []
    for failed in sorted(directory.glob("episodes/*/*/.*-*")):
        task = failed.name[1:].split("-", 1)[0]
        if (failed.parent / task / "receipt.json").is_file():
            superseded.append(
                dict(
                    revision=failed.parents[1].name,
                    order=int(failed.parent.name),
                    task=task,
                )
            )
    starts = [
        int(log.stem.rsplit("-", 1)[1])
        for log in directory.glob("worker-logs/*/*/*-*.log")
    ]
    receipts = list(directory.glob("episodes/*/*/*/receipt.json"))
    sequential = (
        sum(p.stat().st_mtime_ns < min(starts) for p in receipts)
        if starts
        else len(receipts)
    )
    peak_processes = peak_mib = 0
    samples = directory / "gpu-samples.jsonl"
    if samples.is_file():
        with samples.open() as stream:
            for line in stream:
                if not line.endswith("\n"):
                    break
                owned = [
                    p["mib"]
                    for p in json.loads(line)["processes"].values()
                    if p["study"]
                ]
                peak_processes = max(peak_processes, len(owned))
                peak_mib = max(peak_mib, sum(owned))
    return dict(
        superseded_attempts=superseded,
        serial_receipts=sequential,
        peak_study_processes=peak_processes,
        peak_study_vram_mib=peak_mib,
    )


def continuation_proposals(original, continuation):
    first = original["rounds"][0]
    base = original["config"]["base"]
    parent = first["proposals"][0]["revision"]
    if (
        not first["complete"]
        or continuation["rounds"][:1] != [first]
        or continuation["config"] != original["config"]
        or any(
            continuation["scores"].get(rev) != original["scores"][rev]
            for rev in (base, parent)
        )
    ):
        raise ValueError("Continuation differs from the registered first round")
    controls = {
        p["revision"]
        for r in original["rounds"][1:]
        for p in r["proposals"]
        if p.get("revision") not in (None, base, parent)
    }
    children = []
    for rnd in continuation["rounds"][1:]:
        for p in rnd["proposals"]:
            if p.get("revision") in controls:
                raise ValueError("Continuation contains an original round two revision")
            if (
                p.get("revision")
                and p["kind"] == "mutation"
                and p["status"] in ("proposed", "scored")
            ):
                children.append((p["parents"][0], p["revision"]))
    return children


def hypothesis_notes(repo, continuation, children):
    notes = {}
    for parent, child in children:
        record = read(continuation / "admissions" / (child + ".json"))
        git_note = json.loads(
            repo.git("notes", "--ref=" + record["notes_ref"], "show", child)
        )
        if (
            record != git_note
            or record["parent"] != parent
            or record["revision"] != child
        ):
            raise ValueError(
                "Registered hypothesis differs from the candidate Git note"
            )
        notes[child] = record
    return notes


def render(directory, destination, *, continuation=None):
    manifest = read(directory / "manifest.json")
    search_path = directory / "search.json"
    search = read(search_path) if search_path.exists() else {"rounds": [], "scores": {}}
    notes = {}
    if continuation is not None:
        corrected = read(continuation / "search.json")
        notes = hypothesis_notes(
            CandidateRepo(directory / "git"),
            continuation,
            continuation_proposals(search, corrected),
        )
        search = corrected
    base, seeds = manifest["base"], manifest["order_seeds"]
    revisions = {base: "Base"}
    for record in search["rounds"]:
        for proposal in record["proposals"]:
            if "revision" in proposal:
                revisions.setdefault(
                    proposal["revision"], f"Round {record['number']} {proposal['kind']}"
                )
    destination.mkdir(parents=True, exist_ok=True)
    rows, cases, initial = {}, {}, {}
    config = file_hash(directory / "manifest.json")
    for sha in revisions:
        cases[sha], rows[sha] = {}, {}
        for order in seeds:
            values, info = {}, {}
            for task in TASKS:
                case = directory / "episodes" / sha / str(order) / task
                if not (case / "receipt.json").exists():
                    continue
                identity = dict(
                    revision=sha,
                    order=order,
                    target=task,
                    config=config,
                    trial=manifest["trial"],
                )
                row = read_case(case, identity)
                receipt = read(case / "receipt.json")
                state_hash = file_hash(case / "initial-state.json")
                if (
                    state_hash != receipt["initial_state_sha256"]
                    or initial.setdefault(task, state_hash) != state_hash
                ):
                    raise ValueError(f"initial scene differs for {task}")
                if row["target_id"] != task or type(row["passed"]) is not bool:
                    raise ValueError(f"invalid scored outcome for {task}")
                values[task] = row["passed"]
                trace = Path("traces") / sha / str(order) / (task + ".txt")
                (destination / trace).parent.mkdir(parents=True, exist_ok=True)
                (destination / trace).write_text(
                    episode_digest(case / "episode.jsonl") + "\n"
                )
                info[task] = dict(
                    row=row,
                    trace=str(trace),
                    trace_sha256=receipt["trace_sha256"],
                    initial_state_sha256=state_hash,
                )
            rows[sha][str(order)] = values
            cases[sha][str(order)] = info
        if sha in search["scores"]:
            scores = {
                task: sum(rows[sha][str(o)][task] for o in seeds) / len(seeds)
                for task in TASKS
            }
            if scores != search["scores"][sha]:
                raise ValueError(
                    f"frontier scores differ from physical receipts for {sha}"
                )
    metrics = summarize(rows, TASKS, seeds)
    matrix = []
    for sha, label in revisions.items():
        for order in seeds:
            outcomes = rows[sha][str(order)]
            cells = []
            for task in TASKS:
                if task not in outcomes:
                    cells.append('<td class="pending">Pending</td>')
                    continue
                item = cases[sha][str(order)][task]
                cells.append(
                    f'<td><a class="{"pass" if outcomes[task] else "fail"}" href="{item["trace"]}">'
                    f"{'Pass' if outcomes[task] else 'Fail'}</a></td>"
                )
            score = (
                f"{sum(outcomes.values())}/9"
                if len(outcomes) == 9
                else f"{len(outcomes)}/9 scored"
            )
            matrix.append(
                f"<tr><th>{label}<small>{sha[:10]} · order {order}</small></th>{''.join(cells)}<td>{score}</td></tr>"
            )
    progress = []
    for index in range(manifest["rounds"] + 1):
        label = f"Round {index}" if index else "Base"
        record = next((r for r in search["rounds"] if r["number"] == index), {})
        sha = record.get("best") if index else base
        score = metrics["scores"].get(sha)
        status = f"{score}/{len(seeds) * 9}" if score is not None else "Pending"
        detail = (
            f"Best completed revision {sha[:10]}"
            if index and sha
            else (base[:10] if not index else "Awaiting a completed round")
        )
        if score is not None:
            detail += f" · {100 * score / (len(seeds) * len(TASKS)):.1f}% passed"
        progress.append(
            f"<article><h3>{label}</h3><strong>{status}</strong><p>{detail}</p></article>"
        )
    transitions = []
    for sha, label in revisions.items():
        if sha == base:
            continue
        for order in seeds:
            recovered = (
                ", ".join(metrics["recoveries"][sha][str(order)]) or "none observed"
            )
            lost = ", ".join(metrics["regressions"][sha][str(order)]) or "none observed"
            transitions.append(
                f"<li>{label} ({sha[:10]}), order {order}: recovered {recovered}; regressed {lost}.</li>"
            )
    transition_html = (
        "<h3>Matched changes from the base</h3><ul>" + "".join(transitions) + "</ul>"
        if transitions
        else ""
    )
    history = []
    repo = CandidateRepo(directory / "git")
    for record in search["rounds"]:
        for op in record["proposals"]:
            sha = op.get("revision")
            diffs = ""
            if sha and sha not in op["parents"]:
                for parent in op["parents"]:
                    diff = repo.git("diff", parent, sha, "--", "evolved/")
                    diffs += f"<details><summary>Changes from {parent[:10]}</summary><pre>{escape(diff)}</pre></details>"
            reason = escape(op.get("reason", ""))
            result = ""
            if sha:
                verified = sum(len(order) for order in rows[sha].values())
                result = (
                    "<p>"
                    + candidate_result(
                        metrics["scores"][sha], verified, len(seeds) * len(TASKS)
                    )
                    + "</p>"
                )
            if sha in notes:
                hypothesis = notes[sha]["hypothesis"]
                result += (
                    f"<p>{escape(hypothesis['mechanism'])}</p>"
                    f"<p><strong>Prediction</strong> {escape(hypothesis['prediction'])}</p>"
                    f'<p><a href="hypothesis-{sha}.json">Read the pre-evaluation hypothesis, '
                    "source citations and admission probe</a>.</p>"
                )
                save(destination / f"hypothesis-{sha}.json", notes[sha])
            parents = ", ".join(p[:10] for p in op["parents"])
            history.append(
                f"<article><h3>Round {record['number']} · {op['kind']}</h3>"
                f"<p>{escape(op['status'])} · parents {parents} · revision {(sha or 'pending')[:10]}</p>"
                f"{result}<p>{reason}</p>{diffs}</article>"
            )
    with sqlite3.connect(
        (directory / "sail.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        settled, calls, uncertain = db.execute(
            "select coalesce(sum(case when status='settled' then cost end),0),count(*),count(case when status='uncertain' then 1 end) from requests"
        ).fetchone()
    with sqlite3.connect(
        (directory / "gpu.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        gpu_seconds = db.execute(
            "select coalesce(sum(seconds),0) from jobs where status!='reserved'"
        ).fetchone()[0]
    prior = manifest["prior_usage"]
    usage = dict(
        settled_nusd=settled - prior["settled_nusd"],
        calls=calls - prior["calls"],
        uncertain=uncertain,
        closed_gpu_hours=(gpu_seconds - manifest["prior_gpu_seconds"]) / 3600,
    )
    execution = execution_evidence(directory)
    context = ""
    if continuation is not None:
        execution["reviewed_candidates"] = list(notes)
        context = (
            "<h2>Corrected second round</h2><p>This search continues from the measured base and first mutation. "
            "The new author reads complete episode reviews and tests a predicted actor change before admission. "
            "The resource totals include the original comment-only repeat. "
            '<a href="../">Original study and control results</a>.</p>'
        )
        candidate_scores = []
        for sha, label in revisions.items():
            verified = sum(len(c) for c in rows[sha].values())
            result = candidate_result(
                metrics["scores"][sha], verified, len(seeds) * len(TASKS)
            )
            candidate_scores.append(
                f"<li><strong>{escape(label)}</strong> ({sha[:10]}) · {result}</li>"
            )
        context += (
            "<h3>Individual harness success rates</h3><ul>"
            + "".join(candidate_scores)
            + "</ul>"
        )
    public_manifest = {k: v for k, v in manifest.items() if k != "data_root"}
    save(
        destination / "study.json",
        dict(
            manifest=public_manifest,
            search=search,
            metrics=metrics,
            cases=cases,
            usage=usage,
            execution=execution,
        ),
    )
    coverage = ", ".join(f"order {o}: {n}/9" for o, n in metrics["coverage"].items())
    scheduling = ""
    if execution["peak_study_processes"]:
        scheduling = (
            f"<p>The first {execution['serial_receipts']} verified episodes ran "
            f"sequentially. Independent episodes then shared GPU 0, with up to "
            f"{execution['peak_study_processes']} simulator processes observed together. "
            "Each retained its own scene, task memory and three-hour wall limit. "
            "The actor could observe elapsed time, including contention.</p>"
        )
    retries = execution["superseded_attempts"]
    if retries:
        labels = ", ".join(
            f"{item['task']} (order {item['order']}, {item['revision'][:10]})"
            for item in retries
        )
        scheduling += (
            f"<p>{len(retries)} interrupted or unscored attempts were subsequently "
            f"rerun to a verified physical outcome. The resource ledger includes these "
            f"attempts. Affected cells were {escape(labels)}.</p>"
        )
    values = dict(
        continuation=context,
        scheduling=scheduling,
        cards="".join(progress),
        tasks="".join(f"<th>{t}</th>" for t in TASKS),
        matrix="".join(matrix),
        history="".join(history) or "<p>Awaiting the first proposal.</p>",
        model=escape(manifest["model"]),
        orders=", ".join(map(str, seeds)),
        cap=str(manifest["merge_limit"]),
        rounds=str(manifest["rounds"]),
        receipt_count=str(sum(len(d) for v in rows.values() for d in v.values())),
        coverage=escape(coverage),
        transitions=transition_html,
        provider=escape(manifest["backend"].upper()),
        budget=f"{usage['calls']:,} SAIL requests, ${usage['settled_nusd'] / 1e9:.4f} priced usage, "
        f"{uncertain} unsettled requests and {usage['closed_gpu_hours']:.2f} closed GPU-hours",
    )
    page = Path(__file__).with_name("paper_report.html").read_text()
    for key, value in values.items():
        page = page.replace("{{" + key + "}}", value)
    (destination / "index.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--continuation",
        type=Path,
        help="Read the separately registered reviewed search",
    )
    args = parser.parse_args()
    render(args.run, args.destination, continuation=args.continuation)
