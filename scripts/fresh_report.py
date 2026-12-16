"""Render the two physical experiments from verified receipts and live ledgers."""

import argparse
import base64
from collections import Counter
from datetime import datetime
import html
import json
from pathlib import Path
import sqlite3
import time
from zoneinfo import ZoneInfo

from castle_harness.evolution import read
from scripts.episode_analyst import ANALYST
from scripts.fresh_investigation import LEAD, verify_case
from scripts.fresh_proposals import SYNTHESIS, AUTHOR, REVIEWER

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f7f8f5;color:#172b24;font:16px/1.55 system-ui,sans-serif}
main{max-width:1120px;margin:auto;padding:28px clamp(16px,5vw,60px)}header{display:flex;gap:28px;justify-content:space-between;align-items:center}
h1,h2{font-family:Georgia,serif;line-height:1.12;font-weight:500;letter-spacing:-.035em}h1{font-size:clamp(2.3rem,5vw,4rem);margin-bottom:.45em}
h2{font-size:2rem;margin-bottom:.5em}h3{font-size:1.05rem}section{border-top:1px solid #bdcdc4;margin-top:28px;padding:12px 0}
small{color:#4a6358}.views{display:flex;min-width:32%;max-width:38%}.views img{width:33.33%;height:auto;object-fit:contain}
.scroller{overflow-x:auto}table{border-collapse:collapse;width:100%}th,td{text-align:left;padding:8px 12px 8px 0;border-bottom:1px solid #d5ded7}
a,summary{color:#15573e}summary{cursor:pointer;font-weight:650;padding:8px 0}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#ecf1eb;padding:12px}
code{overflow-wrap:anywhere}nav{display:flex;gap:16px;flex-wrap:wrap;margin:20px 0}.pass{color:#15573e}.fail{color:#873e2c}
@media(max-width:650px){header{display:block}.views{max-width:72%}main{padding:16px}th,td{padding:6px}}
"""


def esc(x):
    return html.escape(str(x))


def js(path, default):
    return read(path) if path.is_file() else default


def table(columns, rows):
    return (
        '<div class="scroller"><table><thead><tr>'
        + "".join("<th>" + esc(c) + "</th>" for c in columns)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join("<td>" + esc(c) + "</td>" for c in row) + "</tr>"
            for row in rows
        )
        + "</tbody></table></div>"
    )


def verified_rows(arm, revision):
    reg = read(arm / "physical-registration.json")
    result = {}
    from castle_harness.pilot import file_hash

    manifest = read(arm / "manifest.json")
    config = file_hash(arm / "manifest.json")
    for order, task in reg["cells"]:
        path = arm / "episodes" / revision / str(order) / task
        if (path / "receipt.json").is_file():
            receipt = verify_case(
                path,
                dict(
                    revision=revision,
                    order=order,
                    target=task,
                    trial=manifest["trial"],
                    config=config,
                ),
            )
            if (
                receipt["initial_state_sha256"]
                != reg["paired_states"][f"{order}/{task}"]["initial"]
            ):
                raise ValueError("Paired reset mismatch")
            result[(order, task)] = receipt["row"]
    return result


def paired_results(base, child):
    base_passes = child_passes = 0
    gains, losses = [], []
    for cell, row in sorted(child.items()):
        parent_pass, child_pass = base[cell]["passed"], row["passed"]
        base_passes += int(parent_pass)
        child_passes += int(child_pass)
        if child_pass != parent_pass:
            order, task = cell
            (gains if child_pass else losses).append(f"{task}/{order}")
    return base_passes, child_passes, gains, losses


def followup_table(base, evolved, original):
    metrics = []
    for label, control in (
        ("Existing original at 4M vs evolved at 8M", base),
        ("Original vs evolved, both at 8M", original),
    ):
        pairs = {cell: row for cell, row in evolved.items() if cell in control}
        if not pairs:
            metrics.append([label, "Awaiting overlapping 8M grades" if control is original
                            else "Awaiting evolved grade", "—", "—", "—"])
            continue
        before, after, gains, losses = paired_results(control, pairs)
        metrics.append([label, f"{before} of {len(pairs)}", f"{after} of {len(pairs)}",
                        ", ".join(gains) or "None", ", ".join(losses) or "None"])
    return table(["Comparison", "Original passes", "Evolved passes", "Newly passing", "Lost passes"], metrics)


def matched_section(arm, baseline_rows):
    protocol = read(arm / "protocol.json")
    selection = js(arm / "selection.json", {})
    parts = [
        '<section id="matched"><h2>Evolved harness at a larger budget</h2>',
        f"<p>Each actor gets {protocol['max_total_tokens']:,} tokens per episode and up to "
        f"{protocol['max_output_tokens']:,} output tokens per reply. Both run on the same "
        "18 registered task/order pairs. The evolved actor runs first.</p>",
    ]
    if selection:
        evolved = verified_rows(arm, selection["evolved"])
        original = verified_rows(arm, selection["original"])
        parts.append(f"<p>Evolved actor <code>{esc(selection['evolved'][:10])}</code> has "
                     f"{len(evolved)}/18 grades. The original has {len(original)}/18 at 8M. "
                     "The first comparison changes both actor and budget. The second matches the budget.</p>")
        parts.append(followup_table(baseline_rows, evolved, original))
    else:
        parts.append("<p>Queued for the final evolved actor. Selection follows both 4M search rounds.</p>")
    parts.append("</section>")
    return "".join(parts)


def render(shared, root):
    arm = root / "search"
    pilots = root / "pilots"
    reg = read(arm / "physical-registration.json")
    base = reg["actor_at_start"]
    p_rev = read(pilots / "physical-registration.json")["actor_at_start"]
    now = datetime.now(ZoneInfo("America/New_York")).strftime(
        "%b %d, %Y · %I:%M:%S %p Eastern"
    )
    state = js(arm / "search.json", {"rounds": [], "scores": {}})
    pics = []
    for v in ("top", "front", "side"):
        image = shared / "episodes" / base / "0/U0008/images" / f"target_{v}.png"
        pics.append(
            f'<img alt="U0008 {v} target drawing" src="data:image/png;base64,{base64.b64encode(image.read_bytes()).decode()}">'
        )
    body = [
        f'<small>Castle assembly · {esc(now)}</small><header><div><h1>Opus-guided harness evolution</h1><p>Opus 5.5 investigates and writes changes. DeepSeek V4.1 Flash on SAIL controls the UR5e.</p></div><div class="views">{"".join(pics)}</div></header>',
        '<nav><a href="#search">GEPA scores</a>'
        + ('<a href="#matched">Evolved actor at 8M</a>' if (root / "matched-8m/protocol.json").is_file() else "")
        + '<a href="#pilots">8M pilots</a><a href="#reviews">Trace analysis</a><a href="#algorithm">Algorithm</a><a href="#prompts">Role prompts</a></nav>',
    ]
    with sqlite3.connect(
        (shared / "sail.sqlite").as_uri() + "?mode=ro", uri=True
    ) as db:
        spent, n = db.execute(
            "select coalesce(sum(cost),0),count(*) from requests where status='settled'"
        ).fetchone()
        pending, reserved = db.execute(
            "select count(*), coalesce(sum(cost),0) from requests where status='uncertain'"
        ).fetchone()
        charges = {
            k: (v, z)
            for k, v, z in db.execute(
                "select episode,coalesce(sum(case when status='settled' then cost else 0 end),0),count(*) from requests join episode_requests using(id) group by episode"
            )
        }
    body.append(
        f"<p>Shared SAIL spend <strong>${spent / 1e9:.4f} settled</strong>. The $20 cap also covers up to ${reserved / 1e9:.4f} across {pending} open reservations. Each pilot has a $2 ceiling across attempts.</p>"
    )
    body.append(
        '<section id="search"><h2>GEPA scores</h2><p>Every complete candidate has 18 graded episodes, nine structures in two orders. The baseline reuses the original 4M-token SAIL receipts. Each admitted child is scheduled for an 18-worker cohort. Earlier baseline episodes included sequential and parallel execution. Time spent sharing GPU 0 counts against the three-hour wall limit.</p>'
    )
    candidates = [base]
    for event in sorted((arm / "evaluations").glob("*/recovery-*.json")):
        recovery = read(event)
        tasks = ", ".join(recovery["tasks"])
        body.append(
            f"<p><strong>Execution change for {esc(recovery['revision'][:10])}.</strong> "
            f"{esc(tasks)} in order {esc(recovery['order'])} restarted together after "
            f"{esc(recovery['prior_graded'])} grades. These retries and subsequent new episodes "
            "return malformed tool arguments to the actor for correction. The original baseline "
            "and previously completed grades used the earlier parser.</p>"
        )
    proposal_rows = []
    for rnd in state["rounds"]:
        for prop in rnd["proposals"]:
            rev = prop.get("revision")
            if rev and rev not in candidates:
                candidates.append(rev)
            proposal_rows.append(
                [
                    rnd["number"],
                    prop["kind"],
                    ", ".join(x[:8] for x in prop["parents"]),
                    rev[:8] if rev else "—",
                    prop["status"],
                ]
            )
    summaries = []
    comparisons = []
    matrix = []
    baseline_rows = verified_rows(arm, base)
    for revision in candidates:
        rows = baseline_rows if revision == base else verified_rows(arm, revision)
        if revision != base and rows:
            before, after, gains, losses = paired_results(baseline_rows, rows)
            comparisons.append(
                [
                    revision[:10],
                    len(rows),
                    before,
                    after,
                    ", ".join(gains) or "None",
                    ", ".join(losses) or "None",
                ]
            )
        passes = sum(x["passed"] for x in rows.values())
        summaries.append(
            [
                revision[:10],
                "Original actor" if revision == base else "Evolved actor",
                f"{len(rows)} / 18",
                f"{passes} / 18 ({passes / 18:.1%})"
                if len(rows) == 18
                else "Awaiting full cohort",
            ]
        )
        for (order, task), r in sorted(rows.items()):
            matrix.append(
                [
                    revision[:10],
                    task,
                    order,
                    "Pass" if r["passed"] else "Fail",
                    f"{r['parts_correct']}/{r['parts']}",
                    r["budget_exhausted"] or r["failure_category"],
                    f"{r['input_tokens']:,}",
                    f"{r['output_tokens']:,}",
                ]
            )
    body.append(table(["Revision", "Actor", "Graded", "Success"], summaries))
    if comparisons:
        body.append(
            "<h3>Matched physical grades</h3><p>Both pass counts use the same graded task/order pairs.</p>"
            + table(
                [
                    "Child",
                    "Pairs",
                    "Original passes",
                    "Child passes",
                    "Newly passing",
                    "Previously passing",
                ],
                comparisons,
            )
        )
    if proposal_rows:
        body.append(
            table(["Round", "Operator", "Parents", "Child", "Status"], proposal_rows)
        )
    body.append(
        "<details><summary>Graded task and order outcomes</summary>"
        + table(
            [
                "Revision",
                "Structure",
                "Order",
                "Grade",
                "Parts",
                "Budget or failure",
                "Input tokens",
                "Output tokens",
            ],
            matrix,
        )
        + "</details></section>"
    )
    if (root / "matched-8m/protocol.json").is_file():
        body.append(matched_section(root / "matched-8m", baseline_rows))
    body.append(
        '<section id="pilots"><h2>Two higher-budget retries</h2><p>Both repeat the earlier first mutation on two selected failures. The maximum cumulative tokens doubles from 4M to 8M. Each retry starts from its matched initial state and uses the same images, actor and physical grader. These diagnostic episodes stay outside the GEPA score matrix.</p>'
    )
    results = verified_rows(pilots, p_rev)
    pilot_rows = []
    for order, task in read(pilots / "physical-registration.json")["cells"]:
        previous = read(
            shared / "episodes" / p_rev / str(order) / task / "receipt.json"
        )["row"]
        current = results.get((order, task))
        logroot = pilots / "episodes" / p_rev / str(order)
        streams = sorted(
            logroot.glob("." + task + "-*/episode.jsonl"),
            key=lambda f: f.stat().st_mtime,
        )
        turns = sum(1 for _ in streams[-1].open()) if streams else 0
        cost, n = charges.get(f"{pilots.resolve()}:{p_rev}/{order}/{task}", (0, 0))
        pilot_rows.append(
            [
                task,
                order,
                f"{previous['parts_correct']}/{previous['parts']} · {previous['budget_exhausted']}",
                ("Pass" if current["passed"] else "Fail")
                + f" · {current['parts_correct']}/{current['parts']}"
                if current
                else f"Ungraded · {turns} logged turns",
                f"${cost / 1e9:.4f}",
                n,
            ]
        )
    body.append(
        table(
            [
                "Structure",
                "Order",
                "4M outcome",
                "8M outcome",
                "Settled SAIL",
                "Requests",
            ],
            pilot_rows,
        )
        + "</section>"
    )
    body.append('<section id="reviews"><h2>Trace analysis and changes</h2>')
    for item in sorted((arm / "analysis").glob("*/brief.json")):
        rev = item.parent.name
        completed = list(item.parent.glob("episodes/*/*/review-0.json"))
        counts = Counter()
        for journal in item.parent.glob("episodes/*/*/tools-*.jsonl"):
            for line in journal.read_text().splitlines():
                try:
                    counts[json.loads(line)["tool"]] += 1
                except json.JSONDecodeError:
                    pass
        body.append(
            f"<p><code>{esc(rev[:10])}</code> · {len(completed)}/18 episode reviews. Analysts opened {counts['inspect']} text pages, made {counts['search']} searches, and requested {counts['drawing']} drawings or crops.</p>"
        )
        body.append(
            "<details><summary>Investigation questions</summary><pre>"
            + esc(json.dumps(read(item), ensure_ascii=False, indent=2))
            + "</pre></details>"
        )
    for h in sorted((arm / "proposals").glob("*/*/hypothesis-*.json")):
        hyp = read(h)
        body.append(
            f"<h3>{esc(h.parent.parent.name)} · parent {esc(h.parent.name[:10])}</h3><p>{esc(hyp['mechanism'])}</p><p><strong>Predicted token effect.</strong> {esc(hyp['predicted_tokens'])}</p>"
        )
    drafts = (arm / "proposals").glob("*/*/attempt-*/draft.json")
    for draft_path in sorted(drafts, key=lambda p: (str(p.parents[1]), int(p.parent.name[8:]))):
        attempt = draft_path.parent
        draft = read(draft_path)
        verdict = js(attempt / "review.json", {})
        paths = ["/".join(edit["path"]) for edit in draft["edits"]]
        label = f"{attempt.parent.parent.name} · {attempt.parent.name[:10]} · draft {int(attempt.name[8:]) + 1}"
        body.append(
            f"<details><summary>{esc(label)} · {esc(verdict.get('verdict', draft['decision']))}</summary>"
            f"<p><strong>Actor changes</strong> {esc(', '.join(paths) or 'None submitted')}</p>"
            f"<p>{esc(draft['rationale'])}</p><p>{esc(verdict.get('reason', 'Awaiting review.'))}</p>"
        )
        if draft["decision"] == "propose":
            for edit in draft["edits"]:
                body.append(f"<h3>{esc('/'.join(edit['path']))}</h3><pre>{esc(edit['replacement'])}</pre>")
            result = js(attempt / "verified-probe.json", {})
            if result:
                body.append("<h3>Replay evidence</h3><pre>" + esc(json.dumps(result, indent=2)) + "</pre>")
        body.append("</details>")
    body.append('''</section><section id="algorithm"><h2>How a child earns a score</h2>
<pre>pool = {original_actor: verified_baseline_scores}
for round in [1, 2]:
    parents = GEPA_frontier(pool)  # best per task, with GEPA dominance filtering
    try_eligible_merges(parents, shared_round_limit=3)
    for parent in parents:
        propose_and_score(parent)
    try_eligible_merges(frontier_after_mutations(), remaining_round_slots)

def propose_and_score(parent, optional_merge_parent=None):
    questions = investigation_lead(actor_files, Git_history, grades)
    reports = parallel_episode_analysts(questions, search, inspect, drawings, notes)
    history = previous_scored_children(diffs, grades, analyst_reports)
    hypothesis = synthesize(reports, history)  # may ask for follow-up evidence or abstain
    repeat:
        patch, prediction = author(hypothesis, replay_inputs, previous_critique)
        if author_abstained: return
        observed = check_behavior(parent, patch, prediction)
        if check_failed: return_feedback_and_repeat()
        verdict = independent_reviewer(patch, observed, evidence)
        if verdict == material: break
        return_feedback_and_repeat()
    child = git_commit_reviewed_actor(parent, patch, optional_merge_parent)
    grades = run_SAIL(child, nine_tasks, two_orders, frozen_verifier)
    pool[child] = per_task_mean(grades)  # all 18 grades required</pre>
<p>Merges use the same review and scoring procedure. The search samples at most 12 pairs per phase, then favors complementary task scores and checks for a common ancestor and compatible module changes. The three-merge allowance spans both phases of a round.</p></section>''')
    body.append('<section id="prompts"><h2>Configured role prompts</h2>')
    for name, prompt in [
        ("Investigation lead", LEAD),
        ("Episode analyst", ANALYST),
        ("Hypothesis synthesis", SYNTHESIS),
        ("Mutation author", AUTHOR),
        ("Independent reviewer", REVIEWER),
    ]:
        body.append(
            f"<details><summary>{name}</summary><pre>{esc(prompt)}</pre></details>"
        )
    body.append("</section>")
    page = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Opus-guided Castle study</title><style>'
        + STYLE
        + "</style></head><body><main>"
        + "".join(body)
        + "</main></body></html>"
    )
    path = root / "index.html"
    stage = path.with_suffix(".new")
    stage.write_text(page)
    stage.replace(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shared", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    while True:
        render(a.shared.resolve(), a.root.resolve())
        if not a.watch or (
            (a.root / "search/complete.json").exists()
            and len(list((a.root / "pilots/episodes").glob("*/*/*/receipt.json"))) == 2
            and (not (a.root / "matched-8m/protocol.json").is_file()
                 or (a.root / "matched-8m/complete.json").is_file())
        ):
            break
        time.sleep(45)
