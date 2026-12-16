"""Author and independently review a change against inspected block-stacking evidence."""

import dataclasses
import json
from collections import Counter
from pathlib import Path

from castle_harness.candidates import CandidateRepo, canonical
from castle_harness.evolution import read, save
from castle_harness.frontier import Abstained
from scripts.claude_mutations import ClaudeMutator, digest
from scripts.episode_analyst import review, reviews
from scripts.fresh_investigation import (
    EMAIL,
    MODEL,
    TEXT,
    STRINGS,
    actor_packet,
    plan,
    schema,
)
from scripts.probe_context import observed_inputs
from scripts.review_admission import apply_edits, check_instruction, executables
from scripts.trace_probe import verify_probe

SYNTHESIS = """You are the research lead for a UR5e building a structure from three orthographic drawings.
Read the actual effective actor prompt in prompts/paper_image.txt plus any parent prompt, skill, policy
and tool overlays in actor_files. Study the matched outcomes, Git search history and the analysts' cited
findings. Form one falsifiable hypothesis for a reusable executable skill, perception/geometry tool,
action policy, or prompt improvement. Predict the first altered decision, the physical outcome, and the
direction of actor input and output tokens at matched progress. Include successful contrary evidence.
Use only case IDs and turn numbers in the supplied analysts' citations. If you need information, request
a particular question from an assigned analyst. Choose abstain when the evidence is insufficient."""
REFERENCE = schema(dict(case=TEXT, turn={"type": "integer"}))
HYP = schema(
    dict(
        decision={"enum": ["propose", "ask_analyst", "abstain"]},
        mechanism=TEXT,
        predicted_success=TEXT,
        predicted_tokens=TEXT,
        falsifier=TEXT,
        counterevidence=TEXT,
        evidence={"type": "array", "items": REFERENCE},
        followup_case=TEXT,
        followup_question=TEXT,
    )
)
AUTHOR = """Implement the mechanism for the real block-stacking actor. Prefer programs that replace repeated
visual/geometric reasoning or perform a controllable action policy. See actor_files for the exact base
text and overlays. The actor sees top/front/side target PNGs, get_task part sizes and observe poses, and
dispatches move_part through the physical planner. Edited tools define run(args), return JSON, and read
task.json, state.json, target_top.png, target_front.png and target_side.png in their sandbox. To automate
a physical decision, orchestration defines run(args) and returns {"tool":"move_part","arguments":{...}},
{"instruction":"..."} or null. Skills are named .md files. A nonempty prompt replaces the base prompt.
Edit paths: ["tools",name] accepts {description, parameters, code}, ["tools",name,"code"], ["skills",filename],
["orchestration"] or ["prompt"]. Use replacement format text for strings and json for whole tool objects.
Retain verification, budgets and actor visibility. Do not encode target-specific answers. Explain physical
success AND token savings, matched-progress comparison, regression risks and a falsifier. Write a probe
BEFORE running the change. For tool or policy changes use one supplied replay input in probe_json:
{"case":"U0008/0","through_turn":3,"component":"tool/name","arguments":{},"field":["output_key"],
"before":{"available":false},"after":{"available":true,"value":...}}. through_turn must exactly match
the offered replay input. field selects a JSON path in the tool RESULT (not its inputs). A new tool may
use a readily predicted boolean, length or invariant field of its genuine output. Prior visible tool output
can be mounted via optional files {filename.json:{turn,call_id,field}}. For an instruction-only change use
{"component":"instruction","path":["skills","guide.md"],"text":"exact new substring","trigger":"...",
"action":"..."}. For a proposed merge, preserve complementary modules and explain each parent's contribution.
Use reviewer feedback in your resubmissions. You may abstain if no meaningful change is justified."""
EDIT = schema(dict(path=STRINGS, format={"enum": ["text", "json"]}, replacement=TEXT))
PATCH = schema(
    dict(
        decision={"enum": ["propose", "abstain"]},
        edits={"type": "array", "items": EDIT},
        probe_json=TEXT,
        rationale=TEXT,
        predicted_success=TEXT,
        predicted_tokens=TEXT,
        falsifier=TEXT,
    )
)
REVIEWER = """You independently review the actual changes to the block-stacking actor and the observed
parent/child behavioral probe. Locate the first decision that would materially differ. Check whether the
evidence actually predicts better physical grades and fewer input/output tokens at comparable progress.
Check successful counterexamples, regressions, verifier independence, generality, and that the actor can
use the proposed tools. A proof a tool exists alone is weak evidence. Assess executable programs and
instruction changes alike. Return insufficiently_novel if the difference is cosmetic, inaccessible,
unjustified, or unconvincing. Specify the missing observation, comparison or behavior the author must
supply. Return material only if the cited mechanism plausibly improves the actor. Physical grades come later."""
VERDICT = schema(
    dict(
        verdict={"enum": ["material", "insufficiently_novel"]},
        reason=TEXT,
        first_decision=TEXT,
        expected_success=TEXT,
        expected_tokens=TEXT,
        strongest_objection=TEXT,
    )
)


async def revise_until_accepted(directory, draft, judge):
    feedback = ""
    attempt = 0
    while True:
        folder = directory / f"attempt-{attempt}"
        proposal = await draft(attempt, feedback)
        save(folder / "draft.json", proposal)
        if proposal.get("decision") == "abstain":
            raise Abstained(proposal["rationale"])
        verdict = await judge(attempt, proposal)
        save(folder / "review.json", verdict)
        if verdict["verdict"] == "material":
            save(
                directory / "accepted-attempt.json",
                dict(attempt=attempt, review_sha256=digest(verdict)),
            )
            return proposal
        feedback = canonical(dict(previous_proposal=proposal, review=verdict))
        attempt += 1


def evidence_packet(arm, sha, reports, hyp):
    by_case = {r["case"]["id"]: r for r in reports}
    selected = {}
    for ref in hyp["evidence"]:
        label, turn = ref["case"], ref["turn"]
        if label not in by_case or turn not in by_case[label]["summary"]["citations"]:
            raise ValueError(f"Analyst did not cite {label} turn {turn}")
        selected.setdefault(label, set()).add(turn)
    if len(selected) < 2 or (
        any(r["case"]["passed"] for r in reports)
        and not any(by_case[k]["case"]["passed"] for k in selected)
    ):
        raise ValueError(
            "Cite distinct inspected episodes including a successful comparator"
        )
    result = []
    for label, turns in selected.items():
        case = by_case[label]["case"]
        path = (
            arm / "episodes" / sha / str(case["order"]) / case["task"] / "episode.jsonl"
        )
        rows = [json.loads(line) for line in path.read_bytes().splitlines()]
        last = max(turns)
        options = list(observed_inputs(rows))
        record = next(
            (v for v in reversed(options) if v["through_turn"] <= last),
            options[0] if options else None,
        )
        events = [rows[n - 1] for n in sorted(turns)]
        result.append(
            dict(
                case=label,
                trace_sha256=case["trace"],
                events=events,
                replay_input=record,
            )
        )
    return result


def decoded(patch):
    return [
        dict(
            path=e["path"],
            value=json.loads(e["replacement"])
            if e["format"] == "json"
            else e["replacement"],
        )
        for e in patch["edits"]
    ]


def author_input(base, critique, request):
    payload = dict(base, previous_review=critique)
    if request.is_file():
        # A submitted request is content-addressed. Preserve its exact contract
        # on resume, including requests made before the runtime note was added.
        prior = read(request)["payload"]
        if "actor_runtime" in prior:
            payload["actor_runtime"] = prior["actor_runtime"]
    else:
        payload["actor_runtime"] = (
            "Frozen actor interface (castle_harness/isolated_python.py, tools.py): "
            "the executor serializes the value returned by run(args); do not print. "
            "It retains only the last 4,000 bytes of stdout. The dispatcher calls "
            "json.loads on that suffix. Even an exit-0 tool can therefore produce "
            "Extra data or Expecting value when large plans overflow the output. "
            "Return a compact current decision and summary. A tool may store a larger "
            "plan in its writable episode directory and retrieve it on a later call. "
            "Orchestration receives the recorded last_results; its probe arguments are {}."
        )
    return payload


def probe(arm, sha, parent, child, patch, packets):
    if child.admission_components() == parent.admission_components():
        raise ValueError("No material actor component changed")
    spec = json.loads(patch["probe_json"])
    if spec["component"] == "instruction":
        return check_instruction(parent, child, spec)
    if executables(parent).get(spec["component"]) == executables(child).get(
        spec["component"]
    ):
        raise ValueError("Probe must target an edited executable")
    packet = next((p for p in packets if p["case"] == spec["case"]), None)
    if (
        not packet
        or not packet["replay_input"]
        or spec["through_turn"] != packet["replay_input"]["through_turn"]
    ):
        raise ValueError("Choose one of the supplied replay contexts")
    task, order = spec["case"].split("/")
    path = arm / "episodes" / sha / order / task
    return verify_probe(
        path,
        read(path / "receipt.json")["identity"],
        parent,
        child,
        {**spec, "trace_sha256": packet["trace_sha256"]},
    )


def previous_children(state, number):
    return sorted({
        p["revision"]
        for rnd in state["rounds"] if rnd["complete"] and rnd["number"] < number
        for p in rnd["proposals"]
        if p["status"] == "scored" and p["revision"] != state["config"]["base"]
    })


def move_summary(trace):
    first = None
    attempted = accepted = 0
    rejected = Counter()
    with trace.open() as stream:
        for line in stream:
            event = json.loads(line)
            for call in event["tool_results"]:
                if call["name"] != "move_part":
                    continue
                first = event["turn"] if first is None else first
                attempted += 1
                result = call["result"]
                if result.get("ok") is True:
                    accepted += 1
                else:
                    rejected[result.get("reason") or "no reported reason"] += 1
    return dict(first_move_turn=first, attempted_moves=attempted, planner_ok=accepted,
                rejections=dict(rejected))


async def evaluated_children(arm, state, number, parent, parent_reports):
    comparisons = {}
    for revision in previous_children(state, number):
        if revision == parent:
            reports = parent_reports
        else:
            await plan(arm, revision)
            reports = await reviews(arm, revision)
        actor = actor_packet(arm, revision)
        cases = []
        for report in reports:
            case = report["case"]
            suffix = Path(str(case["order"])) / case["task"] / "episode.jsonl"
            cases.append(dict(
                physical=case, analyst=report["summary"],
                child_moves=move_summary(arm / "episodes" / revision / suffix),
                original_moves=move_summary(arm / "episodes" / state["config"]["base"] / suffix),
            ))
        comparisons[revision] = dict(
            diff_from_original=actor["actor_diff_from_base"],
            admission=actor["git_admission_notes"],
            cases=cases,
        )
    return comparisons


async def propose(arm, sha, number, merge=None):
    parent = CandidateRepo(arm / "git").load(sha)
    suffix = "-" + merge[0][:12] if merge else ""
    directory = arm / "proposals" / f"round-{number}" / (sha + suffix)
    model = ClaudeMutator(arm, MODEL, EMAIL, cli=Path.home() / ".local/bin/claude")
    session = f"{sha}-round-{number}{suffix}"
    await plan(arm, sha)
    reports = await reviews(arm, sha)
    context = dict(
        **actor_packet(arm, sha), reports=reports, search=read(arm / "search.json")
    )
    # Freeze the context on first entry so a later partial score or pending
    # proposal cannot alter the inputs used by an earlier paid stage.
    if (directory / "context.json").exists():
        context = read(directory / "context.json")
    else:
        previous = await evaluated_children(arm, context["search"], number, sha, reports)
        if previous:
            context["previously_evaluated_actors"] = previous
            context["development_objective"] = (
                "Prioritize converting an originally failed physical task into a full verifier pass. "
                "Use the preceding candidates' actual diffs, grades and independently inspected traces "
                "to identify the unresolved failure. Consider an executable perception, placement, "
                "sequencing or recovery program the actor can use on a hard case. Show the first "
                "changed decision and explain what the earlier intervention did on that case. "
                "Compare accepted moves against correctly placed parts. A planner-accepted move "
                "can be a temporary staging move or a placement at incorrect coordinates. "
                "The original run_python tool cannot open drawings under the paper protocol. "
                "A candidate-defined tool or orchestration hook can use PIL, NumPy and SciPy "
                "on the actual target PNGs and read the public part sizes and observed poses. "
                "For instance, test whether labeled metric drawings support programmatic "
                "localization before spending model turns estimating coordinates by eye. "
                "Preserve successful behavior and predict token usage at matched physical progress. "
                "Use current-parent turn citations for the replay and identify other revisions explicitly."
            )
        save(directory / "context.json", context)
    reports = context["reports"]
    if merge:
        await plan(arm, merge[0])
        context["other_reports"] = await reviews(arm, merge[0])
        context["other_parent"] = actor_packet(arm, merge[0])
        context["suggested_merged_program"] = dataclasses.asdict(merge[1])
    feedback = ""
    wave = 0
    while True:
        hyp = await model.generate(
            session,
            f"synthesis_{wave}",
            SYNTHESIS,
            dict(context, feedback=feedback),
            HYP,
        )
        save(directory / f"hypothesis-{wave}.json", hyp)
        if hyp["decision"] == "abstain":
            raise Abstained(hyp["mechanism"])
        if hyp["decision"] == "ask_analyst":
            row = next(
                (r["case"] for r in reports if r["case"]["id"] == hyp["followup_case"]),
                None,
            )
            if row:
                extra = await review(
                    arm,
                    sha,
                    row,
                    dict(followup=hyp["followup_question"], prior=context["reports"]),
                    wave=f"{session}-{wave + 1}",
                )
                for report in reports:
                    if report["case"]["id"] == row["id"]:
                        report["summary"]["citations"] = sorted(
                            set(
                                report["summary"]["citations"]
                                + extra["summary"]["citations"]
                            )
                        )
                context.setdefault("followup_answers", []).append(extra)
                feedback = "Use the follow-up evidence."
            else:
                feedback = "Select a case ID from the supplied reports."
            wave += 1
            continue
        try:
            packets = evidence_packet(arm, sha, reports, hyp)
            break
        except ValueError as error:
            feedback = str(error)
            wave += 1
    save(directory / "evidence.json", packets)
    base = dict(**actor_packet(arm, sha), hypothesis=hyp, cases=packets)
    if "previously_evaluated_actors" in context:
        base.update(previously_evaluated_actors=context["previously_evaluated_actors"],
                    development_objective=context["development_objective"])
    if merge:
        base.update(
            other_parent=context["other_parent"],
            suggested_merged_program=context["suggested_merged_program"],
        )

    async def draft(i, note):
        stage = f"author_{i}"
        request = model.stage_directory(session, stage) / "request.json"
        return await model.generate(
            session, stage, AUTHOR, author_input(base, note, request), PATCH
        )

    async def judge(i, proposal):
        try:
            child = apply_edits(parent, decoded(proposal))
            observation = probe(arm, sha, parent, child, proposal, packets)
        except (ValueError, KeyError, TypeError, SyntaxError, IndexError) as error:
            return dict(
                verdict="insufficiently_novel",
                reason=f"Behavioral admission failed: {error}",
            )
        save(directory / f"attempt-{i}" / "verified-probe.json", observation)
        return await model.generate(
            session,
            f"reviewer_{i}",
            REVIEWER,
            dict(base, proposal=proposal, physical_probe=observation),
            VERDICT,
        )

    accepted = await revise_until_accepted(directory, draft, judge)
    child = apply_edits(parent, decoded(accepted))
    save(
        directory / "admitted.json",
        dict(
            parent=sha,
            second_parent=merge[0] if merge else None,
            actor_digest=digest(child.components()),
            accepted_attempt=read(directory / "accepted-attempt.json"),
            evidence_sha256=digest(packets),
            traced_cases=[item["case"] for item in packets],
            proposal_digest=digest(accepted),
            hypothesis=hyp,
        ),
    )
    return child
