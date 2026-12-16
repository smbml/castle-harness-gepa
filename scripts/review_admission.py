"""Admit a reviewed mutation only after checking its predicted actor change."""

import argparse
import ast
import dataclasses
import fcntl
from pathlib import Path
import subprocess

from castle_harness.candidates import Candidate, CandidateRepo, canonical
from castle_harness.evolution import read, save
from scripts.trace_probe import file_hash, verify_probe


def apply_edits(parent, edits):
    values = dataclasses.asdict(parent)
    for edit in edits:
        path = edit["path"]
        allowed = (
            path in (["prompt"], ["orchestration"])
            or (len(path) == 2 and path[0] in ("skills", "tools"))
            or (
                len(path) == 3
                and path[0] == "tools"
                and path[2] in ("code", "description", "parameters")
            )
        )
        if not allowed or not all(isinstance(key, str) for key in path):
            raise ValueError("Edit must select an actor component")
        target = values
        for key in path[:-1]:
            if key not in target or not isinstance(target[key], dict):
                raise ValueError("Use a full component when introducing a tool")
            target = target[key]
        target[path[-1]] = edit["value"]
    return Candidate(**values)


def executables(actor):
    programs = {"tool/" + name: spec["code"] for name, spec in actor.tools.items()}
    if actor.orchestration:
        programs["orchestration"] = actor.orchestration
    return {name: ast.dump(ast.parse(code)) for name, code in programs.items()}


def check_instruction(parent, child, spec):
    if executables(parent) != executables(child):
        raise ValueError("An executable change requires an executable probe")
    path = spec["path"]
    if not (
        path == ["prompt"]
        or len(path) == 2
        and path[0] == "skills"
        or len(path) == 3
        and path[0] == "tools"
        and path[2] in ("description", "parameters")
    ):
        raise ValueError(
            "Instruction probe must select actor-visible instructions or tool schema"
        )

    def value(actor):
        field = dataclasses.asdict(actor)
        for key in path:
            if not isinstance(field, dict) or key not in field:
                return ""
            field = field[key]
        return field if isinstance(field, str) else canonical(field)

    text = spec["text"]
    if not all(
        isinstance(x, str) and x.strip()
        for x in [text, spec["trigger"], spec["action"]]
    ):
        raise ValueError(
            "An exact instruction, trigger and resulting action are required"
        )
    if text in value(parent) or text not in value(child):
        raise ValueError("The claimed actor instruction must be introduced by the edit")
    return dict(
        kind="actor-visible instruction",
        path=path,
        introduced=text,
        trigger=spec["trigger"],
        action=spec["action"],
    )


def admit(study, version, parent_revision):
    if not (study / "git" / ".git").is_dir():
        raise ValueError("Study Git repository is missing")
    scope = read(version.parent / "scope.json")
    if scope["parent"] != parent_revision or scope["manifest_sha256"] != file_hash(
        study / "manifest.json"
    ):
        raise ValueError(
            "Proposed actor or evaluation manifest differs from the reviewed parent"
        )
    repo = CandidateRepo(study / "git")
    parent = repo.load(parent_revision)
    hypothesis = read(version / "hypothesis.json")
    proposal = read(version / "proposal.json")
    spec = proposal["probe"]
    if hypothesis["decision"] != "propose":
        raise ValueError("A supported hypothesis is required")
    child = apply_edits(parent, proposal["edits"])
    if child.admission_components() == parent.admission_components():
        raise ValueError("No actor component changed")
    if spec["component"] == "instruction":
        result = check_instruction(parent, child, spec)
        assessment = read(version / "instruction-review.json")
        if (
            assessment["classification"] != "material"
            or not assessment["reason"].strip()
        ):
            raise ValueError(
                "Independent reviewer found no material instruction change"
            )
        result["assessment"] = assessment
    else:
        before, after = executables(parent), executables(child)
        if before.get(spec["component"]) == after.get(spec["component"]):
            raise ValueError("Probe must target an edited executable")
        manifest = read(study / "manifest.json")
        task, order = spec["task"], spec["order"]
        if (
            type(order) is not int
            or order not in manifest["order_seeds"]
            or task not in manifest["targets"]
        ):
            raise ValueError("Probe task or order is outside the study")
        case = study / "episodes" / parent_revision / str(order) / task
        identity = dict(
            revision=parent_revision,
            order=order,
            target=task,
            trial=manifest["trial"],
            config=file_hash(study / "manifest.json"),
        )
        result = verify_probe(case, identity, parent, child, spec)
    save(version / "verified-probe.json", result)
    evidence = read(version / "cited-events.json")
    record = dict(
        parent=parent_revision,
        hypothesis=hypothesis,
        probe=result,
        rationale=proposal["rationale"],
        proposal_sha256=file_hash(version / "proposal.json"),
        cited_turns=[
            {k: e[k] for k in ("attempt_id", "turn", "sha256")} for e in evidence
        ],
        review_sha256=file_hash(version / "reviews.json"),
        author_probe_inputs_sha256=file_hash(version / "probe-inputs.json"),
    )
    with (version.parent / "admission.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        revision = repo.commit(parent_revision, child)
        note_ref = "castle-hypothesis-" + record["proposal_sha256"][:16]
        record.update(revision=revision, notes_ref=note_ref)
        existing = subprocess.run(
            ["git", "-C", repo.path, "notes", "--ref=" + note_ref, "show", revision],
            capture_output=True,
            text=True,
        )
        if existing.returncode == 0:
            if existing.stdout.strip() != canonical(record):
                raise ValueError("Conflicting hypothesis note for this candidate")
        else:
            subprocess.run(
                [
                    "git",
                    "-C",
                    repo.path,
                    "notes",
                    "--ref=" + note_ref,
                    "add",
                    "-F",
                    "-",
                    revision,
                ],
                check=True,
                input=canonical(record),
                text=True,
            )
        save(version / "admission.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("version", type=Path)
    parser.add_argument("parent")
    args = parser.parse_args()
    try:
        result = admit(args.study, args.version, args.parent)
    except (KeyError, TypeError, ValueError, SyntaxError) as error:
        save(
            args.version / "rejected.json",
            dict(
                error=str(error),
                proposal_sha256=file_hash(args.version / "proposal.json"),
            ),
        )
        raise
    print(result["revision"])
