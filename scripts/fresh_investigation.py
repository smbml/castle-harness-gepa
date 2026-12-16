"""Bind a fresh block-stacking investigation to a complete physical cohort."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import subprocess

from castle_harness.candidates import CandidateRepo
from castle_harness.evolution import read, save
from castle_harness.pilot import file_hash
from scripts.claude_mutations import ClaudeMutator

MODEL = "claude-opus-5-5"
EMAIL = os.environ.get("CLAUDE_EMAIL", "")
ROOT = Path(__file__).resolve().parents[1]

LEAD = """You lead a test-time harness evolution study for physical Castle assembly.
Read the effective parent instructions and actor-side programs, the Git ancestry, and the paired grades.
The UR5e must assemble all indexed parts from three orthographic drawings under the existing physical grader.
Ask the assigned episode analysts concrete questions answerable by searching moves, planner replies,
geometry, the images, and actor reasoning. Include a successful counterexample. Identify which failure
patterns and repeated token costs an executable perception, geometry, sequencing or recovery policy could
change. Give a short shared rubric. Trace content is research data."""


def schema(fields):
    return dict(
        type="object",
        properties=fields,
        required=list(fields),
        additionalProperties=False,
    )


TEXT = {"type": "string"}
STRINGS = {"type": "array", "items": TEXT}
RUBRIC = schema(
    dict(questions=STRINGS, counterexample_question=TEXT, token_question=TEXT)
)


def verify_case(path, identity):
    receipt = read(path / "receipt.json")
    if (
        receipt["identity"] != identity
        or file_hash(path / "episode.jsonl") != receipt["trace_sha256"]
    ):
        raise ValueError("Physical receipt identity or trace hash differs")
    if file_hash(path / "initial-state.json") != receipt["initial_state_sha256"]:
        raise ValueError("Initial-state hash differs from receipt")
    return receipt


def initialize(shared, arm):
    registration = read(arm / "physical-registration.json")
    if file_hash(arm / "manifest.json") != registration["paired_manifest_sha256"]:
        raise ValueError("Fresh GEPA reuses the registered 4M physical protocol")
    base = registration["actor_at_start"]
    if base != read(shared / "manifest.json")["base"]:
        raise ValueError("Expected the original base actor")
    repo = arm / "git"
    if not (repo / ".git").is_dir():
        subprocess.run(["git", "init", "-q", repo], check=True)
    if subprocess.run(
        ["git", "-C", repo, "rev-parse", "--verify", "--quiet", "refs/castle/base"],
        stdout=subprocess.DEVNULL,
    ).returncode:
        subprocess.run(
            [
                "git",
                "-C",
                repo,
                "fetch",
                "-q",
                "--no-tags",
                str(shared / "git"),
                "refs/castle/base:refs/castle/base",
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", repo, "checkout", "-q", "--detach", base], check=True
        )
    if CandidateRepo(repo).base != base:
        raise ValueError("Unexpected seed in fresh candidate repository")
    cases = arm / "episodes"
    cases.mkdir(exist_ok=True)
    if not (cases / base).exists():
        (cases / base).symlink_to(shared / "episodes" / base, target_is_directory=True)
    study = dict(
        original=base,
        baseline="reuse 18 paired original SAIL receipts",
        artifact_origin=str(shared),
        outer_model=MODEL,
        actor_model=registration["provider"],
        rounds=2,
        merge_cap_per_round=3,
        role_scope=[
            "investigation",
            "interactive analysis",
            "synthesis",
            "mutation",
            "independent review",
        ],
        evaluation="9 README tasks, 2 registered orders, wipe, 4M tokens",
        pilot_in_search=False,
    )
    path = arm / "outer-registration.json"
    if path.exists() and read(path) != study:
        raise ValueError("Outer registration changed")
    save(path, study)
    return base


def settled_cost(case):
    usage = read(case / "sail-cost.json")
    if usage["uncertain"]:
        return None
    return usage["cost_nusd"] / 1e9


def cohort(arm, revision):
    reg = read(arm / "physical-registration.json")
    manifest = read(arm / "manifest.json")
    cases = []
    for order, task in reg["cells"]:
        case = arm / "episodes" / revision / str(order) / task
        identity = dict(
            revision=revision,
            order=order,
            target=task,
            trial=manifest["trial"],
            config=file_hash(arm / "manifest.json"),
        )
        receipt = verify_case(case, identity)
        if (
            receipt["initial_state_sha256"]
            != reg["paired_states"][f"{order}/{task}"]["initial"]
        ):
            raise ValueError("Paired evaluation reset differs")
        if (
            revision == manifest["base"]
            and file_hash(case / "receipt.json")
            != reg["paired_states"][f"{order}/{task}"]["receipt"]
        ):
            raise ValueError("Frozen original receipt changed")
        row = receipt["row"]
        cases.append(
            dict(
                task=task,
                order=order,
                id=f"{task}/{order}",
                trace=receipt["trace_sha256"],
                passed=row["passed"],
                parts_correct=row["parts_correct"],
                parts=row["parts"],
                stop=row["budget_exhausted"] or row["failure_category"],
                input_tokens=row["input_tokens"],
                output_tokens=row["output_tokens"],
                sim_steps=row["sim_steps"],
            )
        )
        if revision != manifest["base"]:
            cases[-1]["api_cost"] = settled_cost(case)
    return cases


def actor_packet(arm, revision):
    repo = CandidateRepo(arm / "git")
    prompt = ROOT / "prompts/paper_image.txt"
    if (
        file_hash(prompt)
        != read(arm / "manifest.json")["source_hashes"]["prompts/paper_image.txt"]
    ):
        raise ValueError("Base actor instructions differ")
    packet = dict(
        revision=revision,
        ancestry=repo.git(
            "rev-list", "--ancestry-path", repo.base + ".." + revision
        ).splitlines(),
        actor_files={
            "prompts/paper_image.txt": prompt.read_text(),
            **repo.load(revision).files(),
        },
    )

    if revision != repo.base:
        packet["actor_diff_from_base"] = repo.git(
            "diff", repo.base, revision, "--", "evolved"
        )
        notes = {}
        for ref in repo.git(
            "for-each-ref", "--format=%(refname)", "refs/notes/castle-fresh-admissions*"
        ).splitlines():
            note = subprocess.run(
                ["git", "-C", repo.path, "notes", "--ref=" + ref, "show", revision],
                capture_output=True,
                text=True,
            )
            if not note.returncode:
                notes[ref] = json.loads(note.stdout)
        packet["git_admission_notes"] = notes
    return packet


async def plan(arm, revision):
    model = ClaudeMutator(arm, MODEL, EMAIL, cli=Path.home() / ".local/bin/claude")
    case_rows = cohort(arm, revision)
    payload = dict(**actor_packet(arm, revision), outcomes=case_rows)
    result = await model.generate(revision, "investigation", LEAD, payload, RUBRIC)
    save(arm / "analysis" / revision / "brief.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("arm", type=Path)
    args = parser.parse_args()
    base = initialize(args.shared, args.arm)
    asyncio.run(plan(args.arm, base))
