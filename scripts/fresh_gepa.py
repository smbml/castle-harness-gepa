"""Run the fresh two-round, same-task GEPA search with the physical SAIL actor."""

import argparse
import asyncio
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from castle_harness.candidates import CandidateRepo, canonical
from castle_harness.evolution import read, save
from castle_harness.frontier import run_search, Abstained
from scripts.fresh_investigation import cohort, initialize
from scripts.fresh_proposals import propose


def experiment(shared, arm, frozen):
    base = initialize(shared, arm)
    repo = CandidateRepo(arm / "git")

    def measure(revision):
        if revision != base:
            save(
                arm / "evaluations" / revision / "dispatch.json",
                dict(revision=revision, workers=18, time=time.time()),
            )
            worker = Path(__file__).resolve().with_name("fresh_rollouts.py")
            env = dict(os.environ, PYTHONPATH=str(frozen))
            process = [sys.executable, worker, "launch", shared, arm, revision]
            subprocess.run(process, cwd=frozen, env=env, check=True)
        cases = cohort(arm, revision)
        scores = {}
        for case in cases:
            scores.setdefault(case["task"], []).append(float(case["passed"]))
        if len(scores) != 9 or any(len(row) != 2 for row in scores.values()):
            raise RuntimeError("Expected eighteen graded physical receipts")
        scores = {task: sum(row) / len(row) for task, row in scores.items()}
        evidence = dict(revision=revision, scores=scores, cases=cases)
        save(arm / "evaluations" / revision / "outcomes.json", evidence)
        git_note(repo, revision, "castle-fresh-evaluation", evidence)
        return scores

    def mutate(parent, number, merge=None):
        try:
            child = asyncio.run(propose(arm, parent, number, merge))
        except Abstained:
            raise
        except Exception as error:
            # A service or controller failure is resumable and cannot reject a candidate.
            raise RuntimeError(
                f"Proposal stage interrupted for {parent}: {error}"
            ) from error
        other = merge[0] if merge else None
        revision = repo.commit(parent, child, second_parent=other)
        suffix = "-" + other[:12] if other else ""
        proof = read(
            arm / "proposals" / f"round-{number}" / (parent + suffix) / "admitted.json"
        )
        git_note(repo, revision, "castle-fresh-admissions-" + str(number), proof)
        return child

    state = run_search(
        arm,
        repo,
        measure,
        mutate,
        rounds=2,
        merge_limit=3,
        review_merge=lambda parents, n, child: mutate(
            parents[0], n, (parents[1], child)
        ),
    )
    save(
        arm / "complete.json",
        dict(
            base=base,
            rounds=[r["complete"] for r in state["rounds"]],
            scores=state["scores"],
        ),
    )
    return state


def git_note(repo, revision, reference, evidence):
    body = canonical(evidence)
    old = subprocess.run(
        ["git", "-C", repo.path, "notes", "--ref=" + reference, "show", revision],
        capture_output=True,
        text=True,
    )
    if not old.returncode:
        if old.stdout.strip() != body:
            raise ValueError("Conflicting Git evidence")
        return
    subprocess.run(
        [
            "git",
            "-C",
            repo.path,
            "notes",
            "--ref=" + reference,
            "add",
            "-F",
            "-",
            revision,
        ],
        input=body,
        text=True,
        check=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("shared", type=Path)
    p.add_argument("arm", type=Path)
    p.add_argument("frozen", type=Path)
    p.add_argument(
        "--after-analysts",
        help="Wait for an already-running analyst cohort before reusing its receipts.",
    )
    a = p.parse_args()
    if a.after_analysts:
        while (
            subprocess.run(
                ["systemctl", "--user", "is-active", "--quiet", a.after_analysts]
            ).returncode
            == 0
        ):
            time.sleep(5)
    with (a.arm / "outer.lock").open("a") as lease:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        experiment(a.shared.resolve(), a.arm.resolve(), a.frozen.resolve())
