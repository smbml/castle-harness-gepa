"""Run the reviewed second GEPA round from the completed original first round."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from castle_harness.evolution import read, save
from scripts.review_continuation import evaluate, physical_results

ROOT = Path(__file__).resolve().parents[1]


def run_proposals(directory, review, admit, attempts):
    """Use rejection feedback for the next author attempt; preserve abstentions."""
    if attempts < 1:
        raise ValueError("At least one proposal attempt is required")
    smoke = review(0, smoke=True)
    if not smoke.get("complete"):
        raise RuntimeError("The sentinel episode review did not complete")
    for attempt in range(attempts):
        version = directory / f"proposal-{attempt}"
        if (version / "admission.json").is_file():
            return attempt
        if (version / "rejected.json").is_file():
            continue
        result = review(attempt)
        if result.get("status") == "abstained":
            return None
        if result.get("status") == "proposed" and admit(attempt):
            return attempt
        if not (version / "rejected.json").is_file():
            raise RuntimeError(
                "Analysis or admission stopped without a recorded rejection"
            )
    raise RuntimeError("All allowed proposals were rejected; no child was evaluated")


def run(study, frozen, crafter_source, crafter_python, attempts):
    study = study.resolve()
    state = read(study / "search.json")
    parent = state["rounds"][0]["proposals"][0]["revision"]
    if not state["rounds"][-1]["complete"]:
        closure = study / "launchers/comment-only-control-closed.json"
        if not closure.is_file():
            raise RuntimeError("The registered repeat is still open")
        record = read(closure)
        if (
            record["parent"] != parent
            or record["revision"] != state["rounds"][-1]["proposals"][0]["revision"]
            or record["uncertain_calls"]
        ):
            raise ValueError("Control closure does not match the registered study")
    if len(state["rounds"]) != 2 or not state["rounds"][0]["complete"]:
        raise ValueError("Expected the registered base, first mutation, and control")
    root = study / "reviewed-round-two"
    root.mkdir(mode=0o700, exist_ok=True)
    analysis = root / "analysis"

    def review(attempt, smoke=False):
        cmd = [
            crafter_python,
            "-m",
            "scripts.review_workflow",
            study,
            analysis,
            parent,
            "--castle-python",
            sys.executable,
            "--attempt",
            str(attempt),
        ]
        if smoke:
            cmd.append("--smoke")
        result = subprocess.run(
            cmd,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, "PYTHONPATH": str(crafter_source.resolve() / "src")},
        )
        if result.returncode:
            if (
                not smoke
                and (analysis / f"proposal-{attempt}" / "rejected.json").exists()
            ):
                return {"status": "rejected"}
            raise subprocess.CalledProcessError(result.returncode, cmd)
        return json.loads(result.stdout)

    def admit(attempt):
        cmd = [
            sys.executable,
            "-m",
            "scripts.review_admission",
            study,
            analysis / f"proposal-{attempt}",
            parent,
        ]
        return subprocess.run(cmd, cwd=ROOT).returncode == 0

    with (root / "controller.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        attempt = run_proposals(analysis, review, admit, attempts)
        if attempt is None:
            save(root / "disposition.json", dict(parent=parent, status="abstained"))
            return
        search = evaluate(
            study,
            root / "search",
            frozen,
            analysis / f"proposal-{attempt}" / "admission.json",
        )
        admission = read(analysis / f"proposal-{attempt}" / "admission.json")
        child = admission["revision"]
        scores, cases = physical_results(study, read(study / "manifest.json"), child)
        if (
            search["scores"].get(child) != scores
            or not search["rounds"][-1]["complete"]
        ):
            raise RuntimeError("No complete, verified score for the admitted revision")
        save(
            root / "disposition.json",
            dict(
                parent=parent,
                status="scored",
                revision=child,
                passed=sum(c["passed"] for c in cases),
                graded=len(cases),
                attempt=attempt,
                final_frontier=search["rounds"][-1]["frontier"],
            ),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("frozen_runtime", type=Path)
    parser.add_argument("--crafter-source", type=Path, required=True)
    parser.add_argument("--crafter-python", type=Path, required=True)
    parser.add_argument("--proposal-attempts", type=int, default=2)
    args = parser.parse_args()
    run(
        args.study,
        args.frozen_runtime,
        args.crafter_source,
        args.crafter_python,
        args.proposal_attempts,
    )
