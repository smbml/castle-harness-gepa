"""Continue the registered two-round search from verified paired scores."""

import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys

from castle_harness.candidates import CandidateRepo, canonical
from castle_harness.evolution import read, save
from castle_harness.frontier import TASKS, run_search
from castle_harness.paper_study import read_case
from scripts.trace_probe import file_hash


def validated_seed(original, physical_scores):
    base = original["config"]["base"]
    first = original["rounds"][0]
    if not (
        first["number"] == 1
        and first["complete"]
        and first["opening"] == [base]
        and len(first["proposals"]) == 1
    ):
        raise ValueError("Expected the complete registered first round")
    proposal = first["proposals"][0]
    if (
        proposal["kind"] != "mutation"
        or proposal["parents"] != [base]
        or proposal["status"] != "scored"
    ):
        raise ValueError("Missing first-round mutation")
    scores = {}
    for rev in (base, proposal["revision"]):
        scores[rev] = physical_scores(rev)
        if scores[rev] != original["scores"][rev]:
            raise ValueError("Registered scores disagree with physical receipts")
    return dict(config=original["config"], scores=scores, rounds=[first])


def physical_results(study, manifest, revision):
    config = file_hash(study / "manifest.json")
    counts = dict.fromkeys(TASKS, 0)
    cases = []
    for order in manifest["order_seeds"]:
        for task in manifest["orders"][str(order)]:
            identity = dict(
                revision=revision,
                order=order,
                target=task,
                trial=manifest["trial"],
                config=config,
            )
            directory = study / "episodes" / revision / str(order) / task
            row = read_case(directory, identity)
            counts[task] += int(row["passed"])
            receipt = read(directory / "receipt.json")
            cases.append(
                dict(
                    **identity,
                    passed=row["passed"],
                    parts_correct=row["parts_correct"],
                    parts=row["parts"],
                    reason=row["budget_exhausted"] or row["failure_category"],
                    trace_sha256=receipt["trace_sha256"],
                    receipt_sha256=file_hash(directory / "receipt.json"),
                )
            )
    return {
        key: value / len(manifest["order_seeds"]) for key, value in counts.items()
    }, cases


def evaluate(study, destination, runtime, admission):
    study, destination, runtime = (
        path.resolve() for path in (study, destination, runtime)
    )
    if destination == study:
        raise ValueError("Continuation requires its own search directory")
    destination.mkdir(exist_ok=True, parents=True)
    with (study / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = read(study / "search.json")
        manifest = read(study / "manifest.json")
        repo = CandidateRepo(study / "git")
        seed = validated_seed(
            original, lambda rev: physical_results(study, manifest, rev)[0]
        )
        init = destination / "search.json"
        if not init.exists():
            save(init, seed)
        state = read(init)
        if (
            state["config"] != seed["config"]
            or state["rounds"][:1] != seed["rounds"]
            or any(state["scores"].get(k) != v for k, v in seed["scores"].items())
        ):
            raise ValueError("Continuation seed changed")
        record = read(admission)
        parent = seed["rounds"][0]["proposals"][0]["revision"]
        if record["parent"] != parent or repo.parent(record["revision"]) != parent:
            raise ValueError("Expected an admitted child of the first-round actor")
        note = repo.git(
            "notes", "--ref=" + record["notes_ref"], "show", record["revision"]
        )
        if note != canonical(record):
            raise ValueError("Candidate Git hypothesis differs from admission")
        registered = destination / "admissions" / (record["revision"] + ".json")
        if registered.exists() and read(registered) != record:
            raise ValueError(
                "Continuation already registered a different hypothesis for this revision"
            )
        save(registered, record)

        def reflect(proposed_parent, number):
            if proposed_parent != parent or number != 2:
                raise RuntimeError(
                    "The continuation was approved for a different round"
                )
            return repo.load(record["revision"])

        def measure(rev):
            # The outer controller and the laboratory's frozen sampler have separate import roots.
            worker = Path(__file__).with_name("measure_reviewed_revision.py").resolve()
            subprocess.run(
                [sys.executable, worker, str(study), rev],
                check=True,
                cwd=runtime,
                env={**os.environ, "PYTHONPATH": str(runtime.resolve())},
            )
            scores, cases = physical_results(study, manifest, rev)
            evidence = dict(
                revision=rev,
                scores=scores,
                cases=cases,
                workers_requested=18,
                manifest_sha256=file_hash(study / "manifest.json"),
            )
            save(destination / "evaluations" / (rev + ".json"), evidence)
            note_ref = "castle-continuation-" + evidence["manifest_sha256"][:16]
            note = canonical(evidence)
            p = subprocess.run(
                ["git", "-C", repo.path, "notes", "--ref=" + note_ref, "show", rev],
                capture_output=True,
                text=True,
            )
            if p.returncode:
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
                        rev,
                    ],
                    check=True,
                    input=note,
                    text=True,
                )
            elif p.stdout.strip() != note:
                raise ValueError("Conflicting recorded evaluation for the candidate")
            return scores

        return run_search(
            destination,
            repo,
            measure,
            reflect,
            rounds=seed["config"]["rounds"],
            merge_limit=seed["config"]["merge_limit"],
            seed=seed["config"]["seed"],
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("frozen_runtime", type=Path)
    parser.add_argument("admission", type=Path)
    args = parser.parse_args()
    state = evaluate(args.study, args.destination, args.frozen_runtime, args.admission)
    print(canonical(state["scores"]))
