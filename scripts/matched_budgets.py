"""Queue and grade the evolved-first, higher-budget Castle comparison."""

import argparse
import fcntl
from pathlib import Path
import subprocess
import sys
import time

from castle_harness.evolution import read, save
from castle_harness.paper_study import file_hash, read_case
from scripts.fresh_rollouts import (
    register,
    EpisodeLedger,
    PhysicalBackend,
    configure_reply_limit,
)


def select_actor(state):
    rounds = state["rounds"]
    if len(rounds) != state["config"]["rounds"] or not all(
        r["complete"] for r in rounds
    ):
        raise ValueError("Finish the complete GEPA search before selecting an actor")
    base = state["config"]["base"]
    for rnd in reversed(rounds):
        children = {
            p["revision"]
            for p in rnd["proposals"]
            if p["status"] == "scored" and p["revision"] != base
        }
        if children:
            chosen = min(
                children, key=lambda sha: (-sum(state["scores"][sha].values()), sha)
            )
            return chosen, rnd["number"]
    raise ValueError("No evolved actor has a complete score")


def smoke(shared, arm):
    marker = arm / "smoke.json"
    if marker.exists():
        return
    manifest = read(arm / "manifest.json")
    limit = manifest["decoding"]["max_output_tokens"]
    configure_reply_limit(manifest)
    ledger = EpisodeLedger(
        shared / "sail.sqlite", f"{arm}:reply-limit-smoke", max_output=limit
    )
    client = PhysicalBackend(ledger, shared)
    reply, usage = client.respond([{"role": "user", "content": "Reply with OK."}], [])
    if not reply.get("content") or usage["output_tokens"] <= 0:
        raise RuntimeError("SAIL returned no text for the reply-limit smoke request")
    save(
        marker,
        dict(
            requested_max_tokens=limit,
            usage=usage,
            manifest_sha256=file_hash(arm / "manifest.json"),
        ),
    )


def grade_rows(arm, rev):
    spec, manifest = (
        read(arm / "physical-registration.json"),
        read(arm / "manifest.json"),
    )
    config = file_hash(arm / "manifest.json")
    results = {}
    for order, task in spec["cells"]:
        path = arm / "episodes" / rev / str(order) / task
        identity = dict(
            revision=rev,
            order=order,
            target=task,
            trial=manifest["trial"],
            config=config,
        )
        row = read_case(path, identity)
        if (
            file_hash(path / "initial-state.json")
            != spec["paired_states"][f"{order}/{task}"]["initial"]
        ):
            raise ValueError("Follow-up cell reset does not match its registered pair")
        results[f"{task}/{order}"] = bool(row["passed"])
    return results


def experiment(shared, root):
    arm = root / "matched-8m"
    arm.mkdir(exist_ok=True)
    with (arm / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        spec = register(shared, arm, "matched")
        search = root / "search"
        actors = arm / "git"
        if not actors.exists():
            actors.symlink_to(search / "git", target_is_directory=True)
        if actors.resolve() != (search / "git").resolve():
            raise ValueError("Unexpected source of physical actor revisions")
        protocol = dict(
            base=spec["actor_at_start"],
            cells=spec["cells"],
            max_total_tokens=8_000_000,
            max_output_tokens=8192,
            prerequisite="two completed 4M GEPA rounds",
            selection="highest 4M success among scored evolved children in the latest round with one; ties by full Git SHA",
            cohort_order=["evolved", "original"],
            workers=18,
            cumulative_sail_usd=20,
        )
        registration = arm / "protocol.json"
        if registration.is_file() and read(registration) != protocol:
            raise ValueError("Follow-up protocol differs on resume")
        save(registration, protocol)
        smoke(shared, arm)
        while not (search / "complete.json").exists():
            time.sleep(15)
        state = read(search / "search.json")
        child, number = select_actor(state)
        selection = dict(
            evolved=child,
            original=protocol["base"],
            round=number,
            search_winner=state["rounds"][-1]["best"],
            search_sha256=file_hash(search / "search.json"),
        )
        path = arm / "selection.json"
        if path.exists() and read(path) != selection:
            raise ValueError("Follow-up selection changed")
        save(path, selection)
        rows = {}
        worker = Path(__file__).with_name("fresh_rollouts.py")
        for label in protocol["cohort_order"]:
            rev = selection[label]
            subprocess.run(
                [sys.executable, worker, "launch", shared, arm, rev], check=True
            )
            rows[label] = grade_rows(arm, rev)
            save(arm / f"{label}-grades.json", rows[label])
        save(arm / "complete.json", dict(selection=selection, grades=rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shared", type=Path)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    experiment(args.shared.resolve(), args.root.resolve())
