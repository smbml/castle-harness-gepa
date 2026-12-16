"""Run frontier-wide Castle evolution on the published nine image-only tasks."""

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3
import subprocess
import sys
import tempfile

import run
from castle_harness.agent import Budgets, run_episode
from castle_harness.candidates import Candidate, CandidateRepo, canonical
from castle_harness.continual import episode_digest
from castle_harness.env import CastleEnv
from castle_harness.evolution import read, save
from castle_harness.frontier import TASKS, run_search
from castle_harness.pilot import (
    CAMPAIGN,
    INDEX_HASH,
    REVISION,
    file_hash,
    verified_targets,
)
from castle_harness.pilot_gpu import run_on_gpu
from castle_harness.sail import Ledger, MODEL, SailBackend

ROOT = Path(__file__).resolve().parents[1]
PROMPT = ROOT / "prompts/paper_image.txt"
UPSTREAM = "4c6e4f0611ac98c9e83491db652c96a68c028af8"
PAPER_BUDGETS = Budgets(300, 4_000_000, 2_000_000, 3 * 3600)
ORDERS = {seed: list(TASKS) for seed in (0, 1)}
for order_seed, order in ORDERS.items():
    random.Random(order_seed).shuffle(order)

PROPOSER = """Evolve the Castle actor using its measured trajectories on these same nine
structures. They will be retried. Diagnose specific failures and preserve successful
behaviors. Return only a JSON object containing the full actor: prompt (string, or empty
to use the upstream image prompt), skills (map of named .md files to text), tools (map
of names to {description, parameters, code}), and orchestration (Python code or "").
Tool implementations define run(args), return JSON and can use task.json, state.json,
memory/ and top/front/side drawings named target_top.png, target_front.png and
target_side.png in their isolated working directory. Built-in run_python can read the
task, state and memory. New tools compute and return data. They cannot dispatch robot
actions themselves. An orchestration module defines run(args) and runs at the beginning
of every turn with turn and last_results. Return null (Python None) to ask the model,
{"instruction":"..."} to guide its next model call, or {"tool":"move_part","arguments":{...}}
to request a real dispatcher action. Each decision is one turn. Check observable outcomes.
Allowed changes are actor-side only. Never redefine built-in tools or modify target data,
grader, action accounting or budgets. Keep the response within 4096 tokens."""


def carry_accounting(history, directory):
    """Copy the completed earlier campaign's ledgers once, preserving its archive."""
    for filename in ("sail.sqlite", "gpu.sqlite"):
        dest = directory / filename
        if dest.exists():
            continue
        with tempfile.NamedTemporaryFile(dir=directory) as tmp:
            with sqlite3.connect(
                (history / filename).as_uri() + "?mode=ro", uri=True
            ) as src:
                with sqlite3.connect(tmp.name) as out:
                    src.backup(out)
            os.link(tmp.name, dest)


def read_case(path, identity):
    receipt = read(path / "receipt.json")
    if (
        receipt["identity"] != identity
        or file_hash(path / "episode.jsonl") != receipt["trace_sha256"]
    ):
        raise ValueError(f"receipt or trace differs at {path}")
    return receipt["row"]


def runtime_hashes():
    files = [
        PROMPT,
        ROOT / "pixi.lock",
        ROOT / "run.py",
        *sorted((ROOT / "castle_harness").glob("*.py")),
    ]
    return {
        str(p.relative_to(ROOT)): file_hash(p)
        for p in files
        if p.name not in ("report.py", "paper_report.py")
    }


class Study:
    def __init__(self, directory):
        self.directory = directory.resolve()
        self.repo = CandidateRepo(self.directory / "git", bootstrap=ROOT)
        self.ledger = Ledger(self.directory / "sail.sqlite", 20, 6500)
        self.manifest = read(self.directory / "manifest.json")

    def identity(self, sha, order, task):
        return dict(
            revision=sha,
            order=order,
            target=task,
            trial=self.manifest["trial"],
            config=file_hash(self.directory / "manifest.json"),
        )

    def case(self, sha, order, task):
        return self.directory / "episodes" / sha / str(order) / task

    def backend(self):
        if self.ledger.summary()["uncertain_calls"]:
            raise RuntimeError(
                "Unsettled SAIL request. Reconcile before further inference."
            )
        if self.manifest["backend"] == "sail":
            return SailBackend(self.ledger, final=True, timeout=600)
        return run.make_backend(
            "anthropic", self.manifest["model"], None, None, None, 600
        )

    def worker(self, sha, order, task):
        device = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        if not device.startswith("GPU-") or device != os.environ.get(
            "CASTLE_PILOT_GPU_UUID"
        ):
            raise RuntimeError("physical GPU 0 admission is required")
        if runtime_hashes() != self.manifest["source_hashes"]:
            raise ValueError("runtime changed since the study was frozen")
        if order not in ORDERS or task not in TASKS:
            raise ValueError("unknown paper task or order")
        dest = self.case(sha, order, task)
        identity = self.identity(sha, order, task)
        if (dest / "receipt.json").exists():
            read_case(dest, identity)
            return
        dest.parent.mkdir(exist_ok=True, parents=True)
        work = Path(tempfile.mkdtemp(prefix=f".{task}-", dir=dest.parent))
        metadata = self.manifest["targets"][task]
        data_root = Path(self.manifest["data_root"])
        for name, digest in metadata["files"].items():
            if file_hash(data_root / name) != digest:
                raise ValueError(f"changed task asset {name}")
        env = CastleEnv(
            data_root / CAMPAIGN / metadata["attempt"], "cuda:0", target_mode="image"
        )
        env.render_target_images(work / "images")
        qpos, qvel = env._snapshot()
        save(
            work / "initial-state.json", {"qpos": qpos.tolist(), "qvel": qvel.tolist()}
        )
        base_state = (
            self.case(self.repo.base, self.manifest["order_seeds"][0], task)
            / "initial-state.json"
        )
        if base_state.is_file() and file_hash(work / "initial-state.json") != file_hash(
            base_state
        ):
            raise ValueError(f"physical reset differs from the baseline for {task}")
        result = run_episode(
            env,
            self.backend(),
            work / "memory",
            PAPER_BUDGETS,
            work / "episode.jsonl",
            PROMPT,
            self.repo.load(sha),
            paper_protocol=True,
        )
        row = run.result_row(
            task,
            env.active_part_count,
            ORDERS[order].index(task),
            "wipe",
            self.manifest["backend"],
            self.manifest["model"],
            result,
        )
        if row["failure_category"] == "sim_fatal" or any(
            x.startswith("checker_error:") for x in row["failing_checks"]
        ):
            raise RuntimeError("simulator or checker failure; attempt incomplete")
        save(
            work / "receipt.json",
            dict(
                identity=identity,
                row=row,
                trace_sha256=file_hash(work / "episode.jsonl"),
                initial_state_sha256=file_hash(work / "initial-state.json"),
            ),
        )
        work.rename(dest)
        print(
            f"{sha[:10]} order={order} {task}: passed={row['passed']} parts={row['parts_correct']}/{row['parts']}",
            flush=True,
        )

    def evaluate_case(self, sha, order, task):
        dest = self.case(sha, order, task)
        if not (dest / "receipt.json").exists():
            argv = [
                sys.executable,
                "-m",
                "castle_harness.paper_study",
                "episode",
                "--run",
                str(self.directory),
                "--revision",
                sha,
                "--order",
                str(order),
                "--task",
                task,
            ]
            run_on_gpu(
                self.directory, argv, final=True, timeout=PAPER_BUDGETS.max_wall_s + 300
            )
        return read_case(dest, self.identity(sha, order, task))

    def measure(self, sha):
        outcomes = {t: [] for t in TASKS}
        for order in self.manifest["order_seeds"]:
            for task in ORDERS[order]:
                row = self.evaluate_case(sha, order, task)
                outcomes[task].append(int(row["passed"]))
        return {task: sum(values) / len(values) for task, values in outcomes.items()}

    def reflect(self, sha, number):
        path = self.directory / "reflections" / f"round-{number}-{sha}.json"
        if not path.exists():
            examples = []
            for order in self.manifest["order_seeds"]:
                for task in ORDERS[order]:
                    case = self.case(sha, order, task)
                    row = read_case(case, self.identity(sha, order, task))
                    examples.append(
                        dict(
                            task=task,
                            order=order,
                            passed=row["passed"],
                            parts_correct=row["parts_correct"],
                            parts=row["parts"],
                            stopped=row["failure_category"],
                            diagnostics=row["per_part_errors"],
                            actions=episode_digest(case / "episode.jsonl"),
                        )
                    )
            payload = dict(
                parent=dataclasses.asdict(self.repo.load(sha)),
                base_prompt=PROMPT.read_text(),
                examples=examples,
            )
            messages = [
                {"role": "system", "content": PROPOSER},
                {"role": "user", "content": canonical(payload)},
            ]
            response, usage = self.backend().respond(messages, [])
            save(
                path,
                dict(
                    revision=sha,
                    round=number,
                    input_sha256=hashlib.sha256(
                        canonical(messages).encode()
                    ).hexdigest(),
                    response=response["content"],
                    usage=usage,
                ),
            )
        reply = read(path)["response"].strip()
        if reply.startswith("```") and reply.endswith("```"):
            reply = reply.split("\n", 1)[1].rsplit("```", 1)[0]
        return Candidate(**json.loads(reply))


def prepare(args):
    marker = args.run / "manifest.json"
    if marker.exists():
        current = read(marker)
        for k, v in {
            "merge_limit": args.max_merges_per_round,
            "rounds": args.rounds,
            "backend": args.backend,
            "trial": args.trial,
            "source_hashes": runtime_hashes(),
            "data_root": str(args.data.resolve()),
            "order_seeds": args.orders,
        }.items():
            if current[k] != v:
                raise ValueError(f"study {k} differs on resume")
        return
    if not args.budget_history:
        raise ValueError(
            "provide --budget-history pointing to the completed prior pilot"
        )
    prior = args.budget_history.resolve()
    if not (prior / "complete.json").is_file():
        raise ValueError("expected a completed earlier study")
    targets = verified_targets(args.data, TASKS)
    repo = CandidateRepo(args.run / "git", bootstrap=ROOT)
    hashes = runtime_hashes()
    for relative, hash_value in hashes.items():
        expected = subprocess.check_output(
            ["git", "-C", repo.path, "show", f"{repo.base}:{relative}"]
        )
        if hashlib.sha256(expected).hexdigest() != hash_value:
            raise ValueError(
                f"running sources differ from base Git revision for {relative}"
            )
    pinned_upstream_sha256 = {
        "prompts/system_image.txt": (
            PROMPT,
            "bff81663d571bf406ae1037b9ef480e071c971a57ed1cf09b44b8f46ceff6fa0",
        ),
        "castle_harness/env.py": (
            ROOT / "castle_harness/env.py",
            "1df283d122d0e39e7206a09e1bc76d86bb4be196f2e61ef88fea33e2c88c5a32",
        ),
    }
    has_upstream_commit = (
        subprocess.run(
            ["git", "-C", ROOT, "cat-file", "-e", f"{UPSTREAM}^{{commit}}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )
    for relative, (path, expected_sha256) in pinned_upstream_sha256.items():
        actual = path.read_bytes()
        if hashlib.sha256(actual).hexdigest() != expected_sha256:
            raise ValueError(f"upstream parity mismatch for {relative}")
        if has_upstream_commit:
            expected = subprocess.check_output(
                ["git", "-C", ROOT, "show", f"{UPSTREAM}:{relative}"]
            )
            if actual != expected:
                raise ValueError(f"upstream parity mismatch for {relative}")
    carry_accounting(prior, args.run)
    balance = Ledger(args.run / "sail.sqlite", 20, 6500).summary()
    if balance["uncertain_calls"]:
        raise ValueError("unreconciled prior SAIL usage")
    with sqlite3.connect(args.run / "gpu.sqlite") as gpu:
        seconds = gpu.execute("select sum(seconds) from jobs").fetchone()[0]
    save(
        marker,
        dict(
            base=repo.base,
            upstream=UPSTREAM,
            source_hashes=hashes,
            data_root=str(args.data.resolve()),
            revision=REVISION,
            index_sha256=INDEX_HASH,
            targets=targets,
            orders=ORDERS,
            order_seeds=args.orders,
            backend=args.backend,
            model=MODEL if args.backend == "sail" else "claude-opus-5-5",
            condition="wipe",
            target_mode="image",
            decoding={
                "max_output_tokens": 4096,
                "reasoning_effort": "none",
                "temperature": 0,
                "service_tier": "asap",
                "repeated_images": "deduplicated",
            }
            if args.backend == "sail"
            else {"max_output_tokens": 8192, "extended_thinking": False},
            trial=args.trial,
            budgets=dataclasses.asdict(PAPER_BUDGETS),
            rounds=args.rounds,
            merge_limit=args.max_merges_per_round,
            prior_usage=balance,
            prior_gpu_seconds=seconds,
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "smoke", "episode"])
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--data", type=Path, default=run.CASTLE_ROOT)
    parser.add_argument("--budget-history", type=Path)
    parser.add_argument("--max-merges-per-round", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--orders", type=int, nargs="+", default=[0, 1], choices=(0, 1))
    parser.add_argument("--backend", choices=["sail", "anthropic"], default="sail")
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--order", type=int)
    parser.add_argument("--task")
    parser.add_argument("--revision")
    args = parser.parse_args()
    args.run = args.run.resolve()
    if (
        len(set(args.orders)) != len(args.orders)
        or min(args.rounds, args.max_merges_per_round, args.trial) < 0
    ):
        parser.error("duplicate order seed or negative scheduling limit")
    if args.action == "episode":
        Study(args.run).worker(args.revision, args.order, args.task)
        return
    args.run.mkdir(parents=True, exist_ok=True)
    with (args.run / "study.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args)
        study = Study(args.run)
        if args.action == "smoke":
            seed = args.orders[0]
            study.evaluate_case(study.repo.base, seed, ORDERS[seed][0])
        else:
            run_search(
                args.run,
                study.repo,
                study.measure,
                study.reflect,
                rounds=args.rounds,
                merge_limit=args.max_merges_per_round,
            )


if __name__ == "__main__":
    main()
