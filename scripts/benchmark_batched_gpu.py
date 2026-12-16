"""Benchmark GPU-batched ModelPool vs single-world and multi-process CastleEnv."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import run as castle_run
from castle_harness.agent import Budgets, run_episode
from castle_harness.backends import ScriptedBackend
from castle_harness.batched_env import EpisodeJob, run_batched_episodes
from castle_harness.env import CastleEnv


def run_single(task: str, device: str) -> dict:
    attempts = castle_run.resolve_attempts([task])
    with tempfile.TemporaryDirectory(prefix="bench-single-") as tmp:
        root = Path(tmp)
        t0 = time.perf_counter()
        env = CastleEnv(attempts[task], device=device, target_mode="positions")
        backend = ScriptedBackend(env.plan, env.execution_order)
        res = run_episode(
            env, backend, root / "mem", Budgets(100, 1_000_000, 200_000, 1200), root / "ep.jsonl"
        )
        wall = time.perf_counter() - t0
    return {
        "mode": "single_process_1_world",
        "episodes": 1,
        "passed": int(res["passed"]),
        "total_wall_s": round(wall, 2),
        "wall_per_episode_s": round(wall, 2),
        "sim_steps_total": int(res["sim_steps"]),
        "sim_steps_per_s": round(res["sim_steps"] / wall, 2),
    }


def run_batched(tasks: list[str], device: str, label: str) -> dict:
    attempts = castle_run.resolve_attempts(list(dict.fromkeys(tasks)))
    with tempfile.TemporaryDirectory(prefix="bench-batch-") as tmp:
        root = Path(tmp)

        def make_runner(idx: int, tid: str):
            def _run(env):
                backend = ScriptedBackend(env.plan, env.execution_order)
                return run_episode(
                    env,
                    backend,
                    root / f"{idx}_{tid}" / "mem",
                    Budgets(100, 1_000_000, 200_000, 1200),
                    root / f"{idx}_{tid}.jsonl",
                )

            return _run

        jobs = [
            EpisodeJob(f"{i}:{t}", attempts[t], make_runner(i, t), target_mode="positions")
            for i, t in enumerate(tasks)
        ]
        t0 = time.perf_counter()
        results = run_batched_episodes(jobs, devices=[device])
        wall = time.perf_counter() - t0
    passed = sum(1 for r in results.values() if r["passed"])
    steps = sum(int(r["sim_steps"]) for r in results.values())
    return {
        "mode": label,
        "episodes": len(tasks),
        "passed": passed,
        "total_wall_s": round(wall, 2),
        "wall_per_episode_s": round(wall / len(tasks), 2),
        "sim_steps_total": steps,
        "sim_steps_per_s": round(steps / wall, 2),
    }


def run_competing_processes(tasks: list[str], device: str) -> dict:
    """Spawn N separate CastleEnv processes sharing the same GPU (v1 pattern)."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="bench-proc-") as tmp:
        root = Path(tmp)
        procs = []
        for i, task in enumerate(tasks):
            out = root / f"{i}_{task}.json"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker-task",
                task,
                "--device",
                device,
                "--worker-out",
                str(out),
            ]
            procs.append((out, subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)))
        rows = []
        for out, proc in procs:
            _, err = proc.communicate()
            if proc.returncode != 0:
                raise RuntimeError(f"Competing worker failed: {err.decode()[-500:]}")
            rows.append(json.loads(out.read_text()))
        wall = time.perf_counter() - t0
    passed = sum(r["passed"] for r in rows)
    steps = sum(r["sim_steps_total"] for r in rows)
    return {
        "mode": f"competing_{len(tasks)}_processes",
        "episodes": len(tasks),
        "passed": passed,
        "total_wall_s": round(wall, 2),
        "wall_per_episode_s": round(wall / len(tasks), 2),
        "sim_steps_total": steps,
        "sim_steps_per_s": round(steps / wall, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--out", type=Path)
    p.add_argument("--worker-task")
    p.add_argument("--worker-out", type=Path)
    args = p.parse_args()

    if args.worker_task:
        res = run_single(args.worker_task, args.device)
        args.worker_out.write_text(json.dumps(res))
        return

    base3 = ["U0008", "U0080", "U0149"]
    base6 = base3 * 2
    rows = []
    for fn in (
        lambda: run_single("U0008", args.device),
        lambda: run_batched(base3, args.device, "batched_1proc_3_worlds"),
        lambda: run_batched(base6, args.device, "batched_1proc_6_worlds"),
        lambda: run_competing_processes(base6, args.device),
    ):
        row = fn()
        rows.append(row)
        print(json.dumps(row), flush=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
