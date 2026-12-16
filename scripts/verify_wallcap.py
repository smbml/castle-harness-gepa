#!/usr/bin/env python3
"""Re-verify wall-clock-capped tasks for a candidate revision under a relaxed wall cap."""
from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import run as castle_run
from castle_harness.agent import Budgets, run_episode
from castle_harness.batched_env import EpisodeJob, SlotCastleEnv, run_batched_episodes
from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.claude_actor import ClaudeSDKActorBackend
from castle_harness.scoring import episode_score
from castle_harness.trace_profiler import profile_episode

from castle_harness.gepa_v2 import BASE_PROMPT_PATH, ROOT


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--candidate-dir",
        type=Path,
        default=None,
        help="Path to an evolved candidate directory (e.g. results/gepa_v2_ablations/full/best_candidate_1d563584ff9a/evolved).",
    )
    ap.add_argument("--git-dir", default=None)
    ap.add_argument("--rev", default=None)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--actor-model", default="claude-haiku-4-5")
    ap.add_argument("--max-turns", type=int, default=90)
    ap.add_argument("--max-total-tokens", type=int, default=2_000_000)
    ap.add_argument("--max-wall-s", type=float, default=5400.0)
    ap.add_argument("--no-orchestration-tool-dispatch", action="store_true")
    ap.add_argument("--no-evolved-drawings", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.candidate_dir is not None:
        candidate = Candidate.from_dir(args.candidate_dir)
        rev_tag = args.candidate_dir.resolve().parent.name[:12] or "candidate"
    elif args.git_dir and args.rev:
        repo = CandidateRepo(Path(args.git_dir).resolve(), bootstrap=ROOT)
        candidate = repo.load(args.rev)
        rev_tag = args.rev[:8]
    else:
        ap.error("Provide either --candidate-dir or both --git-dir and --rev")
    task_ids = [t.strip() for t in args.tasks.split(",") if t.strip()]
    attempts = castle_run.resolve_attempts(task_ids)
    budgets = Budgets(
        max_turns=args.max_turns,
        max_total_tokens=args.max_total_tokens,
        max_sim_steps=1_000_000,
        max_wall_s=args.max_wall_s,
    )

    def make_runner(tid: str):
        def _run(env: SlotCastleEnv) -> dict:
            dest = out_dir / tid
            dest.mkdir(parents=True, exist_ok=True)
            env.render_target_images(dest / "images")
            mem = dest / "memory"
            if mem.exists():
                shutil.rmtree(mem)
            mem.mkdir()
            ep_log = dest / "episode.jsonl"
            backend = ClaudeSDKActorBackend(model=args.actor_model, effort="low")
            try:
                episode = run_episode(
                    env,
                    backend,
                    mem,
                    budgets,
                    ep_log,
                    system_prompt_path=BASE_PROMPT_PATH,
                    candidate=candidate,
                    paper_protocol=True,
                    evolved_drawings=not args.no_evolved_drawings,
                    allow_orchestration_tool_dispatch=not args.no_orchestration_tool_dispatch,
                )
            finally:
                backend.close()
            row = castle_run.result_row(
                tid, env.active_part_count, 0, "wipe", "claude-sdk", args.actor_model, episode
            )
            row["partial_score"] = episode_score(row)
            prof = profile_episode(row, ep_log)
            (dest / "profile.json").write_text(json.dumps(prof, indent=2))
            (dest / "receipt.json").write_text(json.dumps({"revision": rev_tag, "row": row}, indent=2))
            print(
                f"[VERIFY-{rev_tag}] {tid}: pass={row['passed']} "
                f"score={row['partial_score']:.3f} parts={row['parts_correct']}/{row['parts']} "
                f"sim={row['sim_steps']} wall={row['wall_s']:.1f}s "
                f"stop={row['failure_category']}",
                flush=True,
            )
            return row

        return _run

    t0 = time.perf_counter()
    jobs = [
        EpisodeJob(
            job_id=f"{rev_tag}:{tid}",
            attempt_dir=attempts[tid],
            runner=make_runner(tid),
            target_mode="image",
        )
        for tid in task_ids
    ]
    results = run_batched_episodes(jobs, devices=[args.device])
    rows = [results[f"{rev_tag}:{tid}"] for tid in task_ids]
    summary = {
        "rev": rev_tag,
        "tasks": task_ids,
        "max_wall_s": args.max_wall_s,
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "passed": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "rows": rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"DONE verify {rev_tag}: {summary['passed']}/{summary['total']} passed in {summary['elapsed_s']}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
