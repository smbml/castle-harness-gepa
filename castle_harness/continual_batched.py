"""Native GPU-batched runner for continual prompt reflection & GEPA + continual ablations.

Runs multiple continual arms in lockstep over the exact same shuffled task order
(matching upstream ``--order-seed``) so that at every step ``i = 0..8``, all arms
evaluate the same Castle task inside a single multi-world ``BatchedCastlePool``
on one GPU (exact MuJoCo topology match, ~2.5-3x throughput vs sequential).

Between tasks, each arm independently reflects on its own episode outcome and
log to rewrite ``lessons.md`` (while keeping its own persistent ``memory/``
directory across tasks), matching ``--condition keep --reflect``.

Optionally evaluates frozen final ``lessons.md`` + ``memory/`` zero-shot on an
unseen held-out task set at the end of the continual stream.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any

import run as castle_run
from castle_harness.agent import Budgets, run_episode
from castle_harness.backends import ScriptedBackend
from castle_harness.batched_env import EpisodeJob, SlotCastleEnv, run_batched_episodes
from castle_harness.candidates import Candidate, CandidateRepo
from castle_harness.claude_actor import ClaudeSDKActorBackend, ClaudeSDKTextBackend
from castle_harness.continual import reflect
from castle_harness.scoring import episode_score
from castle_harness.tasks import DEFAULT_TASKS
from castle_harness.trace_profiler import profile_episode

ROOT = Path(__file__).resolve().parents[1]
PAPER_IMAGE_PROMPT = ROOT / "prompts" / "paper_image.txt"
PNG_IMAGE_PROMPT = ROOT / "prompts" / "system_image.txt"


@dataclass(frozen=True)
class ArmSpec:
    name: str
    description: str
    prompt_path: Path
    paper_protocol: bool
    run_python_drawings: bool
    evolved_drawings: bool
    allow_orchestration_tool_dispatch: bool
    candidate_dir: Path | None = None
    candidate_git_dir: Path | None = None
    candidate_rev: str | None = None
    reflect_system_extra: str = ""


DEFAULT_ARM_SPECS: dict[str, ArmSpec] = {
    "continual_vlm": ArmSpec(
        name="continual_vlm",
        description="Continual prompt reflection (keep + reflect), VLM-only (no PNG mounts in run_python)",
        prompt_path=PAPER_IMAGE_PROMPT,
        paper_protocol=True,
        run_python_drawings=False,
        evolved_drawings=False,
        allow_orchestration_tool_dispatch=False,
        reflect_system_extra="",
    ),
    "continual_png": ArmSpec(
        name="continual_png",
        description="Continual prompt reflection (keep + reflect) with target PNGs mounted in run_python",
        prompt_path=PNG_IMAGE_PROMPT,
        paper_protocol=False,
        run_python_drawings=True,
        evolved_drawings=True,
        allow_orchestration_tool_dispatch=False,
        reflect_system_extra=(
            "Note: inside run_python, the three target drawings are available as "
            "/episode/target_top.png, /episode/target_front.png, and /episode/target_side.png "
            "(with PIL, numpy, and scipy installed), and reusable Python helper scripts can be "
            "saved in /episode/memory/ and imported across future tasks."
        ),
    ),
    "gepa_nopng_continual": ArmSpec(
        name="gepa_nopng_continual",
        description="GEPA no_png R2 (bdde53dfc661) + continual prompt reflection (keep + reflect), VLM-only",
        prompt_path=PAPER_IMAGE_PROMPT,
        paper_protocol=True,
        run_python_drawings=False,
        evolved_drawings=False,
        allow_orchestration_tool_dispatch=False,
        candidate_dir=ROOT
        / "results"
        / "gepa_v2_ablations"
        / "no_png"
        / "best_candidate_bdde53dfc661"
        / "evolved",
        reflect_system_extra=(
            "Note: this agent also has offline-evolved geometry/planning tools (castle_plan, "
            "castle_next) and an instruction-only orchestrator that turns its image readings into "
            "snapped, support-checked moves. Keep using castle_plan and following NEXT moves; "
            "focus lessons on reading the orthographic drawings more accurately (grid lines, "
            "hidden part labels, shared edges/centers, verification) and avoiding collapse."
        ),
    ),
    "gepa_tools_continual": ArmSpec(
        name="gepa_tools_continual",
        description="GEPA llm_tools R2 (b77a95f52a6c) + continual prompt reflection (keep + reflect), PNG tools allowed",
        prompt_path=PAPER_IMAGE_PROMPT,
        paper_protocol=True,
        run_python_drawings=False,
        evolved_drawings=True,
        allow_orchestration_tool_dispatch=False,
        candidate_dir=ROOT
        / "results"
        / "gepa_v2_ablations"
        / "llm_tools"
        / "best_candidate_b77a95f52a6c"
        / "evolved",
        reflect_system_extra=(
            "Note: this agent has the offline-evolved deterministic vision+geometry tool "
            "castle_next (and mode='targets') which reads the target drawings and proposes "
            "batches of safe move_part calls. Keep using castle_next as the primary loop; "
            "focus lessons on recovery when castle_next gets stuck on repeated rejections "
            "(e.g. planning_cpu_budget or knocked_over), avoiding wasted turns/tokens, and "
            "handling edge cases cleanly."
        ),
    ),
}


def load_arm_candidate(spec: ArmSpec) -> Candidate | None:
    if spec.candidate_dir is not None:
        return Candidate.from_dir(spec.candidate_dir)
    if spec.candidate_git_dir is None or not spec.candidate_rev:
        return None
    repo = CandidateRepo(spec.candidate_git_dir, bootstrap=ROOT)
    return repo.load(spec.candidate_rev)


def _completed_tasks(results_path: Path) -> dict[str, dict[str, Any]]:
    done: dict[str, dict[str, Any]] = {}
    if not results_path.is_file():
        return done
    for line in results_path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done[row["target_id"]] = row
    return done


def _make_actor_backend(backend_name: str, model: str, effort: str, env: SlotCastleEnv):
    if backend_name == "scripted":
        return ScriptedBackend(env.plan, env.execution_order)
    if backend_name == "claude-sdk":
        return ClaudeSDKActorBackend(model=model, effort=effort)
    raise ValueError(f"Unsupported backend: {backend_name}")


def _reflect_with_retry(
    backend_name: str,
    reflect_model: str,
    effort: str,
    lessons: str,
    row: dict[str, Any],
    episode_path: Path,
    system_extra: str,
    retries: int = 2,
) -> tuple[str, dict[str, int]]:
    if backend_name == "scripted":
        return (
            lessons or "# Scripted lessons\n- Place supports before upper parts.\n",
            {"input_tokens": 0, "output_tokens": 0},
        )
    last_err: Exception | None = None
    for attempt in range(retries + 1):
        try:
            rb = ClaudeSDKTextBackend(model=reflect_model, effort=effort)
            return reflect(rb, lessons, row, episode_path, system_extra=system_extra)
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < retries:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"Reflection failed after {retries + 1} attempts: {last_err}") from last_err


def run_continual_seed(
    *,
    out_dir: Path,
    arm_names: list[str],
    order_seed: int,
    device: str,
    backend_name: str = "claude-sdk",
    actor_model: str = "claude-haiku-4-5",
    reflect_model: str = "claude-haiku-4-5",
    effort: str = "low",
    budgets: Budgets | None = None,
    tasks: list[str] | None = None,
    heldout_tasks: list[str] | None = None,
    arm_specs: dict[str, ArmSpec] | None = None,
) -> dict[str, Any]:
    """Run all selected continual arms in GPU-batched lockstep for one task-order seed."""
    specs_map = arm_specs or DEFAULT_ARM_SPECS
    specs = [specs_map[name] for name in arm_names]
    candidates = {spec.name: load_arm_candidate(spec) for spec in specs}

    out_dir = Path(out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    budgets = budgets or Budgets(
        max_turns=120,
        max_total_tokens=2_000_000,
        max_sim_steps=1_000_000,
        max_wall_s=5400.0,
    )

    target_ids = list(tasks or [t.strip() for t in DEFAULT_TASKS.split(",") if t.strip()])
    random.Random(order_seed).shuffle(target_ids)
    attempts = castle_run.resolve_attempts(target_ids)

    # Initialize per-arm directories and resume state
    arm_state: dict[str, dict[str, Any]] = {}
    for spec in specs:
        adir = out_dir / spec.name
        (adir / "memory").mkdir(parents=True, exist_ok=True)
        (adir / "memory_snapshots").mkdir(parents=True, exist_ok=True)
        (adir / "lessons_snapshots").mkdir(parents=True, exist_ok=True)
        (adir / "episodes").mkdir(parents=True, exist_ok=True)
        lessons_path = adir / "lessons.md"
        lessons = lessons_path.read_text() if lessons_path.is_file() else ""
        arm_state[spec.name] = {
            "dir": adir,
            "memory_dir": adir / "memory",
            "results_path": adir / "results.jsonl",
            "reflections_path": adir / "reflections.jsonl",
            "lessons_path": lessons_path,
            "lessons": lessons,
            "completed": _completed_tasks(adir / "results.jsonl"),
        }

    meta = {
        "order_seed": order_seed,
        "target_order": target_ids,
        "arms": arm_names,
        "device": device,
        "backend": backend_name,
        "actor_model": actor_model,
        "reflect_model": reflect_model,
        "effort": effort,
        "budgets": {
            "max_turns": budgets.max_turns,
            "max_total_tokens": budgets.max_total_tokens,
            "max_sim_steps": budgets.max_sim_steps,
            "max_wall_s": budgets.max_wall_s,
        },
        "heldout_tasks": list(heldout_tasks or []),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"=== Continual Batched Suite | seed={order_seed} | device={device} "
        f"| arms={arm_names} | order={target_ids} ===",
        flush=True,
    )

    t_suite = time.perf_counter()
    for order_index, target_id in enumerate(target_ids):
        pending_specs = [
            spec for spec in specs if target_id not in arm_state[spec.name]["completed"]
        ]
        if not pending_specs:
            print(
                f"[seed{order_seed} {order_index+1}/{len(target_ids)} {target_id}] "
                f"already completed for all arms (resume)",
                flush=True,
            )
            continue

        print(
            f"\n--- [seed{order_seed} step {order_index+1}/{len(target_ids)}] "
            f"task={target_id} | batching {len(pending_specs)} arms on {device} ---",
            flush=True,
        )
        t_step = time.perf_counter()

        def make_runner(spec: ArmSpec):
            st = arm_state[spec.name]
            cand = candidates[spec.name]
            current_lessons = st["lessons"]

            def _run(env: SlotCastleEnv) -> dict[str, Any]:
                ep_stem = f"{order_index:03d}_{target_id}"
                ep_dir = st["dir"] / "episodes"
                img_dir = ep_dir / f"{ep_stem}_images"
                env.render_target_images(img_dir)
                ep_log = ep_dir / f"{ep_stem}.jsonl"
                backend = _make_actor_backend(backend_name, actor_model, effort, env)
                try:
                    episode = run_episode(
                        env,
                        backend,
                        st["memory_dir"],
                        budgets,
                        ep_log,
                        system_prompt_path=spec.prompt_path,
                        candidate=cand,
                        paper_protocol=spec.paper_protocol,
                        evolved_drawings=spec.evolved_drawings,
                        allow_orchestration_tool_dispatch=spec.allow_orchestration_tool_dispatch,
                        lessons=current_lessons,
                        run_python_drawings=spec.run_python_drawings,
                    )
                finally:
                    close_fn = getattr(backend, "close", None)
                    if callable(close_fn):
                        close_fn()
                row = castle_run.result_row(
                    target_id,
                    env.active_part_count,
                    order_index,
                    "keep",
                    backend_name,
                    actor_model,
                    episode,
                )
                row["partial_score"] = episode_score(row)
                row["arm"] = spec.name
                row["order_seed"] = order_seed
                row["lessons_chars"] = len(current_lessons)
                prof = profile_episode(row, ep_log)
                (ep_dir / f"{ep_stem}_profile.json").write_text(
                    json.dumps(prof, indent=2) + "\n"
                )
                (ep_dir / f"{ep_stem}_row.json").write_text(
                    json.dumps(row, indent=2, allow_nan=False) + "\n"
                )
                snap_dir = st["dir"] / "memory_snapshots" / ep_stem
                shutil.copytree(st["memory_dir"], snap_dir, dirs_exist_ok=True)
                print(
                    f"[seed{order_seed} {spec.name}] {target_id}: pass={row['passed']} "
                    f"score={row['partial_score']:.3f} parts={row['parts_correct']}/{row['parts']} "
                    f"tok={row['input_tokens']+row['output_tokens']:,} wall={row['wall_s']:.1f}s "
                    f"stop={row['failure_category']}",
                    flush=True,
                )
                return {"row": row, "episode_path": str(ep_log)}

            return _run

        ep_stem = f"{order_index:03d}_{target_id}"
        cached_results: dict[str, dict[str, Any]] = {}
        run_specs: list[ArmSpec] = []
        for spec in pending_specs:
            st = arm_state[spec.name]
            row_file = st["dir"] / "episodes" / f"{ep_stem}_row.json"
            ep_log = st["dir"] / "episodes" / f"{ep_stem}.jsonl"
            if row_file.is_file() and ep_log.is_file():
                cached_results[f"s{order_seed}:{spec.name}:{target_id}"] = {
                    "row": json.loads(row_file.read_text()),
                    "episode_path": str(ep_log),
                }
                print(
                    f"[seed{order_seed} {spec.name}] {target_id}: recovered cached row from {row_file.name}",
                    flush=True,
                )
            else:
                run_specs.append(spec)

        jobs = [
            EpisodeJob(
                job_id=f"s{order_seed}:{spec.name}:{target_id}",
                attempt_dir=attempts[target_id],
                runner=make_runner(spec),
                target_mode="image",
            )
            for spec in run_specs
        ]
        results = dict(cached_results)
        if jobs:
            results.update(run_batched_episodes(jobs, devices=[device]))

        # Persist episode results before running reflection calls
        step_outcomes: list[tuple[ArmSpec, dict[str, Any], Path]] = []
        for spec in pending_specs:
            st = arm_state[spec.name]
            res = results[f"s{order_seed}:{spec.name}:{target_id}"]
            row = res["row"]
            ep_path = Path(res["episode_path"])
            with st["results_path"].open("a") as fh:
                fh.write(json.dumps(row, allow_nan=False) + "\n")
                fh.flush()
            st["completed"][target_id] = row
            step_outcomes.append((spec, row, ep_path))

        # Run post-task continual reflections in parallel across all arms
        def _do_reflect(item: tuple[ArmSpec, dict[str, Any], Path]):
            spec, row, ep_path = item
            st = arm_state[spec.name]
            new_lessons, usage = _reflect_with_retry(
                backend_name,
                reflect_model,
                effort,
                st["lessons"],
                row,
                ep_path,
                spec.reflect_system_extra,
            )
            return spec.name, new_lessons, usage

        with ThreadPoolExecutor(max_workers=max(1, len(step_outcomes))) as ex:
            ref_outputs = list(ex.map(_do_reflect, step_outcomes))

        for name, new_lessons, usage in ref_outputs:
            st = arm_state[name]
            st["lessons"] = new_lessons
            st["lessons_path"].write_text(new_lessons + "\n")
            ep_stem = f"{order_index:03d}_{target_id}"
            (st["dir"] / "lessons_snapshots" / f"{ep_stem}.md").write_text(
                new_lessons + "\n"
            )
            with st["reflections_path"].open("a") as fh:
                fh.write(
                    json.dumps(
                        {
                            "order_index": order_index,
                            "target_id": target_id,
                            "lessons_chars": len(new_lessons),
                            **usage,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
        print(
            f"--- [seed{order_seed} step {order_index+1}/{len(target_ids)} {target_id}] "
            f"batch + reflections finished in {time.perf_counter() - t_step:.1f}s ---",
            flush=True,
        )

    # Optional frozen held-out transfer evaluation using each arm's final lessons.md + memory/
    heldout_summary: dict[str, Any] = {}
    ho_list = list(heldout_tasks or [])
    if ho_list:
        print(
            f"\n=== Frozen Held-Out Transfer [seed{order_seed}] ({ho_list}) ===",
            flush=True,
        )
        ho_attempts = castle_run.resolve_attempts(ho_list)
        ho_jobs: list[EpisodeJob] = []
        for spec in specs:
            st = arm_state[spec.name]
            ho_dir = st["dir"] / "heldout"
            ho_dir.mkdir(parents=True, exist_ok=True)
            ho_results_path = ho_dir / "results.jsonl"
            ho_done = _completed_tasks(ho_results_path)
            final_lessons = st["lessons"]
            final_mem = st["memory_dir"]
            cand = candidates[spec.name]

            for tid in ho_list:
                if tid in ho_done:
                    continue

                def make_ho_runner(
                    spec=spec,
                    tid=tid,
                    ho_dir=ho_dir,
                    final_lessons=final_lessons,
                    final_mem=final_mem,
                    cand=cand,
                ):
                    def _run(env: SlotCastleEnv) -> dict[str, Any]:
                        tdir = ho_dir / tid
                        tdir.mkdir(parents=True, exist_ok=True)
                        env.render_target_images(tdir / "images")
                        # Each held-out task gets an isolated copy of final learned memory/
                        mem_copy = tdir / "memory"
                        if mem_copy.exists():
                            shutil.rmtree(mem_copy)
                        shutil.copytree(final_mem, mem_copy)
                        ep_log = tdir / "episode.jsonl"
                        backend = _make_actor_backend(backend_name, actor_model, effort, env)
                        try:
                            episode = run_episode(
                                env,
                                backend,
                                mem_copy,
                                budgets,
                                ep_log,
                                system_prompt_path=spec.prompt_path,
                                candidate=cand,
                                paper_protocol=spec.paper_protocol,
                                evolved_drawings=spec.evolved_drawings,
                                allow_orchestration_tool_dispatch=spec.allow_orchestration_tool_dispatch,
                                lessons=final_lessons,
                                run_python_drawings=spec.run_python_drawings,
                            )
                        finally:
                            close_fn = getattr(backend, "close", None)
                            if callable(close_fn):
                                close_fn()
                        row = castle_run.result_row(
                            tid,
                            env.active_part_count,
                            -1,
                            "frozen_transfer",
                            backend_name,
                            actor_model,
                            episode,
                        )
                        row["partial_score"] = episode_score(row)
                        row["arm"] = spec.name
                        row["order_seed"] = order_seed
                        prof = profile_episode(row, ep_log)
                        (tdir / "profile.json").write_text(json.dumps(prof, indent=2) + "\n")
                        print(
                            f"[HELDOUT-seed{order_seed} {spec.name}] {tid}: pass={row['passed']} "
                            f"score={row['partial_score']:.3f} parts={row['parts_correct']}/{row['parts']} "
                            f"tok={row['input_tokens']+row['output_tokens']:,} wall={row['wall_s']:.1f}s "
                            f"stop={row['failure_category']}",
                            flush=True,
                        )
                        return row

                    return _run

                ho_jobs.append(
                    EpisodeJob(
                        job_id=f"ho:s{order_seed}:{spec.name}:{tid}",
                        attempt_dir=ho_attempts[tid],
                        runner=make_ho_runner(),
                        target_mode="image",
                    )
                )

        if ho_jobs:
            ho_res = run_batched_episodes(ho_jobs, devices=[device], max_worlds_per_pool=4)
            for spec in specs:
                ho_results_path = arm_state[spec.name]["dir"] / "heldout" / "results.jsonl"
                with ho_results_path.open("a") as fh:
                    for tid in ho_list:
                        jid = f"ho:s{order_seed}:{spec.name}:{tid}"
                        if jid in ho_res:
                            fh.write(json.dumps(ho_res[jid], allow_nan=False) + "\n")
                            fh.flush()

        for spec in specs:
            ho_done = _completed_tasks(arm_state[spec.name]["dir"] / "heldout" / "results.jsonl")
            rows = [ho_done[t] for t in ho_list if t in ho_done]
            heldout_summary[spec.name] = {
                "passed": sum(1 for r in rows if r["passed"]),
                "total": len(rows),
                "mean_score": round(
                    sum(r.get("partial_score", episode_score(r)) for r in rows) / max(1, len(rows)),
                    4,
                ),
                "parts_correct": sum(r["parts_correct"] for r in rows),
                "parts_total": sum(r["parts"] for r in rows),
                "actor_tokens": sum(r["input_tokens"] + r["output_tokens"] for r in rows),
            }

    # Build seed summary JSON
    summary: dict[str, Any] = {
        "order_seed": order_seed,
        "target_order": target_ids,
        "elapsed_s": round(time.perf_counter() - t_suite, 1),
        "arms": {},
        "heldout": heldout_summary,
    }
    for spec in specs:
        st = arm_state[spec.name]
        rows = [st["completed"][t] for t in target_ids if t in st["completed"]]
        ref_in = ref_out = 0
        if st["reflections_path"].is_file():
            for line in st["reflections_path"].read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    ref_in += int(rec.get("input_tokens", 0))
                    ref_out += int(rec.get("output_tokens", 0))
        summary["arms"][spec.name] = {
            "passed": sum(1 for r in rows if r["passed"]),
            "total": len(rows),
            "mean_score": round(
                sum(r.get("partial_score", episode_score(r)) for r in rows) / max(1, len(rows)),
                4,
            ),
            "parts_correct": sum(r["parts_correct"] for r in rows),
            "parts_total": sum(r["parts"] for r in rows),
            "actor_input_tokens": sum(r["input_tokens"] for r in rows),
            "actor_output_tokens": sum(r["output_tokens"] for r in rows),
            "reflect_input_tokens": ref_in,
            "reflect_output_tokens": ref_out,
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nDONE seed{order_seed} in {summary['elapsed_s']}s:", json.dumps(summary["arms"], indent=2), flush=True)
    if heldout_summary:
        print(f"HELDOUT seed{order_seed}:", json.dumps(heldout_summary, indent=2), flush=True)
    return summary


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Native GPU-batched continual & GEPA+continual ablation runner")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--order-seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument(
        "--arms",
        default="continual_vlm,continual_png,gepa_nopng_continual,gepa_tools_continual",
    )
    ap.add_argument("--backend", choices=["claude-sdk", "scripted"], default="claude-sdk")
    ap.add_argument("--actor-model", default="claude-haiku-4-5")
    ap.add_argument("--reflect-model", default="claude-haiku-4-5")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--heldout-tasks", default="")
    ap.add_argument("--max-turns", type=int, default=120)
    ap.add_argument("--max-total-tokens", type=int, default=2_000_000)
    ap.add_argument("--max-sim-steps", type=int, default=1_000_000)
    ap.add_argument("--max-wall-s", type=float, default=5400.0)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    heldout = [t.strip() for t in args.heldout_tasks.split(",") if t.strip()]
    budgets = Budgets(
        max_turns=args.max_turns,
        max_total_tokens=args.max_total_tokens,
        max_sim_steps=args.max_sim_steps,
        max_wall_s=args.max_wall_s,
    )
    run_continual_seed(
        out_dir=args.out,
        arm_names=arms,
        order_seed=args.order_seed,
        device=args.device,
        backend_name=args.backend,
        actor_model=args.actor_model,
        reflect_model=args.reflect_model,
        effort=args.effort,
        budgets=budgets,
        tasks=tasks,
        heldout_tasks=heldout,
    )


if __name__ == "__main__":
    main()
