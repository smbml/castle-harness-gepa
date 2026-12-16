#!/usr/bin/env python3
"""Deterministically replay move_part/reset_scene/submit from episode.jsonl and render HD MP4s."""
from __future__ import annotations

import os
os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import json
import subprocess
import time
from pathlib import Path

import run as castle_run
from castle_harness.agent import ONE_MOVE_PER_TURN_ERROR
from castle_harness.env import CastleEnv
from render_episode import render_episode


def extract_sim_calls(episode_log: Path) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []
    for raw in episode_log.read_text().splitlines():
        if not raw.strip():
            continue
        rec = json.loads(raw)
        if "turn" not in rec:
            continue
        blocked = {
            res.get("id")
            for res in (rec.get("tool_results") or [])
            if isinstance(res.get("result"), dict)
            and res["result"].get("error") == ONE_MOVE_PER_TURN_ERROR
        }
        for tc in rec.get("tool_calls") or []:
            if tc.get("id") in blocked:
                continue
            name = tc.get("name")
            if name in {"move_part", "reset_scene", "submit"}:
                args = tc.get("arguments") or {}
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append((name, dict(args)))
    return calls


def speed_up_mp4(src: Path, dst: Path, target_s: float) -> dict:
    """Re-encode video to a crisp browser-safe H.264 MP4 sped up to ~target_s."""
    probe = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(src),
        ],
        text=True,
    ).strip()
    dur = float(probe) if probe else target_s
    factor = max(1.0, dur / target_s)
    # Cap minimum speed at 1.0x and keep smooth 30fps browser-compatible H.264
    vf = f"setpts=PTS/{factor:.4f},fps=30,scale=trunc(iw/2)*2:trunc(ih/2)*2"
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf,
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return {"src_duration_s": round(dur, 2), "speed_factor": round(factor, 2), "dst": str(dst)}


def replay_one(
    task_id: str,
    episode_log: Path,
    out_dir: Path,
    device: str,
    *,
    stride: int = 5,
    target_duration_s: float = 16.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectory.npz"
    attempts = castle_run.resolve_attempts([task_id])
    attempt_dir = attempts[task_id]

    t0 = time.perf_counter()
    if not traj_path.is_file():
        calls = extract_sim_calls(episode_log)
        print(
            f"[REPLAY {out_dir.name}] task={task_id} calls={len(calls)} device={device}",
            flush=True,
        )
        env = CastleEnv(
            attempt_dir,
            device,
            record_trajectory=True,
            trajectory_stride=stride,
            target_mode="image",
        )
        submitted = False
        for i, (name, args) in enumerate(calls):
            if name == "move_part":
                res = env.move_part(**args)
                print(
                    f"  [{out_dir.name}] {i+1}/{len(calls)} move_part({args.get('part')}) -> ok={res.get('ok')} reason={res.get('reason')}",
                    flush=True,
                )
            elif name == "reset_scene":
                env.reset()
                print(f"  [{out_dir.name}] {i+1}/{len(calls)} reset_scene", flush=True)
            elif name == "submit":
                chk = env.check()
                submitted = True
                print(
                    f"  [{out_dir.name}] {i+1}/{len(calls)} submit -> passed={chk.get('passed')} parts={chk.get('parts_correct')}",
                    flush=True,
                )
                break
        if not submitted:
            chk = env.check()
            print(
                f"  [{out_dir.name}] end check -> passed={chk.get('passed')} parts={chk.get('parts_correct')}",
                flush=True,
            )
        castle_run.save_trajectory(env, traj_path, attempt_dir, stride)
        print(
            f"[REPLAY {out_dir.name}] saved trajectory in {time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    # Render full HD view (with target inset) + clean panel view (for side-by-side grid)
    full_raw = out_dir / "full_raw.mp4"
    full_fast = out_dir / "full_spedup.mp4"
    panel_raw = out_dir / "panel_raw.mp4"
    panel_fast = out_dir / "panel_spedup.mp4"
    still_path = out_dir / "still.png"

    if not full_raw.is_file():
        info1 = render_episode(
            traj_path,
            attempt_dir / "model.mjb",
            full_raw,
            fps=30,
            every=3,
            target_panel=True,
            text_panel=False,
            attempt_dir=attempt_dir,
            episode_log_path=episode_log,
            still_output_path=still_path,
            view_index=1,
            view_width=768,
            view_height=576,
            target_size=576,
        )
        print(f"[RENDER {out_dir.name}] full_raw: {info1}", flush=True)

    if not panel_raw.is_file():
        info2 = render_episode(
            traj_path,
            attempt_dir / "model.mjb",
            panel_raw,
            fps=30,
            every=3,
            target_panel=False,
            text_panel=False,
            attempt_dir=attempt_dir,
            episode_log_path=episode_log,
            view_index=1,
            view_width=640,
            view_height=480,
        )
        print(f"[RENDER {out_dir.name}] panel_raw: {info2}", flush=True)

    sp1 = speed_up_mp4(full_raw, full_fast, target_duration_s)
    sp2 = speed_up_mp4(panel_raw, panel_fast, target_duration_s)
    meta = {
        "task_id": task_id,
        "episode_log": str(episode_log),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "full": sp1,
        "panel": sp2,
    }
    (out_dir / "render_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[DONE {out_dir.name}] {meta}", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target-duration-s", type=float, default=16.0)
    ap.add_argument(
        "--job",
        action="append",
        required=True,
        help="Format: TASK_ID:EPISODE_JSONL:OUT_DIR",
    )
    args = ap.parse_args()
    for spec in args.job:
        task_id, ep_str, out_str = spec.split(":", 2)
        replay_one(
            task_id,
            Path(ep_str),
            Path(out_str),
            args.device,
            target_duration_s=args.target_duration_s,
        )


if __name__ == "__main__":
    main()
