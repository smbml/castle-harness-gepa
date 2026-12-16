"""Fast deterministic trace profiler replacing costly multi-agent log analysts."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from castle_harness.scoring import episode_score, summarize_cohort


def profile_episode(row: dict[str, Any], episode_jsonl: Path | None) -> dict[str, Any]:
    """Extract structured diagnostics from one episode result and JSONL trace.

    Never exposes hidden ground-truth target coordinates — only actor-visible
    actions, planner replies, and scalar verifier error metrics.
    """
    tool_counts: Counter[str] = Counter()
    rejection_reasons: Counter[str] = Counter()
    tool_errors: list[dict[str, Any]] = []
    first_move_turn: int | None = None
    move_calls = 0
    move_ok = 0
    move_failed = 0
    identical_py_streak = 0
    max_py_streak = 0
    last_py_code: str | None = None
    turns = 0
    sample_moves: list[dict[str, Any]] = []

    if episode_jsonl is not None and episode_jsonl.is_file():
        for raw in episode_jsonl.read_text(errors="replace").splitlines():
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if "turn" not in rec:
                continue
            turns += 1
            turn_num = int(rec["turn"])
            calls_by_id = {c["id"]: c for c in rec.get("tool_calls") or []}
            py_codes_this_turn: list[str] = []
            for res_item in rec.get("tool_results") or []:
                name = res_item.get("name", "")
                res = res_item.get("result")
                call = calls_by_id.get(res_item.get("id", ""), {})
                args = call.get("arguments") or {}
                tool_counts[name] += 1

                if name == "run_python":
                    code = str(args.get("code", ""))
                    py_codes_this_turn.append(code)
                    if isinstance(res, dict) and res.get("returncode") not in (0, None):
                        if len(tool_errors) < 8:
                            tool_errors.append(
                                {
                                    "turn": turn_num,
                                    "tool": name,
                                    "error": str(res.get("stderr") or res.get("error") or "")[-300:],
                                }
                            )
                elif name == "move_part":
                    move_calls += 1
                    if first_move_turn is None:
                        first_move_turn = turn_num
                    ok = isinstance(res, dict) and bool(res.get("ok"))
                    if ok:
                        move_ok += 1
                    else:
                        move_failed += 1
                        reason = (
                            str(res.get("reason") or res.get("error") or "unknown")
                            if isinstance(res, dict)
                            else "non_dict"
                        )
                        rejection_reasons[reason] += 1
                    if len(sample_moves) < 8:
                        sample_moves.append(
                            {
                                "turn": turn_num,
                                "part": args.get("part"),
                                "ok": ok,
                                "reason": None if ok else (res.get("reason") if isinstance(res, dict) else str(res)[:80]),
                                "err_mm": round(
                                    float((res.get("error") or {}).get("position_m", 0.0)) * 1000, 1
                                )
                                if isinstance(res, dict) and isinstance(res.get("error"), dict)
                                else None,
                            }
                        )
                elif isinstance(res, dict):
                    if res.get("ok") is False or (
                        "returncode" in res and res.get("returncode") != 0
                    ):
                        if len(tool_errors) < 8:
                            tool_errors.append(
                                {
                                    "turn": turn_num,
                                    "tool": name,
                                    "error": str(
                                        res.get("error")
                                        or res.get("stderr")
                                        or res.get("reason")
                                        or ""
                                    )[-300:],
                                }
                            )
            if len(py_codes_this_turn) == 1 and len(rec.get("tool_calls") or []) == 1:
                if py_codes_this_turn[0] == last_py_code:
                    identical_py_streak += 1
                else:
                    last_py_code = py_codes_this_turn[0]
                    identical_py_streak = 1
                max_py_streak = max(max_py_streak, identical_py_streak)
            else:
                last_py_code = None
                identical_py_streak = 0

    per_part = row.get("per_part_errors") or []
    errs_mm = [round(float(p["position_error_m"]) * 1000, 1) for p in per_part]
    worst_parts = sorted(
        per_part,
        key=lambda p: (bool(p.get("correct")), -float(p.get("position_error_m", 0.0))),
    )[:5]

    return {
        "task": row["target_id"],
        "order": row.get("order_index", 0),
        "passed": bool(row.get("passed")),
        "score": episode_score(row),
        "parts_correct": int(row.get("parts_correct", 0)),
        "parts": int(row.get("parts", 0)),
        "failure_category": row.get("failure_category"),
        "failing_checks": row.get("failing_checks") or [],
        "turns": turns,
        "sim_steps": int(row.get("sim_steps", 0)),
        "wall_s": round(float(row.get("wall_s", 0.0)), 1),
        "input_tokens": int(row.get("input_tokens", 0)),
        "output_tokens": int(row.get("output_tokens", 0)),
        "tool_counts": dict(tool_counts),
        "first_move_turn": first_move_turn,
        "move_calls": move_calls,
        "move_ok": move_ok,
        "move_failed": move_failed,
        "rejection_reasons": dict(rejection_reasons.most_common(6)),
        "max_identical_run_python_streak": max_py_streak,
        "tool_errors": tool_errors[:6],
        "error_buckets": {
            "le_5mm": sum(1 for e in errs_mm if e <= 5.0),
            "5_to_15mm": sum(1 for e in errs_mm if 5.0 < e <= 15.0),
            "15_to_50mm": sum(1 for e in errs_mm if 15.0 < e <= 50.0),
            "gt_50mm": sum(1 for e in errs_mm if e > 50.0),
            "tipped": sum(1 for p in per_part if not p.get("upright", True)),
        },
        "worst_parts": [
            {
                "part": p["index"],
                "pos_err_mm": round(float(p["position_error_m"]) * 1000, 1),
                "ori_err_deg": round(float(p["orientation_error_deg"]), 1),
                "upright": bool(p.get("upright", True)),
            }
            for p in worst_parts
        ],
        "sample_moves": sample_moves,
    }


def format_cohort_markdown(
    title: str,
    rows: list[dict[str, Any]],
    profiles: list[dict[str, Any]] | None = None,
) -> str:
    """Format a compact Markdown table for reports and Author prompts."""
    summary = summarize_cohort(rows)
    lines = [
        f"### {title}",
        (
            f"- Passed: **{summary['passed']}/{summary['episodes']}** "
            f"| Mean partial score: **{summary['mean_score']:.3f}** "
            f"| Parts correct: **{summary['parts_correct']}/{summary['parts_total']}** "
            f"({100 * summary['part_accuracy']:.1f}%) "
            f"| Mean wall: **{summary['mean_wall_s']:.1f}s**"
        ),
        "",
        "| Task | Pass | Score | Parts | Moves (ok/tot) | First Move | Sim Steps | Stop / Top Reject | Max Py Loop | Wall |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    prof_by_key = (
        {(p["task"], p["order"]): p for p in profiles} if profiles else {}
    )
    for row in rows:
        key = (row["target_id"], row.get("order_index", 0))
        p = prof_by_key.get(key)
        moves_s = f"{p['move_ok']}/{p['move_calls']}" if p else "-"
        first_m = str(p["first_move_turn"]) if p and p["first_move_turn"] else "-"
        py_loop = str(p["max_identical_run_python_streak"]) if p else "-"
        rej = ""
        if p and p["rejection_reasons"]:
            top_k, top_v = next(iter(p["rejection_reasons"].items()))
            rej = f" ({top_k}×{top_v})"
        lines.append(
            f"| {row['target_id']} | {'PASS' if row['passed'] else 'fail'} "
            f"| {episode_score(row):.3f} | {row['parts_correct']}/{row['parts']} "
            f"| {moves_s} | {first_m} | {row['sim_steps']} "
            f"| {row.get('failure_category')}{rej} | {py_loop} | {row['wall_s']:.0f}s |"
        )
    return "\n".join(lines)
