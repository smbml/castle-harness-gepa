"""Dense partial-success scoring for Castle harness evolution.

Binary ``passed`` remains the headline metric and always scores 1.0. Failing
episodes receive smooth, monotone partial credit in [0.0, 0.78] derived solely
from the existing Castle physical verifier output (``parts_correct``,
``per_part_errors``, ``sim_steps``), giving GEPA clear Pareto-frontier gradient
even when all hard structures start at 0% full pass.
"""

from __future__ import annotations

from typing import Any


def episode_score(row: dict[str, Any]) -> float:
    """Return a scalar fitness in [0.0, 1.0] for one graded Castle episode."""
    if row.get("passed"):
        return 1.0
    parts = max(1, int(row.get("parts") or len(row.get("per_part_errors") or []) or 1))
    parts_correct = max(0, min(parts, int(row.get("parts_correct") or 0)))
    sim_steps = int(row.get("sim_steps") or 0)
    per_part = row.get("per_part_errors") or []

    # Avoid awarding spurious proximity credit when the robot never executed a move.
    if sim_steps <= 101 and parts_correct == 0:
        return 0.0

    frac_correct = parts_correct / parts
    near_5cm = 0.0
    coarse_20cm = 0.0
    if per_part:
        n = len(per_part)
        near_5cm = sum(
            max(0.0, 1.0 - float(item["position_error_m"]) / 0.05)
            if item.get("upright", True)
            else 0.0
            for item in per_part
        ) / n
        coarse_20cm = sum(
            max(0.0, 1.0 - float(item["position_error_m"]) / 0.20)
            if item.get("upright", True)
            else 0.0
            for item in per_part
        ) / n

    score = 0.55 * frac_correct + 0.18 * near_5cm + 0.05 * coarse_20cm
    return round(min(0.78, max(0.0, score)), 6)


def aggregate_task_scores(rows: list[dict[str, Any]]) -> dict[str, float]:
    """Average dense episode scores per task ID across evaluated orders."""
    by_task: dict[str, list[float]] = {}
    for row in rows:
        by_task.setdefault(row["target_id"], []).append(episode_score(row))
    return {
        task: round(sum(vals) / len(vals), 6) for task, vals in sorted(by_task.items())
    }


def summarize_cohort(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute headline binary pass metrics alongside dense partial-success metrics."""
    if not rows:
        return {
            "episodes": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "mean_score": 0.0,
            "parts_correct": 0,
            "parts_total": 0,
            "part_accuracy": 0.0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "mean_wall_s": 0.0,
        }
    scores = [episode_score(r) for r in rows]
    parts_ok = sum(int(r.get("parts_correct", 0)) for r in rows)
    parts_tot = sum(int(r.get("parts", 0)) for r in rows)
    passed = sum(1 for r in rows if r.get("passed"))
    return {
        "episodes": len(rows),
        "passed": passed,
        "pass_rate": round(passed / len(rows), 4),
        "mean_score": round(sum(scores) / len(scores), 4),
        "parts_correct": parts_ok,
        "parts_total": parts_tot,
        "part_accuracy": round(parts_ok / max(1, parts_tot), 4),
        "total_input_tokens": sum(int(r.get("input_tokens", 0)) for r in rows),
        "total_output_tokens": sum(int(r.get("output_tokens", 0)) for r in rows),
        "mean_wall_s": round(
            sum(float(r.get("wall_s", 0.0)) for r in rows) / len(rows), 2
        ),
    }
