"""Print baseline vs continual results side by side.

Usage: python scripts/compare_arms.py runs/continual_vs_baseline/claude-opus-5-5
(one level above the seed*/ directories).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ARMS = ("baseline", "continual")


def load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main(root: Path) -> None:
    totals = {arm: {"n": 0, "passed": 0, "frac": 0.0, "tokens": 0} for arm in ARMS}
    for seed_dir in sorted(root.glob("seed*")):
        rows = {arm: {r["target_id"]: r for r in load(seed_dir / arm / "results.jsonl")}
                for arm in ARMS}
        order = sorted(
            set(rows["baseline"]) | set(rows["continual"]),
            key=lambda t: min(r[t]["order_index"] for r in rows.values() if t in r),
        )
        print(f"\n== {seed_dir.name}")
        print(f"{'#':>2} {'task':6} {'parts':>5} | {'baseline':>28} | {'continual':>28}")
        for target in order:
            cells = []
            for arm in ARMS:
                row = rows[arm].get(target)
                if row is None:
                    cells.append(f"{'running':>28}")
                    continue
                tokens = row["input_tokens"] + row["output_tokens"]
                mark = "PASS" if row["passed"] else "fail"
                worst_mm = 1000 * max(
                    (e.get("position_error_m", 0) for e in row["per_part_errors"]),
                    default=0,
                )
                cells.append(
                    f"{mark} {row['parts_correct']:>2}/{row['parts']:<2} "
                    f"max{worst_mm:5.1f}mm {tokens/1e6:4.1f}M"
                )
                if not all(target in rows[a] for a in ARMS):
                    continue  # totals count only tasks both arms finished
                t = totals[arm]
                t["n"] += 1
                t["passed"] += row["passed"]
                t["frac"] += row["parts_correct"] / row["parts"]
                t["tokens"] += tokens
            any_row = rows["baseline"].get(target) or rows["continual"].get(target)
            print(
                f"{any_row['order_index']:>2} {target:6} {any_row['parts']:>5} | "
                + " | ".join(cells)
            )
    print("\n== total (paired tasks only)")
    for arm, t in totals.items():
        if t["n"]:
            print(
                f"{arm:9}: {t['passed']}/{t['n']} passed, "
                f"mean parts correct {t['frac'] / t['n']:.0%}, "
                f"{t['tokens'] / 1e6:.1f}M tokens"
            )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
