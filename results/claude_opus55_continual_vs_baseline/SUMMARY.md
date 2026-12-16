# Claude Opus 5.5: baseline vs continual harness (image-only)

Model `claude-opus-5-5` (no extended thinking, `max_tokens` 8192), image-only
target mode, the nine paper tasks, paper budgets (300 turns, 4M tokens, 2M
simulation steps, 3 h per task). Two task orders (`--order-seed 0` and `1`);
within a seed both arms see the same order.

* **Baseline:** `--condition wipe`. Memory is cleared before every task.
* **Continual:** `--condition keep --reflect`. Memory is kept, and after every
  task the harness makes one tool-free reflection call that rewrites
  `lessons.md`; the lessons are appended to the next task's system prompt
  (`castle_harness/continual.py`).

Produced with `scripts/run_continual_vs_baseline.sh`; the table below is the
output of `python scripts/compare_arms.py results/claude_opus55_continual_vs_baseline`.
"max" is the largest position error of any part; a part counts as correct within
5 mm.

```
== seed0
 # task   parts |                     baseline |                    continual
 0 U0024     29 | fail 27/29 max  5.0mm  0.5M | fail 28/29 max  5.0mm  0.7M
 1 U0011     24 | fail 23/24 max 15.0mm  0.4M | fail 23/24 max 10.0mm  0.4M
 2 U0080      7 | PASS  7/7  max  0.2mm  0.1M | PASS  7/7  max  0.2mm  0.1M
 3 U0002     19 | fail 18/19 max  9.5mm  0.4M | PASS 19/19 max  1.4mm  0.4M
 4 U0007     19 | fail 18/19 max 10.0mm  0.3M | fail 18/19 max 10.0mm  0.3M
 5 U0149      7 | PASS  7/7  max  0.1mm  0.1M | PASS  7/7  max  0.1mm  0.1M
 6 U0008      7 | PASS  7/7  max  0.1mm  0.1M | PASS  7/7  max  0.1mm  0.1M
 7 U0052     31 | PASS 31/31 max  1.1mm  0.6M | PASS 31/31 max  1.1mm  0.8M
 8 U0012     30 | fail 29/30 max 10.0mm  0.8M | PASS 30/30 max  0.4mm  0.7M

== seed1
 # task   parts |                     baseline |                    continual
 0 U0011     24 | fail 23/24 max  5.0mm  0.3M | fail 22/24 max  5.0mm  0.5M
 1 U0012     30 | fail 29/30 max  9.5mm  0.6M | PASS 30/30 max  0.6mm  0.7M
 2 U0024     29 | fail 27/29 max  5.0mm  0.7M | PASS 29/29 max  0.6mm  0.6M
 3 U0007     19 | fail 18/19 max 10.0mm  0.3M | fail 18/19 max 10.0mm  0.4M
 4 U0002     19 | fail 18/19 max  9.5mm  0.4M | PASS 19/19 max  1.6mm  0.3M
 5 U0008      7 | PASS  7/7  max  0.1mm  0.1M | PASS  7/7  max  0.1mm  0.1M
 6 U0052     31 | PASS 31/31 max  1.1mm  0.7M | PASS 31/31 max  1.1mm  0.8M
 7 U0080      7 | PASS  7/7  max  0.2mm  0.1M | PASS  7/7  max  0.2mm  0.1M
 8 U0149      7 | PASS  7/7  max  0.1mm  0.1M | PASS  7/7  max  0.1mm  0.1M

== total (paired tasks only)
baseline : 8/18 passed, mean parts correct 97%, 6.4M tokens
continual: 13/18 passed, mean parts correct 99%, 7.3M tokens
```

## Observations

* Continual wins 5 paired tasks and loses none (U0002 and U0012 in seed 0;
  U0012, U0024 and U0002 in seed 1). A one-sided sign test on 5–0 gives
  p ≈ 0.03 (two-sided p ≈ 0.06); two orders are not enough to call this settled.
* The first task of each order is identical in both arms (no lessons yet), and
  both arms fail it in both seeds.
* Almost every baseline failure is a single part off by one or two 5 mm grid
  steps; no part fell over. The continual wins bring that part to 0.4–1.6 mm.
* U0007 fails in all four runs with the same 10 mm miss, which suggests a part
  whose position the three views do not pin down.
* Continual used about 15% more tokens, including the reflection calls
  (`reflections.jsonl`).
* `lessons_snapshots/` shows how the playbook changed. Early lessons said to
  round to 5 mm; after the first failures the reflection replaced that with a
  diagnosis (a one-step miss means the wrong reference edge), a fraction-of-a-
  neighbor measurement for small parts, and a second target audit before submit.

Per-episode logs, memory snapshots and trajectories are not committed.
