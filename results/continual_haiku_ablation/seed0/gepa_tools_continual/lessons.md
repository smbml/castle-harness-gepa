# Lessons from Castle Building Task

## Castle_next as Primary Loop (Validated with Caveats)
- Call `castle_next()`, execute **all** proposed moves in order without modification.
- Each batch is sized and ordered for physics stability; castle_next determines splits.
- After batch completes, call `castle_next()` again.
- **Result:** Early batches (parts 0–14) succeeded with zero rejections; 5–8 moves per batch is typical.
- **Key caveat:** As structure grows and workspace fills, rejection rates increase. Later batches may require reparking or smaller batch sizes.

## Handling Rejections: Recognize Loops Early
- **First `planning_cpu_budget` rejection on a part:** Normal; castle_next replans, usually succeeds.
- **Second rejection on same part:** Warning sign. Part may be grasped badly or its target is obstructed.
- **Third+ rejection on same part:** Exit the loop immediately. Do not retry the same placement 10+ times.
  - Empirical: Parts 10, 27, 28 each got rejected 3–8 times consecutively (t60–t83), consuming 46 extra tool calls.
  - Root cause: Failed `planning_cpu_budget` leaves the part stationary (not at target). Retrying the same placement from the same pose fails identically.
  - Solution: When stuck, call `castle_next()` to repark the part to an open location first, or skip it.
- **Loop exit rule:** After 2 rejections on the same part, assume grasp or geometry is fundamentally incompatible. Do not attempt a third placement without structural change (repark, remove obstruction, etc.).

## Token Budget Awareness
- Full task (25–35 parts): Expected ~40 total tool calls (8 castle_next + ~31 move_part + 1 submit).
- **This task:** 84 tool calls for 30 parts → ~46 extra calls wasted on retry loops.
- **Action:** Monitor cumulative tool calls. If past 60 calls and progress stalled, budget is under pressure.
- Budget exhaustion is a real failure mode. Submitting 26/30 is better than consuming all tokens on 4 blocked parts.

## Build Order and Physics Stability (Validated)
- castle_next reads the target image and generates moves in increasing z-order (height).
- **Foundation (z ≈ 0.005–0.035):** Stable; zero knockovers.
- **Mid-layers (z 0.045–0.08):** Depend on stable foundation.
- **Upper layers (z > 0.08):** Physics becomes fragile. Early success ≠ late success.

## Position Accuracy
- **Typical error:** 10–300 microns; observed range 10 µm to ~1.2 mm.
- **Rejection signature:** When `planning_cpu_budget` fails, the part does not move. Final error is 0.2–0.36 m (far exceeds tolerance).
- **Submission tolerance:** Position error ≤0.0005 m; yaw error <1°. Failed parts will not pass.

## Submission
- When castle_next reports "All N/N parts at target," call `submit()` immediately.
- If rejection loops persist past reasonable retry limit, call `submit()` to close and get feedback. Partial credit beats token bankruptcy.
