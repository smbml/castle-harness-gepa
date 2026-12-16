# Lessons for Structure Building Task

## Fresh Start: Every Task Requires Grid Validation

**Do not use memory files from prior tasks.** Each new task has a different structure, scale, and origin. Stale coordinates cause systematic 0.1–0.3m errors across all parts.

1. Call `observe()`. Note exact positions of all initial parts.
2. Clear mind: forget prior coordinates. This task is new.

## Grid Validation: Non-Negotiable First Step

1. **Identify world origin** in the target image—a clear corner or grid edge where (0,0,0) aligns.
2. Select a small reference part (~0.02m cube). Record its pixel position in the target image relative to the origin.
3. Move the reference part exactly **0.05m in one axis** (+X, +Y, or +Z). After `ok: true`, call `observe()`.
4. Measure the reference part's new pixel location in the target image in that same axis.
5. **Calculate grid scale**: `pixels_per_meter = pixels_moved / 0.05`.
6. Verify with a second axis. If discrepancy > ±0.01m, repeat calibration on both axes.
7. **Do not proceed until grid scale is confirmed.**

## Target Reading: After Grid Validation Only

1. **Measure all part positions at once** using the validated grid scale. For each part:
   - Identify center position in pixels.
   - Calculate world coordinates using grid scale and origin.
   - Snap to 0.01m precision (match grid squares in target image).
2. **Record complete plan before moving any part.**

## Build Process: Verify After Every Placement

1. **Place one part.** Call `observe()` immediately.
2. **Compare actual vs. target position.** If error **> 0.015m, STOP immediately.** Do not place another part.
3. Use the actual position from `observe()` to recompute grid origin and scale.
4. Recalibrate with a reference part movement before resuming.
5. **Repeat for each part.** This catches systematic errors early, preventing cascading failures.

## Build Order: Ground Layer Only

- **Plan all positions first.**
- Build only the ground layer: largest parts by area that sit on z=ground.
- Place in descending size order.
- Verify each placement before the next. All errors must stay **< 0.015m**.

## Planner Rejections: What They Mean

| Failure | Interpretation |
|---|---|
| `planning_cpu_budget` | Grid miscalibration. Stop, observe(), recompute origin. |
| `no_feasible_removal_or_grasp` | Grid is definitely wrong. Stop, revalidate. |
| `execution_guard` / rotation | Misread position. Reset once, recalibrate grid. |

## Verification Before Submit

- Call `observe()` for all parts.
- Compare positions to target image using validated grid scale.
- If any error > 0.015m, do not submit. Recalibrate and reposition.

## Budget

Expect ~1 calibration move + ~2 moves per part. If >40% moves fail, grid is wrong. Stop and recompute from placed parts.
