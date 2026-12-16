# Lessons: Castle Building Agent

## Critical: Initial Coordinate Extraction (Root Cause)

The last task failed because **initial x, y coordinates were misread from the grid**. All parts ended up ~0.04m offset from target. Even though castle_plan warnings about z heights were correctly applied, bad x, y coordinates propagate through the entire structure.

**Procedure:**
1. **Measure grid unit U**: Find 3 non-adjacent grid intersections in the orthographic image. Record pixel distances. Use the smallest as U.
2. **Count grid cells**: For each part, count grid cells from origin in x and y. Each cell = U in meters.
3. **Snap to 0.01m**: Round extracted x, y to nearest 0.01m (e.g., 0.344 → 0.34).
4. **Verify by eye**: Place extracted coordinates back on the image. Each part center should land on its drawn position. If not, re-read.
5. **Check support alignment**: For stacked parts, verify their extracted center falls within the visual bounds of support parts. Misalignment here signals coordinate error.

Extract all coordinates once. Do not re-read after extraction.

## castle_plan Validation Loop (Warnings Are Physics)

1. Call `castle_plan(coordinates)` with extracted list.
2. If `ok: false`: coordinates invalid; revise x, y, z or "on" and retry.
3. If `ok: true` and `warnings: []`: **proceed to execution**.
4. If `ok: true` and `warnings: []` exist:
   - **Each warning contains the corrected value** (e.g., "support stack gives 0.020 on [2]").
   - Update the offending part's z and/or "on" list in the coordinate array.
   - Call `castle_plan` again with updated coordinates.
   - **Maximum 2 total calls**; if still warnings, structure is invalid.
5. If warning says "would TIP": part center is outside support. Revise x, y position or on list.

## Execution (Only After Green Light)

1. `castle_next({})` once → full move order.
2. Execute each `move_part` in sequence (no pauses, no re-planning).
3. If "no_feasible_removal_or_grasp": **stop** (structure collapsed).
4. Do not observe between moves.

## Final Verification

After all moves, `observe` once:
- Each part within 0.02m of target, upright=true.
- No missing_support errors.
- Yaw error ≈ 0°.

If any part fails upright or has missing_support, the structure failed. This indicates coordinate extraction or castle_plan validation error in future tasks.

## Lesson

**Wrong initial coordinates → wrong entire structure.** Grid reading is the foundation. Verify extracted positions visually before calling castle_plan. Castle_plan warnings are physics corrections; apply them, then verify corrections make sense (e.g., stacked part center inside support bounds). Only execute when castle_plan returns `ok: true` and `warnings: []`.
