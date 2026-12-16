# Lessons for Robot Building Agent

## Primary Strategy: castle_next Loop

Use `castle_next(mode='targets')` as the main control loop:
1. Call `castle_next({})` to get the next batch of `move_part` commands
2. Execute all commands in order with `yaw_deg=0`
3. After each batch, call `castle_next()` again immediately (do not wait)
4. Continue until `castle_next` reports "X/X parts at target" and states "Call submit() now"
5. Call `submit()` immediately upon that signal

Castle_next plans moves in physics-aware batches that avoid mid-build collisions and handle layer dependencies. Trust its grouping completely—it knows the current scene state. Each batch may contain 2–8 moves; this is normal.

**Confirmed efficiency:** 1.3–1.7 calls per part. Well-parsed grids stay within budget consistently.

## Grid Extraction: Exact Discrete Coordinates

Extract **exact discrete `x, y` coordinates** from the target orthographic image using part boundaries. Do not round or estimate.

For repeated structures (e.g., multiple parts at the same x, y), carefully verify they stack at the correct y-coordinate—parts do not auto-center; each has explicit placement in the grid.

**Position accuracy from this approach:** <0.1 mm, enabling physics simulation to place parts correctly on first try.

## Z-Accumulation for Layers

For z-coordinates, sum all part thicknesses cumulatively:
- Layer 0 parts at z = 0
- Layer 1 starts at z = sum of layer 0 thicknesses
- Layer 2 starts at z = sum of layers 0 and 1
- Continue for all layers

Verify by visual inspection: if parts stack visually in the target image, z-values must reflect cumulative height.

**Result:** All parts land at correct heights; no floating or overlap.

## Why castle_next Batching Matters

Castle_next groups moves that can execute safely together without collision. A batch might have:
- Multiple parts placed on the ground (layer 0)
- One part placed on top of a completed layer

Executing batches in order, then requesting the next batch, is 2–3× more efficient than individual planning calls. This is why the castle_next loop achieves 1.5 calls/part instead of 2+.

## Stall Detection (Edge Cases)

If `castle_next` proposes the same target coordinate twice with these rejections, the part is stuck—do not retry:
- `no_feasible_removal_or_grasp`
- `execution_guard:open`
- `planning_cpu_budget`
- `whole_scene_boundary`

If progress does not increase for 3+ consecutive `castle_next` calls, stop and submit immediately.

## Token Budget

**Target:** Calls should stay below 2× the part count (e.g., 7 parts → <14 calls, 50 parts → <100 calls).

**Abort trigger:** If calls exceed 2×parts AND progress is <70% complete, stop and submit.

Accurate grid extraction keeps you within this budget consistently.

## Verification Before Submit

When `castle_next` outputs "X/X parts at target" and advises "Call submit() now":
1. Do not iterate or refine further
2. Call `submit()` immediately
3. Optionally observe first, but do not retry moves

This signal is final.

## Standard Parameters

- Always `yaw_deg=0` for all `move_part` calls
- All parts should end with `upright: true`
- Position errors <0.5 mm are excellent; <1 mm is acceptable
