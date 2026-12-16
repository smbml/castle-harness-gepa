# Lessons: box-structure assembly from orthographic views

## Workflow
1. **Setup, before any `move_part`:** `list_memory`, `get_task`, `observe`, `read_memory`.
   - Non-move tools can share one turn.
   - Read memory before planning.
2. **Infer every target pose from the three views before moving anything.**
   - Write a plan table with columns: part, x, y, z, left/right edge, front/back edge, support, offset from the support's edge.
   - Mirror-symmetric twins share the same coordinate on the symmetric axis.
3. **Place parts bottom-up.** Copy x, y, z from the table before each call.
4. **Mandatory finish:** `observe`, verify, fix, `write_memory`, `submit`.
   - `write_memory` and `submit` may share a turn.
   - Skipping verification once failed a build with 18 of 19 parts correct.

## Tool-call rules
- **Exactly one `move_part` per turn.** Wait for its result before the next.
  - This is still violated: after a planner rejection, the urge is to send the retry and the next part together. The second call is rejected and wastes a call.
  - Before sending, check that the turn has only one `move_part`.
- Tools: `list_memory`, `read_memory`, `write_memory`, `get_task`, `observe`, `move_part`, `reset_scene`, `run_python`, `submit`.

## Deriving exact positions (main failure source)
- **Placement control is solved.** Parts land within 0.02–0.5 mm.
  - Thin 1 cm parts and wide plates may land 0.5–1.5 mm off. That still passes; do not re-place them.
- **Failures come from plan errors:** 5 mm (half a cell) or 10 mm (a miscounted cell).
- **Highest risk:** small blocks off-center on a longer beam or plate.
  - Count cells from the support's end or a nearby post edge, not from the global grid.
  - Confirm the count in a second view.
- **Never snap centers to a 0.01 m grid.** Use center = edge ± size/2.
  - A 1 cm or odd-cm extent with its edge on a grid line gives a center ending in .xx5.
  - Check edge alignment, not the center's last digit.
- **Cross-check axes.** Get x from the front and top views, y from the side and top views. If they disagree, re-measure.
- **Use `run_python` (1–3 calls)** for off-center, overhanging or non-flush parts:
  1. Get px/m from a known part size.
  2. Measure both edges.
  3. Compute the center.
- Flush or symmetric stacks need only careful edge reasoning.
- **Height:** z = support top + height/2, where support top = support z + support height/2.
  - Chain this through every level.
  - Parts on different supports at the same level can differ in z. Compute each one separately.
- **Orientation:** match the size axes to the image footprint. Yaw is about 0.

## Build order
Base plate → posts → beams → plates and cross-members → upper levels → small top parts.

A part goes down only after all its supports exist. Thin plates stack fine on beams, posts and small blocks.

## Planner rejections
- `planning_cpu_budget` (sim_steps 0, part not moved) is not fatal.
- Do not retry immediately. Place one other pending part whose supports exist (in its own turn), then retry. This has always worked.
- Expected rejection rate is about 10–15%. It happens most often for parts parked near others or far away.

## Corrections
- If you find a plan error mid-build, re-issue `move_part` with the fixed pose before placing anything on that part.
- If dependents already exist, remove them first, fix the part, then re-place them.

## Budget
- **Calls ≈** setup (2–4 turns) + parts + about 15% for rejections + corrections + observe + memory write + submit.
- Examples:
  - 7 parts: 12–14 calls.
  - 19 parts: 28–32 calls.
  - 30–31 parts: 41–43 calls.
- Always reserve 1 `observe` and up to 3 `run_python`. Never skip verification to save calls.

## Verify before submit
1. `observe`. Check |observed − planned| per part: under 1 mm for small parts, under about 2 mm for wide plates.
2. Re-check the plan against the images.
   - For each part, compute its edges as observed center ± size/2.
   - Count cells to its support's edge in two views. Flag any mismatch of 5 mm or more.
   - Prioritize small off-center top parts, 1 cm and odd-extent parts, upper levels, non-flush parts, and twins.
3. Fix wrong parts and everything resting on them, removing dependents first.

## Memory
- Save only general procedural notes, never coordinates.
- Write memory after verification, just before submit.
- Record this: "read memory first; edge ± size/2; cell-count relative to the support edge; cross-check two views; one move_part per turn, even after a rejection; observe and verify before submit."
- Never record "snap to grid".