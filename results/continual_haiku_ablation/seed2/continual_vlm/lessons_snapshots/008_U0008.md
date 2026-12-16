# Lessons for Robot Building Tasks

## Understanding Planner Errors

**`planning_cpu_budget`**: Part's target is geometrically unreachable
- Part is wedged, blocked, or surrounded; planner cannot find a valid grasp trajectory
- May be wedged into initial cluster, or trapped after partial clearing
- **Action**: Identify blocking neighbors; move them away first. If target still unreachable after clearing neighbors, **try a nearby alternative target (±0.02m shift)**. If two different targets both fail: reset.

**`no_feasible_removal_or_grasp`**: Part cannot be grasped at all
- Surrounded too tightly; no grasp point exists
- **Action**: Move all adjacent parts away from part's center. Retry immediately.

**Two consecutive failures on same part → reset.** Each failure after first wastes budget on an impasse.

---

## Phase 0: Topology & Wedge Analysis (5–8 calls, MANDATORY)

Do NOT move any part during this phase.

1. **Extract target structure**:
   - TOP view: floor parts' x, y grid positions
   - FRONT/SIDE views: vertical stacking layers and dependency order
   - Build explicit dependency graph

2. **Identify wedged clusters**:
   - Clusters: multiple parts at nearly identical x, y (within 0.02m)
   - Rank by part size; smaller parts free more easily
   - Note which clusters block which targets

3. **Checkpoint at call 6**: Confirm target layout and cluster list. **Do not proceed to Phase 1 until certain.**

---

## Phase 1: Interleaved Clearing & Placement (5–10 calls)

**Move wedged parts toward their final target positions, not to neutral zones.**

For each wedged cluster (smallest parts first):
1. Attempt direct move to that part's target position (x, y, z = size_z/2 for base layer)
2. If `planning_cpu_budget`: move blocking neighbors first, then retry
3. If `planning_cpu_budget` again on same part: shift target ±0.02m; try once more
4. If still blocked: **reset immediately** (deep wedging)

Avoid temp clearing zones—they create second-order placement problems.

---

## Phase 2: Base Layer Verification (1–2 calls)

Checkpoint: observe. All floor parts should be at correct x, y; z = size_z/2.
- If >2 parts wrong, reset before stacking
- Do not proceed to Phase 3 until base is confirmed correct

---

## Phase 3: Stacking Layers (8–15 calls)

Build in strict dependency order: z = z_top_of_support + (this_part_size_z / 2).

- Verify support part is correctly positioned before placing dependent part
- Each part ≤2 placement attempts; two consecutive failures on same part → reset

---

## Phase 4: Validation (1–2 calls)

Observe final scene and submit.

---

## Key Discipline

- **Phase 0 is mandatory**: Wedged clusters are the primary budget sink; identify them fully before moving
- **Target positions are fixed**: Extract from images carefully. Use the grid system consistently
- **Large parts (>0.08m) in wedges are expensive**: If one shows ≥2 planning_cpu_budget failures, reset
- **Interleave, don't batch**: Move parts toward final target immediately; avoid temp zones
- **Reset threshold**: Any part needing >2 moves, or any cluster with >2 consecutive failures, triggers immediate reset
