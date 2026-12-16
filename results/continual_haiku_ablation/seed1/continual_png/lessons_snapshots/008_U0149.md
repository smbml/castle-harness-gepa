# Lessons for Robot Building Agent

## 1. **Extract Fresh Coordinates from Task Images**

Do NOT reuse coordinates from previous tasks—each task has a new target structure.

**Coordinate Extraction Process:**
- **FRONT view** (x-z plane): read part x-positions (horizontal) and z-positions (height)
- **SIDE view** (y-z plane): read part y-positions (depth) and z-positions
- **TOP view**: identify x,y positions; overlapping rectangles = stacked parts at different z
- Snap all coordinates to 0.01m grid
- Cross-verify: if a 0.22m-wide part is centered at x=0.4, it spans [0.29, 0.51]—confirm this appears consistent in FRONT and TOP views

**Before Any Moves:**
Test extract 1–2 small parts and place them. Verify they match target visually in all three views. If placement is significantly wrong (error >0.025m), stop and re-extract coordinates from images.

## 2. **Build Complete Support Dependency Graph Before Moving**

Identify ALL stacking layers and dependencies:
1. Count vertical overlaps in FRONT/SIDE views—each overlap = stacked parts
2. Use TOP view to map which parts occupy same (x,y), different z
3. **For every part:** determine what must be under it at target position
   - Narrow parts (e.g., 0.02m wide) may stack on wide parts (0.22m) → wide part is base
   - If a part expects support, that support part must reach TARGET position first
4. Build complete DAG: no part moves to target until all its support parts are at target

**Key Rule:** If part A expects part B underneath (validation error `missing_support_A_B`), B must already be at correct target position—moving A before B fails validation and wastes budget.

## 3. **Early Validation After Test Placements**

After successfully placing 1–2 parts:
- Call observe() and visually check against all three target views
- Verify part looks globally correct (not just hitting coordinates)
- If any part is significantly misplaced (error >0.025m or visually wrong): reset scene and re-extract coordinates
- If placement succeeds but target is unreachable on retry, **coordinate extraction was wrong**—do not persist; reset and re-read

## 4. **Diagnosis: Failure Modes**

| Failure | Likely Cause | Action |
|---------|--------------|--------|
| `planning_cpu_budget` once | Coordinate unreachable; try intermediate position | Retry once with simpler path |
| `planning_cpu_budget` 2+ times, same part | Coordinate extraction wrong | Reset, re-extract from images |
| `no_feasible_removal_or_grasp` first attempt | Part blocked or support dependency wrong | Check build order; verify support parts at target |
| `no_feasible_removal_or_grasp` 2+ times, same part | Build order violated or coordinate wrong | Reset, re-analyze dependency graph |
| Validation fails: `missing_support_X_Y` | Part X placed before its support part Y | Build order wrong; reset and retry with correct order |

## 5. **Budget Discipline (44 tool calls / 7 parts ≈ 6 calls per part)**

Each part typically needs 1–2 moves; failures waste budget with zero progress:
- 2 failed attempts on same part → reset and re-analyze (don't persist)
- 3+ different parts failing → reset entire scene and re-read coordinates
- Resets cost ~1–2 steps; use them early if initial strategy fails

## 6. **Final Verification Before Submit**

For 4–5 parts spanning different heights and locations:
- Verify position error <0.025m AND part matches target visually in all three views
- If ANY part fails either check: do not submit
