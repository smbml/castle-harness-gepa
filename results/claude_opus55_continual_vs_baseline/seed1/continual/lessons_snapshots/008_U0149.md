# Lessons: box-structure assembly from target images

## Tool mechanics
- **Send exactly one `move_part` per message.** Only the first runs; the rest are rejected but still cost calls.
- **`run_python` needs `{"code": "..."}`.** An empty call returns `KeyError: 'code'`.
- Moves take about 30–80 s for small parts and up to about 2.5 min for long beams or large plates.
- `move_part` reports error against *your* commanded target. A tiny error confirms execution, not correctness.
- **Startup order:** `list_memory`, `read_memory`, `get_task`, `observe`, then plan. Sizes from `observe` are authoritative.

## Parked stacks
- In `observe`, find parked parts that are stacked: overlapping x/y footprints at different z.
- Plan to move the top part of each such stack before the part beneath it.
- Never move a part to a temporary staging spot. Move the top part straight to its final target, then the freed part.
- A `planning_cpu_budget` rejection on a part that is lying under another part means it is buried. Move the covering part first.

## Deriving exact targets
- **z:** top of the supporting surface plus half the part's height. Chain upward from the floor (floor top = 0). A part on two supports rests on the higher top.
- **x/y:** edges are center ± size/2. A flush neighbor's center is that edge ± its own half-size.
  - Decide per axis whether a part is center- or edge-aligned to its support.
  - Parts flush to one edge are often offset 5 mm from the stack center.
- Structures sit on a 5 mm lattice. A coordinate that breaks its siblings' pattern is suspect.
- Mirror pairs must be numerically symmetric about the structure center.
- Check every ambiguous part in the top, front and side views.
- **Diagnosing misses:** off by half a part size means edge/center confusion. Off by one 5 mm unit means a wrong reference edge.

## Planning depth
- **Simple builds** (up to about 8 parts, one stack or one symmetry axis): derive targets mentally, then move.
- **Otherwise:** build a placement table in `run_python`.
  - Record part → x, y, z, plus which edge or center each coordinate aligns to.
  - Save it with the build order to `plan.json`.
  - After any patch, print the full ordered table once.

## Small parts (usual failure point)
Before moving each small cube, filler or off-center block:
1. Measure its image position as a fraction along a known large part.
2. Convert that fraction to world coordinates.
3. Compare with the plan. Resolve any gap of 5 mm or more.

Also confirm that every stacked part's footprint lies on its support.

## Build order
1. Base plate and floor posts.
2. Low beams and plates.
3. Each tower bottom to top: posts, then the beam or plate on them, then the next level.
4. Small top details last, lowest first.

Within a layer, place mirror siblings consecutively. Place parts that don't block grasp access first. This has worked for up to 31 parts.

## Planner rejections
- `planning_cpu_budget` with `sim_steps: 0` means the part did not move. The cause is ordering or transient, not a bad target.
- First check whether the part is buried in a parked stack.
- Otherwise place one or two other parts first, then retry. This has always worked.
- Expect about 2 rejections per 30 parts.
- Never change a correct target just to get past the planner.

## Verify before submit
- **Simple builds:** if every move reported under 0.2 mm error and `upright: true`, skip the final `observe`. This has passed every time.
- **Complex builds:**
  1. Run `observe` and diff against `plan.json`. Print each part's max per-axis error in mm and its upright flag.
  2. Expect under 0.6 mm. Large or thin top plates may land up to about 1.5 mm off and still pass.
  3. An error of 5 mm or more means a failed or disturbed move. Re-move that part.
- The diff cannot catch wrong targets; only the pre-move audit can.
- Update memory, then submit. Submitting is final.

## Budget
- Plan for 1 move per part, plus retries, plus overhead.
  - Simple builds: about 6 overhead calls.
  - Complex builds: about 9–11 overhead calls.
- Past results:
  - 7 parts: 13, 13 and 14 calls (the 14 included one rejected move).
  - 19 parts: 28 calls.
  - 31 parts: 44 calls.
- Spend calls on derivation and audit, never on trial, staging or batched moves.