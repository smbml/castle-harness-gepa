# Castle GEPA v2 Evolution Report

- Mode: `no_png` — No-PNG LLM-in-the-loop (VLM-only vision; NO PNG mounts in evolved tools/orchestration, NO direct tool dispatch)
- Actor backend: `claude-sdk` (`claude-haiku-4-5`)
- Author model: `claude-opus-5-5` (Bubblewrap-jailed sandbox)
- Devices: `cuda:0` (native `ModelPool` + `ActivePathControl` GPU batching)
- Base revision: `340c40d2b42c`

## Scored Candidates (9-Task Suite)

| Revision | Passed | Mean Partial Score | Parts Correct | Actor Tokens (In/Out) | Mean Wall |
| --- | --- | --- | --- | --- | --- |
| `340c40d2b42c` (base) | **0/9** | **0.069** | 5/173 (2.9%) | 9385k / 265k | 1008.0s |
| `047bbb4e38e2` | **0/9** | **0.043** | 1/173 (0.6%) | 14941k / 446k | 1564.5s |
| `bdde53dfc661` | **0/9** | **0.134** | 10/173 (5.8%) | 5562k / 195k | 1059.8s |

## Round 1 (`047bbb4e38e2` — promoted)
- Parent: `340c40d2b42c` | Minibatch: `U0080, U0012, U0052`
- Minibatch score: `0.0113` → `0.0638`
- Hypothesis: The parent was the base prompt with nothing added, and it scored 0/9 (5 of 173 parts correct). Most rejected moves came back as `planning_cpu_budget` or `no_feasible_removal_or_grasp`. The ones I could trace had two causes: (a) trying to pick a parked part that had another part stacked on it (parked piles up to 4 deep are common, e.g. U0080 part 4 under part 2, U0149 part 2 under part 0, U0012 part 29 under 3 parts); (b) destinations taken from rough image readings, with z or support guessed wrong. I think the rest of the failures have the same causes, but I haven't confirmed that. The fix is to move the geometry out of the VLM's hands: the VLM only reads edges and centers from the drawings, and tools do the snapping, exact z from supports, overlap and tipping checks, build order, unstacking of parked piles and clearing of the build area, then hand back exact move_part arguments. An instruction-only guard stops identical failing moves from being resent.
- Changes: 1) tools/castle_plan (.py + .json): takes the VLM's readings per part (x/y/z centers and/or x_range/y_range/z_range edges, optional `on` list of supports). It averages edge-based and center-based estimates using the exact part sizes, snaps x,y to the 5 mm grid, and recomputes every z from the support stack (table = size_z/2). It flags parts whose read z disagrees with their supports, centers outside the support contact area (tipping), and pairwise 3D overlaps. It builds a supports-first order, lists parked parts sitting in target volumes, and saves the plan to /episode/castle_plan.json. `merge=true` lets the VLM correct a few parts at a time.
2) tools/castle_next (.py + .json): reads the saved plan and the live state.json and simulates up to 12 upcoming moves (default 6), returned as exact move_part arguments. It never picks a buried part: it finds the top of the pile and moves that part first, straight to its own target if that target is ready, otherwise to a free table spot outside the build area with 3 cm clearance. It parks parts occupying a target volume, only places parts whose supports are already within 4 mm of their targets, and reports progress, tipped parts and parked parts within 2 cm of the next destination. Parts rejected twice or more (reported via `failed_part` or recorded by the orchestration) drop to the back of the queue.
3) actor/orchestration.py (instruction-only): gives a workflow instruction on turn 1. It reads move_part results without assuming a fixed result format, records failures per part to /episode for castle_next, and after a rejection tells the actor to call castle_next(failed_part=...). It escalates when the same failing move is repeated or after 4 failures in a row, and nudges the actor if castle_plan hasn't been called by turn 6.
4) actor/prompt.md: the base prompt rewritten to describe the new tools, note that labels sit at each part's projected center and that parked parts can be stacked, drop the memory and run_python busywork, and stress partial credit (keep building; reset only if the build collapsed).
5) skills/castle_build.md: how to read the drawings (edges against tick labels, x from FRONT, y from SIDE, z from FRONT/SIDE, hidden-part labels, the 5 mm grid), how to call castle_plan, and the castle_next loop.

```text
evolved/actor/orchestration.py | 117 +++++++++++++++++++++
 evolved/actor/prompt.md        |  22 ++++
 evolved/skills/castle_build.md |  22 ++++
 evolved/tools/castle_next.json |   1 +
 evolved/tools/castle_next.py   | 199 +++++++++++++++++++++++++++++++++++
 evolved/tools/castle_plan.json |   1 +
 evolved/tools/castle_plan.py   | 228 +++++++++++++++++++++++++++++++++++++++++
 7 files changed, 590 insertions(+)
```

## Round 2 (`bdde53dfc661` — promoted)
- Parent: `047bbb4e38e2` | Minibatch: `U0149, U0052, U0012`
- Minibatch score: `0.0221` → `0.1885`
- Hypothesis: The parent got 1 of 173 parts correct, and its large tasks mostly ended on `budget_exhausted:total_tokens` with most parts never moved. I think the main cause is turn and token overhead, not physics. It used up to 10 `castle_plan` calls per task, `castle_next` calls that use a turn and return long JSON, long commentary, and repeated rejected moves; U0008 averaged about 61k input tokens per turn. A secondary cause is `castle_plan` errors with an empty message on the first call of almost every task, plausibly from a strict schema (`on:["table"]`, string-encoded `parts`). Partial credit also rewards upright parts that end up within 5 cm or 20 cm of their target. So the hypothesis is: if every turn after the plan is spent on exactly one correct move, many more parts get moved, and that raises partial credit even when the image reading is imprecise. Direct tool dispatch is disabled in this ablation, so the orchestrator delivers the move as an instruction instead.
- Changes: 1) orchestration.py (instruction-only): before every turn it reads `/episode/state.json` and the saved plan and runs a built-in copy of the build advisor. It then injects a short "NEXT: move_part(part=…, x=…, y=…, z=…)" line with progress, so the actor never spends a turn on `castle_next`. Other behaviour:
   - Tracks rejected moves per part and steers away from repeats: other ready parts come first, and a blocker that keeps failing gets a different parking spot.
   - Lists parts missing from the plan, says "submit now" when everything is at target or the build is stuck, and ignores "only one move_part per turn" rejections.
   - Keeps an overlay of successful commanded poses in case `state.json` is not refreshed between turns (it is applied only while `sim_steps` is unchanged).
2) Advisor (shared, identical code in `castle_next.py` and the orchestrator):
   - Unstacks parked piles from the top, and sends a blocker straight to its own target when it is ready.
   - Parking search tries four clearance levels and stays clear of each part's actual target footprint rather than the whole build bounding box.
   - Parts whose target overlaps an already-placed part are skipped instead of halting the advisor.
   - Fixed a progress-count bug (the count was taken after the simulated moves, not before).
   - Output is compact.
3) castle_plan rewrite:
   - Accepts loose input: `parts` as a JSON string or dict, `index`/`id` keys, `center` lists, string numbers, `on:"table"`.
   - Loose JSON schema, which should prevent the empty-message errors.
   - Pulls near-coincident edges and centres of different parts together before snapping to the 5 mm grid.
   - Repairs overlaps of up to 12.5 mm by nudging a part, and stacks parts whose footprints overlap by more than 5.5 mm instead of reporting OVERLAP.
   - Still computes exact z from the supports, checks tipping and orders supports first; output is a short summary string.
4) Shorter prompt and skill: precise reading guide (labels sit at part centres, rectangle size checks against `size_m`, grid interpolation, middle grid line is usually x=0.40 / y=0.00), one plan call, then follow NEXT with no commentary, no memory or `run_python`.

```text
evolved/actor/orchestration.py | 298 ++++++++++++++++++++++++++++++---
 evolved/actor/prompt.md        |  32 ++--
 evolved/skills/castle_build.md |  31 ++--
 evolved/tools/castle_next.json |   2 +-
 evolved/tools/castle_next.py   | 280 +++++++++++++++++--------------
 evolved/tools/castle_plan.json |   2 +-
 evolved/tools/castle_plan.py   | 362 +++++++++++++++++++++++++++--------------
 7 files changed, 703 insertions(+), 304 deletions(-)
```

## Held-Out Generalization (U0297, U0337, U0236, U0078, U0161)
- Base: **0/5** passed, mean score **0.096**, parts **3/53**
- Evolved (`bdde53dfc661`): **0/5** passed, mean score **0.047**, parts **1/53**
