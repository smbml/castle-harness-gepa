# Castle GEPA v2 Evolution Report

- Mode: `llm_tools` — LLM-in-the-loop (evolved tools/skills/instructions, PNG access allowed; NO direct tool dispatch in orchestration)
- Actor backend: `claude-sdk` (`claude-haiku-4-5`)
- Author model: `claude-opus-5-5` (Bubblewrap-jailed sandbox)
- Devices: `cuda:3` (native `ModelPool` + `ActivePathControl` GPU batching)
- Base revision: `340c40d2b42c`

## Scored Candidates (9-Task Suite)

| Revision | Passed | Mean Partial Score | Parts Correct | Actor Tokens (In/Out) | Mean Wall |
| --- | --- | --- | --- | --- | --- |
| `340c40d2b42c` (base) | **0/9** | **0.069** | 5/173 (2.9%) | 9385k / 265k | 1008.0s |
| `93dbebfb9ff1` | **7/9** | **0.829** | 154/173 (89.0%) | 4958k / 56k | 1370.9s |
| `b77a95f52a6c` | **7/9** | **0.904** | 157/173 (90.8%) | 4848k / 63k | 1412.9s |

## Round 1 (`93dbebfb9ff1` — promoted)
- Parent: `340c40d2b42c` | Minibatch: `U0080, U0012, U0052`
- Minibatch score: `0.0113` → `0.6667`
- Hypothesis: The parent (empty candidate, base prompt) failed because haiku misread target poses from the drawings (10-250 mm errors) and repeatedly tried to pick parked parts buried under other parked parts, producing planning_cpu_budget/no_feasible rejections. A deterministic in-sandbox vision+geometry solver that reconstructs exact targets from the drawings (tick OCR calibration + part-label OCR + hidden-part constrained search + support-exact z) combined with a state-aware planner that emits batches of safe move_part calls (unstack parked parts, clear the footprint, build bottom-up, retry with a different order after failures) lets the LLM act as a thin executor and should raise parts_correct sharply.
- Changes: New candidate (parent had none):
- tools/castle_next.py + .json: (1) Per-view calibration: finds grid lines, OCRs tick labels using embedded 8x7 digit templates (splits merged glyphs and reads '-' and '.'), robust linear fit pixel->meters. (2) Part-label OCR of the white index boxes, including partly covered boxes with strict width/digit checks. Label center = projected part center, giving x/y/z estimates, median across views, snapped to 2.5 mm. (3) Parts with missing coordinates: constrained search where the label must fall under other label boxes in views where it is unseen, no 3D overlap, z only on table or on top of placed parts, scored by rectangle-edge darkness + palette color (index%7) + a bonus for supporting an otherwise floating part. (4) settle_z sets each z exactly to the support top, without dropping parts whose labels are far from any support. (5) Planner on live state.json: done = within 4 mm. Ready parts are those whose target supports are done, ordered bottom-up with failures deprioritized. Unstacks parked parts on top (places them at target if ready, otherwise parks them on a free table spot outside the structure bbox). Clears parts that block a target volume. Returns up to 5 moves per call, forward-simulated. Remembers the batch in /episode and counts failures and bad parking spots. Says submit when finished or stuck. Targets cached in /episode. mode='targets' lists all targets.
- actor/prompt.md: concise replacement prompt defining the castle_next -> move_part loop -> submit.
- skills/castle_build_loop.md: short loop/recovery rules.
- actor/orchestration.py: instruction-only nudges (start: call castle_next; after a rejected move: call castle_next; on finish: submit).

```text
evolved/actor/orchestration.py      |  28 ++
 evolved/actor/prompt.md             |  20 ++
 evolved/skills/castle_build_loop.md |   8 +
 evolved/tools/castle_next.json      |   1 +
 evolved/tools/castle_next.py        | 558 ++++++++++++++++++++++++++++++++++++
 5 files changed, 615 insertions(+)
```

## Round 2 (`b77a95f52a6c` — promoted)
- Parent: `340c40d2b42c` | Minibatch: `U0149, U0052, U0012`
- Minibatch score: `0.0163` → `0.8918`
- Hypothesis: The parent is an empty candidate, so a small LLM actor has to read the drawings itself and keeps mis-placing parts or picking buried ones. Round 1's tool-based approach scored 1.0 on 7 of 9 tasks, but its diff was cut off partway through the tool code. Rebuilding it should recover most of that score: a deterministic vision+geometry solver, plus a planner that tracks the live state and remembers failures. The LLM then only copies the next safe move_part calls. A few small recovery additions should also help: re-parking a part after repeated failures, stopping attempts on a part after 6 failures, and avoiding parking spots that already failed.
- Changes: - **candidate/tools/castle_next.py + .json (rebuilt, ~25 KB):**
  - Kept Round 1's perception code: reads axis tick numbers to calibrate pixels to meters, reads part labels, handles stacked or hidden labels, places hidden parts by searching for the best fit, and snaps z to exact support contacts.
  - Wrote the missing end of the target solver: a search box from the drawn-content extents, hidden parts placed lowest-first, and a final support pass.
  - New planner: a part is placed only after its supports are at target; parts on top of a part are moved first; non-done parts inside a target box are cleared (placed directly if ready, otherwise parked); parking spots stay ≥4.5 cm from every target footprint and ≥3 cm from other parts, within reach.
  - Failure memory in /episode/castle_mem.json: the first move of the last batch that didn't land counts as a failure; failing parts are tried after others, re-parked after 2 failures, and dropped after 6; failed parking spots are avoided.
  - Targets are cached per episode. Each call returns at most 5 moves.
- **actor/prompt.md, skills/castle_build_loop.md:** tight call-castle_next / execute / repeat / submit loop.
- **actor/orchestration.py:** instruction-only nudges (start the loop, re-plan after a rejection, submit when told).

```text
evolved/actor/orchestration.py      |  28 ++
 evolved/actor/prompt.md             |  20 ++
 evolved/skills/castle_build_loop.md |   8 +
 evolved/tools/castle_next.json      |   1 +
 evolved/tools/castle_next.py        | 622 ++++++++++++++++++++++++++++++++++++
 5 files changed, 679 insertions(+)
```

## Held-Out Generalization (U0297, U0337, U0236, U0078, U0161)
- Base: **0/5** passed, mean score **0.096**, parts **3/53**
- Evolved (`b77a95f52a6c`): **5/5** passed, mean score **1.000**, parts **53/53**
