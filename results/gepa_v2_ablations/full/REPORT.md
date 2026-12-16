# Castle GEPA v2 Evolution Report

- Mode: `full` — Full GEPA (tools + orchestration, PNG access allowed)
- Actor backend: `claude-sdk` (`claude-haiku-4-5`)
- Author model: `claude-opus-5-5` (Bubblewrap-jailed sandbox)
- Devices: `cuda:1` (native `ModelPool` + `ActivePathControl` GPU batching)
- Base revision: `d8d1ed866f17`

## Scored Candidates (9-Task Suite)

| Revision | Passed | Mean Partial Score | Parts Correct | Actor Tokens (In/Out) | Mean Wall |
| --- | --- | --- | --- | --- | --- |
| `d8d1ed866f17` (base) | **0/9** | **0.069** | 5/173 (2.9%) | 9385k / 265k | 1008.0s |
| `d4d6696ce65b` | **7/9** | **0.845** | 140/173 (80.9%) | 0k / 0k | 1257.7s |
| `1d563584ff9a` | **6/9** | **0.895** | 162/173 (93.6%) | 0k / 0k | 1583.7s |

## Round 1 (`none` — invalid)
- Parent: `d8d1ed866f17` | Minibatch: `U0080, U0012, U0052`
- Minibatch score: `None` → `None`
- Hypothesis: Recovered from error_max_turns/tool_use
- Changes: 

## Round 2 (`d4d6696ce65b` — promoted)
- Parent: `d8d1ed866f17` | Minibatch: `U0149, U0052, U0012`
- Minibatch score: `0.0163` → `0.7175`
- Hypothesis: Recovered from error_max_turns/tool_use
- Changes: 

```text
evolved/actor/orchestration.py | 295 +++++++++++++++++++++++
 evolved/tools/castle_plan.json |   1 +
 evolved/tools/castle_plan.py   | 527 +++++++++++++++++++++++++++++++++++++++++
 3 files changed, 823 insertions(+)
```

## Round 3 (`1d563584ff9a` — promoted)
- Parent: `d4d6696ce65b` | Minibatch: `U0008, U0052, U0002`
- Minibatch score: `0.5347` → `0.8845`
- Hypothesis: The two remaining failures come from (1) planning: a part hidden in every drawing (U0052 part 3) was placed where it matches the images but leaves another part (6) resting on one support with its centre past the edge, so it tipped when released and the run cascaded; and (2) execution: a 'move aside' (staging) spot at y=-0.26, outside the area where parts were parked, likely made a tiny part fall off the world (U0002 part 17, ~93 km error), after which every move was refused with recovery_state_not_safe. Fixing the plan with a stability check and repair, and avoiding or constraining staging, should turn both into passes without changing the 7 tasks that already pass.
- Changes: castle_plan.py: added unstable_parts() (part centre must lie inside the bounding box of its contact patches; flags floating parts), stability_repair() (moves parts whose position the drawings don't determine into gaps under unstable parts, optionally letting a same-size hidden part fill the vacated spot; kept only if image mismatch does not grow, there is no 3D overlap and fewer parts are unstable), and center_ties() (for hidden horizontal coordinates where several values match the drawings equally, picks the value shared by at least two other parts' observed coordinates). The output reports unstable/repaired/ties. orchestration.py: records the initial parked positions; staging spots are limited to the bounding box of those positions (old search as fallback); staging is deferred while another ready part can be placed directly, as long as its footprint (plus a 2 cm margin) doesn't cover a lower target that is still pending; submits after 4 consecutive recovery_state_not_safe rejections. Everything else is unchanged from parent d4d6696ce65b.

```text
evolved/actor/orchestration.py | 121 ++++++++++++++++++++++---------
 evolved/tools/castle_plan.py   | 158 ++++++++++++++++++++++++++++++++++++++++-
 2 files changed, 245 insertions(+), 34 deletions(-)
```

## Held-Out Generalization (U0297, U0337, U0236, U0078, U0396, U0161, U0094, U0256, U0290, U0158)
- Base: **0/10** passed, mean score **0.057**, parts **3/143**
- Evolved (`1d563584ff9a`): **9/10** passed, mean score **0.970**, parts **141/143**
