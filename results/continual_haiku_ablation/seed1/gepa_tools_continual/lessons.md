# Lessons

**Primary Loop**: Use `castle_next({})` to generate move batches. Execute all moves in exact order and specified coordinates. After batch completes, call `castle_next()` again. Repeat until `castle_next()` returns `"All parts at target. Call submit() now."`, then call `submit()` immediately. This is the only execution pattern. Do not call `observe()` before the first `castle_next()`—unnecessary overhead.

**Exact Coordinate Execution**:
- Execute each move exactly as proposed: no coordinate modifications, no reordering.
- castle_next pre-computes collision-free paths and snaps coordinates precisely to part geometry.
- Use coordinates directly; they are architecturally sound and do not require adjustment.
- Typical batch sizes: 3–5 parts early, 1–2 parts near completion.
- Successful placement: position errors <0.001m, orientation errors <1°.

**Progress Verification**:
- After each `castle_next()` call, check `"progress": "X/N parts at target"` or the completion message.
- Healthy progress is monotonic: 3–5 parts added per cycle mid-task, 1–2 late.
- Completion is signaled by `"All parts at target. Call submit() now."`—submit immediately.
- Stalled progress (same X for two consecutive `castle_next()` calls) suggests structural blocking.

**Rejection & Stuck-Loop Recovery**:

*Single rejection*: Call `castle_next()` immediately—it will replan.

*Stuck-loop confirmation* requires all four conditions:
1. `castle_next()` proposes part P at coordinates (x, y, z).
2. `move_part()` rejects.
3. Next `castle_next()` call proposes the **same part at identical coordinates**.
4. Next `move_part()` rejects again.
→ Only then call `reset_scene()`.

Identical coordinates across two rejections = structural unplanability.

**Reset Procedure**:
- `reset_scene()` returns to 0/N and rebuilds.
- After reset, monitor token budget carefully.
- Confirm stuck loops early to avoid token wastage.

**Efficiency & Completion**:
- Each cycle costs ~1.5k–2k tokens and places 3–5 parts.
- Typical completion: `ceil(parts / 4) + 1` cycles.
- All moves should execute with `"ok": true` and errors within spec.
- Submit immediately when `castle_next()` signals completion.
