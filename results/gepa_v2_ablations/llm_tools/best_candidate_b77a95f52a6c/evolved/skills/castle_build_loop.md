# Castle build loop (castle_next)

- `castle_next` is a deterministic vision+geometry solver: it OCRs the axis ticks and part labels in the three drawings, recovers each part's exact center (2.5 mm grid, z from exact support contacts), and plans moves against the live state.
- Its move list already handles parked stacks (top part moved first), parked parts inside the target footprint (moved to a free table spot), and bottom-up order (supports before the parts they carry).
- Execute moves verbatim: `move_part(part=P, x=X, y=Y, z=Z, yaw_deg=0)`.
- On any rejection (e.g. `planning_cpu_budget`, `no_feasible_removal_or_grasp`, guard failure): do NOT retry the same numbers yourself; call `castle_next` again. It records the failure, tries other parts first, re-parks a stubborn part, and re-plans.
- "why" texts starting with `clear` or `repark` are temporary parking moves; that is expected.
- Call `submit()` only when castle_next says so (all parts at target, or no further safe moves).
