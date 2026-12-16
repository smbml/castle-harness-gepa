# Castle build loop (castle_next)

- `castle_next` is a deterministic vision+geometry solver: it OCRs the axis ticks and part labels in the three drawings, recovers each part's exact center (snapped to the 2.5 mm grid, z from exact support contacts), and plans moves against the live state.
- Its move list already handles: parked stacks (top part moved first), parked parts sitting inside the target footprint (parked to a free table spot), bottom-up order (supports placed before the parts they carry).
- Execute moves verbatim: `move_part(part=P, x=X, y=Y, z=Z, yaw_deg=0)`.
- On any rejection (e.g. `planning_cpu_budget`, `no_feasible_removal_or_grasp`, guard failure): do NOT retry the same numbers yourself, call `castle_next` — it records the failure, avoids that part/spot for a while and re-plans.
- "why" texts starting with `unstack`/`clear` are temporary parking moves; that is expected.
- Finish with `submit()` only when castle_next says so (or when it says no further safe moves).
