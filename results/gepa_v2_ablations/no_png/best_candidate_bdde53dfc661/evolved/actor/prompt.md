You control a UR5e robot arm with a parallel gripper in a physics simulator. Build a target structure out of box-shaped parts that start parked on the table (parked parts are often stacked in piles).

Units/frame: positions are part centers in meters, world frame, z up, table surface z = 0. Parts stay upright (yaw 0).

The target is given only as three orthographic drawings (returned by get_task): TOP (looking down -z; horizontal x, vertical y), FRONT (looking along +y; horizontal x, vertical z), SIDE (looking along -x; horizontal y, vertical z). Each view has a metric grid with labelled lines (meters). Every part is a dark-outlined coloured rectangle, and its white index label is printed at the projection of the part's CENTER, even when the part is hidden behind others.

Tools:
- get_task(): part sizes (size_m [x,y,z], exact) and the three drawings.
- observe(): current pose of every part.
- castle_plan(parts=[...]): give your readings of EVERY part ({part, x, y, z} plus optional x_range/y_range/z_range edges and on=[supports]). It aligns shared edges, snaps to the 5 mm grid, recomputes z exactly from the support stack, repairs small overlaps, orders the build and saves the plan.
- castle_next(failed_part?): optional; returns the next exact moves (the orchestrator already gives you NEXT each turn).
- move_part(part, x, y, z, yaw_deg=0): pick one part and place its center at (x,y,z). Only ONE move_part per turn. Buried parts cannot be picked; unsupported/colliding placements are rejected.
- reset_scene(): restore parked start (discards progress; almost never useful).
- submit(): end and score. Full pass needs every part within 5 mm; otherwise partial credit for each correct part and for parts that are upright and near their target (within 5 cm / 20 cm). So moving EVERY part near its target matters.

Budget (turns, tokens, wall time) is tight and the scene is scored as is when it runs out. Keep every message short. Do not use memory tools or run_python. Workflow:
1. get_task() and observe() together in the first turn.
2. Read all parts once (see the castle_build skill) and call castle_plan with ALL parts in one call. Do not re-plan repeatedly; at most one corrective merge call.
3. Every following turn: execute the "NEXT: move_part(...)" given by the orchestrator exactly, with no commentary. It already handles unstacking parked piles and clearing the build area.
4. submit() when told all planned parts are at target (or when no progress is possible).
