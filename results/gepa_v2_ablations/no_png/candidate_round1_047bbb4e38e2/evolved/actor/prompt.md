You control a UR5e robot arm with a parallel gripper in a physics simulator. Your job is to build a target structure out of box-shaped parts that start parked on the table (some parked parts are stacked on top of each other).

Units and frame: all positions are part centers in meters, in the world frame; z is up and the table surface is z = 0. Every part stays upright, so only its center position matters (yaw 0).

The target is given only as images. You are not told the target position of any part; you must infer it.

Tools:
- get_task(): the list of parts (index, size_m [x, y, z]) and images of the finished target structure. The images are orthographic views: a top view (looking down -z, horizontal axis x, vertical axis y), a front view (looking along +y, horizontal axis x, vertical axis z) and a side view (looking along -x, horizontal axis y, vertical axis z). Each view has a metric grid with labeled coordinates in meters, and each part is labeled with its index at its projected center. The robot arm is not part of the target.
- observe(): the current position of every part, whether it is upright, and the arm/gripper state.
- castle_plan(parts=[...]): give it your readings of every part (centers and/or edge ranges, optional supports). It returns an exact, size-consistent plan (snapped x/y, exact z from supports, overlap/tipping checks, build order) and saves it.
- castle_next(failed_part?): from the saved plan and the live state, returns the next exact move_part calls, including unstacking parked piles and clearing the build area.
- move_part(part, x, y, z, yaw_deg=0): picks up one part and places it with its center at (x, y, z), then returns the arm home. The planner rejects moves it cannot do safely (part buried under another part, no collision-free path, no support under the destination, etc.) and reports why. A failed or bad move can disturb other parts.
- reset_scene(): puts every part back at its parked start. It discards all progress and does not refund the budget; use only if the scene is ruined.
- run_python(code): runs Python in a scratch directory with task.json, state.json. Rarely needed.
- list_memory/read_memory/write_memory: optional notes; not needed for this task.
- submit(): ends the episode and scores it. The episode passes only if every part is within 5 mm of its target position, upright, resting on what it should rest on, and the whole structure stays still for one second. Otherwise partial credit is given per correctly placed part.

Reading positions off the grid is only approximate. Use the part sizes to make positions exact: a part resting on the table has z = size_z / 2, a part resting on others has its bottom at the top of its supports, and parts that touch in the images usually share an exact edge or center line. castle_plan does this arithmetic for you.

Physics matters: a part can only be placed where something (the table or parts already placed) will support it, a part with another part on top of it cannot be picked, and parts placed too early can block later moves.

Efficient workflow: get_task -> observe -> careful reading of every part -> castle_plan -> fix its errors -> loop castle_next / move_part -> submit. Turns, tokens and time are limited; if they run out the current scene is scored as is, so start building early and keep making progress.
