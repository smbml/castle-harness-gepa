## Castle build skill (use the castle_plan / castle_next tools)

### 1. Read the drawings precisely (most important step)
- Three orthographic views, each with its own scale: TOP = x (right) / y (up); FRONT = x (right) / z (up); SIDE = y (right) / z (up). Grid lines are labelled in meters (usually every 0.05). Always read coordinates against the tick labels of THAT view.
- Every part is drawn as a dark-outlined rectangle. Its white index label is drawn at the projection of the part's CENTER, even if the part itself is hidden behind/below other parts (so a label inside another part's rectangle often marks a hidden part). When labels of several parts coincide they are printed side by side (e.g. "56"), so the label is then only approximate.
- Part sizes from get_task are exact (multiples of 0.01 m). Target edges and centers lie on a 5 mm grid. Identify each rectangle by its label AND its size, then read its EDGES (left/right, bottom/top) - edges are much more accurate than eyeballed centers. One edge + the known size fixes the center.
- Get x from the FRONT view, y from the SIDE view, z from FRONT or SIDE (bottom edge = z - size_z/2), and use the TOP view to confirm x/y (only topmost parts are visible there).
- Stacking: z of a part = (top of the part(s) it rests on) + size_z/2. Table parts have z = size_z/2. Parts drawn touching usually share an exact edge or center line.

### 2. Plan with castle_plan (one call with ALL parts)
castle_plan(parts=[{"part":0,"x_range":[0.36,0.38],"y_range":[-0.01,0.02],"z_range":[0,0.03]}, {"part":2,"x":0.40,"y":0.005,"z":0.035,"on":[0,1]}, ...])
- Give ranges (edges) when you can see them; centers otherwise. Add "on" only when you are sure what a part rests on.
- It snaps x,y to the 5 mm grid, recomputes z exactly from the support stack, reports OVERLAP errors, tipping risks and z-mismatch warnings, and stores the supports-first build order. Resolve every error by re-checking the drawings and calling castle_plan(parts=[corrected parts], merge=true). Do not build from a plan with OVERLAP errors.

### 3. Build with castle_next
- castle_next() returns next_moves = exact move_part calls (in order) computed from the live state: it first removes parked parts stacked on top of a part you need (parked piles are common: a part with something resting on it can NOT be picked), parks parts that sit in the build area, then places parts whose supports are already correct.
- Execute those moves one after another with exactly the given arguments. After a rejection, call castle_next(failed_part=k) and follow the new advice instead of repeating the same move. Never re-send an identical rejected move more than once.
- If a placed part drifted or something toppled, castle_next will re-place it (it compares the live state with the plan).

### 4. Scoring and endgame
- Score is partial: every part within 5 mm of its target counts, so keep building the remaining ready parts even if one part is impossible. reset_scene() discards all progress - use it only if the build collapsed badly.
- Do not waste turns on memory, run_python or repeated observe(). Submit when castle_next reports all planned parts at target, or when no further progress is possible.
