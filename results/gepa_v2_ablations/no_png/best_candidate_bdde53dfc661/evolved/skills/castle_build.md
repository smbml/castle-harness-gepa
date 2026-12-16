## castle_build: reading the drawings fast and accurately

Scale: each view has its own scale (same px/m on both axes of that view). Grid lines are every 0.05 m (sometimes 0.10) with labels on the left (vertical axis) and bottom (horizontal axis). The vertical grid line through the middle of FRONT/TOP is usually x = 0.40 and the middle of SIDE is y = 0.00 - check the labels. Measure a coordinate by locating it between the two neighbouring labelled lines and interpolating; 5 mm = 1/10 of a 0.05 gap.

Per part (use the index labels; a label sits at the part's CENTER projection):
- x: FRONT view label (or the rectangle's left/right edges). Cross-check with TOP.
- y: SIDE view label (or edges). Cross-check with TOP.
- z: FRONT or SIDE label height; the bottom edge of the rectangle = z - size_z/2. Table parts have bottom 0.
- Check the rectangle size against size_m: FRONT width = size_x, height = size_z; SIDE width = size_y; TOP = size_x by size_y. If it doesn't match, you are looking at a different part.
- Exact values: sizes are multiples of 0.01, target edges/centers lie on a 5 mm grid. Parts that touch share edges; parts drawn centered on each other share a center line. Prefer consistent numbers (e.g. if a beam spans from the left edge of one post to the right edge of another, its x_range is exactly those edges).
- Several labels printed side by side (e.g. "56") mean coincident centers; the parts share that x (or y).

castle_plan call format (compact, one call, ALL parts):
castle_plan(parts=[{"part":0,"x":0.30,"y":0.0,"z":0.015},{"part":2,"x":0.40,"y":0.0,"z":0.035,"x_range":[0.29,0.51],"on":[0,1]}, ...])
Give "on" only when obviously true. z only needs to be roughly right: the tool computes exact z from the supports it finds under the part's footprint. Fix only real OVERLAP errors (one merge call), then build.

Building: follow the orchestrator's NEXT move each turn (one move_part per turn). After a rejection it automatically proposes an alternative; never resend an identical rejected move more than once. If parts toppled, the NEXT advice re-places them. Partial credit counts, so keep placing parts until done, then submit().
