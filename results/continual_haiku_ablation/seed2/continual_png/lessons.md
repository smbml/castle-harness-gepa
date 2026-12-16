# Lessons for Structure-Building Tasks

## Image Extraction & Verification (CRITICAL FOUNDATION)
- **Always extract fresh for each task** – never reuse positions from memory, even if the structure looks similar. Each task has different part arrangement.
- **Coordinate system**: Three orthographic views map to world coordinates:
  - TOP view: (x, y) coordinates  
  - FRONT view: (x, z) coordinates
  - SIDE view: (y, z) coordinates
- **Extraction procedure**:
  1. Load target images and task.json (part sizes)
  2. Find colored regions (not white/gray background) via color thresholding
  3. Use connected components to separate individual parts
  4. Convert pixel centers to world coordinates using visible grid/axes
  5. Cross-reference all three views to find consistent 3D positions

- **Z-coordinate critical step**: For a part with size_z=H sitting at height Z, the extracted center pixel typically represents z_center = Z + H/2. When converting to place_height, subtract H/2 to get the actual placement z-coordinate.

- **Grid calibration validation** (ESSENTIAL):
  - After computing pixel-to-meter mapping, verify by sampling 2-3 known grid intersections
  - Check that converted distances between parts roughly match part sizes
  - If mismatch found, recalibrate scale factors before ANY moves

- **Mandatory overlay verification**:
  1. Render extracted positions as circles/crosses overlaid on each target image
  2. Confirm each colored region has exactly one extracted position centered on it
  3. Check no two parts occupy the same (x, y, z) location
  4. If regions don't align, re-extract with corrected scale factors
  5. **DO NOT MOVE ANY PART until overlay verification passes**

## Build Order & Layer Strategy
- **Identify base layer immediately**: Sort all parts by z-height. Base layer = lowest z-values. Identify all upper layers and their z-dependencies.
- **Determine dependency chain**: For upper layers, verify which base parts must be in place first to provide support.
- **Plan part order before moving**: If part A depends on part B, B must be placed first. Write down the full sequence.

## Workspace Management (Critical for Planner Success)
- **Spawn location access**: Parts start at y ≈ -0.19m. Placing many parts at y ≈ 0.009m can block robot arm access to spawn.
- **Pre-clear spawn if needed**: If base layer parts are at y ≠ spawn_y, check that parts still at spawn can be grasped. If not, move them to a temporary safe location first.
- **Avoid tight y-corridors**: If multiple parts cluster at a single y-value, the planner will timeout. Spread work across different y-levels when possible.

## Planner Errors & Recovery
- **planning_cpu_budget**: Planner timed out. Workspace is cluttered or path is blocked. Check if spawn location is accessible. Move blocking parts away first.
- **no_feasible_removal_or_grasp**: Part is blocked by surrounding clutter. Move other parts (especially those at spawn) away before retrying.
- **no_destination_support**: Target location has no surface below it. Verify: (1) base layer is complete at this x,y, (2) extracted position is correct against images.
- **Retry policy**: If a move fails twice with same error, do NOT retry the same move. Resolve the underlying issue (clear workspace/verify extraction) first.

## Verification Before Submit
- Run observe() and verify:
  - Base layer: position_error < 0.01m
  - Upper layers: position_error < 0.05m  
  - All parts upright (orientation_error < 1°)
- Check no "missing_support" errors remain – if any exist, extraction was wrong
- If >10% of parts have errors > 0.1m: **do NOT submit**. Re-extract and retry the full sequence.

## Budget Awareness
- Extraction verification (overlay check) prevents wasted moves. Do it once, correctly.
- Reset_scene() re-randomizes parts; use only if truly stuck (not for extraction retry).
- If >20 failed moves without progress, extraction is likely wrong – re-extract rather than continue.
