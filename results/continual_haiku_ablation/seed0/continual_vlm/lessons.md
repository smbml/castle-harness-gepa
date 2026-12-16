# Lessons for Robot Building Agent

## Verify Coordinate Extraction Immediately on Ground Level
- After extracting coordinates from target image, do NOT attempt multiple parts sequentially.
- Identify the ground-level parts (z ≈ 0.02 or size_z/2).
- Move ONE ground-level part to test coordinates; observe its position_error.
- **If position_error > 0.05m on first move: coordinates are globally wrong.** Stop, reset, re-extract grid scale and origin.
- **If position_error < 0.03m: coordinates are acceptable; proceed to other parts systematically.**
- Never proceed to stacked parts until ground level is verified.

## Planning_CPU_Budget Failures: Coordinate vs. Blocking
- **First move on a new part, planning_cpu_budget failure:**
  - If final_pose position_error > 0.05m: coordinates are wrong; recalibrate immediately.
  - If final_pose position_error < 0.03m: coordinates acceptable; part likely lightly blocked.
- **Second failure on same part:** part is blocked; move blocking parts first.
- **Stop after 2 failures on same part; move to different part.**
- **Stop after 3+ distinct parts show first-attempt failures with large position_error (>0.05m): coordinate extraction is wrong. Reset and re-analyze grid before proceeding further.**

## Coordinate Extraction: Systematic Measurement
- Measure grid square size in pixels from target image.
- Use part sizes to calibrate pixel-to-meter scale: measure 2-3 different-sized parts' widths in pixels and confirm scale consistency.
- Identify origin point clearly (usually bottom-left of visible structure).
- For each part: extract center position in grid squares, convert to meters.
- Extract only ground-level parts' coordinates initially; verify via move before extracting stacked parts.

## Build Order: Ground Level Verified, Then Stacked
- Move ground-level parts (z_center = size_z / 2) in sequence, verifying each placement.
- After ground level verified, extract stacked parts' coordinates.
- Identify stacking dependencies from grid images.
- For stacked parts: z_bottom = z_top_of_support + 0.001; z_center = z_bottom + size_z / 2.
- If a stacked part fails to place, verify its support part is at correct position.

## Budget: Verify Coordinates Early, Not Late
- First move should verify coordinate system; do not attempt full placement without verification.
- Large position_error on first move should trigger reset and re-extraction, not more attempts.
- Budget spent on coordinate verification saves budget vs. placing all parts incorrectly.

## Submission: Validation Checklist
- All parts must have position_error < 0.01m.
- All parts must pass pose_valid check.
- All parts upright (orientation_error_deg ≈ 0.0).
- All parts pass missing_support checks (stacked parts have support below).
