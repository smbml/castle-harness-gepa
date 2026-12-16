# Lessons for Robot Building Agent

## Mandatory Validation Before Build
- **NEVER attempt to place all 30 parts without first validating extraction accuracy**
- Mandatory procedure:
  1. Extract target position for ONE base-layer grasppable part
  2. Attempt ONE move_part() with that position
  3. Check error from final_pose: if position_error_m > 0.05m → extraction is WRONG
  4. If validation fails: reset and use different extraction approach (do NOT proceed with current positions)
- Skipping validation is why this task got 0/30 correct

## Planner Rejection = Extraction Failure
- `planning_cpu_budget` on FIRST move → workspace is not congested; extraction positions are incompatible with environment
- Action: **immediately reset and re-extract using different method**
- Getting this rejection twice in a row (before reset) confirms extraction strategy is wrong
- Never attempt second move with same extraction if first gets planning_cpu_budget

## Pixel-to-Meter Calibration (When No task.json Metadata)
- task.json may contain only part sizes, not target positions; check first
- If no target positions, manual calibration is required:
  1. Find a reference object with known size (e.g., part 0 is 0.02×0.02×0.04m)
  2. Measure its dimensions in pixels across all three views
  3. Compute scale factor: pixels_per_meter = part_pixels / part_meters
  4. Scale must be consistent across all views OR extraction is wrong
  5. Only after successful calibration, extract other part coordinates
- Visual grid reading without calibration WILL produce 0.1-0.4m errors (as seen here)

## Z-Height for Resting Parts
- Part resting on table: center_z = part_height / 2
- Example: 0.01m tall part → z = 0.005m; 0.04m tall part → z = 0.02m
- Verify all base-layer z-values match computed heights before attempting moves

## Missing_Support at Submit = Extraction Failed
- Multiple `missing_support_X_Y` errors at submit indicate stacking structure was placed at wrong positions
- This confirms extraction method was fundamentally wrong
- Do NOT iterate on small fixes; re-extract using validated calibration approach
- If 0 parts correct at submit + missing_support errors → extraction strategy failed completely

## Build Sequence (If Validation Passes)
1. Place base layer (lowest z-values) only
2. Verify base with observe() before stacking
3. Stack upper layers only after base confirmed correct
4. Each remaining missing_support error = wrong position (indicates validation didn't catch extraction error)

## Gripper Constraints
- Cannot grasp if both x < 0.03m AND y < 0.03m
- Skip ungrasppable parts; build with grasppable parts first
- Some tiny cubes may remain unplaced—this is expected
