# Lessons: Castle Building Agent

## CRITICAL: castle_plan Warnings = STOP & RESET IMMEDIATELY

**If castle_plan returns ANY warnings about z-heights, tipover, or mismatches:**
1. **Do NOT call move_part**
2. **Do NOT continue**
3. **Reset scene immediately**
4. These warnings mean your orthographic image reading was **wrong**, not that the planner is wrong
5. Re-read the orthographic image from scratch—focus on grid lines, support lines (dashed), and part positions
6. Re-measure grid spacing using ≥3 parts; re-identify all support dependencies; re-calculate all z-heights
7. Only after all manual calculations are self-consistent should you call castle_plan again

## Reading Orthographic Images: Support Lines & Z-Heights

**Before calling castle_plan, verify these for every part:**

1. **Identify grid lines and measure spacing:**
   - Count grid units across a known part (from task description)
   - Compute: `grid_spacing = part_size / grid_units`
   - Verify with ≥2 other parts; must agree within 5%

2. **Identify dashed support lines (critical):**
   - Dashed or lighter lines show which part sits on which
   - Trace them carefully—they show the dependency structure
   - Each part either rests on ground or on other parts (not floating)

3. **Calculate z-heights correctly:**
   - Ground parts: `z = height/2`
   - Stacked parts: `z = z(support) + 0.5×height(support) + 0.5×height(part)`
   - Check 3+ representative parts; all must be internally consistent
   - If your z-heights disagree with castle_plan's support-stack calculation, your image reading was wrong—do NOT proceed

4. **Verify snap-to-grid positions:**
   - All part centers (x, y) must align with grid lines
   - Measure pixel-to-physical using grid spacing from step 1
   - Cross-check: a part's neighbors should touch or nest without overlap

## Build Bottom-Up; Never Retry Failed Moves

1. castle_plan gives correct order if z-heights and supports are right
2. Move parts in order: ground parts first, then lower-stacked before upper-stacked
3. **If a move fails (boundary, no feasible grasp, tip):** do NOT retry—reset scene and re-read the orthographic image for that part's position/support
4. Retrying failed moves risks cascade failure

## Before Submit

- Observe all parts
- Spot-check 3–5 parts: position_error must be <0.05m, orientation_error ≈0°, upright=true
- If any part is tilted, shifted >0.05m, or missing support: structure was wrong from the start (do not submit)
