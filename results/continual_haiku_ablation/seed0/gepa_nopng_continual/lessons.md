# Lessons from Failed Build

## castle_plan() Warnings Mean Stop—Do Not Move Any Parts

This is mandatory. The agent received 10+ warnings about z-values and tipping, then moved parts anyway. Result: collapsed structure with 0 parts correct.

Mandatory workflow:
1. `observe()` → extract part sizes
2. Read all coordinates from orthographic grid
3. `castle_plan({"parts": [...]})` → parse response immediately
4. If `"warnings": []` **and** `"errors": []` → proceed to move_part()
5. If ANY warning:
   - Parse each: `"part N: read z=X, support stack gives Y"` → Use Y (planner is correct)
   - Parse each: `"part N would TIP"` → Your x, y are wrong; re-read grid for N
   - `castle_plan()` again with corrected values
   - Repeat until warnings clear
6. Only then move parts

Ignoring warnings cascades into missing support, tipped parts, and structural collapse.

## Build Exactly in castle_next() Order, Never Out-of-Order

Do not guess or reorder parts. After `castle_plan()` returns clean:
- Call `castle_next()` → returns next stable part to place
- Move that part only
- Call `castle_next()` again for next part
- Repeat until all placed

Placing parts out of order breaks stacking; placing them in planner's order preserves stability.

## Never Re-Move Already-Placed Parts

The agent moved part 5, then later re-moved part 5 at different z. This breaks all parts stacked on part 5.

Rule: **Each part is placed once. Never move it again.**

## Huge Position Errors (>0.08 m) = Grid Reading Is Wrong

If observe() reports position_error > 0.08 m consistently across many parts, the grid spacing or grid reading is systematically wrong.

Diagnostic:
- Recalculate grid spacing: measure pixel distance between two distant reference features, divide by known world distance
- Recompute `spacing_m`
- Re-read all part coordinates using new spacing
- `castle_plan()` again

Do not assume placement slop; fix the grid first.

## move_part() Returns ok=false → Reset Immediately

Do not retry. Call `reset_scene()`, then re-read grid, re-plan, restart.

## Final Verification Before submit()

- `observe()`: all upright, position_error < 0.005 m, all parts supported
- If any fails → `reset_scene()` and rebuild with corrected grid reading
- Never submit incomplete or unstable builds
