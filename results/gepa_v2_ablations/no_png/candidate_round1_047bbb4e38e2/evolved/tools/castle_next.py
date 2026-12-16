import json, os

EP = "/episode"
PLAN = os.path.join(EP, "castle_plan.json")
FAIL = os.path.join(EP, "castle_failures.json")
FAIL_ORCH = os.path.join(EP, "castle_fail_orch.json")
TOL_XY = 0.004
TOL_Z = 0.004
XB = (0.20, 0.76)
YB = (-0.24, 0.30)


def _load(name):
    with open(os.path.join(EP, name)) as f:
        return json.load(f)


def _ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _readf(path):
    try:
        return {int(k): int(v) for k, v in json.load(open(path)).items()}
    except Exception:
        return {}


def run(args):
    sizes = {int(p["index"]): [float(v) for v in p["size_m"]] for p in _load("task.json")["parts"]}
    st = _load("state.json")
    pos = {int(p["index"]): [float(v) for v in p["position"]] for p in st["parts"]}
    upright = {int(p["index"]): bool(p.get("upright", True)) for p in st["parts"]}
    own = _readf(FAIL)
    fp = args.get("failed_part")
    if fp is not None:
        try:
            own[int(fp)] = own.get(int(fp), 0) + 1
            json.dump({str(k): v for k, v in own.items()}, open(FAIL, "w"))
        except Exception:
            pass
    orch = _readf(FAIL_ORCH)
    fails = {k: max(own.get(k, 0), orch.get(k, 0)) for k in set(own) | set(orch)}
    if not os.path.exists(PLAN):
        return {"error": "no plan saved yet - call castle_plan first with your readings of every part"}
    plan = json.load(open(PLAN))
    T = {int(k): v for k, v in plan["targets"].items()}
    S = {int(k): v for k, v in plan["supports"].items()}
    order = [int(k) for k in plan["order"]]

    def box(c, s):
        return [c[i] - s[i] / 2 for i in range(3)], [c[i] + s[i] / 2 for i in range(3)]

    def at_target(k):
        if k not in T:
            return False
        p, t = pos[k], T[k]
        return abs(p[0] - t[0]) <= TOL_XY and abs(p[1] - t[1]) <= TOL_XY and abs(p[2] - t[2]) <= TOL_Z and upright.get(k, True)

    def on_top_of(j):
        out = []
        jl, jh = box(pos[j], sizes[j])
        for k in pos:
            if k == j:
                continue
            kl, kh = box(pos[k], sizes[k])
            if abs(kl[2] - jh[2]) < 0.004 and _ov(jl[0], jh[0], kl[0], kh[0]) > 0.001 and _ov(jl[1], jh[1], kl[1], kh[1]) > 0.001:
                out.append(k)
        return out

    def topmost_above(j, seen=None):
        seen = seen or set()
        ups = [u for u in on_top_of(j) if u not in seen]
        if not ups:
            return j
        seen.add(j)
        return topmost_above(ups[0], seen)

    def intersects_current(k, c, ignore=()):
        cl, ch = box(c, sizes[k])
        hits = []
        for j in pos:
            if j == k or j in ignore:
                continue
            jl, jh = box(pos[j], sizes[j])
            o = [_ov(cl[a], ch[a], jl[a], jh[a]) for a in range(3)]
            if o[0] > 0.0005 and o[1] > 0.0005 and o[2] > 0.0005:
                hits.append(j)
        return hits

    if T:
        txs = [T[k][0] - sizes[k][0] / 2 for k in T] + [T[k][0] + sizes[k][0] / 2 for k in T]
        tys = [T[k][1] - sizes[k][1] / 2 for k in T] + [T[k][1] + sizes[k][1] / 2 for k in T]
        region = (min(txs) - 0.035, max(txs) + 0.035, min(tys) - 0.035, max(tys) + 0.035)
    else:
        region = None

    def free_spot(k):
        s = sizes[k]
        best = None
        cur = pos[k]
        x = XB[0] + s[0] / 2
        while x <= XB[1] - s[0] / 2 + 1e-9:
            y = YB[0] + s[1] / 2
            while y <= YB[1] - s[1] / 2 + 1e-9:
                x0, x1, y0, y1 = x - s[0] / 2, x + s[0] / 2, y - s[1] / 2, y + s[1] / 2
                ok = True
                if region and _ov(x0, x1, region[0], region[1]) > 0 and _ov(y0, y1, region[2], region[3]) > 0:
                    ok = False
                if ok:
                    for j in pos:
                        if j == k:
                            continue
                        jl, jh = box(pos[j], sizes[j])
                        if _ov(x0 - 0.03, x1 + 0.03, jl[0], jh[0]) > 0 and _ov(y0 - 0.03, y1 + 0.03, jl[1], jh[1]) > 0:
                            ok = False
                            break
                if ok:
                    d = (x - cur[0]) ** 2 + (y - cur[1]) ** 2
                    if best is None or d < best[0]:
                        best = (d, [round(x, 3), round(y, 3), round(s[2] / 2, 4)])
                y += 0.01
            x += 0.01
        return best[1] if best else None

    def supports_ready(k):
        return all(s == "table" or at_target(s) for s in S.get(k, []))

    def mv(k, c, why):
        return {"tool": "move_part", "arguments": {"part": k, "x": round(c[0], 4), "y": round(c[1], 4), "z": round(c[2], 4), "yaw_deg": 0}, "why": why}

    def relocate(j, why):
        top = topmost_above(j)
        if top != j:
            why = why + "; part %d is itself buried, first remove part %d from the top of the pile" % (j, top)
            j = top
        if j in T and supports_ready(j) and not at_target(j) and not intersects_current(j, T[j]):
            return mv(j, T[j], why + " -> part %d can go straight to its own target" % j)
        spot = free_spot(j)
        if spot is None:
            return {"tool": "move_part", "arguments": None, "why": why + "; no free table spot found for part %d - pick one manually away from the build area" % j}
        return mv(j, spot, why + " -> park part %d on a free table spot" % j)

    placed = [k for k in order if at_target(k)]
    remaining = [k for k in order if not at_target(k)]
    status = {"placed": len(placed), "total_planned": len(order), "placed_parts": placed, "remaining_in_order": remaining}
    try:
        nmax = max(1, min(12, int(args.get("n_moves", 6))))
    except Exception:
        nmax = 6
    moves, note = [], []
    first_ready = None
    tipped = [k for k in pos if not upright.get(k, True)]
    if tipped:
        note.append("parts %s are NOT upright (tipped). They cannot count; re-place them (move_part) when they are clear, or reset_scene if the build collapsed." % tipped)
    for step in range(nmax):
        remaining = [k for k in order if not at_target(k)]
        if not remaining:
            break
        ready = [k for k in remaining if supports_ready(k)]
        if not ready:
            if step == 0:
                note.append("No remaining part has all its supports at target. A support probably drifted or was mis-planned; observe() and re-place it, or fix the plan.")
            break
        ready_sorted = sorted(ready, key=lambda k: (fails.get(k, 0) >= 2, order.index(k)))
        k = ready_sorted[0]
        if step == 0:
            first_ready = ready_sorted
            if fails.get(k, 0) >= 2:
                note.append("part %d already failed %d times and every ready part has failed >=2 times. Re-check its target reading (z/support/overlap) or park parts near its pick/drop area." % (k, fails[k]))
        top = topmost_above(k)
        if top != k:
            act = relocate(top, "part %d (next to build) is buried under parked part %d" % (k, top))
        else:
            allhits = intersects_current(k, T[k])
            hits = [j for j in allhits if not at_target(j)]
            placed_hits = [j for j in allhits if at_target(j)]
            if placed_hits:
                note.append("WARNING: target of part %d overlaps already-placed part(s) %s - plan inconsistent; re-run castle_plan(merge=true) with corrected readings." % (k, placed_hits))
                break
            if hits:
                act = relocate(hits[0], "target area of part %d is occupied by part %d" % (k, hits[0]))
            else:
                act = mv(k, T[k], "place part %d on %s" % (k, S.get(k)))
        moves.append(act)
        if act.get("arguments") is None:
            break
        a = act["arguments"]
        pos[a["part"]] = [a["x"], a["y"], a["z"]]
        upright[a["part"]] = True
    rem_after = [k for k in order if not at_target(k)]
    out = {"status": status, "next_moves": moves,
           "remaining_after_these_moves": len(rem_after),
           "other_ready_parts_now": (first_ready or [])[1:8],
           "failures": {str(a): b for a, b in fails.items()}, "notes": note,
           "how_to_use": "Execute next_moves in order with move_part using the exact arguments. If a move is rejected or anything looks unexpected, stop and call castle_next again (pass failed_part if a move was rejected)."}
    if not moves and not rem_after:
        out["advice"] = "All planned parts are at their targets. observe() once, then submit()."
    return out
