import json, os, math

EP = "/episode"
PLAN = os.path.join(EP, "castle_plan.json")
EPS = 1e-6


def _load(name):
    with open(os.path.join(EP, name)) as f:
        return json.load(f)


def _sizes():
    t = _load("task.json")
    return {int(p["index"]): [float(v) for v in p["size_m"]] for p in t["parts"]}


def _state():
    try:
        s = _load("state.json")
        return {int(p["index"]): [float(v) for v in p["position"]] for p in s["parts"]}
    except Exception:
        return {}


def _r(v, g):
    return round(round(v / g) * g, 4)


def _ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _box(c, s):
    return [c[i] - s[i] / 2 for i in range(3)], [c[i] + s[i] / 2 for i in range(3)]


def _num(v):
    try:
        return float(v)
    except Exception:
        return None


def _center_from(entry, key, rng_key, size):
    """combine center reading and/or edge range reading."""
    vals = []
    c = _num(entry.get(key))
    if c is not None:
        vals.append(c)
    rg = entry.get(rng_key)
    if isinstance(rg, (list, tuple)) and len(rg) == 2:
        a, b = _num(rg[0]), _num(rg[1])
        if a is not None and b is not None:
            lo, hi = min(a, b), max(a, b)
            vals.append(lo + size / 2)
            vals.append(hi - size / 2)
    if not vals:
        return None
    return sum(vals) / len(vals)


def run(args):
    sizes = _sizes()
    grid = float(args.get("grid_m", 0.005) or 0.005)
    entries = args.get("parts") or []
    merge = bool(args.get("merge", False))
    old = {}
    if merge and os.path.exists(PLAN):
        try:
            for e in json.load(open(PLAN)).get("raw", []):
                old[int(e["part"])] = e
        except Exception:
            old = {}
    for e in entries:
        try:
            old[int(e["part"])] = e
        except Exception:
            pass
    raw = [old[k] for k in sorted(old)]
    errors, warnings = [], []
    items = {}
    for e in raw:
        i = int(e["part"])
        if i not in sizes:
            errors.append("unknown part %s" % i)
            continue
        s = sizes[i]
        x = _center_from(e, "x", "x_range", s[0])
        y = _center_from(e, "y", "y_range", s[1])
        z = _center_from(e, "z", "z_range", s[2])
        if x is None or y is None:
            errors.append("part %d: need x and y (or x_range/y_range)" % i)
            continue
        on = e.get("on")
        if on is not None and not isinstance(on, list):
            on = [on]
        items[i] = {"part": i, "size": s, "x": _r(x, grid), "y": _r(y, grid),
                    "rough_z": z, "on": [int(v) for v in on] if on is not None else None,
                    "raw_xy": [round(x, 4), round(y, 4)]}
    missing = [i for i in sizes if i not in items]

    # order for support resolution: explicit 'on' dependencies + rough bottom height
    def rough_bottom(it):
        if it["rough_z"] is not None:
            return it["rough_z"] - it["size"][2] / 2
        return 0.0 if it["on"] in (None, []) else 1.0

    remaining = sorted(items.values(), key=lambda it: (rough_bottom(it), it["part"]))
    done = []
    resolved = {}
    guard = 0
    while remaining and guard < 10000:
        guard += 1
        pick = None
        for it in remaining:
            if it["on"]:
                if all(o in resolved for o in it["on"] if o in items):
                    pick = it
                    break
            else:
                pick = it
                break
        if pick is None:
            pick = remaining[0]
            warnings.append("part %d: 'on' dependency cycle/missing; resolved anyway" % pick["part"])
        remaining.remove(pick)
        s = pick["size"]
        x0, x1 = pick["x"] - s[0] / 2, pick["x"] + s[0] / 2
        y0, y1 = pick["y"] - s[1] / 2, pick["y"] + s[1] / 2
        cands = []
        for j, q in resolved.items():
            qs = q["size"]
            ox = _ov(x0, x1, q["x"] - qs[0] / 2, q["x"] + qs[0] / 2)
            oy = _ov(y0, y1, q["y"] - qs[1] / 2, q["y"] + qs[1] / 2)
            if ox > 1e-4 and oy > 1e-4:
                cands.append((q["z"] + qs[2] / 2, j, ox * oy))
        if pick["on"] is not None:
            explicit = [c for c in cands if c[1] in pick["on"]]
            for o in pick["on"]:
                if o in items and o not in [c[1] for c in cands]:
                    warnings.append("part %d: declared on %d but footprints do not overlap in xy - check x/y readings" % (pick["part"], o))
            bottom = max([c[0] for c in explicit], default=0.0)
        else:
            if pick["rough_z"] is not None:
                rb = pick["rough_z"] - s[2] / 2
                ok = [c for c in cands if c[0] <= rb + 0.009]
                bottom = max([c[0] for c in ok], default=0.0)
                above = [c for c in cands if c[0] > rb + 0.009]
                if above:
                    warnings.append("part %d: footprint overlaps part(s) %s whose top is above this part's read bottom (%.3f); treated as not-below. If wrong, fix x/y or use 'on'." % (pick["part"], [c[1] for c in above], rb))
            else:
                bottom = max([c[0] for c in cands], default=0.0)
        bottom = round(bottom, 4)
        sup = sorted({c[1] for c in cands if abs(c[0] - bottom) < 1e-4}) if bottom > 0 else []
        pick["z"] = round(bottom + s[2] / 2, 4)
        pick["supports"] = sup if bottom > 0 else ["table"]
        if pick["rough_z"] is not None and abs(pick["rough_z"] - pick["z"]) > 0.006:
            warnings.append("part %d: read z=%.3f but support stack gives z=%.4f (supports %s). Re-check the front/side view or the x/y of its supports." % (pick["part"], pick["rough_z"], pick["z"], pick["supports"]))
        # support coverage (center of mass inside contact bbox)
        if bottom > 0:
            cx0 = cy0 = 1e9
            cx1 = cy1 = -1e9
            for j in sup:
                q = resolved[j]
                qs = q["size"]
                cx0 = min(cx0, max(x0, q["x"] - qs[0] / 2)); cx1 = max(cx1, min(x1, q["x"] + qs[0] / 2))
                cy0 = min(cy0, max(y0, q["y"] - qs[1] / 2)); cy1 = max(cy1, min(y1, q["y"] + qs[1] / 2))
            if not (cx0 - 1e-4 <= pick["x"] <= cx1 + 1e-4 and cy0 - 1e-4 <= pick["y"] <= cy1 + 1e-4):
                warnings.append("part %d: center (%.3f,%.3f) is outside its support contact area x[%.3f,%.3f] y[%.3f,%.3f] -> would tip; a support is probably missing or misread" % (pick["part"], pick["x"], pick["y"], cx0, cx1, cy0, cy1))
        resolved[pick["part"]] = pick
        done.append(pick["part"])

    # pairwise 3D overlaps
    keys = sorted(resolved)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            p, q = resolved[keys[a]], resolved[keys[b]]
            pl, ph = _box([p["x"], p["y"], p["z"]], p["size"])
            ql, qh = _box([q["x"], q["y"], q["z"]], q["size"])
            o = [_ov(pl[k], ph[k], ql[k], qh[k]) for k in range(3)]
            if min(o) > 0.0005:
                errors.append("OVERLAP parts %d and %d by (%.3f,%.3f,%.3f) m - fix x/y readings" % (keys[a], keys[b], o[0], o[1], o[2]))

    # build order: supports first, then lower z
    order = []
    placed = set()
    pend = sorted(resolved.values(), key=lambda it: (it["z"] - it["size"][2] / 2, it["part"]))
    while pend:
        for it in pend:
            if all(s == "table" or s in placed for s in it["supports"]):
                order.append(it["part"]); placed.add(it["part"]); pend.remove(it); break
        else:
            order += [it["part"] for it in pend]; break

    targets = {str(k): [resolved[k]["x"], resolved[k]["y"], resolved[k]["z"]] for k in keys}
    plan = {"raw": raw, "targets": targets,
            "supports": {str(k): resolved[k]["supports"] for k in keys},
            "order": order}
    try:
        with open(PLAN, "w") as f:
            json.dump(plan, f)
    except Exception as ex:
        warnings.append("could not save plan: %s" % ex)

    # parked-state info
    st = _state()
    blockers = []
    for k in keys:
        t = resolved[k]
        tl, th = _box([t["x"], t["y"], t["z"]], t["size"])
        for j, pos in st.items():
            if j == k or j not in sizes:
                continue
            if str(j) in targets and all(abs(pos[a] - targets[str(j)][a]) < 0.004 for a in range(3)):
                continue
            ql, qh = _box(pos, sizes[j])
            o = [_ov(tl[a], th[a], ql[a], qh[a]) for a in range(3)]
            if min(o[:2]) > -0.01 and o[2] > -0.005:
                blockers.append({"target_of": k, "currently_blocked_by": j})
    lines = []
    for k in order:
        t = resolved[k]
        lines.append({"part": k, "target": [t["x"], t["y"], t["z"]], "supports": t["supports"]})
    return {"ok": not errors, "errors": errors, "warnings": warnings,
            "missing_parts": missing, "build_order": order, "placements": lines,
            "parked_parts_in_the_way": blockers[:40],
            "note": "Plan saved. Call castle_next before each move_part; it handles unstacking parked parts and clearing target areas."}
