import json, os

EP = "/episode"
PLAN = os.path.join(EP, "castle_plan.json")


def _load(name):
    with open(os.path.join(EP, name)) as f:
        return json.load(f)


def _sizes():
    t = _load("task.json")
    return {int(p["index"]): [float(v) for v in p["size_m"]] for p in t["parts"]}


def _r(v, g):
    return round(round(v / g) * g, 4)


def _ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _box(c, s):
    return [c[i] - s[i] / 2 for i in range(3)], [c[i] + s[i] / 2 for i in range(3)]


def _num(v):
    try:
        if isinstance(v, str):
            v = v.strip().rstrip("m")
        f = float(v)
        if f != f:
            return None
        return f
    except Exception:
        return None


def _pair(v):
    if isinstance(v, str):
        try:
            v = json.loads(v)
        except Exception:
            v = [t for t in v.replace("[", " ").replace("]", " ").replace(",", " ").split() if t]
    if isinstance(v, (list, tuple)) and len(v) == 2:
        a, b = _num(v[0]), _num(v[1])
        if a is not None and b is not None:
            return min(a, b), max(a, b)
    return None


def _center_from(entry, key, rng_key, size):
    vals = []
    rg = _pair(entry.get(rng_key))
    if rg is not None:
        lo, hi = rg
        vals.append(lo + size / 2)
        vals.append(hi - size / 2)
    c = _num(entry.get(key))
    if c is not None:
        vals.append(c)
    if not vals:
        return None
    return sum(vals) / len(vals)


def _parse_parts(p):
    if isinstance(p, str):
        try:
            p = json.loads(p)
        except Exception:
            return []
    if isinstance(p, dict):
        out = []
        for k, v in p.items():
            if isinstance(v, dict):
                v = dict(v)
                v.setdefault("part", k)
                out.append(v)
            elif isinstance(v, (list, tuple)) and len(v) >= 2:
                out.append({"part": k, "x": v[0], "y": v[1], "z": v[2] if len(v) > 2 else None})
        return out
    out = []
    if isinstance(p, list):
        for e in p:
            if isinstance(e, str):
                try:
                    e = json.loads(e)
                except Exception:
                    continue
            if isinstance(e, (list, tuple)) and len(e) >= 3:
                e = {"part": e[0], "x": e[1], "y": e[2], "z": e[3] if len(e) > 3 else None}
            if isinstance(e, dict):
                e = dict(e)
                for alt in ("index", "id", "idx", "p"):
                    if "part" not in e and alt in e:
                        e["part"] = e[alt]
                c = e.get("center") or e.get("pos") or e.get("position")
                if isinstance(c, (list, tuple)) and len(c) >= 2:
                    e.setdefault("x", c[0]); e.setdefault("y", c[1])
                    if len(c) > 2:
                        e.setdefault("z", c[2])
                out.append(e)
    return out


def _parse_on(v):
    if v is None:
        return None
    if isinstance(v, str):
        if v.strip().lower() in ("table", "ground", "floor", ""):
            return []
        try:
            v = json.loads(v)
        except Exception:
            v = [t for t in v.replace("[", " ").replace("]", " ").replace(",", " ").split()]
    if not isinstance(v, (list, tuple)):
        v = [v]
    out = []
    for o in v:
        try:
            out.append(int(o))
        except Exception:
            pass
    return out


def _align(items, axis, tol):
    """cluster near-coincident edges/centers of different parts along one axis and pull them together"""
    feats = []
    for i, it in items.items():
        s = it["size"][axis]
        c = it["c"][axis]
        for off in (-s / 2, 0.0, s / 2):
            feats.append((c + off, i, off))
    feats.sort()
    groups, cur = [], []
    for f in feats:
        if cur and (f[0] - cur[-1][0] > tol or f[0] - cur[0][0] > 2 * tol):
            groups.append(cur); cur = []
        cur.append(f)
    if cur:
        groups.append(cur)
    est = {i: [(items[i]["c"][axis], 1.0)] for i in items}
    for g in groups:
        parts = set(f[1] for f in g)
        if len(parts) < 2:
            continue
        m = sum(f[0] for f in g) / len(g)
        for f in g:
            est[f[1]].append((m - f[2], 0.7))
    for i in items:
        w = sum(e[1] for e in est[i])
        items[i]["c"][axis] = sum(e[0] * e[1] for e in est[i]) / w


SMALL = 0.0055  # xy overlaps up to this are treated as reading noise (nudged), larger ones mean "stacked"


def _resolve_z(items):
    def rough_bottom(it):
        if it["rough_z"] is not None:
            return it["rough_z"] - it["size"][2] / 2
        return 0.0 if not it["on"] else 1.0

    remaining = sorted(items.values(), key=lambda it: (round(rough_bottom(it), 4), it["part"]))
    resolved = {}
    while remaining:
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
                cands.append((round(q["z"] + qs[2] / 2, 4), j, min(ox, oy)))
        rb = pick["rough_z"] - s[2] / 2 if pick["rough_z"] is not None else None
        # candidates that are plausibly below this part
        if rb is None:
            usable = cands
        else:
            usable = [c for c in cands if c[0] <= rb + 0.009 or c[2] > SMALL]
        if pick["on"]:
            explicit = [c for c in cands if c[1] in pick["on"]]
            big = [c for c in usable if c[2] > SMALL]
            bottom = max([c[0] for c in explicit + big], default=None)
            if bottom is None:
                bottom = max([c[0] for c in usable], default=0.0)
        else:
            bottom = max([c[0] for c in usable], default=0.0)
        bottom = round(bottom, 4)
        sup = sorted({c[1] for c in cands if abs(c[0] - bottom) < 1e-4}) if bottom > 0 else []
        pick["z"] = round(bottom + s[2] / 2, 4)
        pick["supports"] = sup if bottom > 0 else ["table"]
        resolved[pick["part"]] = pick
    return resolved


def run(args):
    args = args or {}
    sizes = _sizes()
    grid = _num(args.get("grid_m")) or 0.005
    entries = _parse_parts(args.get("parts"))
    merge = args.get("merge", False)
    merge = merge is True or str(merge).lower() == "true"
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
    errors, warnings, fixes = [], [], []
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
            errors.append("part %d: need x and y" % i)
            continue
        items[i] = {"part": i, "size": s, "c": [x, y], "rough_z": z, "on": _parse_on(e.get("on"))}
    missing = [i for i in sorted(sizes) if i not in items]

    if args.get("align", True) is not False and len(items) > 1:
        for ax in (0, 1):
            _align(items, ax, 0.0045)
    for it in items.values():
        it["x"] = _r(it["c"][0], grid)
        it["y"] = _r(it["c"][1], grid)

    resolved = _resolve_z(items)
    for _ in range(4):
        bad = []
        keys = sorted(resolved)
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                p, q = resolved[keys[a]], resolved[keys[b]]
                pl, ph = _box([p["x"], p["y"], p["z"]], p["size"])
                ql, qh = _box([q["x"], q["y"], q["z"]], q["size"])
                o = [_ov(pl[k], ph[k], ql[k], qh[k]) for k in range(3)]
                if min(o) > 0.0005:
                    bad.append((keys[a], keys[b], o))
        if not bad:
            break
        changed = False
        for a, b, o in bad:
            p, q = resolved[a], resolved[b]
            mv = q if (q["z"], b) >= (p["z"], a) else p
            other = p if mv is q else q
            ax = 0 if o[0] <= o[1] else 1
            if o[ax] > 0.0125:
                continue
            key = "x" if ax == 0 else "y"
            d = o[ax] if mv[key] >= other[key] else -o[ax]
            mv[key] = _r(mv[key] + d, grid)
            fixes.append("part %d shifted %s by %+.3f (overlap with %d)" % (mv["part"], key, d, other["part"]))
            changed = True
        if not changed:
            break
        for it in resolved.values():
            items[it["part"]].update({"x": it["x"], "y": it["y"]})
        resolved = _resolve_z(items)

    keys = sorted(resolved)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            p, q = resolved[keys[a]], resolved[keys[b]]
            pl, ph = _box([p["x"], p["y"], p["z"]], p["size"])
            ql, qh = _box([q["x"], q["y"], q["z"]], q["size"])
            o = [_ov(pl[k], ph[k], ql[k], qh[k]) for k in range(3)]
            if min(o) > 0.0005:
                errors.append("OVERLAP %d/%d by (%.3f,%.3f,%.3f)" % (keys[a], keys[b], o[0], o[1], o[2]))
    for k in keys:
        it = resolved[k]
        if it["rough_z"] is not None and abs(it["rough_z"] - it["z"]) > 0.008:
            warnings.append("part %d: read z=%.3f, support stack gives %.3f on %s" % (k, it["rough_z"], it["z"], it["supports"]))
        if it["supports"] != ["table"]:
            s = it["size"]
            cx0 = cy0 = 1e9; cx1 = cy1 = -1e9
            for j in it["supports"]:
                q = resolved[j]; qs = q["size"]
                cx0 = min(cx0, max(it["x"] - s[0] / 2, q["x"] - qs[0] / 2)); cx1 = max(cx1, min(it["x"] + s[0] / 2, q["x"] + qs[0] / 2))
                cy0 = min(cy0, max(it["y"] - s[1] / 2, q["y"] - qs[1] / 2)); cy1 = max(cy1, min(it["y"] + s[1] / 2, q["y"] + qs[1] / 2))
            if not (cx0 - 1e-4 <= it["x"] <= cx1 + 1e-4 and cy0 - 1e-4 <= it["y"] <= cy1 + 1e-4):
                warnings.append("part %d would TIP: center outside support area of %s" % (k, it["supports"]))

    order, placed = [], set()
    pend = sorted(resolved.values(), key=lambda it: (round(it["z"] - it["size"][2] / 2, 4), it["part"]))
    while pend:
        for it in pend:
            if all(s == "table" or s in placed for s in it["supports"]):
                order.append(it["part"]); placed.add(it["part"]); pend.remove(it); break
        else:
            order += [it["part"] for it in pend]; break

    targets = {str(k): [resolved[k]["x"], resolved[k]["y"], resolved[k]["z"]] for k in keys}
    plan = {"raw": raw, "targets": targets, "supports": {str(k): resolved[k]["supports"] for k in keys}, "order": order}
    try:
        with open(PLAN, "w") as f:
            json.dump(plan, f)
    except Exception as ex:
        errors.append("could not save plan: %s" % ex)
    out = {"ok": not errors, "saved": True, "n_planned": len(keys), "missing_parts": missing,
           "errors": errors[:15], "warnings": warnings[:12], "auto_fixes": fixes[:12],
           "plan": " ".join("%d:(%.3f,%.3f,%.3f)on%s" % (k, resolved[k]["x"], resolved[k]["y"], resolved[k]["z"],
                                                          "T" if resolved[k]["supports"] == ["table"] else ",".join(str(s) for s in resolved[k]["supports"]))
                            for k in order)}
    if missing:
        out["note"] = "Missing parts are not built. Add them with castle_plan(parts=[...], merge=true)."
    elif errors:
        out["note"] = "Plan saved anyway; fix only the OVERLAP parts with merge=true (one retry max), then build."
    else:
        out["note"] = "Plan saved. Now build: the orchestrator gives you the next exact move_part each turn."
    return out
