import json, os, re

EP = "/episode"
PLAN = os.path.join(EP, "castle_plan.json")
ST = os.path.join(EP, "orch_state.json")
FAIL_ORCH = os.path.join(EP, "castle_fail_orch.json")
OVERLAY = os.path.join(EP, "castle_overlay.json")
REASONS = ["planning_cpu_budget", "no_feasible_removal_or_grasp", "execution_guard", "unsupported_yaw",
           "whole_scene_boundary", "recovery_state_not_safe", "no_support", "collision", "unreachable",
           "infeasible", "only one move_part", "rejected"]

# ---------------- shared advisor (identical copy in tools/castle_next.py) ----------------
TOL_XY = 0.004
TOL_Z = 0.004
XB = (0.20, 0.76)
YB = (-0.24, 0.31)


def _ov(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _box(c, s):
    return [c[i] - s[i] / 2 for i in range(3)], [c[i] + s[i] / 2 for i in range(3)]


def load_world():
    with open(os.path.join(EP, "task.json")) as f:
        task = json.load(f)
    sizes = {int(p["index"]): [float(v) for v in p["size_m"]] for p in task["parts"]}
    with open(os.path.join(EP, "state.json")) as f:
        st = json.load(f)
    pos = {int(p["index"]): [float(v) for v in p["position"]] for p in st["parts"]}
    upright = {int(p["index"]): bool(p.get("upright", True)) for p in st["parts"]}
    steps = st.get("sim_steps")
    try:
        ov = json.load(open(OVERLAY))
        if ov.get("steps") == steps and ov.get("moves"):
            for k, c in ov["moves"].items():
                pos[int(k)] = [float(v) for v in c]
                upright[int(k)] = True
    except Exception:
        pass
    return sizes, pos, upright, steps


def advise(sizes, pos, upright, plan, fails, nmax=6):
    pos = {k: list(v) for k, v in pos.items()}
    upright = dict(upright)
    T = {int(k): v for k, v in plan["targets"].items() if int(k) in sizes}
    S = {int(k): v for k, v in plan["supports"].items()}
    order = [int(k) for k in plan["order"] if int(k) in pos and int(k) in T]

    def at_target(k):
        if k not in T:
            return False
        p, t = pos[k], T[k]
        return abs(p[0] - t[0]) <= TOL_XY and abs(p[1] - t[1]) <= TOL_XY and abs(p[2] - t[2]) <= TOL_Z and upright.get(k, True)

    def on_top_of(j):
        out = []
        jl, jh = _box(pos[j], sizes[j])
        for k in pos:
            if k == j:
                continue
            kl, kh = _box(pos[k], sizes[k])
            if abs(kl[2] - jh[2]) < 0.006 and _ov(jl[0], jh[0], kl[0], kh[0]) > 0.001 and _ov(jl[1], jh[1], kl[1], kh[1]) > 0.001:
                out.append(k)
        return out

    def topmost_above(j):
        seen = set([j])
        cur = j
        for _ in range(40):
            ups = [u for u in on_top_of(cur) if u not in seen]
            if not ups:
                return cur
            ups.sort(key=lambda u: (at_target(u), u))
            cur = ups[0]
            seen.add(cur)
        return cur

    def intersects_current(k, c):
        cl, ch = _box(c, sizes[k])
        hits = []
        for j in pos:
            if j == k:
                continue
            jl, jh = _box(pos[j], sizes[j])
            o = [_ov(cl[a], ch[a], jl[a], jh[a]) for a in range(3)]
            if o[0] > 0.0005 and o[1] > 0.0005 and o[2] > 0.0005:
                hits.append(j)
        return hits

    tfoot = [(T[k][0] - sizes[k][0] / 2, T[k][0] + sizes[k][0] / 2, T[k][1] - sizes[k][1] / 2, T[k][1] + sizes[k][1] / 2) for k in T]

    def free_spot(k):
        s = sizes[k]
        cur = pos[k]
        nf = int(fails.get(k, 0))
        for clear, tmargin in ((0.03, 0.04), (0.022, 0.03), (0.015, 0.02), (0.012, 0.01)):
            cands = []
            x = XB[0] + s[0] / 2
            while x <= XB[1] - s[0] / 2 + 1e-9:
                y = YB[0] + s[1] / 2
                while y <= YB[1] - s[1] / 2 + 1e-9:
                    x0, x1, y0, y1 = x - s[0] / 2, x + s[0] / 2, y - s[1] / 2, y + s[1] / 2
                    ok = True
                    for f in tfoot:
                        if _ov(x0 - tmargin, x1 + tmargin, f[0], f[1]) > 0 and _ov(y0 - tmargin, y1 + tmargin, f[2], f[3]) > 0:
                            ok = False
                            break
                    if ok:
                        for j in pos:
                            if j == k:
                                continue
                            jl, jh = _box(pos[j], sizes[j])
                            if _ov(x0 - clear, x1 + clear, jl[0], jh[0]) > 0 and _ov(y0 - clear, y1 + clear, jl[1], jh[1]) > 0:
                                ok = False
                                break
                    if ok:
                        cands.append(((x - cur[0]) ** 2 + (y - cur[1]) ** 2, [round(x, 3), round(y, 3), round(s[2] / 2, 4)]))
                    y += 0.01
                x += 0.01
            if cands:
                cands.sort(key=lambda c: c[0])
                pick, i, used = cands[0], 0, [cands[0][1]]
                for _ in range(min(nf, 4)):
                    for c in cands[i + 1:]:
                        if all(abs(c[1][0] - u[0]) + abs(c[1][1] - u[1]) > 0.06 for u in used):
                            pick = c
                            i = cands.index(c)
                            used.append(c[1])
                            break
                return pick[1]
        return None

    def supports_ready(k):
        return all(s == "table" or (s in T and at_target(s)) for s in S.get(k, []))

    def mv(k, c, why):
        return {"part": k, "x": round(c[0], 4), "y": round(c[1], 4), "z": round(c[2], 4), "yaw_deg": 0, "why": why}

    def relocate(j, why):
        top = topmost_above(j)
        if top != j:
            why += "; first unstack part %d from the top of that pile" % top
            j = top
        if j in T and supports_ready(j) and not at_target(j) and fails.get(j, 0) < 2 and not intersects_current(j, T[j]):
            return mv(j, T[j], why + " -> part %d goes straight to its own target" % j)
        spot = free_spot(j)
        if spot is None:
            return {"part": j, "x": None, "why": why + "; no free table spot for part %d" % j}
        return mv(j, spot, why + " -> park part %d on free table" % j)

    def eff_fail(k):
        t = topmost_above(k)
        return fails.get(k, 0) + (fails.get(t, 0) if t != k else 0)

    moves, notes = [], []
    skipped = set()
    done0 = [k for k in order if at_target(k)]
    for step in range(nmax):
        remaining = [k for k in order if not at_target(k)]
        if not remaining:
            break
        ready = [k for k in remaining if supports_ready(k) and k not in skipped]
        if not ready:
            if step == 0:
                notes.append("no remaining part has its supports at target")
            break
        ready.sort(key=lambda k: (eff_fail(k) >= 2, eff_fail(k) >= 4, order.index(k)))
        act = None
        for k in ready:
            top = topmost_above(k)
            if top != k:
                act = relocate(top, "part %d is buried under part %d" % (k, top))
                break
            allhits = intersects_current(k, T[k])
            placed_hits = [j for j in allhits if at_target(j)]
            if placed_hits:
                skipped.add(k)
                notes.append("target of part %d overlaps placed part(s) %s (plan inconsistent) - skipped" % (k, placed_hits))
                continue
            if allhits:
                act = relocate(allhits[0], "target of part %d is occupied by part %d" % (k, allhits[0]))
            else:
                act = mv(k, T[k], "place part %d on %s" % (k, S.get(k)))
            break
        if act is None:
            break
        moves.append(act)
        if act.get("x") is None:
            break
        pos[act["part"]] = [act["x"], act["y"], act["z"]]
        upright[act["part"]] = True
    return {"moves": moves, "notes": notes, "done": done0, "order": order,
            "remaining": [k for k in order if k not in done0]}
# ---------------- end shared advisor ----------------


def _load(p, d):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return d


def _save(p, v):
    try:
        with open(p, "w") as f:
            json.dump(v, f)
    except Exception:
        pass


def _name(r):
    if not isinstance(r, dict):
        return ""
    for k in ("tool", "name", "tool_name", "function"):
        v = r.get(k)
        if isinstance(v, str):
            return v
        if isinstance(v, dict) and isinstance(v.get("name"), str):
            return v["name"]
    return ""


def _args(r):
    if not isinstance(r, dict):
        return {}
    for k in ("arguments", "args", "input", "params"):
        v = r.get(k)
        if isinstance(v, dict):
            return v
        if isinstance(v, str):
            try:
                return json.loads(v)
            except Exception:
                pass
    return {}


def _failed(text):
    t = text.lower()
    if re.search(r'\\?"(ok|success)\\?"\s*:\s*false', t):
        return True
    if re.search(r'\\?"(ok|success)\\?"\s*:\s*true', t):
        return False
    return any(x in t for x in REASONS)


def _reason(text):
    t = text.lower()
    for x in REASONS:
        if x in t:
            return x
    return "rejected"


def _fmt(m):
    return "move_part(part=%d, x=%s, y=%s, z=%s, yaw_deg=0)" % (m["part"], m["x"], m["y"], m["z"])


WORKFLOW = ("Workflow (budget is tight - be brief, no long commentary): 1) get_task() and observe() in the same turn. "
            "2) Read the three drawings ONCE: for every part, x from the FRONT label/edges, y from the SIDE label/edges, z from FRONT/SIDE; "
            "use the grid lines as a ruler (find the two labelled grid lines around the part and interpolate; 5 mm steps). "
            "3) castle_plan(parts=[{part,x,y,z,(x_range,y_range,on)} for ALL parts]) in ONE call. "
            "4) Then each turn I give you NEXT: move_part(...) computed from your plan + the live state (it unstacks parked piles and clears the build area). "
            "Execute exactly that one move_part per turn. 5) submit() when told all parts are at target.")


def run(args):
    args = args or {}
    turn = int(args.get("turn", 0) or 0)
    results = args.get("last_results") or []
    st = _load(ST, {"planned": False, "fails": {}, "last_fail_sig": None, "same_fail": 0, "consec_fail": 0,
                    "moves_ok": 0, "prev_steps": None, "stuck": 0})
    msgs = []
    try:
        cur_steps = _load(os.path.join(EP, "state.json"), {}).get("sim_steps")
    except Exception:
        cur_steps = None
    overlay = _load(OVERLAY, {"steps": None, "moves": {}})
    if overlay.get("steps") != cur_steps:
        overlay = {"steps": cur_steps, "moves": {}}
    submitted = False
    for r in results:
        name = _name(r)
        try:
            text = json.dumps(r)
        except Exception:
            text = str(r)
        if name == "castle_plan":
            st["planned"] = os.path.exists(PLAN)
        if name == "submit":
            submitted = True
        if name == "move_part":
            a = _args(r)
            part = a.get("part")
            sig = json.dumps([a.get("part"), a.get("x"), a.get("y"), a.get("z")])
            if _failed(text):
                why = _reason(text)
                if why == "only one move_part":
                    continue
                if part is not None:
                    st["fails"][str(part)] = st["fails"].get(str(part), 0) + 1
                st["consec_fail"] = st.get("consec_fail", 0) + 1
                st["same_fail"] = st.get("same_fail", 0) + 1 if st.get("last_fail_sig") == sig else 1
                st["last_fail_sig"] = sig
                m = "Last move_part(part=%s) was REJECTED (%s)." % (part, why)
                if st["same_fail"] >= 2:
                    m += " Same move failed %d times - do not resend it." % st["same_fail"]
                msgs.append(m)
            else:
                st["consec_fail"] = 0
                st["same_fail"] = 0
                st["last_fail_sig"] = None
                st["moves_ok"] = st.get("moves_ok", 0) + 1
                try:
                    if cur_steps is not None and cur_steps == st.get("prev_steps"):
                        overlay["moves"][str(int(part))] = [float(a["x"]), float(a["y"]), float(a["z"])]
                except Exception:
                    pass
    st["prev_steps"] = cur_steps
    _save(OVERLAY, overlay)
    _save(FAIL_ORCH, st.get("fails", {}))
    if submitted:
        _save(ST, st)
        return None
    if turn <= 1 and not results:
        _save(ST, st)
        return {"instruction": WORKFLOW}
    if not os.path.exists(PLAN):
        _save(ST, st)
        if turn >= 4:
            msgs.append("No plan yet. Call castle_plan now with your readings of ALL parts (rough is fine - the tool snaps z/edges); building early matters more than perfect reading.")
            return {"instruction": " ".join(msgs)[:1200]}
        return {"instruction": " ".join(msgs)} if msgs else None
    try:
        sizes, pos, upright, _ = load_world()
        plan = _load(PLAN, None)
        fails = {int(k): int(v) for k, v in st.get("fails", {}).items()}
        r = advise(sizes, pos, upright, plan, fails, 1)
    except Exception as ex:
        _save(ST, st)
        msgs.append("(advisor unavailable: %s) Call castle_next() for the next moves." % str(ex)[:120])
        return {"instruction": " ".join(msgs)}
    missing = [k for k in sizes if str(k) not in plan.get("targets", {})]
    prog = "Progress: %d/%d planned parts at target." % (len(r["done"]), len(r["order"]))
    if missing:
        prog += " Parts NOT in plan (never built): %s - add them via castle_plan(parts=[...], merge=true)." % missing[:20]
    if r["moves"]:
        m = r["moves"][0]
        if m.get("x") is None:
            msgs.append(prog + " Advisor: %s. Choose a free table spot yourself (away from the build area, >=3 cm from other parts) and move that part there." % m["why"])
        else:
            nxt = "NEXT: %s  (%s)." % (_fmt(m), m["why"])
            if st.get("last_fail_sig") and st.get("same_fail", 0) >= 3:
                nxt += " Moves keep failing; if nothing else is possible, observe() once, then submit()."
            msgs.append(prog + " " + nxt + " Call exactly this ONE move_part now, no commentary.")
        st["stuck"] = 0
    else:
        if not r["remaining"] and not missing:
            msgs.append(prog + " All planned parts are at target. Call submit() now.")
        else:
            st["stuck"] = st.get("stuck", 0) + 1
            extra = (" Notes: %s." % "; ".join(r["notes"])[:300]) if r["notes"] else ""
            msgs.append(prog + " No executable move: remaining parts %s wait for supports that are not at target.%s "
                        "Fix the plan for those parts (castle_plan merge=true) or, if no progress is possible, submit()." % (r["remaining"][:15], extra))
            if st["stuck"] >= 3:
                msgs.append("Still stuck for several turns: submit() now to bank partial credit.")
    _save(ST, st)
    return {"instruction": " ".join(msgs)[:1500]}
