import json, os, re

EP = "/episode"
ST = os.path.join(EP, "orch_state.json")
FAIL_ORCH = os.path.join(EP, "castle_fail_orch.json")
REASONS = ["planning_cpu_budget", "no_feasible_removal_or_grasp", "execution_guard", "unsupported_yaw",
           "whole_scene_boundary", "no_support", "collision", "unreachable", "infeasible", "rejected"]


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
    if re.search(r'"(ok|success)"\s*:\s*false', t):
        return True
    if re.search(r'"(ok|success)"\s*:\s*true', t):
        return False
    return any(x in t for x in REASONS)


def _reason(text):
    t = text.lower()
    for x in REASONS:
        if x in t:
            return x
    return "rejected"


def run(args):
    turn = int(args.get("turn", 0) or 0)
    results = args.get("last_results") or []
    st = _load(ST, {"planned": False, "fails": {}, "last_fail_sig": None, "same_fail": 0, "consec_fail": 0, "moves_ok": 0})
    msgs = []
    for r in results:
        name = _name(r)
        try:
            text = json.dumps(r)
        except Exception:
            text = str(r)
        if name == "castle_plan":
            st["planned"] = True
        if name == "move_part":
            a = _args(r)
            part = a.get("part")
            sig = json.dumps([a.get("part"), a.get("x"), a.get("y"), a.get("z")])
            if _failed(text):
                why = _reason(text)
                if part is not None:
                    st["fails"][str(part)] = st["fails"].get(str(part), 0) + 1
                st["consec_fail"] = st.get("consec_fail", 0) + 1
                st["same_fail"] = st.get("same_fail", 0) + 1 if st.get("last_fail_sig") == sig else 1
                st["last_fail_sig"] = sig
                m = "move_part(part=%s) was REJECTED (%s). Do not repeat an identical call blindly. Call castle_next(failed_part=%s) and follow its next_moves." % (part, why, part)
                if why == "execution_guard" or "contacts" in text.lower():
                    m += " The arm may have disturbed parts: castle_next re-reads the real state; if parts toppled, re-place them."
                if why in ("planning_cpu_budget", "no_feasible_removal_or_grasp"):
                    m += " Typical causes: the part is buried under another part, something sits in/next to the destination, or the destination is not exactly supported (wrong z/x/y). One plain retry is OK; after that change something (clear neighbours, build another ready part first, or re-check the reading with castle_plan(merge=true))."
                if st["same_fail"] >= 2:
                    m += " You have now sent this exact failing move %d times - choose a different action." % st["same_fail"]
                if st["consec_fail"] >= 4:
                    m += " %d move failures in a row: build any other ready part (see other_ready_parts_now) and come back later; partial credit counts every correctly placed part." % st["consec_fail"]
                msgs.append(m)
            else:
                st["consec_fail"] = 0
                st["same_fail"] = 0
                st["last_fail_sig"] = None
                st["moves_ok"] = st.get("moves_ok", 0) + 1
    _save(ST, st)
    _save(FAIL_ORCH, st.get("fails", {}))
    if turn <= 1 and not results:
        return {"instruction": "Workflow: get_task() and observe() -> read EVERY part's edges from the drawings (x from FRONT, y from SIDE, z from FRONT/SIDE, confirm with TOP) -> castle_plan(parts=[...]) with all parts -> fix its errors/warnings (castle_plan merge=true) -> repeatedly call castle_next and execute its next_moves with move_part exactly -> submit() when castle_next reports all parts at target. Do not spend turns on memory or run_python."}
    if not st.get("planned") and turn >= 6 and turn % 3 == 0:
        msgs.append("You have not called castle_plan yet. Read all part extents now and call castle_plan; it computes exact z, overlaps and build order, then castle_next gives exact moves.")
    if msgs:
        return {"instruction": " ".join(msgs)[:1500]}
    return None
