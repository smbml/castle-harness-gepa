"""Deterministic build driver.

turn flow: castle_plan (perception) -> repeated move_part (bottom-up, clearing parked
stacks / obstacles first, verifying each placement from the latest state) -> submit.
State is taken from the freshest source: observe/move results in last_results, else
/episode/state.json; if neither is known to be fresh after a move, call observe().

Staging (moving a blocking part out of the way) is risky, so it is deferred whenever
another part can be placed directly without covering a lower pending target, and
staging spots are restricted to the area where parts were originally parked.
"""
import json, os, math

EP = '/episode'
ST = os.path.join(EP, 'orch_state.json')
PLAN = os.path.join(EP, 'castle_plan.json')
TOL_XY = 0.003
TOL_Z = 0.003


def _load(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return default


def _save(path, obj):
    try:
        with open(path, 'w') as f:
            json.dump(obj, f)
    except Exception:
        pass


def _log(msg):
    try:
        with open(os.path.join(EP, 'orch_log.txt'), 'a') as f:
            f.write(str(msg)[:2000] + '\n')
    except Exception:
        pass


def _find_parts(obj, depth=0):
    """recursively find a list of parts with index+position"""
    if depth > 6:
        return None
    if isinstance(obj, str):
        s = obj.strip()
        if '"position"' in s and ('{' in s):
            try:
                return _find_parts(json.loads(s), depth + 1)
            except Exception:
                i = s.find('{')
                j = s.rfind('}')
                if 0 <= i < j:
                    try:
                        return _find_parts(json.loads(s[i:j + 1]), depth + 1)
                    except Exception:
                        return None
        return None
    if isinstance(obj, dict):
        ps = obj.get('parts')
        if isinstance(ps, list) and ps and isinstance(ps[0], dict) and 'position' in ps[0] and 'index' in ps[0]:
            return {int(p['index']): [float(c) for c in p['position']] for p in ps}
        for k, v in obj.items():
            r = _find_parts(v, depth + 1)
            if r:
                return r
        return None
    if isinstance(obj, (list, tuple)):
        for v in reversed(obj):
            r = _find_parts(v, depth + 1)
            if r:
                return r
    return None


def _text(obj):
    try:
        return json.dumps(obj, default=str)
    except Exception:
        return str(obj)


def _oxy(si, pi, sj, pj, eps=1e-3):
    return (min(pi[0] + si[0] / 2, pj[0] + sj[0] / 2) - max(pi[0] - si[0] / 2, pj[0] - sj[0] / 2) > eps and
            min(pi[1] + si[1] / 2, pj[1] + sj[1] / 2) - max(pi[1] - si[1] / 2, pj[1] - sj[1] / 2) > eps)


def _o3(si, pi, sj, pj, eps=1e-3, m=0.0):
    for a in range(3):
        mm = m if a < 2 else 0.0
        if min(pi[a] + si[a] / 2 + mm, pj[a] + sj[a] / 2) - max(pi[a] - si[a] / 2 - mm, pj[a] - sj[a] / 2) <= eps:
            return False
    return True


def run(args):
    try:
        return _run(args or {})
    except Exception as e:
        _log('EXC ' + repr(e))
        return None


def _run(args):
    turn = int(args.get('turn', 0) or 0)
    last = args.get('last_results') or []
    st = _load(ST, None) or {'phase': 'init', 'fails': {}, 'moves': 0, 'pending': None,
                             'obs_after_move': 0, 'stale_mode': False, 'last_sim': None, 'done': False}
    ltxt = _text(last)
    _log('turn %s last=%s' % (turn, ltxt[:600]))
    if st.get('done'):
        return None
    plan = _load(PLAN)
    if plan is None:
        if st.get('plan_calls', 0) >= 2:
            st['done'] = True; _save(ST, st)
            return {'instruction': 'Automatic planning failed. Call castle_plan yourself if useful, then build bottom-up with move_part and submit.'}
        st['plan_calls'] = st.get('plan_calls', 0) + 1
        _save(ST, st)
        return {'tool': 'castle_plan', 'arguments': {}}

    T = plan['targets']; sizes = plan['sizes']; sup = plan['supports']
    order = plan['build_order']; yaw = plan.get('yaw') or [0.0] * len(T)
    N = len(T)

    # ---- the simulator refuses everything once the scene is unsafe: stop wasting time
    if st.get('pending') is not None:
        if 'recovery_state_not_safe' in ltxt:
            st['unsafe_streak'] = st.get('unsafe_streak', 0) + 1
        else:
            st['unsafe_streak'] = 0
    if st.get('unsafe_streak', 0) >= 4:
        st['done'] = True; _save(ST, st)
        return {'tool': 'submit', 'arguments': {}}

    # ---- current state
    cur = _find_parts(last)
    sj = _load(os.path.join(EP, 'state.json'), {}) or {}
    sim = sj.get('sim_steps')
    if cur is None:
        if st.get('pending') and st.get('pending_sim') is not None and sim == st.get('pending_sim') and not st.get('observed_once_for_pending'):
            st['observed_once_for_pending'] = True
            _save(ST, st)
            return {'tool': 'observe', 'arguments': {}}
        cur = _find_parts(sj)
    if cur is None:
        _log('no state available')
        return None
    if len(cur) < N:
        return None
    if not st.get('init'):
        st['init'] = {str(k): list(v) for k, v in cur.items()}

    def ok(i):
        p = cur[i]; t = T[i]
        return abs(p[0] - t[0]) <= TOL_XY and abs(p[1] - t[1]) <= TOL_XY and abs(p[2] - t[2]) <= TOL_Z

    # ---- evaluate pending move
    pend = st.get('pending')
    if pend is not None:
        k = str(pend['part'])
        if pend.get('kind') == 'target':
            if not ok(pend['part']):
                st['fails'][k] = st['fails'].get(k, 0) + 1
        else:
            p = cur[pend['part']]
            if math.hypot(p[0] - pend['xyz'][0], p[1] - pend['xyz'][1]) > 0.01:
                st['fails']['s' + k] = st['fails'].get('s' + k, 0) + 1
        st['pending'] = None
        st['observed_once_for_pending'] = False

    oks = [ok(i) for i in range(N)]
    if all(oks):
        st['done'] = True; _save(ST, st)
        return {'tool': 'submit', 'arguments': {}}
    if st['moves'] >= 4 * N + 30:
        st['done'] = True; _save(ST, st)
        return {'tool': 'submit', 'arguments': {}}

    def top(i):
        return cur[i][2] + sizes[i][2] / 2

    def bot(i):
        return cur[i][2] - sizes[i][2] / 2

    def on_top_of(i):
        return [j for j in range(N) if j != i and _oxy(sizes[i], cur[i], sizes[j], cur[j]) and abs(bot(j) - top(i)) < 0.006]

    def topmost_above(i, seen=None):
        seen = seen or set([i])
        above = [j for j in on_top_of(i) if j not in seen]
        if not above:
            return i
        j = above[0]
        seen.add(j)
        return topmost_above(j, seen)

    def ready(i):
        return all(oks[s] for s in sup[i])

    def target_obstacles(i):
        """non-ok parts intersecting target box of i (with small xy margin)"""
        res = []
        for j in range(N):
            if j == i or oks[j]:
                continue
            if _o3(sizes[i], T[i], sizes[j], cur[j], eps=1e-3, m=0.004):
                res.append(j)
        return res

    tb = [min(T[i][0] - sizes[i][0] / 2 for i in range(N)), max(T[i][0] + sizes[i][0] / 2 for i in range(N)),
          min(T[i][1] - sizes[i][1] / 2 for i in range(N)), max(T[i][1] + sizes[i][1] / 2 for i in range(N))]

    def staging_spot(j):
        sj_ = sizes[j]
        cx, cy = cur[j][0], cur[j][1]
        ini = [v for v in (st.get('init') or {}).values()]
        if ini:
            pb = [min(v[0] for v in ini), max(v[0] for v in ini), min(v[1] for v in ini), max(v[1] for v in ini)]
        else:
            pb = None
        mT = 0.05

        def search(restrict):
            best = None
            xs = [0.20 + 0.01 * k for k in range(56)]
            ys = [-0.26 + 0.01 * k for k in range(53)]
            if restrict:
                xs = [x for x in xs if pb[0] - 1e-9 <= x <= pb[1] + 1e-9]
                ys = [y for y in ys if pb[2] - 1e-9 <= y <= pb[3] + 1e-9]
            for x in xs:
                for y in ys:
                    if (x + sj_[0] / 2 > tb[0] - mT and x - sj_[0] / 2 < tb[1] + mT and
                            y + sj_[1] / 2 > tb[2] - mT and y - sj_[1] / 2 < tb[3] + mT):
                        continue
                    p = [x, y, sj_[2] / 2]
                    bad = False
                    for k in range(N):
                        if k == j:
                            continue
                        if _oxy([sj_[0] + 0.05, sj_[1] + 0.05, 0], p, sizes[k], cur[k]):
                            bad = True
                            break
                    if bad:
                        continue
                    d = math.hypot(x - cx, y - cy)
                    if best is None or d < best[0]:
                        best = (d, p)
            return best[1] if best else None
        p = search(True) if pb else None
        if p is None:
            p = search(False)
        return p

    def issue_target(i):
        st['pending'] = {'part': i, 'kind': 'target', 'xyz': T[i]}
        st['pending_sim'] = sim
        st['moves'] += 1
        _save(ST, st)
        return {'tool': 'move_part', 'arguments': {'part': int(i), 'x': round(T[i][0], 4), 'y': round(T[i][1], 4),
                                                   'z': round(T[i][2], 4), 'yaw_deg': float(yaw[i] if i < len(yaw) else 0.0)}}

    def issue_stage(j):
        p = staging_spot(j)
        if p is None:
            return None
        st['pending'] = {'part': j, 'kind': 'stage', 'xyz': p}
        st['pending_sim'] = sim
        st['moves'] += 1
        _save(ST, st)
        return {'tool': 'move_part', 'arguments': {'part': int(j), 'x': round(p[0], 4), 'y': round(p[1], 4),
                                                   'z': round(p[2], 4), 'yaw_deg': 0.0}}

    def target_free(i):
        return not target_obstacles(i)

    def clear_for(i, allow_stage=True):
        """returns an action that makes progress toward placing i, None if i can be placed
        now, or a string describing why not ('need_stage' when only staging would help)"""
        above = [j for j in on_top_of(i)]
        if above:
            j = topmost_above(i)
            if j != i:
                if oks[j]:
                    return 'blocked_by_ok'
                if ready(j) and target_free(j) and st['fails'].get(str(j), 0) < 2 and not oks[j]:
                    return issue_target(j)
                if st['fails'].get('s' + str(j), 0) < 3:
                    if not allow_stage:
                        return 'need_stage'
                    a = issue_stage(j)
                    if a:
                        return a
                return 'stuck'
        obst = target_obstacles(i)
        for j in obst:
            k = topmost_above(j)
            if oks[k]:
                continue
            if st['fails'].get('s' + str(k), 0) < 3:
                if not allow_stage:
                    return 'need_stage'
                a = issue_stage(k)
                if a:
                    return a
            return 'stuck'
        return None

    def covers_pending_lower(i, pending):
        """would placing i (now) sit over the target of a pending lower part?"""
        bi = T[i][2] - sizes[i][2] / 2
        for k in pending:
            if k == i:
                continue
            bk = T[k][2] - sizes[k][2] / 2
            if bk < bi + 1e-4 and _oxy([sizes[i][0] + 0.04, sizes[i][1] + 0.04, 0], T[i], sizes[k], T[k]):
                return True
        return False

    for max_f in (1, 2, 3):
        deferred = []
        for i in order:
            if oks[i] or not ready(i):
                continue
            if st['fails'].get(str(i), 0) >= max_f:
                continue
            if deferred:
                # only skip ahead with a move that cannot block a deferred / lower target
                if covers_pending_lower(i, [k for k in range(N) if not oks[k]]):
                    continue
            a = clear_for(i, allow_stage=False)
            if a is None:
                return issue_target(i)
            if isinstance(a, dict):
                return a
            if a == 'need_stage':
                deferred.append(i)
        for i in deferred:
            a = clear_for(i, allow_stage=True)
            if a is None:
                return issue_target(i)
            if isinstance(a, dict):
                return a
    st['done'] = True
    _save(ST, st)
    return {'tool': 'submit', 'arguments': {}}
