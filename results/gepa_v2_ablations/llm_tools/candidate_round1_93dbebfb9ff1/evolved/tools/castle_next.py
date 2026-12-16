# castle_next: reconstruct target poses from the 3 orthographic drawings + plan safe build moves.
import json, os, re
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from scipy.ndimage import uniform_filter

TPL = {"6": "00566000340250060004007465000730360070007005202600066600", "5": "02766400330000042000004565000430360000007005202600066600", "4": "00028000006700005370002507000600700376685000007000000700", "3": "00566200440070000027000058200000250050007005302600066600", "2": "00366200060070003007000003500000700000620000530000386660", "0": "00565000440440070007007000700700070070007004404400056500", "1": "00057000063700000070000007000000700000070000007000000700", "7": "05666700000340000060000025000006000002500000520000060000", "8": "02666200700070062027002878200630350070007006202600166610", "9": "00666000620250070007006203700056470040006005204300066500"}
TPLA = {k: np.array([int(c) for c in v], float).reshape(8, 7) / 9.0 for k, v in TPL.items()}
PALETTE = [(160, 194, 232), (244, 190, 148), (177, 211, 167), (213, 184, 221), (239, 218, 142), (143, 207, 205), (232, 166, 173)]
GRID = np.array([224, 228, 233])
VIEWS = {'top': ('x', 'y'), 'front': ('x', 'z'), 'side': ('y', 'z')}
AX = {'x': 0, 'y': 1, 'z': 2}


def load(path):
    return np.array(Image.open(path).convert('RGB')).astype(int)


def segs_of(m):
    segs = []; c = 0; n = len(m)
    while c < n:
        if m[c]:
            s = c
            while c < n and m[c]: c += 1
            segs.append((s, c))
        else:
            c += 1
    return segs


def classify(crop):
    h, w = crop.shape
    if h <= 2 and w >= 3: return '-', 0.0
    if h <= 3 and w <= 3: return '.', 0.0
    if h < 7: return '?', 9.0
    best = ('?', 1e9)
    for sh in (-1, 0, 1):
        g = np.zeros((8, 7)); o = (7 - w) // 2 + sh
        if o < 0 or o + w > 7:
            if w > 7: return '?', 9.0
            continue
        g[:min(8, crop.shape[0]), o:o + w] = crop[:8] / 255.0
        for k, t in TPLA.items():
            d = ((g - t) ** 2).sum()
            if d < best[1]: best = (k, d)
    return best


def trim(crop):
    rr = np.where(crop.sum(1) > 0)[0]
    if len(rr) == 0: return None, 0
    return crop[rr[0]:rr[-1] + 1], rr[0]


def split_seg(crop, off, depth=0):
    c, _ = trim(crop)
    if c is None: return []
    h, w = c.shape
    if w <= 7 or depth > 3:
        ch, d = classify(c); return [(ch, d, off)]
    best = None
    for k in range(2, w - 1):
        a, _ = trim(crop[:, :k]); b, _ = trim(crop[:, k:])
        if a is None or b is None: continue
        ra = split_seg(crop[:, :k], off, depth + 1)
        rb = split_seg(crop[:, k:], off + k, depth + 1)
        sc = sum(x[1] for x in ra + rb)
        if best is None or sc < best[0]: best = (sc, ra + rb)
    return best[1] if best else [('?', 9, off)]


def read_text2(ink):
    ink = ink.copy(); ink[ink < 40] = 0; out = []
    for s, e in segs_of(ink.sum(0) > 0):
        out += split_seg(ink[:, s:e], s)
    return out


def grid_lines(im):
    g = (np.abs(im - GRID).sum(2) < 8)
    cols = np.where(g.sum(0) > 60)[0]; rows = np.where(g.sum(1) > 60)[0]
    def merge(a):
        res = []
        for v in a:
            if res and v - res[-1][-1] <= 1: res[-1].append(v)
            else: res.append([v])
        return [float(np.mean(r)) for r in res]
    return merge(cols), merge(rows)


def fit_axis(pix, vals):
    pairs = [(p, v) for p, v in zip(pix, vals) if v is not None]
    best = None
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (p1, v1), (p2, v2) = pairs[i], pairs[j]
            if p2 == p1 or v2 == v1: continue
            b = (v2 - v1) / (p2 - p1); a = v1 - b * p1
            inl = sum(1 for p, v in pairs if abs(a + b * p - v) < 0.004)
            if best is None or inl > best[0]: best = (inl, a, b)
    if best is not None and best[0] >= 2:
        inl = [(p, v) for p, v in pairs if abs(best[1] + best[2] * p - v) < 0.004]
        P = np.array([x[0] for x in inl]); V = np.array([x[1] for x in inl])
        b, a = np.polyfit(P, V, 1)
        return a, b, True
    return None, None, False


def calib(im):
    cols, rows = grid_lines(im)
    L = im.mean(2); ink = 255 - L; H, W = L.shape
    xs = []
    for c in cols:
        c0 = int(max(0, c - 22)); c1 = int(min(W, c + 23))
        r = int(max(rows)) + 2 if rows else H // 2
        win = ink[r:, c0:c1].copy(); win[win < 40] = 0
        v = None
        for s, e in segs_of(win.sum(1) > 0):
            if 5 <= e - s <= 10:
                t = ''.join(o[0] for o in read_text2(win[s:e]))
                m = re.search(r'-?\d\.\d\d', t)
                v = float(m.group(0)) if m else None
                break
        xs.append(v)
    ys = []
    for r in rows:
        r0 = int(max(0, r - 8)); r1 = int(min(H, r + 9))
        t = ''.join(o[0] for o in read_text2(ink[r0:r1, 0:max(4, int(min(cols)) - 3)])) if cols else ''
        m = re.search(r'-?\d\.\d\d', t)
        ys.append(float(m.group(0)) if m else None)
    ah, bh, okh = fit_axis(cols, xs)
    av, bv, okv = fit_axis(rows, ys)
    return dict(ah=ah, bh=bh, av=av, bv=bv, ok=okh and okv)


def read_labels_full(im):
    white = (im >= 254).all(2)
    lab, n = ndi.label(white)
    L = im.mean(2); ink = 255 - L
    out = []; boxes = []
    for sl in ndi.find_objects(lab):
        if sl is None: continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        h = r1 - r0; w = c1 - c0
        if h < 2 or w < 2 or h > 16 or w > 40: continue
        boxes.append((r0 - 1, r1 + 1, c0 - 1, c1 + 1))
        if h < 10 or h > 11 or w < 6 or w > 15: continue
        g = read_text2(ink[r0:r1, c0:c1])
        if not g or any(ch not in '0123456789' for ch, d, o in g): continue
        full = (h == 11 and w in (9, 15))
        nd = len(g)
        if full and nd != (1 if w == 9 else 2): continue
        if not full:
            if nd == 1:
                if w != 9: continue
                gc = c0 + g[0][2] + 2.0
                if abs(gc - (c0 + c1 - 1) / 2.0) > 0.8: continue
            if nd == 2 and w < 13: continue
            if nd > 2: continue
            if max(d for ch, d, o in g) > 2.5: continue
        if max(d for ch, d, o in g) > 6: continue
        cx = (c0 + c1 - 1) / 2.0; cy = (r0 + r1 - 1) / 2.0
        if not full:
            gx0 = c0 + g[0][2]; gx1 = c0 + g[-1][2] + 5
            cx = (gx0 + gx1) / 2.0
            if h == 10: cy = None
        out.append(dict(idx=int(''.join(ch for ch, d, o in g)), cx=cx, cy=cy, full=full))
    return out, boxes


class View:
    def __init__(self, name, path):
        self.name = name
        self.im = load(path)
        self.L = self.im.mean(2)
        self.dark = self.L < 110
        self.H, self.W = self.L.shape
        c = calib(self.im)
        self.ok = c['ok']
        self.ah, self.bh, self.av, self.bv = c['ah'], c['bh'], c['av'], c['bv']
        self.labels, self.boxes = read_labels_full(self.im)
        self.hax, self.vax = VIEWS[name]

    def px(self, h): return (h - self.ah) / self.bh
    def py(self, v): return (v - self.av) / self.bv
    def wh(self, px): return self.ah + self.bh * px
    def wv(self, py): return self.av + self.bv * py

    def edge_score(self, hc, vc, dh, dv, color=None):
        x0 = self.px(hc - dh / 2); x1 = self.px(hc + dh / 2)
        y0 = self.py(vc + dv / 2); y1 = self.py(vc - dv / 2)
        if x1 < x0: x0, x1 = x1, x0
        if y1 < y0: y0, y1 = y1, y0
        tot = 0; hit = 0
        xs = np.arange(int(round(x0)) + 2, int(round(x1)) - 1)
        ys = np.arange(int(round(y0)) + 2, int(round(y1)) - 1)
        for (rr, cc) in ((np.full(len(xs), int(round(y0))), xs), (np.full(len(xs), int(round(y1))), xs),
                         (ys, np.full(len(ys), int(round(x0)))), (ys, np.full(len(ys), int(round(x1))))):
            ok = (rr >= 0) & (rr < self.H) & (cc >= 0) & (cc < self.W)
            rr = rr[ok]; cc = cc[ok]
            tot += len(rr)
            if len(rr): hit += self.dark[rr, cc].sum()
        es = hit / tot if tot else 0.0
        cs = 0.0
        if color is not None:
            r0 = int(round(y0)) + 2; r1 = int(round(y1)) - 1; c0 = int(round(x0)) + 2; c1 = int(round(x1)) - 1
            if r1 > r0 and c1 > c0 and r0 >= 0 and c0 >= 0:
                patch = self.im[r0:r1, c0:c1]
                cs = (np.abs(patch - np.array(color)).sum(2) < 12).mean()
        return es, cs


def snap(v, q=0.0025):
    return round(round(v / q) * q, 5)


def xy_overlap(p, s, q, t, eps=0.001):
    return (abs(p[0] - q[0]) < (s[0] + t[0]) / 2 - eps) and (abs(p[1] - q[1]) < (s[1] + t[1]) / 2 - eps)


def hidden_map(V, nd):
    m = np.zeros((V.H, V.W), float)
    for r0, r1, c0, c1 in V.boxes:
        m[max(0, r0):r1, max(0, c0):c1] = 1.0
    bw = 9 if nd == 1 else 15
    f = uniform_filter(m, size=(11, bw), mode='constant')
    return f > 0.5


def settle_z(pos, sizes):
    n = len(pos)
    order = sorted(range(n), key=lambda i: pos[i][2] - sizes[i][2] / 2)
    done = []; newz = {}
    for i in order:
        bot_est = pos[i][2] - sizes[i][2] / 2
        best = 0.0
        for j in done:
            if not xy_overlap(pos[i], sizes[i], pos[j], sizes[j]): continue
            top = newz[j] + sizes[j][2] / 2
            if top <= bot_est + 0.006 and top > best: best = top
        if bot_est - best > 0.006:
            best = round(round(bot_est / 0.005) * 0.005, 5)
        newz[i] = round(best + sizes[i][2] / 2, 5)
        done.append(i)
    return [[float(pos[i][0]), float(pos[i][1]), newz[i]] for i in range(n)]


def floating(placed, sizes):
    fl = []
    for i, p in placed.items():
        bot = p[2] - sizes[i][2] / 2
        if bot < 0.002: continue
        sup = any(xy_overlap(p, sizes[i], q, sizes[j]) and abs(q[2] + sizes[j][2] / 2 - bot) < 0.003
                  for j, q in placed.items() if j != i)
        if not sup: fl.append(i)
    return fl


def search_part(i, kn, sizes, placed, views, hmaps, seen, box, relax=0):
    s = sizes[i]
    nd = 1 if i < 10 else 2
    xs = [kn[0]] if kn[0] is not None else list(np.arange(round(box[0] / 0.0025), round(box[1] / 0.0025) + 1) * 0.0025)
    ys = [kn[1]] if kn[1] is not None else list(np.arange(round(box[2] / 0.0025), round(box[3] / 0.0025) + 1) * 0.0025)
    fl = floating(placed, sizes)
    best = None
    for x in xs:
        for y in ys:
            p = (x, y, 0)
            if 'top' not in seen and relax < 2 and 'top' in views:
                V = views['top']; px = int(round(V.px(x))); py = int(round(V.py(y)))
                if not (0 <= px < V.W and 0 <= py < V.H and hmaps[('top', nd)][py, px]): continue
            zopts = {s[2] / 2}
            for j, q in placed.items():
                if xy_overlap(p, s, q, sizes[j]):
                    zopts.add(round(q[2] + sizes[j][2] / 2 + s[2] / 2, 5))
            for z in zopts:
                c = (x, y, z)
                if kn[2] is not None and abs(z - kn[2]) > 0.004: continue
                okh = True
                for vn, V in views.items():
                    if vn in seen or relax >= 2: continue
                    px = int(round(V.px(c[AX[V.hax]]))); py = int(round(V.py(c[AX[V.vax]])))
                    if not (0 <= px < V.W and 0 <= py < V.H and hmaps[(vn, nd)][py, px]):
                        okh = False; break
                if not okh: continue
                ov = False
                for j, q in placed.items():
                    if all(abs(c[a] - q[a]) < (s[a] + sizes[j][a]) / 2 - 0.0015 for a in range(3)):
                        ov = True; break
                if ov: continue
                sc = 0.0
                for vn, V in views.items():
                    es, cs = V.edge_score(c[AX[V.hax]], c[AX[V.vax]], s[AX[V.hax]], s[AX[V.vax]], PALETTE[i % 7])
                    sc += es + 0.5 * cs
                top = z + s[2] / 2
                for f in fl:
                    q = placed[f]
                    if xy_overlap(c, s, q, sizes[f]) and abs(q[2] - sizes[f][2] / 2 - top) < 0.003:
                        sc += 1.5
                if best is None or sc > best[0]:
                    best = (sc, c)
    if best is None and relax < 2:
        return search_part(i, kn, sizes, placed, views, hmaps, seen, box, relax + 2)
    if best is None:
        x = kn[0] if kn[0] is not None else 0.4
        y = kn[1] if kn[1] is not None else 0.0
        z = kn[2] if kn[2] is not None else s[2] / 2
        return [x, y, z]
    return list(best[1])


def solve_targets(paths, sizes):
    n = len(sizes)
    views = {}
    for k, p in paths.items():
        V = View(k, p)
        if V.ok: views[k] = V
    est = [[[], [], []] for _ in range(n)]
    seen = [set() for _ in range(n)]
    for vn, V in views.items():
        full_ids = {l['idx'] for l in V.labels if l['full']}
        for l in V.labels:
            i = l['idx']
            if i >= n: continue
            if not l['full'] and i in full_ids: continue
            seen[i].add(vn)
            if l['cx'] is not None: est[i][AX[V.hax]].append(V.wh(l['cx']))
            if l['cy'] is not None: est[i][AX[V.vax]].append(V.wv(l['cy']))
    known = [[None] * 3 for _ in range(n)]
    for i in range(n):
        for a in range(3):
            if est[i][a]:
                v = float(np.median(est[i][a]))
                known[i][a] = snap(v) if a < 2 else v
    hmaps = {}
    for vn, V in views.items():
        for nd in (1, 2):
            hmaps[(vn, nd)] = hidden_map(V, nd)
    placed = {}
    complete = [i for i in range(n) if None not in known[i]]
    if complete:
        zs = settle_z([known[i] for i in complete], [sizes[i] for i in complete])
        for k, i in enumerate(complete):
            placed[i] = zs[k]
    rest = [i for i in range(n) if i not in placed]
    rest.sort(key=lambda i: -sum(v is not None for v in known[i]))
    allx = [p[0] for p in placed.values()] or [0.4]
    ally = [p[1] for p in placed.values()] or [0.0]
    box = (min(allx) - 0.06, max(allx) + 0.06, min(ally) - 0.06, max(ally) + 0.06)
    for i in rest:
        placed[i] = search_part(i, known[i], sizes, placed, views, hmaps, seen[i], box)
    pos = settle_z([placed[i] for i in range(n)], sizes)
    return pos


# ---------------------------------------------------------------- planner
EP = '/episode'
CACHE = os.path.join(EP, 'castle_targets.json')
MEM = os.path.join(EP, 'castle_mem.json')
TOL = 0.004


def get_targets():
    task = json.load(open(os.path.join(EP, 'task.json')))
    sizes = [list(map(float, p['size_m'])) for p in sorted(task['parts'], key=lambda p: p['index'])]
    if os.path.exists(CACHE):
        try:
            d = json.load(open(CACHE))
            if len(d['targets']) == len(sizes):
                return d['targets'], sizes
        except Exception:
            pass
    paths = {v: os.path.join(EP, 'target_%s.png' % v) for v in ('top', 'front', 'side')}
    pos = solve_targets(paths, sizes)
    tg = [[round(float(v), 4) for v in p] for p in pos]
    try:
        json.dump({'targets': tg}, open(CACHE, 'w'))
    except Exception:
        pass
    return tg, sizes


def load_mem():
    try:
        m = json.load(open(MEM))
        m.setdefault('fails', {}); m.setdefault('bad_spots', [])
        return m
    except Exception:
        return {'fails': {}, 'batch': [], 'bad_spots': []}


def save_mem(m):
    try:
        json.dump(m, open(MEM, 'w'))
    except Exception:
        pass


def boxes_intersect(p, s, q, t, eps=0.0015):
    return all(abs(p[a] - q[a]) < (s[a] + t[a]) / 2 - eps for a in range(3))


def at(p, q, tol=TOL):
    return all(abs(p[a] - q[a]) <= tol for a in range(3))


def supports_of(i, tg, sizes):
    bot = tg[i][2] - sizes[i][2] / 2
    if bot < 0.002: return []
    return [j for j in range(len(tg)) if j != i and xy_overlap(tg[i], sizes[i], tg[j], sizes[j])
            and abs(tg[j][2] + sizes[j][2] / 2 - bot) < 0.003]


def resting_on(k, cur, sizes):
    top = cur[k][2] + sizes[k][2] / 2
    return [j for j in range(len(cur)) if j != k and xy_overlap(cur[j], sizes[j], cur[k], sizes[k])
            and abs(cur[j][2] - sizes[j][2] / 2 - top) < 0.005]


def topmost_above(k, cur, sizes, seen=None):
    seen = seen or set()
    seen.add(k)
    for j in resting_on(k, cur, sizes):
        if j not in seen:
            return topmost_above(j, cur, sizes, seen)
    return k


def find_spot(k, cur, sizes, tg, reserved, bad):
    s = sizes[k]
    n = len(tg)
    bx0 = min(tg[i][0] - sizes[i][0] / 2 for i in range(n)) - 0.03
    bx1 = max(tg[i][0] + sizes[i][0] / 2 for i in range(n)) + 0.03
    by0 = min(tg[i][1] - sizes[i][1] / 2 for i in range(n)) - 0.03
    by1 = max(tg[i][1] + sizes[i][1] / 2 for i in range(n)) + 0.03
    best = None
    for gx in np.arange(0.22, 0.741, 0.01):
        for gy in np.arange(-0.28, 0.281, 0.01):
            x0, x1 = gx - s[0] / 2 - 0.012, gx + s[0] / 2 + 0.012
            y0, y1 = gy - s[1] / 2 - 0.012, gy + s[1] / 2 + 0.012
            if x1 > bx0 and x0 < bx1 and y1 > by0 and y0 < by1: continue
            ok = True
            for j in range(len(cur)):
                if j == k: continue
                if (abs(cur[j][0] - gx) < (sizes[j][0] + s[0]) / 2 + 0.015 and
                        abs(cur[j][1] - gy) < (sizes[j][1] + s[1]) / 2 + 0.015):
                    ok = False; break
            if not ok: continue
            for (rx, ry, rs) in reserved:
                if abs(rx - gx) < (rs[0] + s[0]) / 2 + 0.015 and abs(ry - gy) < (rs[1] + s[1]) / 2 + 0.015:
                    ok = False; break
            if not ok: continue
            if any(abs(bx - gx) < 0.03 and abs(by - gy) < 0.03 for bx, by in bad): continue
            d = (gx - cur[k][0]) ** 2 + (gy - cur[k][1]) ** 2
            r2 = gx * gx + gy * gy
            sc = d + 0.5 * max(0.0, r2 - 0.40)
            if best is None or sc < best[0]:
                best = (sc, round(float(gx), 3), round(float(gy), 3))
    if best is None:
        return None
    return [best[1], best[2], round(s[2] / 2, 4)]


def plan_moves(tg, sizes, cur, mem, kmax=5):
    n = len(tg)
    cur = [list(c) for c in cur]
    fails = {int(k): v for k, v in mem.get('fails', {}).items()}
    bad = mem.get('bad_spots', [])
    moves = []; reserved = []; guard = 0
    while len(moves) < kmax and guard < 80:
        guard += 1
        done = [at(cur[i], tg[i]) for i in range(n)]
        if all(done): break
        ready = [i for i in range(n) if not done[i] and fails.get(i, 0) < 4
                 and all(done[j] for j in supports_of(i, tg, sizes))]
        if not ready: break
        ready.sort(key=lambda i: (fails.get(i, 0) >= 2, round(tg[i][2] - sizes[i][2] / 2, 3),
                                  fails.get(i, 0), -(tg[i][0] ** 2 + tg[i][1] ** 2), i))
        i = ready[0]
        mv = None
        above = resting_on(i, cur, sizes)
        if above:
            k = topmost_above(above[0], cur, sizes)
            if (not done[k] and fails.get(k, 0) < 2 and all(done[j] for j in supports_of(k, tg, sizes))
                    and not any(boxes_intersect(tg[k], sizes[k], cur[m], sizes[m]) for m in range(n) if m != k)):
                mv = (k, tg[k], 'place (unstacks part %d)' % i)
            else:
                sp = find_spot(k, cur, sizes, tg, reserved, bad)
                if sp: mv = (k, sp, 'unstack: park on free table spot (it sits on part %d)' % i)
        if mv is None:
            obs = [m for m in range(n) if m != i and boxes_intersect(tg[i], sizes[i], cur[m], sizes[m], eps=0.0005)]
            if obs:
                k = topmost_above(obs[0], cur, sizes)
                if done[k]:
                    fails[i] = fails.get(i, 0) + 10
                    continue
                sp = find_spot(k, cur, sizes, tg, reserved, bad)
                if sp:
                    mv = (k, sp, 'clear: park away, it blocks target of part %d' % i)
                else:
                    fails[i] = fails.get(i, 0) + 10
                    continue
            else:
                mv = (i, tg[i], 'place at target')
        k, dest, why = mv
        moves.append({'part': int(k), 'x': round(float(dest[0]), 4), 'y': round(float(dest[1]), 4),
                      'z': round(float(dest[2]), 4), 'why': why})
        if not why.startswith('place'):
            reserved.append((dest[0], dest[1], sizes[k]))
        cur[k] = [float(dest[0]), float(dest[1]), float(dest[2])]
    return moves


def run(args):
    args = args or {}
    mode = str(args.get('mode', 'next'))
    tg, sizes = get_targets()
    n = len(tg)
    st = json.load(open(os.path.join(EP, 'state.json')))
    cur = [list(tg[i]) for i in range(n)]
    upright = [True] * n
    for p in st['parts']:
        cur[p['index']] = [float(v) for v in p['position']]
        upright[p['index']] = bool(p.get('upright', True))
    if mode == 'targets':
        return {'targets': {str(i): tg[i] for i in range(n)}}
    mem = load_mem()
    batch = mem.get('batch') or []
    if batch:
        lastidx = {}
        for bi, b in enumerate(batch): lastidx[b['part']] = bi
        for bi, b in enumerate(batch):
            if lastidx[b['part']] != bi: continue
            k = b['part']; dest = b['dest']
            if not at(cur[k], dest, 0.006):
                mem['fails'][str(k)] = mem['fails'].get(str(k), 0) + 1
                if b.get('staging'):
                    mem['bad_spots'].append([dest[0], dest[1]])
                break
    done = [at(cur[i], tg[i]) and upright[i] for i in range(n)]
    ndone = sum(done)
    moves = plan_moves(tg, sizes, cur, mem)
    mem['batch'] = [{'part': m['part'], 'dest': [m['x'], m['y'], m['z']],
                     'staging': not m['why'].startswith('place')} for m in moves]
    save_mem(mem)
    out = {'progress': '%d/%d parts at target' % (ndone, n)}
    if ndone == n:
        out['next'] = 'ALL PARTS AT TARGET -> call submit() now.'
        return out
    if not moves:
        out['next'] = 'No further safe moves. Call submit() now.'
        out['unfinished'] = [i for i in range(n) if not done[i]]
        return out
    out['moves'] = moves
    out['do'] = ('Call move_part for each entry in order with exactly these numbers (yaw_deg=0). '
                 'If a move fails/is rejected, stop and call castle_next again.')
    return out
