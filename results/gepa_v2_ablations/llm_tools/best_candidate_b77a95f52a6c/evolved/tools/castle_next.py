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
EP = '/episode'
MEM = os.path.join(EP, 'castle_mem.json')
TGT = os.path.join(EP, 'castle_targets.json')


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
    return dict(ah=ah, bh=bh, av=av, bv=bv, ok=okh and okv, cols=cols, rows=rows)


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
        self.cols, self.rows = c['cols'], c['rows']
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

    def content_box(self):
        if not self.cols or not self.rows: return None
        c0 = int(min(self.cols)) + 1; c1 = int(max(self.cols)); r0 = int(min(self.rows)) + 1; r1 = int(max(self.rows))
        sub = self.im[r0:r1, c0:c1]
        sat = sub.max(2) - sub.min(2)
        m = (sat > 25) | (sub.mean(2) < 110)
        rr, cc = np.where(m)
        if len(rr) == 0: return None
        h = sorted([self.wh(c0 + cc.min()), self.wh(c0 + cc.max())])
        v = sorted([self.wv(r0 + rr.min()), self.wv(r0 + rr.max())])
        return h, v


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
        try:
            V = View(k, p)
        except Exception:
            continue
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
    bx = [0.25, 0.55]; by = [-0.15, 0.15]
    if 'top' in views:
        cb = views['top'].content_box()
        if cb: bx, by = cb[0], cb[1]
    else:
        if 'front' in views:
            cb = views['front'].content_box()
            if cb: bx = cb[0]
        if 'side' in views:
            cb = views['side'].content_box()
            if cb: by = cb[0]
    box = [bx[0], bx[1], by[0], by[1]]
    rest.sort(key=lambda i: (known[i][2] if known[i][2] is not None else 9, -sum(1 for a in known[i] if a is not None)))
    for i in rest:
        s = sizes[i]
        b = [box[0] + s[0] / 2 - 0.0025, box[1] - s[0] / 2 + 0.0025, box[2] + s[1] / 2 - 0.0025, box[3] - s[1] / 2 + 0.0025]
        if b[1] < b[0]: b[0], b[1] = (box[0] + box[1]) / 2, (box[0] + box[1]) / 2
        if b[3] < b[2]: b[2], b[3] = (box[2] + box[3]) / 2, (box[2] + box[3]) / 2
        placed[i] = search_part(i, known[i], sizes, placed, views, hmaps, seen[i], b)
    allp = [placed[i] for i in range(n)]
    final = settle_z(allp, sizes)
    info = {'unseen': [i for i in range(n) if not seen[i]], 'searched': rest}
    return [[snap(p[0]), snap(p[1]), round(p[2], 5)] for p in final], info


# ---------------------------------------------------------------- planning

def boxes_overlap3(p, s, q, t, eps=0.0015):
    return all(abs(p[a] - q[a]) < (s[a] + t[a]) / 2 - eps for a in range(3))


def footprint_gap(p, s, q, t):
    dx = abs(p[0] - q[0]) - (s[0] + t[0]) / 2
    dy = abs(p[1] - q[1]) - (s[1] + t[1]) / 2
    return max(dx, dy)


def at_target(p, t, up=True):
    return up and abs(p[0] - t[0]) < 0.004 and abs(p[1] - t[1]) < 0.004 and abs(p[2] - t[2]) < 0.004


def above(cur, sizes, j):
    """parts anywhere above j with xy overlap"""
    out = []
    for k in range(len(cur)):
        if k == j: continue
        if xy_overlap(cur[k], sizes[k], cur[j], sizes[j]) and cur[k][2] > cur[j][2] + 0.002:
            out.append(k)
    return out


def target_supports(T, sizes):
    n = len(T); sup = {}
    for i in range(n):
        bot = T[i][2] - sizes[i][2] / 2
        sup[i] = [j for j in range(n) if j != i and xy_overlap(T[i], sizes[i], T[j], sizes[j])
                  and abs(T[j][2] + sizes[j][2] / 2 - bot) < 0.003]
    return sup


def find_park(i, cur, sizes, T, done, avoid_spots, reserved):
    s = sizes[i]
    n = len(cur)
    best = None
    for x in np.arange(0.22, 0.701, 0.01):
        for y in np.arange(-0.36, 0.361, 0.01):
            r = (x * x + y * y) ** 0.5
            if r < 0.27 or r > 0.68: continue
            p = (round(float(x), 4), round(float(y), 4), s[2] / 2)
            bad = False
            for k in range(n):
                if footprint_gap(p, s, T[k], sizes[k]) < 0.045:
                    bad = True; break
            if bad: continue
            for k in range(n):
                if k == i: continue
                if footprint_gap(p, s, cur[k], sizes[k]) < 0.03:
                    bad = True; break
            if bad: continue
            for q, t in reserved:
                if footprint_gap(p, s, q, t) < 0.03:
                    bad = True; break
            if bad: continue
            if any(abs(p[0] - a[0]) < 0.006 and abs(p[1] - a[1]) < 0.006 for a in avoid_spots): continue
            d = ((p[0] - cur[i][0]) ** 2 + (p[1] - cur[i][1]) ** 2) ** 0.5
            sc = d + 0.3 * abs(r - 0.5)
            if best is None or sc < best[0]: best = (sc, p)
    if best is None: return None
    return [best[1][0], best[1][1], round(s[2] / 2, 5)]


def plan(T, sizes, cur, upright, mem, max_moves=5):
    n = len(T)
    cur = [list(c) for c in cur]
    sup = target_supports(T, sizes)
    fails = mem.setdefault('fails', {})
    reparked = mem.setdefault('reparked', {})
    moves = []
    reserved = []
    avoid = [tuple(a) for a in mem.get('bad_spots', [])]
    order_bias = mem.get('round', 0)

    def done_set():
        return {i for i in range(n) if at_target(cur[i], T[i], upright[i])}

    def obstacles_for(i, d):
        out = []
        for k in range(n):
            if k == i or k in d: continue
            if boxes_overlap3(cur[k], sizes[k], T[i], sizes[i], eps=-0.004):
                out.append(k)
        return out

    def topmost(blockers, d):
        stack = list(blockers); seen_ = set()
        while stack:
            k = stack.pop(0)
            if k in seen_: continue
            seen_.add(k)
            up = above(cur, sizes, k)
            if not up: return k
            if any(a in d for a in up): continue
            stack = up + stack
        return None

    guard = 0
    while len(moves) < max_moves and guard < 60:
        guard += 1
        d = done_set()
        if len(d) == n: break
        todo = [i for i in range(n) if i not in d]
        ready = [i for i in todo if all(j in d for j in sup[i]) and fails.get(str(i), 0) < 6]
        if not ready:
            ready = sorted([i for i in todo if fails.get(str(i), 0) < 6], key=lambda i: T[i][2])[:1]
        if not ready: break

        def key(i):
            f = fails.get(str(i), 0)
            return (f, round(T[i][2] - sizes[i][2] / 2, 3), -sizes[i][0] * sizes[i][1], (i + order_bias) % n)
        ready.sort(key=key)
        made = False
        for i in ready:
            ab = above(cur, sizes, i)
            if any(k in d for k in ab):
                continue
            blockers = [k for k in ab + obstacles_for(i, d) if k not in d and k != i]
            if blockers:
                k = topmost(blockers, d)
                if k is None: continue
                if (k in ready and k != i and fails.get(str(k), 0) == 0 and not above(cur, sizes, k)
                        and not obstacles_for(k, d) and not boxes_overlap3(T[k], sizes[k], T[i], sizes[i])):
                    tgt = list(T[k]); why = 'place at target'
                else:
                    tgt = find_park(k, cur, sizes, T, d, avoid, reserved)
                    why = 'clear: park part %d out of the way' % k
                if tgt is None: continue
                moves.append({'part': k, 'x': tgt[0], 'y': tgt[1], 'z': tgt[2], 'why': why})
                cur[k] = list(tgt); upright[k] = True
                made = True
                break
            f = fails.get(str(i), 0)
            if f >= 2 and reparked.get(str(i), 0) < f // 2 and len(moves) == 0:
                tgt = find_park(i, cur, sizes, T, d, avoid + [tuple(cur[i][:2])], reserved)
                reparked[str(i)] = f // 2
                if tgt is not None:
                    moves.append({'part': i, 'x': tgt[0], 'y': tgt[1], 'z': tgt[2],
                                  'why': 'repark part %d at an open spot for an easier grasp' % i})
                    cur[i] = list(tgt); upright[i] = True
                    made = True
                    break
            moves.append({'part': i, 'x': T[i][0], 'y': T[i][1], 'z': T[i][2], 'why': 'place at target'})
            cur[i] = list(T[i]); upright[i] = True
            made = True
            break
        if not made: break
    return moves


def load_json(p, default):
    try:
        with open(p) as f: return json.load(f)
    except Exception:
        return default


def save_json(p, obj):
    try:
        with open(p, 'w') as f: json.dump(obj, f)
    except Exception:
        pass


def get_targets(sizes):
    cache = load_json(TGT, None)
    if cache and len(cache.get('T', [])) == len(sizes):
        return cache['T'], cache.get('info', {})
    paths = {}
    for v in ('top', 'front', 'side'):
        p = os.path.join(EP, 'target_%s.png' % v)
        if os.path.exists(p): paths[v] = p
    T, info = solve_targets(paths, sizes)
    save_json(TGT, {'T': T, 'info': info})
    return T, info


def run(args):
    args = args or {}
    task = load_json(os.path.join(EP, 'task.json'), {})
    state = load_json(os.path.join(EP, 'state.json'), {})
    parts = sorted(task.get('parts', []), key=lambda p: p['index'])
    sizes = [list(map(float, p['size_m'])) for p in parts]
    n = len(sizes)
    T, info = get_targets(sizes)
    if args.get('mode') == 'targets':
        return {'targets': [{'part': i, 'x': T[i][0], 'y': T[i][1], 'z': T[i][2]} for i in range(n)]}
    sp = {p['index']: p for p in state.get('parts', [])}
    cur = [list(map(float, sp[i]['position'])) if i in sp else list(T[i]) for i in range(n)]
    upright = [bool(sp[i].get('upright', True)) if i in sp else True for i in range(n)]
    mem = load_json(MEM, {'fails': {}, 'bad_spots': [], 'round': 0, 'last': [], 'calls': 0})
    # evaluate the previous batch: the first proposed move that did not land is counted as failed
    failed_now = []
    for m in mem.get('last', []):
        i = m['part']
        if i >= n: continue
        p = cur[i]
        ok = abs(p[0] - m['x']) < 0.006 and abs(p[1] - m['y']) < 0.006 and abs(p[2] - m['z']) < 0.006 and upright[i]
        if ok: continue
        failed_now.append(i)
        break
    for i in failed_now:
        mem['fails'][str(i)] = mem['fails'].get(str(i), 0) + 1
        lm = [m for m in mem.get('last', []) if m['part'] == i]
        if lm and not lm[0]['why'].startswith('place'):
            mem.setdefault('bad_spots', []).append([lm[0]['x'], lm[0]['y']])
    if failed_now:
        mem['round'] = mem.get('round', 0) + 1
    for i in range(n):
        if at_target(cur[i], T[i], upright[i]) and str(i) in mem['fails']:
            mem['fails'][str(i)] = 0
    d = [i for i in range(n) if at_target(cur[i], T[i], upright[i])]
    moves = plan(T, sizes, cur, list(upright), mem)
    mem['last'] = moves
    mem['calls'] = mem.get('calls', 0) + 1
    save_json(MEM, mem)
    out_moves = [{'part': m['part'], 'x': round(m['x'], 4), 'y': round(m['y'], 4), 'z': round(m['z'], 4), 'why': m['why']} for m in moves]
    res = {'progress': '%d/%d parts at target' % (len(d), n)}
    if len(d) == n:
        res['next'] = 'All parts at target. Call submit() now.'
        return res
    if not moves:
        res['next'] = 'No further safe moves found. Call submit() now.'
        return res
    if failed_now:
        res['note'] = 'previous move of part %s did not land; re-planned' % failed_now
    res['moves'] = out_moves
    res['next'] = 'Execute these move_part calls in order (yaw_deg=0), then call castle_next again.'
    return res
