"""castle_plan: reconstruct the 3D target from the three orthographic drawings.

Pipeline: OCR axis tick labels -> pixel/world calibration per view; read the white
part-index label boxes (drawn at each part's projected centre, in index order) ->
coordinates; render-and-compare search (part colour = PALETTE[idx % 7], painter's
order) with overlap/support penalties for coordinates hidden in all views; snap to a
5 mm grid; stability repair (hidden parts moved into support slots under parts whose
centre would otherwise be cantilevered); tie-break image-undetermined hidden
coordinates toward centre lines shared by other parts; settle z so every part rests
on the table or on its supports.
Writes /episode/castle_plan.json.
"""
import json, time, os
import numpy as np
from PIL import Image
from scipy import ndimage

EP = '/episode'
_T = {
 0: '0066600/0440440/0710170/0800070/0800070/0710170/0440440/0066600',
 1: '0005800/0063800/0010800/0000800/0000800/0000800/0000800/0000800',
 2: '0036720/0160170/0130070/0000350/0001710/0007200/0063000/0386660',
 3: '0056720/0440170/0100270/0005820/0000350/0500080/0530260/0166610',
 4: '0000280/0000680/0005380/0026080/0061080/0376685/0000080/0000080',
 5: '0276640/0330000/0430000/0556610/0530360/0100080/0530260/0166610',
 6: '0056610/0340360/0610040/0846610/0830360/0700080/0520260/0166610',
 7: '0566680/0000340/0000710/0003500/0006100/0026000/0062000/0160000',
 8: '0266620/0710170/0720270/0287820/0630350/0800080/0620270/0266620',
 9: '0166610/0620250/0800070/0630380/0166470/0400160/0630430/0166500',
}
TPL = {k: np.array([[int(c) for c in r] for r in v.split('/')], float) / 9.0 for k, v in _T.items()}
PAL = [(160, 194, 232), (244, 190, 148), (177, 211, 167), (213, 184, 221),
       (239, 218, 142), (143, 207, 205), (232, 166, 173)]
G = 0.005
VIEWS = ['top', 'front', 'side']
# view: (horizontal world axis, vertical world axis, depth axis, painter sign)
VAX = {'top': (0, 1, 2, 1), 'front': (0, 2, 1, -1), 'side': (1, 2, 0, 1)}


def load(path):
    return np.array(Image.open(path).convert('RGB')).astype(int)


def grid_lines(im):
    g = (im[:, :, 0] == 224) & (im[:, :, 1] == 228) & (im[:, :, 2] == 233)
    cs = g.sum(0); rs = g.sum(1)

    def merge(a):
        out = []
        for v in a:
            if out and v - out[-1][-1] <= 1:
                out[-1].append(v)
            else:
                out.append([v])
        return [float(np.mean(o)) for o in out]
    return merge([c for c in range(im.shape[1]) if cs[c] > 60]), merge([r for r in range(im.shape[0]) if rs[r] > 60])


def classify_digit(win):
    best = (None, 1e9)
    W = win.shape[1]
    for d, t in TPL.items():
        for dx in range(-2, W - 7 + 3):
            cand = np.zeros((8, W))
            for c in range(7):
                cc = c + dx
                if 0 <= cc < W:
                    cand[:, cc] = t[:, c]
            e = np.abs(cand - win).sum()
            if e < best[1]:
                best = (d, e)
    return best


def read_number(reg):
    ink = reg.astype(float)
    m = ink.max()
    if m < 40:
        return None
    ink = ink / m
    rows = np.where((ink > 0.25).any(1))[0]
    if len(rows) == 0:
        return None
    bot = rows[-1]; top = bot - 7
    if top < 0:
        return None
    band = ink[top:bot + 1]
    dot = None
    for c in range(band.shape[1]):
        if band[7, c] > 0.3 and band[:6, c].max() < 0.2:
            dot = c
            break
    if dot is None or dot < 5:
        return None

    def dig(x0, x1):
        x0 = max(0, x0); x1 = min(band.shape[1], x1)
        if x1 - x0 < 4:
            return (None, 1e9)
        return classify_digit(band[:, x0:x1])
    d0 = dig(dot - 7, dot); d1 = dig(dot + 1, dot + 8); d2 = dig(dot + 7, dot + 14)
    if None in (d0[0], d1[0], d2[0]):
        return None
    neg = False
    lx = max(0, dot - 13)
    left = band[:, lx:max(lx, dot - 7)]
    if left.size and left[3:6].max() > 0.3 and left[0:2].max() < 0.3 and left[7:].max() < 0.3:
        neg = True
    v = d0[0] + d1[0] / 10.0 + d2[0] / 100.0
    return -v if neg else v


def robust_fit(pairs):
    if len(pairs) < 2:
        return None
    best = None
    for i in range(len(pairs)):
        for j in range(i + 1, len(pairs)):
            (p1, v1), (p2, v2) = pairs[i], pairs[j]
            if p1 == p2 or v1 == v2:
                continue
            a = (v2 - v1) / (p2 - p1); b = v1 - a * p1
            inl = [(p, v) for p, v in pairs if abs(a * p + b - v) < 0.003]
            if best is None or len(inl) > len(best):
                best = inl
    if not best or len(best) < 2:
        return None
    P = np.array([p for p, v in best]); V = np.array([v for p, v in best])
    a, b = np.polyfit(P, V, 1)
    return float(a), float(b)


def axis_calib(im):
    cols, rows = grid_lines(im)
    ink = np.clip(253 - im.min(2), 0, 255)
    H, W = ink.shape
    hx, vy = [], []
    for c in cols:
        ci = int(round(c))
        v = read_number(ink[468:494, max(0, ci - 20):min(W, ci + 20)])
        if v is not None:
            hx.append((c, v))
    for r in rows:
        ri = int(round(r))
        v = read_number(ink[max(0, ri - 9):ri + 10, 0:46])
        if v is not None:
            vy.append((r, v))
    return robust_fit(hx), robust_fit(vy)


def classify_exact(win):
    best = (None, 1e9)
    for d, t in TPL.items():
        if win.shape != t.shape:
            continue
        e = np.abs(t - win).sum()
        if e < best[1]:
            best = (d, e)
    return best


def label_boxes(im):
    wh = (im == 255).all(2)
    lab, n = ndimage.label(wh)
    out = []
    H, W = wh.shape
    for k, sl in enumerate(ndimage.find_objects(lab)):
        h = sl[0].stop - sl[0].start; w = sl[1].stop - sl[1].start
        if (h, w) == (11, 9):
            nd = 1
        elif (h, w) == (11, 15):
            nd = 2
        else:
            continue
        y0 = sl[0].start; x0 = sl[1].start
        if y0 < 1 or x0 < 1 or y0 + 12 > H or x0 + w + 1 > W:
            continue
        if (lab[sl] == k + 1).sum() < h * w * 0.5:
            continue
        ink = 255 - im[y0 - 1:y0 + 12, x0 - 1:x0 + w + 1].min(2)
        digs = []; ok = True
        for j in range(nd):
            win = ink[4:12, 1 + 6 * j:1 + 6 * j + 7].astype(float) / 255.0
            d, e = classify_exact(win)
            if d is None or e > 6:
                ok = False
            digs.append(d)
        if not ok:
            continue
        out.append({'idx': int(''.join(str(d) for d in digs)),
                    'cx': x0 - 1 + (w + 2) / 2.0 - 0.5, 'cy': y0 - 1 + 6.0})
    return out


def classmap(im):
    cm = np.full(im.shape[:2], -1, np.int8)
    for k, c in enumerate(PAL):
        cm[(im[:, :, 0] == c[0]) & (im[:, :, 1] == c[1]) & (im[:, :, 2] == c[2])] = k
    bg = ((im[:, :, 0] == 250) & (im[:, :, 1] == 251) & (im[:, :, 2] == 253)) | \
         ((im[:, :, 0] == 224) & (im[:, :, 1] == 228) & (im[:, :, 2] == 233))
    cm[bg] = 7
    bad = ndimage.binary_dilation(cm < 0, iterations=2)
    cm[bad] = -1
    return cm


def snap(v, g=G):
    return round(round(v / g) * g, 4)


class Scene:
    def __init__(self, ep):
        self.task = json.load(open(ep + '/task.json'))
        self.sizes = [list(map(float, p['size_m'])) for p in self.task['parts']]
        self.N = len(self.sizes)
        self.v = {}
        for vn in VIEWS:
            im = load(ep + '/target_%s.png' % vn)
            fx, fy = axis_calib(im)
            if fx is None or fy is None:
                raise RuntimeError('axis calibration failed for ' + vn)
            labs = [b for b in label_boxes(im) if b['idx'] < self.N]
            white = (im == 255).all(2) | (im.max(2) < 120)
            self.v[vn] = dict(fx=fx, fy=fy, cm=classmap(im), labs=labs, white=white)

    def w2p(self, vn, h, vv):
        fx, fy = self.v[vn]['fx'], self.v[vn]['fy']
        return (h - fx[1]) / fx[0], (vv - fy[1]) / fy[0]

    def rect(self, vn, i, pos):
        ha, va, da, ds = VAX[vn]
        s = self.sizes[i]
        x0, y0 = self.w2p(vn, pos[ha] - s[ha] / 2, pos[va] - s[va] / 2)
        x1, y1 = self.w2p(vn, pos[ha] + s[ha] / 2, pos[va] + s[va] / 2)
        xa, xb = sorted((x0, x1)); ya, yb = sorted((y0, y1))
        return int(round(xa)), int(round(ya)), int(round(xb)), int(round(yb))

    def render(self, vn, P, active):
        ha, va, da, ds = VAX[vn]
        H, W = self.v[vn]['cm'].shape
        out = np.full((H, W), 7, np.int8)
        for i in sorted(active, key=lambda i: ds * P[i][da]):
            xa, ya, xb, yb = self.rect(vn, i, P[i])
            xa = max(xa, 0); ya = max(ya, 0); xb = min(xb, W); yb = min(yb, H)
            if xa < xb and ya < yb:
                out[ya:yb, xa:xb] = i % 7
        return out

    def score(self, vn, P, active):
        cm = self.v[vn]['cm']
        r = self.render(vn, P, active)
        m = cm >= 0
        return int(((r == cm) & m).sum()), int(m.sum())


def ov1(a0, a1, b0, b1):
    return min(a1, b1) - max(a0, b0)


def _oxy(si, pi, sj, pj, eps=1e-4):
    return (ov1(pi[0] - si[0] / 2, pi[0] + si[0] / 2, pj[0] - sj[0] / 2, pj[0] + sj[0] / 2) > eps and
            ov1(pi[1] - si[1] / 2, pi[1] + si[1] / 2, pj[1] - sj[1] / 2, pj[1] + sj[1] / 2) > eps)


def overlap3(sizes, P, i, j, eps=1e-4):
    return all(ov1(P[i][a] - sizes[i][a] / 2, P[i][a] + sizes[i][a] / 2,
                   P[j][a] - sizes[j][a] / 2, P[j][a] + sizes[j][a] / 2) > eps for a in range(3))


def overlap_xy(sizes, P, i, j, eps=1e-4):
    return _oxy(sizes[i], P[i], sizes[j], P[j], eps)


def settle(sizes, P, tol=0.0045):
    N = len(P)
    order = sorted(range(N), key=lambda i: (P[i][2] - sizes[i][2] / 2, i))
    Z, sup, placed = {}, {}, []
    for i in order:
        b = P[i][2] - sizes[i][2] / 2
        best_top, ss = 0.0, []
        for j in placed:
            Pj = [P[j][0], P[j][1], Z[j]]
            if _oxy(sizes[i], P[i], sizes[j], Pj):
                top = Z[j] + sizes[j][2] / 2
                if top <= b + tol:
                    if abs(top - best_top) < 1e-6:
                        ss.append(j)
                    elif top > best_top:
                        best_top, ss = top, [j]
        Z[i] = round(best_top + sizes[i][2] / 2, 4)
        sup[i] = ss
        placed.append(i)
    return [[P[i][0], P[i][1], Z[i]] for i in range(N)], [sup[i] for i in range(N)]


def unstable_parts(sizes, Q, sup):
    """parts whose centre lies outside the bbox of their contact patches (or floating)"""
    bad = []
    for i in range(len(Q)):
        if not sup[i]:
            if Q[i][2] - sizes[i][2] / 2 > 1e-3:
                bad.append(i)
            continue
        lo = [1e9, 1e9]; hi = [-1e9, -1e9]
        for j in sup[i]:
            for a in range(2):
                l = max(Q[i][a] - sizes[i][a] / 2, Q[j][a] - sizes[j][a] / 2)
                h = min(Q[i][a] + sizes[i][a] / 2, Q[j][a] + sizes[j][a] / 2)
                lo[a] = min(lo[a], l); hi[a] = max(hi[a], h)
        if any(Q[i][a] < lo[a] - 1e-4 or Q[i][a] > hi[a] + 1e-4 for a in range(2)):
            bad.append(i)
    return bad


def _mismatch(S, sizes, Pp):
    Q, _ = settle(sizes, Pp)
    act = list(range(len(Pp)))
    m = 0
    for vn in VIEWS:
        a, b = S.score(vn, Q, act)
        m += b - a
    return m


def _phys(sizes, Pp):
    N = len(Pp)
    Q, sp = settle(sizes, Pp)
    ov = sum(1 for i in range(N) for j in range(i + 1, N) if overlap3(sizes, Q, i, j))
    return Q, sp, ov, len(unstable_parts(sizes, Q, sp))


def stability_repair(S, sizes, P, unknown, deadline):
    """Move parts with unobserved coordinates into support slots under unstable parts
    (optionally with a same-size hidden part filling the vacated place). Accept only if
    image mismatch does not grow, no 3D overlap appears and fewer parts are unstable."""
    N = len(P)
    unk = {}
    for (i, a) in unknown:
        unk.setdefault(i, set()).add(a)
    for _ in range(6):
        if time.time() > deadline:
            break
        Q, sup0, ov0, un0 = _phys(sizes, P)
        bad = unstable_parts(sizes, Q, sup0)
        if not bad:
            break
        m0 = _mismatch(S, sizes, P)
        best = None
        for u in bad:
            bu = Q[u][2] - sizes[u][2] / 2
            for k in sorted(unk):
                if k == u or time.time() > deadline:
                    continue
                ax = unk[k]
                if 0 not in ax and 1 not in ax:
                    continue
                zk = snap(bu - sizes[k][2] / 2)
                if zk < sizes[k][2] / 2 - 1e-6:
                    continue
                if 2 not in ax and abs(zk - P[k][2]) > 1e-6:
                    continue
                xs = [P[k][0]] if 0 not in ax else [snap(v) for v in np.arange(
                    Q[u][0] - (sizes[u][0] + sizes[k][0]) / 2 + G, Q[u][0] + (sizes[u][0] + sizes[k][0]) / 2 - G + 1e-9, G)]
                ys = [P[k][1]] if 1 not in ax else [snap(v) for v in np.arange(
                    Q[u][1] - (sizes[u][1] + sizes[k][1]) / 2 + G, Q[u][1] + (sizes[u][1] + sizes[k][1]) / 2 - G + 1e-9, G)]
                fillers = [None] + [f for f in range(N) if f != k and f != u and sizes[f] == sizes[k] and
                                    all(a in unk.get(f, ()) or abs(P[f][a] - P[k][a]) < 1e-6 for a in range(3))]
                for x in xs:
                    for y in ys:
                        for f in fillers:
                            Pp = [list(p) for p in P]
                            Pp[k] = [x, y, zk]
                            if f is not None:
                                Pp[f] = list(P[k])
                            _, _, ov, un = _phys(sizes, Pp)
                            if ov > ov0 or un >= un0:
                                continue
                            if best is not None and (un, ov) > best[0][:2]:
                                continue
                            m = _mismatch(S, sizes, Pp)
                            if m > m0:
                                continue
                            key = (un, ov, m)
                            if best is None or key < best[0]:
                                best = (key, Pp)
        if best is None:
            break
        P = best[1]
    return P


def center_ties(S, sizes, P, unknown, deadline):
    """For hidden horizontal coordinates whose value is not determined by the images
    (several values give identical mismatch/overlap/stability), prefer the value that
    is shared by the most observed coordinates of other parts (structures are built on
    common centre lines). Unchanged unless at least two parts agree."""
    unk = set((i, a) for (i, a) in unknown)
    base_m = _mismatch(S, sizes, P)
    _, _, base_ov, base_un = _phys(sizes, P)
    base = (base_m, base_ov, base_un)
    changed = []
    for (i, a) in unknown:
        if a == 2 or time.time() > deadline:
            continue
        known = [P[j][a] for j in range(len(P)) if j != i and (j, a) not in unk]

        def cnt(v):
            return sum(1 for k in known if abs(k - v) < 1e-6)

        def evv(v):
            Pp = [list(p) for p in P]
            Pp[i][a] = v
            _, _, ov, un = _phys(sizes, Pp)
            if (ov, un) != (base_ov, base_un):
                return None
            return (_mismatch(S, sizes, Pp), ov, un)
        cur = P[i][a]
        tied = [cur]
        for step in (G, -G):
            v = cur
            for _ in range(8):
                v = snap(v + step)
                if time.time() > deadline or evv(v) != base:
                    break
                tied.append(v)
        if len(tied) > 1:
            nv = max(tied, key=lambda t: (cnt(t), -abs(t - cur)))
            if cnt(nv) > cnt(cur) and cnt(nv) >= 2:
                P[i][a] = nv
                changed.append([i, a, cur, nv])
    return P, changed


def reconstruct(ep=EP, budget=25.0):
    t0 = time.time()
    S = Scene(ep)
    N = S.N; sizes = S.sizes
    lists = [[[], [], []] for _ in range(N)]
    labelled = {vn: set() for vn in VIEWS}
    for vn in VIEWS:
        ha, va, _, _ = VAX[vn]
        fx, fy = S.v[vn]['fx'], S.v[vn]['fy']
        for b in S.v[vn]['labs']:
            i = b['idx']
            labelled[vn].add(i)
            lists[i][ha].append(fx[0] * b['cx'] + fx[1])
            lists[i][va].append(fy[0] * b['cy'] + fy[1])
    obs = [[snap(float(np.median(lists[i][a]))) if lists[i][a] else None for a in range(3)] for i in range(N)]
    rng = {}
    for a in range(3):
        lo, hi = [], []
        for vn in VIEWS:
            ha, va, _, _ = VAX[vn]
            cm = S.v[vn]['cm']; fx, fy = S.v[vn]['fx'], S.v[vn]['fy']
            occ = (cm >= 0) & (cm < 7)
            if not occ.any():
                continue
            ys, xs = np.where(occ)
            if ha == a:
                w = [fx[0] * xs.min() + fx[1], fx[0] * xs.max() + fx[1]]
            elif va == a:
                w = [fy[0] * ys.min() + fy[1], fy[0] * ys.max() + fy[1]]
            else:
                continue
            lo.append(min(w)); hi.append(max(w))
        rng[a] = (snap(min(lo)) - G, snap(max(hi)) + G) if lo else (0.0, 0.3)
    rng[2] = (0.0, max(rng[2][1], 0.01))
    P, unknown = [], []
    for i in range(N):
        p = []
        for a in range(3):
            if obs[i][a] is None:
                unknown.append((i, a))
                p.append(snap(sizes[i][2] / 2) if a == 2 else snap((rng[a][0] + rng[a][1]) / 2))
            else:
                p.append(obs[i][a])
        P.append(p)
    active = list(range(N))

    def label_pen(i, pos):
        pen = 0.0
        for vn in VIEWS:
            if i in labelled[vn]:
                continue
            ha, va, _, _ = VAX[vn]
            px, py = S.w2p(vn, pos[ha], pos[va])
            wm = S.v[vn]['white']; H, W = wm.shape
            xi, yi = int(round(px)), int(round(py))
            x0, x1 = max(0, xi - 4), min(W, xi + 5); y0, y1 = max(0, yi - 4), min(H, yi + 5)
            if x0 >= x1 or y0 >= y1 or wm[y0:y1, x0:x1].mean() < 0.3:
                pen += 1.0
        return pen

    def phys_pen(i, pos):
        old = P[i]; P[i] = pos
        pen = 0.0
        for j in range(N):
            if j != i and overlap3(sizes, P, i, j):
                pen += 1.0
        b = pos[2] - sizes[i][2] / 2
        sup = b < 1e-3
        if not sup:
            for j in range(N):
                if j != i and overlap_xy(sizes, P, i, j) and abs(P[j][2] + sizes[j][2] / 2 - b) < 1e-3:
                    sup = True
                    break
        P[i] = old
        return pen * 3.0 + (0.0 if sup else 0.7)

    def render_win(vn, Pp, win):
        ha, va, da, ds = VAX[vn]
        X0, Y0, X1, Y1 = win
        out = np.full((Y1 - Y0, X1 - X0), 7, np.int8)
        for j in sorted(active, key=lambda j: ds * Pp[j][da]):
            xa, ya, xb, yb = S.rect(vn, j, Pp[j])
            xa = max(xa, X0); ya = max(ya, Y0); xb = min(xb, X1); yb = min(yb, Y1)
            if xa < xb and ya < yb:
                out[ya - Y0:yb - Y0, xa - X0:xb - X0] = j % 7
        return out

    def base_maps(i):
        others = [j for j in active if j != i]
        maps = {}
        for vn in VIEWS:
            cm = S.v[vn]['cm']
            B = (S.render(vn, P, others) == cm) & (cm >= 0)
            maps[vn] = (B, int(B.sum()))
        return maps

    def img_score(i, pos, maps):
        old = P[i]; P[i] = pos
        s = 0
        for vn in VIEWS:
            B, tot = maps[vn]
            H, W = B.shape
            xa, ya, xb, yb = S.rect(vn, i, pos)
            xa = max(xa, 0); ya = max(ya, 0); xb = min(xb, W); yb = min(yb, H)
            s += tot
            if xa < xb and ya < yb:
                r = render_win(vn, P, (xa, ya, xb, yb))
                cm = S.v[vn]['cm'][ya:yb, xa:xb]
                s += int(((r == cm) & (cm >= 0)).sum()) - int(B[ya:yb, xa:xb].sum())
        P[i] = old
        return s

    PH = [0.0]

    def evalc(i, pos, maps):
        return img_score(i, pos, maps) - 400.0 * label_pen(i, pos) - PH[0] * phys_pen(i, pos)

    def axis_vals(i, a, step):
        lo, hi = rng[a]
        if a == 2:
            lo = sizes[i][2] / 2
        return [snap(float(v)) for v in np.arange(snap(lo), hi + 1e-9, step)]

    def search(i, axes):
        maps = base_maps(i)
        best = (evalc(i, P[i], maps), list(P[i]))
        if len(axes) == 1:
            a = axes[0]
            for v in axis_vals(i, a, G):
                pos = list(P[i]); pos[a] = v
                sc = evalc(i, pos, maps)
                if sc > best[0] + 1e-9:
                    best = (sc, pos)
        else:
            a, b = axes[0], axes[1]
            for va in axis_vals(i, a, 2 * G):
                for vb in axis_vals(i, b, 2 * G):
                    pos = list(P[i]); pos[a] = va; pos[b] = vb
                    sc = evalc(i, pos, maps)
                    if sc > best[0] + 1e-9:
                        best = (sc, pos)
            c0 = list(best[1])
            for da in (-G, 0, G):
                for db in (-G, 0, G):
                    pos = list(c0); pos[a] = snap(c0[a] + da); pos[b] = snap(c0[b] + db)
                    sc = evalc(i, pos, maps)
                    if sc > best[0] + 1e-9:
                        best = (sc, pos)
        changed = best[1] != P[i]
        P[i] = best[1]
        return changed

    def global_obj(Pp):
        Q, _ = settle(sizes, Pp)
        mism = 0
        for vn in VIEWS:
            a, b = S.score(vn, Q, active)
            mism += b - a
        ov = sum(1 for i in range(N) for j in range(i + 1, N) if overlap3(sizes, Q, i, j))
        return mism + 3000 * ov

    unk_parts = sorted(set(i for i, a in unknown))
    unk_axes = {i: [a for (j, a) in unknown if j == i] for i in unk_parts}
    best_P = [list(p) for p in P]
    best_obj = global_obj(P) if unk_parts else 0
    for it in range(7):
        if not unk_parts or time.time() - t0 > budget:
            break
        PH[0] = 0.0 if it < 2 else 1000.0
        changed = False
        for i in unk_parts:
            if time.time() - t0 > budget:
                break
            ax = unk_axes[i]
            if len(ax) == 3:
                changed |= search(i, [0, 1])
                changed |= search(i, [2])
                changed |= search(i, [0, 2])
                changed |= search(i, [1, 2])
            else:
                changed |= search(i, ax)
        # swap step for identical-size parts consistent with their label observations
        for i in unk_parts:
            if time.time() - t0 > budget:
                break
            for j in range(N):
                if j == i or sizes[j] != sizes[i]:
                    continue
                if all((obs[i][a] is None or abs(obs[i][a] - P[j][a]) < 1e-6) and
                       (obs[j][a] is None or abs(obs[j][a] - P[i][a]) < 1e-6) for a in range(3)):
                    cur = global_obj(P)
                    P[i], P[j] = P[j], P[i]
                    if global_obj(P) < cur:
                        changed = True
                    else:
                        P[i], P[j] = P[j], P[i]
        ob = global_obj(P)
        if ob < best_obj:
            best_obj = ob; best_P = [list(p) for p in P]
        if not changed and it >= 2:
            break
    P = [[snap(c) for c in p] for p in best_P]
    repaired = False
    ties = []
    if unknown:
        try:
            Pr = stability_repair(S, sizes, [list(p) for p in P], unknown, t0 + budget * 0.4 + 6.0)
            repaired = Pr != P
            P = Pr
        except Exception:
            pass
        try:
            P, ties = center_ties(S, sizes, [list(p) for p in P], unknown, t0 + budget * 0.4 + 10.0)
        except Exception:
            pass
    Q, sup = settle(sizes, P)
    mism = {}
    for vn in VIEWS:
        a, b = S.score(vn, Q, active)
        mism[vn] = b - a
    overl = [[i, j] for i in range(N) for j in range(i + 1, N) if overlap3(sizes, Q, i, j)]
    return dict(targets=Q, sizes=sizes, supports=sup, unknown=[list(u) for u in unknown],
                mismatch_px=mism, overlaps=overl, secs=round(time.time() - t0, 2),
                unstable=unstable_parts(sizes, Q, sup), repaired=repaired, ties=ties,
                yaw=[float(p.get('target_yaw_deg', 0.0) or 0.0) for p in S.task['parts']])


def run(args):
    args = args or {}
    ep = args.get('episode_dir', EP)
    try:
        res = reconstruct(ep, budget=float(args.get('budget_s', 25.0)))
    except Exception as e:
        return {'ok': False, 'error': repr(e)}
    sizes = res['sizes']; Q = res['targets']; sup = res['supports']
    order = sorted(range(len(Q)), key=lambda i: (round(Q[i][2] - sizes[i][2] / 2, 4), i))
    res['build_order'] = order
    try:
        with open(os.path.join(ep, 'castle_plan.json'), 'w') as f:
            json.dump(res, f)
    except Exception as e:
        res['write_error'] = repr(e)
    return {'ok': True,
            'targets': {str(i): [round(c, 4) for c in Q[i]] for i in range(len(Q))},
            'supports': {str(i): sup[i] for i in range(len(Q))},
            'build_order': order,
            'mismatch_px': res['mismatch_px'], 'overlaps': res['overlaps'],
            'unstable': res['unstable'], 'repaired': res['repaired'], 'ties': res['ties'],
            'n_unknown_coords': len(res['unknown']), 'secs': res['secs'],
            'note': 'targets are part centers (m); place in build_order; z already consistent with supports.'}
