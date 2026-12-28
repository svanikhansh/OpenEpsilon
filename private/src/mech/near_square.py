"""near_square: rectangle gadgets (tilted block + upright rows) chained along a fault line, for n = K^2 + d.

Target family: n = K^2 + d with d from 1 to ~2K (sizes just above K^2, equivalently just below (K+1)^2),
where our own side is K + f and the single-block scan (mech/block_scan.py) and the own-crop fault chains
(mech/fault_dp.py) stall for larger d.

What it does (our own mechanism; it joins our two modules block_scan and fault_dp):
  * Rectangle gadgets. For a window of w x h cells and a slack f < 1, a gadget is a packing of w*h + dm unit
    squares in the box [0, w+f] x [0, h+f]. fault_dp gets its gadgets only from corner crops of our own SQUARE
    packings, so long or flat windows (w != h) are rarely covered. Here every gadget is built directly in the
    rectangle: h upright rows of w (row j in the band [j + e_j, j + 1 + e_j], 0 <= e_0 <= ... <= f, the rows
    split by the block), plus ONE block of a x b unit squares rotated by theta. The count is exact per row
    (floor of the free x-gaps left and right of the block's slab extent) and maximised by a monotone DP over
    row levels, an exact px candidate set and a py grid -- the same counting idea as block_scan, rewritten
    here for a rectangle (width w+f, h rows) instead of a K x K square, with a full py range (no periodicity
    shortcut: gadget windows are small).
  * For each (w, h, a, b, theta) and each surplus dm the smallest f is bisected; theta is refined by a
    pattern search. The table (w, h, dm, tip class) -> min f is merged with fault_dp's own-crop table, our
    gadgets enter as synthetic donors, and fault_dp's chain DP / binary search over f / composition is reused
    unchanged. So the composed packing can mix own crops and several tilted-block gadgets along the fault --
    the "two blocks, or one block plus a fault line" extension for larger d.
  * The composed packing is squeezed by pack.compact.compact_rot (our rotating LP compactor).
All built gadgets keep clearance 1e-9 (block pitch 1 + 2e-9, row tests with tol), so the composition is
pair-feasible before compaction; integrate.accept finalizes and verifies.

Source credit (ideas only, no code copied, no public coordinates): Gobel 1979 and Kearney & Shiu 2002 (tilted
blocks between upright rows), Chris Deotte's fault-line composition and goodpjw2008's block/diamond scan
docstrings (as already credited in mech/fault_dp.py and mech/block_scan.py, whose functions are imported).
Statistics of the records (angle families, tilt counts) from OpenEpsilon-public/record_stats.csv were used
only to pick targets.

run(n, seconds, seed, own_dir) -> [(n, X)].
Cost: the gadget table is built once per process (cached on disk under NEAR_SQUARE_CACHE), then a call is
the fault DP (< 1 s) plus compact_rot for the rest of the budget.
"""
import json
import math
import os
import time
import warnings

import numpy as np
from numba import njit

from mech import fault_dp as fd
from mech.block_scan import _slab_extent, _quad

TOL = 1e-9
PITCH = 1.0 + 2e-9
MAXLV = 48
WG = 14              # gadget window sides 1..WG
CACHE_DIR = os.environ.get('NEAR_SQUARE_CACHE', '/tmp/near_square_cache')
SYN0 = 100000        # synthetic donor ids start here
VERSION = 3
CWG = 14             # chamfered-block windows up to this side
GMAX = 24            # run() uses every cached window up to this side


# ------------------------------------------------------------------------------------- rectangle count
@njit(cache=True)
def _levels(f, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0):
    tol = 1e-9
    vx, vy = _quad(a, b, th, 0.0, py)
    tmp = np.empty(MAXLV)
    for r in range(nloc):
        j = j0 + r
        m = 0
        for q in range(E + 1):
            tmp[m] = f * q / E; m += 1
        for i in range(4):
            for e in (vy[i] - j - 1.0 - 2 * tol, vy[i] - j + 2 * tol):
                if e > 0.0 and e < f and m < MAXLV:
                    tmp[m] = e; m += 1
        srt = np.sort(tmp[:m])
        k = 0
        for t in range(m):
            if k == 0 or srt[t] > lev[r, k - 1] + 1e-13:
                lev[r, k] = srt[t]; k += 1
        nlev[r] = k
        for q in range(k):
            y0 = j + lev[r, q]
            hh, l, u = _slab_extent(vx, vy, y0 - tol, y0 + 1.0 + tol)
            hit[r, q] = hh; lo0[r, q] = l; hi0[r, q] = u


@njit(cache=True)
def _dp(W, w, px, nloc, lev, nlev, hit, lo0, hi0, choice):
    tol = 1e-9
    NEG = -(10 ** 9)
    best = np.full((nloc, MAXLV), NEG, np.int64)
    arg = np.zeros((nloc, MAXLV), np.int64)
    for r in range(nloc):
        for q in range(nlev[r]):
            if hit[r, q]:
                l = lo0[r, q] + px - tol
                u = W - (hi0[r, q] + px) - tol
                c = (int(math.floor(l)) if l > 0.0 else 0) + (int(math.floor(u)) if u > 0.0 else 0)
            else:
                c = w
            if r == 0:
                best[r, q] = c; arg[r, q] = -1
            else:
                bb = NEG; ba = -1
                e = lev[r, q]
                for q2 in range(nlev[r - 1]):
                    if lev[r - 1, q2] <= e + 1e-15 and best[r - 1, q2] > bb:
                        bb = best[r - 1, q2]; ba = q2
                if ba >= 0:
                    best[r, q] = bb + c; arg[r, q] = ba
    r = nloc - 1
    bq = 0
    for q in range(nlev[r]):
        if best[r, q] > best[r, bq]:
            bq = q
    tot = best[r, bq]
    for rr in range(nloc - 1, -1, -1):
        choice[rr] = bq
        bq = arg[rr, bq]
    return tot


@njit(cache=True)
def _best_count(w, h, f, a, b, th, E, Ny):
    """max squares in [0, w+f] x [0, h+f] with h upright rows and one a x b block at theta: (count, px, py)"""
    tol = 1e-9
    p = 1.0 + 2e-9
    c = math.cos(th); s = math.sin(th)
    bh = (a * s + b * c) * p
    W = w + f; H = h + f
    pxmin = b * p * s + tol
    pxmax = W - a * p * c - tol
    pymax = H - bh - tol
    if pxmax < pxmin or pymax < tol:
        return -1, 0.0, 0.0
    hrel = np.array([0.0, a * p * s, a * p * s + b * p * c, b * p * c])
    span = pymax - tol
    nyg = max(2, int(Ny * max(span, 0.05)) + 1)
    pys = np.empty(nyg + 64 * (int(span) + 2))
    m = 0
    for k in range(nyg):
        pys[m] = tol + span * k / (nyg - 1); m += 1
    # flush values: a block vertex level with a row boundary j + e (e in {0, f})
    for i in range(4):
        for off in (2 * tol, f + 2 * tol, -2 * tol, f - 2 * tol):
            v = off - hrel[i]
            v = v - math.floor(v)
            while v <= tol + span:
                if v >= tol:
                    pys[m] = v; m += 1
                v += 1.0
    lev = np.zeros((h + 2, MAXLV)); nlev = np.zeros(h + 2, np.int64)
    hit = np.zeros((h + 2, MAXLV), np.bool_); lo0 = np.zeros((h + 2, MAXLV)); hi0 = np.zeros((h + 2, MAXLV))
    choice = np.zeros(h + 2, np.int64)
    best = -1; bpx = 0.0; bpy = 0.0
    for t in range(m):
        py = pys[t]
        ymax = py + bh
        j0 = max(0, int(math.ceil(py - 1.0 - f - 2 * tol)))
        j1 = min(h - 1, int(math.floor(ymax + 2 * tol)))
        nloc = j1 - j0 + 1
        if nloc <= 0:
            continue
        _levels(f, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0)
        base = w * (h - nloc) + a * b
        cand = np.empty(1 + nloc * MAXLV)
        nc = 0
        cand[nc] = pxmin; nc += 1
        top = min(pxmax, pxmin + 1.0)
        for r in range(nloc):
            for q in range(nlev[r]):
                if hit[r, q]:
                    x = math.ceil(pxmin + lo0[r, q] - tol) + tol - lo0[r, q] + 1e-12
                    if x < pxmin:
                        x += 1.0
                    if x <= top:
                        cand[nc] = x; nc += 1
        for k in range(nc):
            tot = base + _dp(W, w, cand[k], nloc, lev, nlev, hit, lo0, hi0, choice)
            if tot > best:
                best = tot; bpx = cand[k]; bpy = py
    return best, bpx, bpy


def build(w, h, f, a, b, th, E=8, Ny=40):
    """explicit squares (centres, angles) of the best configuration in [0, w+f] x [0, h+f]"""
    cnt, px, py = _best_count(w, h, f, a, b, th, E, Ny)
    if cnt < 0:
        return None
    tol = TOL
    c, s = math.cos(th), math.sin(th)
    bh = (a * s + b * c) * PITCH
    W = w + f
    j0 = max(0, int(math.ceil(py - 1.0 - f - 2 * tol)))
    j1 = min(h - 1, int(math.floor(py + bh + 2 * tol)))
    nloc = j1 - j0 + 1
    lev = np.zeros((h + 2, MAXLV)); nlev = np.zeros(h + 2, np.int64)
    hit = np.zeros((h + 2, MAXLV), np.bool_); lo0 = np.zeros((h + 2, MAXLV)); hi0 = np.zeros((h + 2, MAXLV))
    choice = np.zeros(h + 2, np.int64)
    _levels(f, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0)
    _dp(W, w, px, nloc, lev, nlev, hit, lo0, hi0, choice)
    sq = []
    u = np.array([c, s]); v = np.array([-s, c]); P = np.array([px, py])
    for i in range(a):
        for j in range(b):
            q = P + (i + 0.5) * PITCH * u + (j + 0.5) * PITCH * v
            sq.append((q[0], q[1], th))
    for j in range(h):
        if j < j0:
            y0, hh, l, r = float(j), False, 0.0, 0.0
        elif j > j1:
            y0, hh, l, r = j + f, False, 0.0, 0.0
        else:
            q = choice[j - j0]
            y0 = j + lev[j - j0, q]
            hh = bool(hit[j - j0, q]); l = lo0[j - j0, q] + px; r = hi0[j - j0, q] + px
        if not hh:
            for k in range(w):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
        else:
            nl = max(0, math.floor(l - tol)); nr = max(0, math.floor(W - r - tol))
            for k in range(nl):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
            for k in range(nr):
                sq.append((W - 0.5 - k, y0 + 0.5, 0.0))
    X = np.array(sq, float)
    assert len(X) == cnt, (len(X), cnt)
    return X


def min_f(w, h, a, b, th, dm, E=6, Ny=16, iters=22, fhi=0.999):
    """smallest f < fhi with count >= w*h + dm (bisection), or None"""
    need = w * h + dm
    if _best_count(w, h, fhi, a, b, th, E, Ny)[0] < need:
        return None
    lo, hi = 0.0, fhi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _best_count(w, h, mid, a, b, th, E, Ny)[0] >= need:
            hi = mid
        else:
            lo = mid
    return hi


def _angles(count):
    special = [math.pi / 4] + [math.atan2(p, q) for p, q in ((1, 2), (1, 3), (2, 3), (1, 4), (3, 4))]
    special += [math.pi / 2 - t for t in special[1:]]
    out = list(special)
    for t in np.linspace(0.0, math.pi / 2, count + 2)[1:-1]:
        if min(abs(t - u) for u in out) > 1e-6:
            out.append(float(t))
    return out


def _gadget_job(args):
    """all (dm, f, a, b, th) gadgets for one window (w, h): coarse scan over blocks and angles, refine theta"""
    w, h, nth = args
    best = {}                                    # dm -> (f, a, b, th)
    for th in _angles(nth):
        c, s = math.cos(th), math.sin(th)
        for a in range(1, w + 2):
            for b in range(1, h + 2):
                bw = a * c + b * s; bhh = a * s + b * c
                if bw > w + 0.999 or bhh > h + 0.999 or a * b < 1:
                    continue
                # a block is useful only when it reaches close to the window's walls (else it is a smaller window)
                if bw < w - 2.0 or bhh < h - 2.0:
                    continue
                cmax = _best_count(w, h, 0.999, a, b, th, 6, 16)[0]
                for dm in range(1, cmax - w * h + 1):
                    cur = best.get(dm, (0.999, 0, 0, 0.0))[0]
                    f = min_f(w, h, a, b, th, dm, fhi=min(0.999, cur + 0.03), iters=16)
                    if f is not None and f < cur + 0.02:
                        if f < best.get(dm, (9, 0, 0, 0))[0]:
                            best[dm] = (f, a, b, th)
    # refine theta for each dm's best block (pattern search), then fine count
    out = []
    for dm, (f, a, b, th) in sorted(best.items()):
        fb = min_f(w, h, a, b, th, dm, E=10, Ny=40, iters=30, fhi=min(0.999, f + 0.03))
        if fb is None:
            fb = 0.999
        step = 0.02
        while step > 1e-6:
            moved = False
            for d in (-step, step):
                t2 = th + d
                if not 0.0 < t2 < math.pi / 2:
                    continue
                f2 = min_f(w, h, a, b, t2, dm, E=10, Ny=40, iters=30, fhi=fb)
                if f2 is not None and f2 < fb - 1e-13:
                    fb, th, moved = f2, t2, True
                    break
            if not moved:
                step *= 0.4
        if fb < 0.999:
            out.append((w, h, dm, fb, a, b, th))
    return out


def _window_path(w, h, nth):
    return os.path.join(CACHE_DIR, f'win_v{VERSION}_{nth}', f'{w}x{h}.json')


def _window_job(args):
    """_gadget_job with a per-window disk cache (so the table can be extended window by window)"""
    w, h, nth = args
    p = _window_path(w, h, nth)
    if os.path.exists(p):
        return [tuple(r) for r in json.load(open(p))]
    r = _gadget_job(args)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(r, open(tmp, 'w')); os.replace(tmp, p)
    return r


def gadget_list(verbose=False, procs=1, nth=20, wg=None, build=True):
    """[(w, h, dm, f, a, b, th)] for windows w <= h <= wg (the 8 symmetries cover h < w); per-window
    disk cache. With build=False only the cached windows are returned (run() never builds big windows)."""
    wg = wg or int(os.environ.get('NEAR_SQUARE_WG', WG))
    legacy = os.path.join(CACHE_DIR, f'gadgets_v{VERSION}_{WG}_{nth}.json')
    have = {}
    if os.path.exists(legacy):
        for r in json.load(open(legacy)):
            have.setdefault((r[0], r[1]), []).append(tuple(r))
    jobs = [(w, h, nth) for w in range(1, wg + 1) for h in range(w, wg + 1)
            if (w, h) not in have and (build or os.path.exists(_window_path(w, h, nth)))]
    jobs.sort(key=lambda j: -j[0] * j[1])
    t0 = time.time()
    if procs > 1 and jobs:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            res = pool.map(_window_job, jobs, chunksize=1)
    else:
        res = [_window_job(j) for j in jobs]
    out = [g for v in have.values() for g in v] + [g for r in res for g in r]
    if verbose:
        print(f'near_square: {len(out)} gadgets ({len(jobs)} windows computed or loaded) in {time.time() - t0:.0f} s',
              flush=True)
    return out


# --------------------------------------------------------------------------------------------- table
_AUG = {}


def augmented_table(own_dir):
    """fault_dp's own-crop table merged with our rectangle gadgets (synthetic donors SYN0 + i)"""
    ftab, src, Xo, Lo = fd.get_table(own_dir)
    key = id(ftab)
    if key in _AUG:
        return _AUG[key]
    ftab = ftab.copy(); src = src.copy(); Xo = dict(Xo)
    gl = gadget_list(wg=GMAX, build=False) + gadget_list(nth=40, wg=GMAX, build=False) + chamfer_list(build=False) + chamfer_list(nth=40, build=False)
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'near_square_gadgets.json')
    if os.path.exists(repo):                     # the committed table (so a fresh machine needs no build)
        gl += [tuple(r) for r in json.load(open(repo))]
    gl = sorted(set(tuple(g) for g in gl))
    for i, g in enumerate(gl):
        w, h, dm, f, a, b, th = g[:7]
        X = build(w, h, f, a, b, th) if len(g) == 7 else build_c(w, h, f, a, b, th, g[7:])
        if X is None or len(X) < w * h + dm:
            continue
        d = SYN0 + i
        Xo[d] = X
        smax = max(w, h)
        for s in range(8):
            Y = fd._sym(X, s)
            hh = fd._half(Y[:, 2])
            fd._scan(Y[:, 0] - hh, Y[:, 1] - hh, Y[:, 0] + hh, Y[:, 1] + hh, smax, ftab, src, d, s)
    _AUG[key] = (ftab, src, Xo, Lo)
    return _AUG[key]


def run(n: int, seconds: float, seed: int, own_dir: str):
    warnings.filterwarnings('ignore')
    del seed
    t0 = time.time()
    ftab, src, Xo, Lo = augmented_table(own_dir)
    if n not in Lo:
        return []
    out = []
    plans = fd.plan(n, own_dir, ftab, Lo[n], ks_back=2)
    # keep plans that use at least one of our gadgets first (the rest is fault_dp's own job)
    for k, (K, f, chain, Lnom) in enumerate(plans[:2]):
        X, L = fd.compose(ftab, src, Xo, K, f, chain, n)
        out.append((n, X))
        left = seconds - (time.time() - t0)
        if k == 0 and left > 2.0:
            from pack.compact import compact_rot
            Z, Lz = compact_rot(X, iters=int(min(400, max(10, 2 * left))), time_limit=0.5 * left)
            if Lz < L - 1e-12:
                out.append((n, Z))
    return out


# ------------------------------------------------------------------- chamfered blocks (corner cells cut)
# A block of a x b lattice cells with a staircase of depth c_k removed at each corner k (cells with
# i + j < c_0 at (0, 0), (a-1-i) + j < c_1 at (a, 0), (a-1-i) + (b-1-j) < c_2 at (a, b), i + (b-1-j) < c_3
# at (0, b)). Its convex hull is the rectangle with each corner replaced by a 45-degree chamfer (in lattice
# coordinates) and all removed cells lie outside that hull, so the rows are split by the hull's slab
# extent (conservative). Placement is by the hull's bounding-box lower-left corner (bx, by).
CUTS = ((1, 0, 0, 0), (1, 0, 1, 0), (0, 1, 0, 1), (1, 1, 0, 0), (1, 1, 1, 1), (2, 0, 0, 0), (2, 0, 2, 0),
        (2, 2, 2, 2), (1, 0, 0, 1), (2, 1, 2, 1), (3, 0, 0, 0), (3, 0, 3, 0))


@njit(cache=True)
def _poly0(a, b, th, c0, c1, c2, c3):
    """hull vertices (ccw) of the chamfered block rotated by th, shifted to bbox min (0, 0)"""
    p = 1.0 + 2e-9
    lx = np.empty(8); ly = np.empty(8); m = 0
    # lattice-coordinate hull, ccw from the (0,0) corner
    if c0 > 0:
        lx[m] = 0.0; ly[m] = c0; m += 1
        lx[m] = c0; ly[m] = 0.0; m += 1
    else:
        lx[m] = 0.0; ly[m] = 0.0; m += 1
    if c1 > 0:
        lx[m] = a - c1; ly[m] = 0.0; m += 1
        lx[m] = a; ly[m] = c1; m += 1
    else:
        lx[m] = a; ly[m] = 0.0; m += 1
    if c2 > 0:
        lx[m] = a; ly[m] = b - c2; m += 1
        lx[m] = a - c2; ly[m] = b; m += 1
    else:
        lx[m] = a; ly[m] = b; m += 1
    if c3 > 0:
        lx[m] = c3; ly[m] = b; m += 1
        lx[m] = 0.0; ly[m] = b - c3; m += 1
    else:
        lx[m] = 0.0; ly[m] = b; m += 1
    c = math.cos(th); s = math.sin(th)
    vx = np.empty(m); vy = np.empty(m)
    for i in range(m):
        vx[i] = (lx[i] * c - ly[i] * s) * p
        vy[i] = (lx[i] * s + ly[i] * c) * p
    mx = vx.min(); my = vy.min()
    for i in range(m):
        vx[i] -= mx; vy[i] -= my
    return vx, vy, -mx, -my                     # (-mx, -my): lattice origin in the shifted frame


@njit(cache=True)
def _pext(vx, vy, y0, y1):
    lo = 1e18; hi = -1e18
    n = len(vx)
    for i in range(n):
        j = (i + 1) % n
        xa = vx[i]; ya = vy[i]; xb = vx[j]; yb = vy[j]
        if ya > yb:
            xa, xb = xb, xa
            ya, yb = yb, ya
        if yb < y0 or ya > y1:
            continue
        dy = yb - ya
        if dy < 1e-15:
            lo = min(lo, xa, xb); hi = max(hi, xa, xb)
            continue
        t0 = max(0.0, (y0 - ya) / dy)
        t1 = min(1.0, (y1 - ya) / dy)
        x0 = xa + t0 * (xb - xa)
        x1 = xa + t1 * (xb - xa)
        lo = min(lo, x0, x1); hi = max(hi, x0, x1)
    return lo <= hi, lo, hi


@njit(cache=True)
def _levels_p(f, vx0, vy0, by, E, j0, nloc, lev, nlev, hit, lo0, hi0):
    tol = 1e-9
    vy = vy0 + by
    tmp = np.empty(MAXLV)
    for r in range(nloc):
        j = j0 + r
        m = 0
        for q in range(E + 1):
            tmp[m] = f * q / E; m += 1
        for i in range(len(vy)):
            for e in (vy[i] - j - 1.0 - 2 * tol, vy[i] - j + 2 * tol):
                if e > 0.0 and e < f and m < MAXLV:
                    tmp[m] = e; m += 1
        srt = np.sort(tmp[:m])
        k = 0
        for t in range(m):
            if k == 0 or srt[t] > lev[r, k - 1] + 1e-13:
                lev[r, k] = srt[t]; k += 1
        nlev[r] = k
        for q in range(k):
            y0 = j + lev[r, q]
            hh, l, u = _pext(vx0, vy, y0 - tol, y0 + 1.0 + tol)
            hit[r, q] = hh; lo0[r, q] = l; hi0[r, q] = u


@njit(cache=True)
def _best_count_c(w, h, f, a, b, th, c0, c1, c2, c3, E, Ny):
    """as _best_count for the chamfered block; returns (count, bx, by)"""
    tol = 1e-9
    vx0, vy0, ox, oy = _poly0(a, b, th, c0, c1, c2, c3)
    bw = vx0.max(); bh = vy0.max()
    ncell = a * b - (c0 * (c0 + 1) + c1 * (c1 + 1) + c2 * (c2 + 1) + c3 * (c3 + 1)) // 2
    W = w + f; H = h + f
    bxmin = tol; bxmax = W - bw - tol; bymax = H - bh - tol
    if bxmax < bxmin or bymax < tol:
        return -1, 0.0, 0.0
    span = bymax - tol
    nyg = max(2, int(Ny * max(span, 0.05)) + 1)
    nv = len(vy0)
    pys = np.empty(nyg + 4 * nv * (int(span) + 2))
    m = 0
    for k in range(nyg):
        pys[m] = tol + span * k / (nyg - 1); m += 1
    for i in range(nv):
        for off in (2 * tol, f + 2 * tol, -2 * tol, f - 2 * tol):
            v = off - vy0[i]
            v = v - math.floor(v)
            while v <= tol + span:
                if v >= tol and m < len(pys):
                    pys[m] = v; m += 1
                v += 1.0
    lev = np.zeros((h + 2, MAXLV)); nlev = np.zeros(h + 2, np.int64)
    hit = np.zeros((h + 2, MAXLV), np.bool_); lo0 = np.zeros((h + 2, MAXLV)); hi0 = np.zeros((h + 2, MAXLV))
    choice = np.zeros(h + 2, np.int64)
    best = -1; bbx = 0.0; bby = 0.0
    for t in range(m):
        by = pys[t]
        j0 = max(0, int(math.ceil(by - 1.0 - f - 2 * tol)))
        j1 = min(h - 1, int(math.floor(by + bh + 2 * tol)))
        nloc = j1 - j0 + 1
        if nloc <= 0:
            continue
        _levels_p(f, vx0, vy0, by, E, j0, nloc, lev, nlev, hit, lo0, hi0)
        base = w * (h - nloc) + ncell
        cand = np.empty(1 + nloc * MAXLV)
        nc = 0
        cand[nc] = bxmin; nc += 1
        top = min(bxmax, bxmin + 1.0)
        for r in range(nloc):
            for q in range(nlev[r]):
                if hit[r, q]:
                    x = math.ceil(bxmin + lo0[r, q] - tol) + tol - lo0[r, q] + 1e-12
                    if x < bxmin:
                        x += 1.0
                    if x <= top:
                        cand[nc] = x; nc += 1
        for k in range(nc):
            tot = base + _dp(W, w, cand[k], nloc, lev, nlev, hit, lo0, hi0, choice)
            if tot > best:
                best = tot; bbx = cand[k]; bby = by
    return best, bbx, bby


def build_c(w, h, f, a, b, th, cuts, E=8, Ny=40):
    c0, c1, c2, c3 = cuts
    cnt, bx, by = _best_count_c(w, h, f, a, b, th, c0, c1, c2, c3, E, Ny)
    if cnt < 0:
        return None
    tol = TOL
    vx0, vy0, ox, oy = _poly0(a, b, th, c0, c1, c2, c3)
    bh = vy0.max()
    W = w + f
    j0 = max(0, int(math.ceil(by - 1.0 - f - 2 * tol)))
    j1 = min(h - 1, int(math.floor(by + bh + 2 * tol)))
    nloc = j1 - j0 + 1
    lev = np.zeros((h + 2, MAXLV)); nlev = np.zeros(h + 2, np.int64)
    hit = np.zeros((h + 2, MAXLV), np.bool_); lo0 = np.zeros((h + 2, MAXLV)); hi0 = np.zeros((h + 2, MAXLV))
    choice = np.zeros(h + 2, np.int64)
    _levels_p(f, vx0, vy0, by, E, j0, nloc, lev, nlev, hit, lo0, hi0)
    _dp(W, w, bx, nloc, lev, nlev, hit, lo0, hi0, choice)
    c, s = math.cos(th), math.sin(th)
    u = np.array([c, s]); v = np.array([-s, c]); P = np.array([bx + ox, by + oy])
    sq = []
    for i in range(a):
        for j in range(b):
            if i + j < c0 or (a - 1 - i) + j < c1 or (a - 1 - i) + (b - 1 - j) < c2 or i + (b - 1 - j) < c3:
                continue
            q = P + (i + 0.5) * PITCH * u + (j + 0.5) * PITCH * v
            sq.append((q[0], q[1], th))
    for j in range(h):
        if j < j0:
            y0, hh, l, r = float(j), False, 0.0, 0.0
        elif j > j1:
            y0, hh, l, r = j + f, False, 0.0, 0.0
        else:
            q = choice[j - j0]
            y0 = j + lev[j - j0, q]
            hh = bool(hit[j - j0, q]); l = lo0[j - j0, q] + bx; r = hi0[j - j0, q] + bx
        if not hh:
            for k in range(w):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
        else:
            nl = max(0, math.floor(l - tol)); nr = max(0, math.floor(W - r - tol))
            for k in range(nl):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
            for k in range(nr):
                sq.append((W - 0.5 - k, y0 + 0.5, 0.0))
    X = np.array(sq, float)
    assert len(X) == cnt, (len(X), cnt)
    return X


def min_f_c(w, h, a, b, th, cuts, dm, E=6, Ny=16, iters=22, fhi=0.999):
    need = w * h + dm
    if _best_count_c(w, h, fhi, a, b, th, *cuts, E, Ny)[0] < need:
        return None
    lo, hi = 0.0, fhi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _best_count_c(w, h, mid, a, b, th, *cuts, E, Ny)[0] >= need:
            hi = mid
        else:
            lo = mid
    return hi


def _gadget_job_c(args):
    """chamfered-block gadgets for one window: (w, h, dm, f, a, b, th, c0, c1, c2, c3)"""
    w, h, nth = args
    best = {}
    for th in _angles(nth):
        for cuts in CUTS:
            for a in range(3, w + 3):
                for b in range(3, h + 3):
                    if max(cuts[0] + cuts[1], cuts[2] + cuts[3]) >= a or max(cuts[0] + cuts[3], cuts[1] + cuts[2]) >= b:
                        continue
                    vx0, vy0, _, _ = _poly0(a, b, th, *cuts)
                    bw, bhh = vx0.max(), vy0.max()
                    if bw > w + 0.999 or bhh > h + 0.999 or bw < w - 2.0 or bhh < h - 2.0:
                        continue
                    cmax = _best_count_c(w, h, 0.999, a, b, th, *cuts, 6, 16)[0]
                    for dm in range(1, cmax - w * h + 1):
                        cur = best.get(dm, (0.999,))[0]
                        f = min_f_c(w, h, a, b, th, cuts, dm, fhi=min(0.999, cur + 0.03), iters=16)
                        if f is not None and f < cur:
                            best[dm] = (f, a, b, th, cuts)
    out = []
    for dm, (f, a, b, th, cuts) in sorted(best.items()):
        fb = min_f_c(w, h, a, b, th, cuts, dm, E=10, Ny=40, iters=30, fhi=min(0.999, f + 0.03)) or 0.999
        step = 0.02
        while step > 1e-6:
            moved = False
            for d in (-step, step):
                t2 = th + d
                if not 0.0 < t2 < math.pi / 2:
                    continue
                f2 = min_f_c(w, h, a, b, t2, cuts, dm, E=10, Ny=40, iters=30, fhi=fb)
                if f2 is not None and f2 < fb - 1e-13:
                    fb, th, moved = f2, t2, True
                    break
            if not moved:
                step *= 0.4
        if fb < 0.999:
            out.append((w, h, dm, fb, a, b, th) + tuple(cuts))
    return out


def _window_job_c(args):
    w, h, nth = args
    p = os.path.join(CACHE_DIR, f'cwin_v{VERSION}_{nth}', f'{w}x{h}.json')
    if os.path.exists(p):
        return [tuple(r) for r in json.load(open(p))]
    r = _gadget_job_c(args)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + f'.{os.getpid()}.tmp'
    json.dump(r, open(tmp, 'w')); os.replace(tmp, p)
    return r


def chamfer_list(wg=CWG, nth=16, procs=1, build=True, verbose=False):
    jobs = [(w, h, nth) for w in range(2, wg + 1) for h in range(w, wg + 1)
            if build or os.path.exists(os.path.join(CACHE_DIR, f'cwin_v{VERSION}_{nth}', f'{w}x{h}.json'))]
    jobs.sort(key=lambda j: -j[0] * j[1])
    t0 = time.time()
    if procs > 1 and jobs:
        from multiprocessing import Pool
        with Pool(procs) as pool:
            res = pool.map(_window_job_c, jobs, chunksize=1)
    else:
        res = [_window_job_c(j) for j in jobs]
    out = [g for r in res for g in r]
    if verbose:
        print(f'near_square: {len(out)} chamfer gadgets ({len(jobs)} windows) in {time.time() - t0:.0f} s', flush=True)
    return out
