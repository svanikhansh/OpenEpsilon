"""block_scan: a rotated a x b block of unit squares inside an upright row grid (k^2 + d family).

What it does
  Box [0,S]^2 with K = floor(S) rows of upright unit squares; row j occupies the band [j+e_j, j+1+e_j],
  0 <= e_0 <= e_1 <= ... <= f = S - K (rows may slide up into the slack f, never cross). One block of a x b
  unit squares rotated by theta sits with its lowest vertex at (px, py). A row whose band meets the block is
  split by the block's x-extent [lo, hi] in that band: floor(lo) + floor(S - hi) squares; other rows hold K.
  For each (a, b, theta) we maximise the count over (px, py, e) and bisect the smallest S with count >= n,
  then build explicit coordinates and squeeze them with our rotating LP compactor (pack.compact.compact_rot).

  Own design choices (differ from the public scan whose idea we follow):
  * no full-column parameter: c full upright columns at one side give exactly the same count as c = 0
    (floor(S - c - hi) + c = floor(S - hi)), so it is dropped;
  * row offsets are a monotone DP (not only J1 bottom-aligned + J2 top-aligned rows); each row's levels are a
    uniform grid of [0, f] plus the levels that make the band flush with a block vertex;
  * px is exact, not gridded: the count is invariant under px -> px + 1 and is maximal right after some
    row's left part gains a square, so the candidates are px_min and px = m - lo_j (one per row/level);
  * py uses a grid of [0, 2) (y-periodicity + mirror symmetry make that complete) plus the vertex-flush values;
  * all tests carry a clearance tol = 1e-9 and the block pitch is 1 + 2e-9, so every built packing is
    strictly overlap-free before compaction (no tilted exact contacts).
  Because the count is invariant under integer shifts, the gain (count - K^2) for a given f does not depend
  on K once K exceeds the block size by ~3: one configuration serves the whole k^2 + d column.

Source credit (ideas only, no code copied): goodpjw2008 tools/block_scan.py and diamond_scan2.py docstrings
  (Kaggle dataset "squares-in-squares-union-register-packings": rotated block / 45-degree diamond in an upright
  grid, rows split by the block); Kearney & Shiu 2002 (tilted blocks in strip packings); Gobel 1979 (45-degree
  constructions for k^2 + small n). Implementation is ours.

Expected use: n = K^2 + d, d = 1..~8, K roughly 8..30 (where our own side exceeds K + f_d of this family).
Cost per call: ~5-40 s of scan + refine (numba, single thread) + compact_rot on the built packing (budget
  share 35%); respects `seconds`.
"""
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

TOL = 1e-9          # clearance kept in every count test
PITCH = 1.0 + 2e-9  # block cell pitch (keeps block squares apart)
MAXLV = 40          # max levels per row
COARSE_SLACK = 0.04


@njit(cache=True)
def _slab_extent(vx, vy, y0, y1):
    """x-range of the convex quad (vx, vy) intersected with the slab y0 <= y <= y1."""
    lo = 1e18
    hi = -1e18
    for i in range(4):
        j = (i + 1) % 4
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
def _quad(a, b, th, px, py):
    p = 1.0 + 2e-9
    c = math.cos(th); s = math.sin(th)
    vx = np.empty(4); vy = np.empty(4)
    vx[0] = px; vy[0] = py
    vx[1] = px + a * p * c; vy[1] = py + a * p * s
    vx[2] = px + a * p * c - b * p * s; vy[2] = py + a * p * s + b * p * c
    vx[3] = px - b * p * s; vy[3] = py + b * p * c
    return vx, vy


@njit(cache=True)
def _levels(S, K, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0):
    """fill per-row levels (sorted) and slab extents at px = 0 for local rows j0..j0+nloc-1"""
    tol = 1e-9
    f = S - K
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
            h, l, u = _slab_extent(vx, vy, y0 - tol, y0 + 1.0 + tol)
            hit[r, q] = h; lo0[r, q] = l; hi0[r, q] = u


@njit(cache=True)
def _dp(S, K, px, nloc, lev, nlev, hit, lo0, hi0, choice):
    """max row-squares over monotone level choices for the local rows; fills choice (level index per row)"""
    tol = 1e-9
    NEG = -(10 ** 9)
    best = np.full((nloc, MAXLV), NEG, np.int64)
    arg = np.zeros((nloc, MAXLV), np.int64)
    for r in range(nloc):
        for q in range(nlev[r]):
            if hit[r, q]:
                l = lo0[r, q] + px - tol
                u = S - (hi0[r, q] + px) - tol
                c = (int(math.floor(l)) if l > 0.0 else 0) + (int(math.floor(u)) if u > 0.0 else 0)
            else:
                c = K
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
def _best_count(S, K, a, b, th, E, Ny):
    """max total count at side S for block (a, b, th); returns (count, px, py)"""
    tol = 1e-9
    p = 1.0 + 2e-9
    c = math.cos(th); s = math.sin(th)
    bw = (a * c + b * s) * p; bh = (a * s + b * c) * p
    f = S - K
    pxmin = b * p * s + tol
    pxmax = S - a * p * c - tol
    pymax = S - bh - tol
    if pxmax < pxmin or pymax < tol or K < 1:
        return -1, 0.0, 0.0
    hrel = np.array([0.0, a * p * s, a * p * s + b * p * c, b * p * c])
    ny_extra = 32
    pys = np.empty(Ny + ny_extra)
    m = 0
    span = min(2.0, pymax - tol)
    for k in range(Ny):
        pys[m] = tol + span * k / max(Ny - 1, 1); m += 1
    for i in range(4):
        for off in (2 * tol, f + 2 * tol, -2 * tol, f - 2 * tol):
            v = off - hrel[i]
            v = v - math.floor(v)
            for sh in (0.0, 1.0):
                w = v + sh
                if w >= tol and w <= tol + span:
                    pys[m] = w; m += 1
    lev = np.zeros((K + 2, MAXLV)); nlev = np.zeros(K + 2, np.int64)
    hit = np.zeros((K + 2, MAXLV), np.bool_); lo0 = np.zeros((K + 2, MAXLV)); hi0 = np.zeros((K + 2, MAXLV))
    choice = np.zeros(K + 2, np.int64)
    best = -1; bpx = 0.0; bpy = 0.0
    for t in range(m):
        py = pys[t]
        ymax = py + bh
        j0 = max(0, int(math.ceil(py - 1.0 - f - 2 * tol)))
        j1 = min(K - 1, int(math.floor(ymax + 2 * tol)))
        nloc = j1 - j0 + 1
        if nloc <= 0:
            continue
        _levels(S, K, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0)
        base = K * (K - nloc) + a * b
        # px candidates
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
            tot = base + _dp(S, K, cand[k], nloc, lev, nlev, hit, lo0, hi0, choice)
            if tot > best:
                best = tot; bpx = cand[k]; bpy = py
    return best, bpx, bpy


def min_side(n, K, a, b, th, E, Ny, s_hi, iters=24):
    """smallest S in (K, s_hi] with count >= n (bisection), or None"""
    cnt, px, py = _best_count(s_hi, K, a, b, th, E, Ny)
    if cnt < n:
        return None
    lo, hi = float(K), s_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _best_count(mid, K, a, b, th, E, Ny)[0] >= n:
            hi = mid
        else:
            lo = mid
    return hi


def build(S, K, a, b, th, E, Ny):
    """explicit coordinates for the best configuration at side S: (X, count)"""
    cnt, px, py = _best_count(S, K, a, b, th, E, Ny)
    if cnt < 0:
        return None, cnt
    tol = TOL
    f = S - K
    c, s = math.cos(th), math.sin(th)
    bh = (a * s + b * c) * PITCH
    j0 = max(0, int(math.ceil(py - 1.0 - f - 2 * tol)))
    j1 = min(K - 1, int(math.floor(py + bh + 2 * tol)))
    nloc = j1 - j0 + 1
    lev = np.zeros((K + 2, MAXLV)); nlev = np.zeros(K + 2, np.int64)
    hit = np.zeros((K + 2, MAXLV), np.bool_); lo0 = np.zeros((K + 2, MAXLV)); hi0 = np.zeros((K + 2, MAXLV))
    choice = np.zeros(K + 2, np.int64)
    _levels(S, K, a, b, th, py, E, j0, nloc, lev, nlev, hit, lo0, hi0)
    _dp(S, K, px, nloc, lev, nlev, hit, lo0, hi0, choice)
    sq = []
    u = np.array([c, s]); v = np.array([-s, c]); P = np.array([px, py])
    for i in range(a):
        for j in range(b):
            q = P + (i + 0.5) * PITCH * u + (j + 0.5) * PITCH * v
            sq.append((q[0], q[1], th))
    for j in range(K):
        if j < j0:
            y0, h, l, r = float(j), False, 0.0, 0.0
        elif j > j1:
            y0, h, l, r = j + f, False, 0.0, 0.0
        else:
            q = choice[j - j0]
            y0 = j + lev[j - j0, q]
            h = bool(hit[j - j0, q]); l = lo0[j - j0, q] + px; r = hi0[j - j0, q] + px
        if not h:
            for k in range(K):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
        else:
            nl = max(0, math.floor(l - tol)); nr = max(0, math.floor(S - r - tol))
            for k in range(nl):
                sq.append((k + 0.5, y0 + 0.5, 0.0))
            for k in range(nr):
                sq.append((S - 0.5 - k, y0 + 0.5, 0.0))
    X = np.array(sq, float)
    return X, len(X)


def _drop_to(X, n, nblock):
    """remove surplus upright squares, the ones farthest from the block first"""
    if len(X) <= n:
        return X
    cb = X[:nblock, :2].mean(0)
    d = np.hypot(X[nblock:, 0] - cb[0], X[nblock:, 1] - cb[1])
    keep = np.argsort(-d)[len(X) - n:]
    return np.vstack([X[:nblock], X[nblock:][np.sort(keep)]])


def _angles(count):
    """special angles first (45 deg, small rational slopes), then a uniform grid of (0, pi/2)"""
    special = [math.pi / 4] + [math.atan2(p, q) for p, q in ((1, 2), (1, 3), (2, 3), (1, 4), (3, 4))]
    special += [math.pi / 2 - t for t in special[1:]]
    out = list(special)
    for t in np.linspace(0.0, math.pi / 2, count + 2)[1:-1]:
        if min(abs(t - u) for u in out) > 1e-6:
            out.append(float(t))
    return out


def scan(n, K, s_hi, deadline, amax=8, bmax=8, abmax=64, nth=24, E=4, Ny=10, slack=0.03):
    """coarse scan: per (a, b, theta) the bisected min side; returns sorted [(S, a, b, th)].
    Configs that cannot get within `slack` of the best side so far are pruned by one count test."""
    out = []
    best = s_hi
    for th in _angles(nth):
        for a in range(1, amax + 1):
            for b in range(1, bmax + 1):
                if a * b > abmax:
                    continue
                if time.time() > deadline:
                    out.sort(); return out
                S = min_side(n, K, a, b, th, E, Ny, min(s_hi, best + slack), iters=16)
                if S is not None:
                    out.append((S, a, b, th))
                    best = min(best, S)
    out.sort()
    return out


def refine(n, K, cfg, s_hi, deadline, E=10, Ny=40):
    """pattern search on theta around a config using the fine count; returns (S, a, b, th)"""
    S0, a, b, th = cfg
    best = min_side(n, K, a, b, th, E, Ny, min(s_hi, S0 + 0.05), iters=30)
    if best is None:
        best = S0 + 0.05
        if best > s_hi:
            return cfg
    step = 0.02
    while step > 2e-6 and time.time() < deadline:
        moved = False
        for d in (-step, step):
            t2 = th + d
            if not 0.0 < t2 < math.pi / 2:
                continue
            S2 = min_side(n, K, a, b, t2, E, Ny, best, iters=30)
            if S2 is not None and S2 < best - 1e-13:
                best, th, moved = S2, t2, True
                break
        if not moved:
            step *= 0.4
    return (best, a, b, th)


def run(n, seconds, seed, own_dir):
    from pack.compact import compact_rot, side, true_min_slack
    from pack.tighten import finalize
    t0 = time.time()
    rng = np.random.default_rng(seed)
    K = int(math.isqrt(n))
    if K * K == n or K < 3:
        return []
    jp = f'{own_dir}/n{n:04d}.json'
    own = float(json.load(open(jp))['L']) if os.path.exists(jp) else K + 1.0
    # the coarse count overestimates the side by up to ~0.03 (py / level grid), so scan a bit above own
    s_hi = min(K + 0.9999, own + COARSE_SLACK if own > K else K + 0.9999)
    t_scan = t0 + 0.40 * seconds
    cfgs = scan(n, K, s_hi, t_scan)
    if not cfgs:  # nothing beats own: scan the whole range so callers still see the family's best
        cfgs = scan(n, K, K + 0.9999, t_scan + 0.10 * seconds)
    if not cfgs:
        return []
    # keep the best few distinct (a, b) and refine them
    top, seen = [], set()
    order = list(range(len(cfgs)))
    for i in order:
        S, a, b, th = cfgs[i]
        key = (a, b)
        if key in seen:
            continue
        seen.add(key); top.append(cfgs[i])
        if len(top) >= 4:
            break
    t_ref = t0 + 0.65 * seconds
    ref = []
    for k, c in enumerate(top):
        dl = time.time() + max(0.0, (t_ref - time.time()) / (len(top) - k))
        ref.append(refine(n, K, c, K + 0.9999, dl))
    ref.sort()
    out = []
    for S, a, b, th in ref[:3]:
        X, cnt = build(S, K, a, b, th, 10, 40)
        if X is None or cnt < n:
            continue
        Xn = _drop_to(X, n, a * b)
        rem = t0 + seconds - time.time()
        try:
            Xc, _ = compact_rot(Xn, time_limit=max(1.0, 0.35 * rem))
            # a time-limited compaction can end slightly overlapping: compare after the margin repair
            Lc = finalize(Xc)[1] if true_min_slack(Xc) < 0 else side(Xc)
            out.append((n, Xc if Lc < side(Xn) else Xn))
        except Exception:
            out.append((n, Xn))
        if cnt > n:
            out.append((cnt, X))
        if time.time() > t0 + seconds:
            break
    return out
