"""Fault-line gadget composition (mechanism 14 in private/research/public_methods.md).

What it does: builds n = K^2 + D squares in a box of side K + F (F < 1) from OUR packings only.
  * Lower-left continent S: upright cells (i, j) at [i, i+1] x [j, j+1] for the cells below/left of a
    monotone lattice path from (0, K) to (K, 0) (the fault). Upper-right continent U: the remaining cells,
    shifted by (F, F). S and U never overlap for any monotone path (a conflict would need a U cell <= an
    S cell componentwise), so the path is free.
  * Gadgets: at some steps the path crosses a w x h cell window diagonally (top-left corner to bottom-right
    corner). The window's free box [a, a+w+F] x [b, b+h+F] holds a crop of one of our own packings:
    w*h + dm squares that fit in [0, w+f] x [0, h+f] (f <= F). So every gadget adds dm squares.
  * Donor-gadget table: for every own packing (private/own), each of its 8 symmetries (4 corners x
    transpose), every window w x h, the w*h + dm squares of smallest overhang r = max(0, xmax-w, ymax-h);
    f is that order statistic. Kept per (w, h, dm, corner class): the minimum f. Corner class records
    whether the gadget leaves its bottom-right / top-left F x F tip region empty (needed when two gadgets
    meet corner to corner).
  * DP over the chain: state (columns used, rows used, last gadget's bottom-right tip clean); seams between
    consecutive gadgets: X (one lattice column), Y (one lattice row) or 0 (corners touch; allowed only if
    the earlier gadget's bottom-right tip or the later one's top-left tip is clean). Maximises D for a
    threshold F; a binary search over the table's f values gives the smallest F with D >= n - K^2.
  * Explicit coordinates (gadget m offset by E (1+m) in x and E (M-m) in y so every seam has a gap >= E,
    Deotte's offset rule), surplus squares dropped, then pack.compact.compact_rot.
Every composed packing is pair-feasible with gaps >= E = 1e-9 before compaction (tested with geom.min_sep).

Source credit (idea only; read the docstring and comments of goodpjw2008's tools/fault_dp2.py as data,
no code copied): Chris Deotte's fault-line composition (two lattice continents offset by F along the
anti-diagonal, gadget chain with seam modes 0 / X / Y, crop by overhang order statistic, offset rule).
The extraction, the tip classes, the DP and the composition are our own implementation.

Expected use: n = K^2 + D with K = floor(own side) (also tried K - 1), every n with non-integer own side.
It generalises our border-growth closure (a single gadget = a whole own donor) to chains of corner crops,
so it pays mostly where several small dense gadgets fit along the diagonal (D small or medium relative
to K). Cost per call: the donor table is built once per process (numba, ~60 s over 1000 own packings,
cached in memory and on disk under FAULT_DP_CACHE keyed by the own sides); after that a call is ~0.05-0.5 s
of DP (binary search over f) plus one compact_rot for the remaining budget (it can overshoot by ~15% at
n ~ 600). Single process.
Test (2026-12-27, own as of then): the raw composition beat our own side on 402 of 999 sizes, all 402
verified after pack.tighten.finalize (official metric, both read modes), score gain -0.4485 in total.
Most wins are chains of the 5-in-(2 + 1/sqrt 2) gadget (side K + 0.7071, the classical k^2 + j family);
the rest use crops of larger own donors (e.g. n = 600 from two 5x18 crops of own n = 808).
"""
import hashlib
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from numba import njit

WMAX = 32          # window side cap (K <= 31 for n <= 1000)
DMAX = 64          # surplus cap per gadget
RCUT = 0.999       # squares with overhang >= RCUT are never selected (f < 1 is required)
CLEAN = 0.9995     # a tip >= CLEAN cannot meet a partner tip (partner extents are <= f < RCUT)
E = 1e-9           # seam / wall offset
CACHE_DIR = os.environ.get('FAULT_DP_CACHE',
                           '/private/tmp/claude-501/s/911471947173/scratchpad/mech_fault_dp')

_TABLE = {}


# ----------------------------------------------------------------------------------------------- table
def _half(t):
    return 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def _sym(X, s):
    """symmetry s (bit0 flip x, bit1 flip y, bit2 transpose); returns X' with bbox min at the origin"""
    x, y, t = X[:, 0].copy(), X[:, 1].copy(), X[:, 2].copy()
    par = 0
    if s & 1:
        x = -x; par ^= 1
    if s & 2:
        y = -y; par ^= 1
    if s & 4:
        x, y = y, x; par ^= 1
    if par:
        t = -t
    h = _half(t)
    x = x - (x - h).min(); y = y - (y - h).min()
    return np.stack([x, y, t], 1)


@njit(cache=True)
def _select(xmin, ymin, xmax, ymax, w, h):
    """overhang r per square and the stable ascending order of the squares with r < RCUT"""
    n = len(xmax)
    r = np.empty(n)
    for i in range(n):
        v = max(xmax[i] - w, ymax[i] - h)
        r[i] = v if v > 0.0 else 0.0
    order = np.argsort(r, kind='mergesort')
    cnt = 0
    while cnt < n and r[order[cnt]] < RCUT:
        cnt += 1
    return r, order, cnt


@njit(cache=True)
def _scan(xmin, ymin, xmax, ymax, smax, ftab, src, donor, sym):
    """update ftab[w, h, dm, cls] (min f) and src[..] = (donor, sym) for one donor symmetry"""
    W = ftab.shape[0] - 1
    D = ftab.shape[2] - 1
    for w in range(1, min(smax, W) + 1):
        for h in range(1, min(smax, W) + 1):
            r, order, cnt = _select(xmin, ymin, xmax, ymax, float(w), float(h))
            if cnt <= w * h:
                continue
            tbr = 1e9; ebr = 0.0; ttl = 1e9; etl = 0.0
            for k in range(cnt):
                i = order[k]
                if xmax[i] > w + 1e-12:
                    tbr = min(tbr, ymin[i]); ebr = max(ebr, xmax[i] - w)
                if ymax[i] > h + 1e-12:
                    ttl = min(ttl, xmin[i]); etl = max(etl, ymax[i] - h)
                c = k + 1
                dm = c - w * h
                if dm < 1 or dm > D:
                    continue
                f = r[i]
                cls = 0
                if ebr == 0.0 or tbr >= CLEAN:
                    cls |= 1
                if etl == 0.0 or ttl >= CLEAN:
                    cls |= 2
                if f < ftab[w, h, dm, cls]:
                    ftab[w, h, dm, cls] = f
                    src[w, h, dm, cls, 0] = donor
                    src[w, h, dm, cls, 1] = sym


def _load_own(own_dir):
    X = {}; L = {}
    for n in range(1, 1001):
        p = f'{own_dir}/n{n:04d}.csv'
        if not os.path.exists(p):
            continue
        X[n] = pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)
        L[n] = float(json.load(open(f'{own_dir}/n{n:04d}.json'))['L'])
    return X, L


def get_table(own_dir, verbose=False):
    """(ftab, src, Xown, Lown); built once per own_dir state, cached in memory and on disk"""
    Xo, Lo = _load_own(own_dir)
    key = hashlib.sha1(json.dumps(sorted((n, repr(v)) for n, v in Lo.items())).encode()).hexdigest()[:16]
    if key in _TABLE:
        return _TABLE[key]
    path = os.path.join(CACHE_DIR, f'table_{key}.npz')
    if os.path.exists(path):
        z = np.load(path)
        _TABLE[key] = (z['ftab'], z['src'], Xo, Lo)
        return _TABLE[key]
    t0 = time.time()
    ftab = np.full((WMAX + 1, WMAX + 1, DMAX + 1, 4), np.inf)
    src = np.full((WMAX + 1, WMAX + 1, DMAX + 1, 4, 2), -1, dtype=np.int64)
    for n, X in Xo.items():
        smax = int(math.floor(Lo[n] + 1e-9))
        if Lo[n] - smax < 1e-9 or n < 2:       # integer sides (grids) give no gadget with f < 1
            continue
        for s in range(8):
            Y = _sym(X, s)
            hh = _half(Y[:, 2])
            _scan(Y[:, 0] - hh, Y[:, 1] - hh, Y[:, 0] + hh, Y[:, 1] + hh, smax, ftab, src, n, s)
    if verbose:
        print(f'fault_dp table built in {time.time() - t0:.1f} s', flush=True)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        tmp = path + '.tmp.npz'
        np.savez(tmp, ftab=ftab, src=src)
        os.replace(tmp, path)
    except OSError:
        pass
    _TABLE[key] = (ftab, src, Xo, Lo)
    return _TABLE[key]


def gadget_squares(Xo, donor, sym, w, h, dm):
    """explicit squares of a table gadget in its box coordinates [0, w+f] x [0, h+f]"""
    Y = _sym(Xo[donor], sym)
    hh = _half(Y[:, 2])
    r, order, cnt = _select(Y[:, 0] - hh, Y[:, 1] - hh, Y[:, 0] + hh, Y[:, 1] + hh, float(w), float(h))
    return Y[order[:w * h + dm]]


# ------------------------------------------------------------------------------------------------- DP
def _types(ftab, F):
    """dm[w, h, cls] = largest dm with f <= F among gadgets at least as clean as cls (-1 if none)"""
    ok = ftab <= F                                       # (W, H, D, 4)
    eff = np.zeros_like(ok)
    eff[..., 0] = ok.any(-1)
    eff[..., 1] = ok[..., 1] | ok[..., 3]
    eff[..., 2] = ok[..., 2] | ok[..., 3]
    eff[..., 3] = ok[..., 3]
    D = ftab.shape[2]
    dmidx = np.arange(D)[None, None, :, None]
    dm = np.where(eff, dmidx, -1).max(2)                 # (W, H, 4)
    return dm.astype(np.int64)


@njit(cache=True)
def _dp(dm, K):
    """best[c, r, b]: max surplus with c columns, r rows used, b = last gadget's BR tip clean.
    par[c, r, b] = (pc, pr, pb, w, h, cls, seam) with pc = -1 for the first gadget."""
    best = np.full((K + 2, K + 2, 2), -1, dtype=np.int64)
    par = np.full((K + 2, K + 2, 2, 7), -1, dtype=np.int64)
    W = dm.shape[0] - 1
    for w in range(1, min(W, K) + 1):
        for h in range(1, min(W, K) + 1):
            for cls in range(4):
                v = dm[w, h, cls]
                if v < 1:
                    continue
                b = cls & 1
                if v > best[w, h, b]:
                    best[w, h, b] = v
                    par[w, h, b, 0] = -1; par[w, h, b, 3] = w; par[w, h, b, 4] = h; par[w, h, b, 5] = cls
    for c in range(1, K + 1):
        for r in range(1, K + 1):
            for b in range(2):
                cur = best[c, r, b]
                if cur < 0:
                    continue
                for w in range(1, min(W, K - c) + 1):
                    for h in range(1, min(W, K - r) + 1):
                        for cls in range(4):
                            v = dm[w, h, cls]
                            if v < 1:
                                continue
                            nb = cls & 1
                            for seam in range(3):
                                if seam == 0:
                                    if not (b == 1 or (cls & 2)):
                                        continue
                                    c2 = c + w; r2 = r + h
                                elif seam == 1:
                                    c2 = c + w + 1; r2 = r + h
                                else:
                                    c2 = c + w; r2 = r + h + 1
                                if c2 > K or r2 > K:
                                    continue
                                if cur + v > best[c2, r2, nb]:
                                    best[c2, r2, nb] = cur + v
                                    par[c2, r2, nb, 0] = c; par[c2, r2, nb, 1] = r; par[c2, r2, nb, 2] = b
                                    par[c2, r2, nb, 3] = w; par[c2, r2, nb, 4] = h; par[c2, r2, nb, 5] = cls
                                    par[c2, r2, nb, 6] = seam
    return best, par


def _chain(best, par, K, need):
    """reconstruct the chain with surplus >= need (fewest columns + rows among those); None if none"""
    pick = None
    for c in range(K + 1):
        for r in range(K + 1):
            for b in range(2):
                v = best[c, r, b]
                if v >= need and (pick is None or (c + r, -v) < (pick[0] + pick[1], -best[pick]) ):
                    pick = (c, r, b)
    if pick is None:
        return None
    chain = []
    c, r, b = pick
    while True:
        pc, pr, pb, w, h, cls, seam = par[c, r, b]
        chain.append((int(w), int(h), int(cls), int(seam)))
        if pc < 0:
            break
        c, r, b = pc, pr, pb
    return chain[::-1]                                   # seam of element m = seam before it (m >= 1)


def solve(ftab, K, need, Fmax):
    """smallest table f <= Fmax with a chain of surplus >= need; returns (f, chain) or None"""
    fs = np.unique(ftab[np.isfinite(ftab)])
    fs = fs[fs <= Fmax]
    if len(fs) == 0:
        return None
    best, par = _dp(_types(ftab, fs[-1]), K)
    if best.max() < need:
        return None
    lo, hi = 0, len(fs) - 1                              # fs[hi] feasible
    while lo < hi:
        mid = (lo + hi) // 2
        best, par = _dp(_types(ftab, fs[mid]), K)
        if best.max() >= need:
            hi = mid
        else:
            lo = mid + 1
    F = fs[hi]
    best, par = _dp(_types(ftab, F), K)
    return F, _chain(best, par, K, need)


# ----------------------------------------------------------------------------------------- compose
def _pick_gadget(ftab, src, w, h, cls, F):
    """concrete gadget for a DP type: largest dm with f <= F in a class at least as clean as cls"""
    allowed = {0: (0, 1, 2, 3), 1: (1, 3), 2: (2, 3), 3: (3,)}[cls]
    for dm in range(ftab.shape[2] - 1, 0, -1):
        cands = [(ftab[w, h, dm, k], k) for k in allowed if ftab[w, h, dm, k] <= F]
        if cands:
            f, k = min(cands)
            return dm, f, int(src[w, h, dm, k, 0]), int(src[w, h, dm, k, 1])
    raise ValueError('no gadget')


def compose(ftab, src, Xo, K, f, chain, n):
    """explicit coordinates (centres, angles) of the composition; returns (X, side)"""
    M = len(chain)
    F = f + (M + 2) * E
    gad = [(w, h) + _pick_gadget(ftab, src, w, h, cls, f) for (w, h, cls, seam) in chain]
    cols = sum(w for w, h, *_ in gad) + sum(1 for (_, _, _, s) in chain[1:] if s == 1)
    rows = sum(h for w, h, *_ in gad) + sum(1 for (_, _, _, s) in chain[1:] if s == 2)
    # path from (0, K): spare down steps, spare right steps, then the chain
    steps = ['D'] * (K - rows) + ['R'] * (K - cols)
    for m, (w, h, cls, seam) in enumerate(chain):
        if m > 0 and seam == 1:
            steps.append('R')
        elif m > 0 and seam == 2:
            steps.append('D')
        steps.append(('G', m))
    thr = np.zeros(K, dtype=int)          # column i: S cells j < lo[i], U cells j >= hi[i]
    hi_ = np.zeros(K, dtype=int)
    x, y = 0, K
    windows = []
    for s in steps:
        if s == 'D':
            y -= 1
        elif s == 'R':
            thr[x] = y; hi_[x] = y; x += 1
        else:
            m = s[1]; w, h = gad[m][0], gad[m][1]
            for i in range(x, x + w):
                thr[i] = y - h; hi_[i] = y
            windows.append((x, y - h)); x += w; y -= h
    assert x == K and y == 0, (x, y)
    P = []
    for i in range(K):
        for j in range(thr[i]):
            P.append((i + 0.5, j + 0.5, 0.0))
        for j in range(hi_[i], K):
            P.append((i + 0.5 + F, j + 0.5 + F, 0.0))
    for m, ((w, h, dm, fg, donor, sym), (a, b)) in enumerate(zip(gad, windows)):
        G = gadget_squares(Xo, donor, sym, w, h, dm).copy()
        G[:, 0] += a + E * (1 + m); G[:, 1] += b + E * (M - m)
        P.extend(map(tuple, G))
    X = np.array(P, dtype=float)
    if len(X) > n:                         # drop surplus upright cells nearest the lower-left corner
        up = np.where(np.abs(X[:, 2]) == 0.0)[0]
        drop = up[np.argsort(X[up, 0] + X[up, 1], kind='mergesort')[:len(X) - n]]
        X = np.delete(X, drop, axis=0)
    from pack.compact import side
    return X, side(X)


# ---------------------------------------------------------------------------------------------- run
def plan(n, own_dir, ftab=None, Lown=None, ks_back=1):
    """[(K, f, chain, nominal side)] for the K values tried, smallest nominal side first"""
    if Lown is None:
        Lown = float(json.load(open(f'{own_dir}/n{n:04d}.json'))['L'])
    out = []
    K0 = int(math.floor(Lown - 1e-9))
    for K in range(K0, max(1, K0 - ks_back) - 1, -1):
        need = n - K * K
        if need <= 0:
            continue
        Fmax = min(RCUT, Lown - K + 5e-3)          # allow slightly worse starts: compaction may win
        r = solve(ftab, K, need, Fmax)
        if r is None:
            continue
        f, chain = r
        out.append((K, f, chain, K + f + (len(chain) + 2) * E))
    return sorted(out, key=lambda t: t[3])


def run(n: int, seconds: float, seed: int, own_dir: str):
    """candidates [(n, X)] for n from fault-line compositions of own gadgets (raw and compacted)"""
    warnings.filterwarnings('ignore')
    t0 = time.time()
    ftab, src, Xo, Lo = get_table(own_dir)
    if n not in Lo:
        return []
    out = []
    plans = plan(n, own_dir, ftab, Lo[n])
    for k, (K, f, chain, Lnom) in enumerate(plans[:2]):
        X, L = compose(ftab, src, Xo, K, f, chain, n)
        out.append((n, X))
        left = seconds - (time.time() - t0)
        if k == 0 and left > 2.0:                # compact_rot overshoots its limit by its polish phase
            from pack.compact import compact_rot
            # compact_rot runs up to iters + 40 iterations when its polish cannot reach zero overlap
            # (finalize repairs that); bound iters so the call stays near the budget
            Z, Lz = compact_rot(X, iters=int(min(400, max(10, 2 * left))), time_limit=0.5 * left)
            if Lz < L - 1e-12:
                out.append((n, Z))
    return out
