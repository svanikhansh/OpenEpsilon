"""Composition DP (mechanism name compose_dp): guillotine layouts whose pieces may be crops of OUR OWN packings.

What it does, for a target n and a trial side S = k + d (k = floor S):
  * The square S x S is cut recursively by straight guillotine cuts at lattice positions i + j*d, j in {0, 1}
    (the lattice of pack/guillo.py), so every piece is (a + ja*d) x (b + jb*d).
  * A piece is filled by the best of: an upright grid, a Kearney-Shiu tilted strip in either orientation
    (pack/guillo._fill, pack/strip), or a CORNER CROP of one of our own packings (private/own), any of its
    8 symmetries: the donor is put with its bounding-box corner at the piece corner and every donor square
    whose far extents fit inside the piece (with eps) is kept. A whole own packing of m squares and side
    L(m) is the special case of a piece >= L(m) in both directions, so the DP contains "scaled copies"
    of our best smaller packings (scale 1, i.e. the copy at its own side) and the core + L-border family.
  * Crop capacity table cap[piece] = max over all (donor, symmetry) of the crop count, computed per S with
    one 2-D histogram + prefix sum per donor-symmetry (numba): O(total squares + #donors * (2k+2)^2).
  * DP over pieces (exact integer counts), bisection on S (the count is monotone in d for a fixed k),
    explicit coordinates, then pack.compact.compact_rot (rotating LP compactor) if the budget allows.
  * By-product: the layout at side S also holds every m in [n, count(S)]; those are returned too.
Fault-line gadgets enter as donors: the mech/fault_dp compositions are already stored in private/own, and a
fault_dp gadget is a corner crop of an own donor, which the crop table covers for every window (not only
integer windows with a symmetric overhang).

Differences to what exists: pack/guillo fills pieces only with grids and strips (no donor crops);
mech/fault_dp chains crops only along one anti-diagonal staircase between two lattice continents; the
border-growth closure (own_pipeline B2) is one donor + an upright L border. compose_dp mixes all of these in
one guillotine tree, with any number of crop pieces of different donors.

Source credit (ideas only, nothing copied): Kearney & Shiu (2002) strips; Chris Deotte's fault-line gadget
composition (read as data in public notebooks); the public "core + L-border" multiblock decomposition noted
in oceanwang525-creator/squares-in-squares docs (q4_multiblock_composition.md) and its rectangle-gadget
pocket table (a (w+f) x (h+f) pocket holding w*h + g squares). The crop table, the DP and the composition
are our own implementation; only our own packings are used as donors.
"""
import json
import math
import os
import sys
import time
import warnings

import numpy as np
from numba import njit

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pack.guillo import _fill                     # grid / Kearney-Shiu strip piece fill (own code)
from pack.strip import strip_count, strip_squares
from mech.fault_dp import _load_own, _sym, _half  # own-packing loader and 8 symmetries (own code)

EPS = 1e-9          # crop squares keep this gap to the piece walls (so neighbouring pieces never touch)
_TAB = {}


# ------------------------------------------------------------------------------------------- donors
def get_donors(own_dir):
    """flat arrays of far extents (xmax, ymax) for every (own donor, symmetry); cached per own state"""
    key = (own_dir, os.stat(own_dir).st_mtime_ns)    # atomic saves (tmp + os.replace) bump the dir mtime
    if key in _TAB:
        return _TAB[key]
    X, L = _load_own(own_dir)
    xs, ys, off, ids = [], [], [0], []
    for m in sorted(X):
        seen = set()
        for s in range(8):
            Y = _sym(X[m], s)
            h = _half(Y[:, 2])
            xm = Y[:, 0] + h; ym = Y[:, 1] + h
            sig = (round(float(xm.sum()), 9), round(float(ym.sum()), 9))
            if sig in seen:                          # identical symmetry image (symmetric donors)
                continue
            seen.add(sig)
            xs.append(xm); ys.append(ym); off.append(off[-1] + len(xm)); ids.append((m, s))
    T = dict(X=X, L=L, xmax=np.concatenate(xs), ymax=np.concatenate(ys),
             off=np.array(off, np.int64), ids=ids)
    _TAB.clear(); _TAB[key] = T
    return T


@njit(cache=True)
def _cap(xmax, ymax, off, k, d, eps):
    """cap[i, j]: best crop count for piece (val i) x (val j), val(2a + j) = a + j*d; arg = donor-sym index"""
    NW = 2 * k + 2
    cap = np.zeros((NW, NW), np.int64)
    arg = -np.ones((NW, NW), np.int64)
    H = np.zeros((NW, NW), np.int64)
    for q in range(len(off) - 1):
        H[:, :] = 0
        any_ = False
        for p in range(off[q], off[q + 1]):
            x = xmax[p] + eps
            a = int(math.floor(x))
            if x == a: ix = 2 * a
            elif x <= a + d: ix = 2 * a + 1
            else: ix = 2 * a + 2
            if ix >= NW: continue
            y = ymax[p] + eps
            b = int(math.floor(y))
            if y == b: iy = 2 * b
            elif y <= b + d: iy = 2 * b + 1
            else: iy = 2 * b + 2
            if iy >= NW: continue
            H[ix, iy] += 1; any_ = True
        if not any_: continue
        for i in range(NW):
            for j in range(1, NW):
                H[i, j] += H[i, j - 1]
        for i in range(1, NW):
            for j in range(NW):
                H[i, j] += H[i - 1, j]
        for i in range(NW):
            for j in range(NW):
                if H[i, j] > cap[i, j]:
                    cap[i, j] = H[i, j]; arg[i, j] = q
    return cap, arg


@njit(cache=True)
def _dp(S, cap):
    """F[a, ja, b, jb] best count; C = (type 0 fill / 1 vcut / 2 hcut, cut, cut j, fill kind 0-3)"""
    k = int(math.floor(S + 1e-12)); d = S - k
    F = np.zeros((k + 1, 2, k + 1, 2), np.int64)
    C = np.zeros((k + 1, 2, k + 1, 2, 4), np.int64)
    tmp = np.zeros(6)
    for a in range(k + 1):
        for ja in range(2):
            w = a + ja * d
            if w < 1 - 1e-12: continue
            for b in range(k + 1):
                for jb in range(2):
                    h = b + jb * d
                    if h < 1 - 1e-12: continue
                    best, kind = _fill(w, h, tmp)
                    c = cap[2 * a + ja, 2 * b + jb]
                    if c > best: best = c; kind = 3
                    C[a, ja, b, jb, 0] = 0; C[a, ja, b, jb, 3] = kind
                    for x in range(1, a + 1):
                        for jx in range(ja + 1):
                            if x == a and jx == ja: continue
                            r = a - x; jr = ja - jx
                            if r + jr * d < 1 - 1e-12 or x + jx * d < 1 - 1e-12: continue
                            v = F[x, jx, b, jb] + F[r, jr, b, jb]
                            if v > best:
                                best = v; C[a, ja, b, jb, 0] = 1; C[a, ja, b, jb, 1] = x; C[a, ja, b, jb, 2] = jx
                    for y in range(1, b + 1):
                        for jy in range(jb + 1):
                            if y == b and jy == jb: continue
                            r = b - y; jr = jb - jy
                            if r + jr * d < 1 - 1e-12 or y + jy * d < 1 - 1e-12: continue
                            v = F[a, ja, y, jy] + F[a, ja, r, jr]
                            if v > best:
                                best = v; C[a, ja, b, jb, 0] = 2; C[a, ja, b, jb, 1] = y; C[a, ja, b, jb, 2] = jy
                    F[a, ja, b, jb] = best
    return F, C


@njit(cache=True)
def _pin(F, k):
    """best top-level pinwheel (5 pieces, not guillotine) on lattice indices; returns count, x1, x2, y1, y2.
    i -> value i//2 + (i%2) d; complement S - val(i) has index 2(k - i//2) + 1 - i%2."""
    NW = 2 * k + 2
    best = 0; bx1 = bx2 = by1 = by2 = -1
    for x2 in range(1, NW):
        cx2 = 2 * (k - x2 // 2) + 1 - x2 % 2
        for y1 in range(1, NW):
            A = F[x2 // 2, x2 % 2, y1 // 2, y1 % 2]
            cy1 = 2 * (k - y1 // 2) + 1 - y1 % 2
            for x1 in range(1, x2 + 1):
                cx1 = 2 * (k - x1 // 2) + 1 - x1 % 2
                D = F[x1 // 2, x1 % 2, cy1 // 2, cy1 % 2]
                ex = x2 // 2 - x1 // 2; jx = x2 % 2 - x1 % 2
                for y2 in range(y1, NW):
                    cy2 = 2 * (k - y2 // 2) + 1 - y2 % 2
                    v = A + D + F[cx2 // 2, cx2 % 2, y2 // 2, y2 % 2] + F[cx1 // 2, cx1 % 2, cy2 // 2, cy2 % 2]
                    ey = y2 // 2 - y1 // 2; jy = y2 % 2 - y1 % 2
                    if jx >= 0 and jy >= 0 and ex <= k and ey <= k:
                        v += F[ex, jx, ey, jy]
                    if v > best:
                        best = v; bx1 = x1; bx2 = x2; by1 = y1; by2 = y2
    return best, bx1, bx2, by1, by2


PINWHEEL = True


def solve(T, S):
    """count, F, C, arg, pin (pin = None or lattice indices of the winning top-level pinwheel)"""
    k = int(math.floor(S + 1e-12)); d = S - k
    cap, arg = _cap(T['xmax'], T['ymax'], T['off'], k, d, EPS)
    F, C = _dp(S, cap)
    c = int(F[k, 1, k, 1]); pin = None
    if PINWHEEL:
        p, x1, x2, y1, y2 = _pin(F, k)
        if p > c:
            c = int(p); pin = (x1, x2, y1, y2)
    return c, F, C, arg, pin


def count(T, S):
    return solve(T, S)[0]


def build(T, S, slack=1e-9):
    """explicit coordinates of the best composition at side S; returns X, count, piece list"""
    k = int(math.floor(S + 1e-12)); d = S - k
    cnt, F, C, arg, pin = solve(T, S)
    out, pieces = [], []

    def rec(a, ja, b, jb, x0, y0):
        w = a + ja * d; h = b + jb * d
        t, cut, jc, kind = C[a, ja, b, jb]
        if t == 1:
            rec(cut, jc, b, jb, x0, y0); rec(a - cut, ja - jc, b, jb, x0 + cut + jc * d, y0); return
        if t == 2:
            rec(a, ja, cut, jc, x0, y0); rec(a, ja, b - cut, jb - jc, x0, y0 + cut + jc * d); return
        tmp = np.zeros(6)
        if kind == 0:
            q = [(x0 + i + 0.5, y0 + j + 0.5, 0.0) for i in range(int(math.floor(w + 1e-9)))
                 for j in range(int(math.floor(h + 1e-9)))]
            pieces.append(('grid', round(w, 6), round(h, 6), len(q)))
        elif kind == 1:
            strip_count(w, h - slack, tmp)
            q = [(x0 + x, y0 + y, th) for x, y, th in strip_squares(w, h - slack, tmp)]
            pieces.append(('strip', round(w, 6), round(h, 6), len(q)))
        elif kind == 2:
            strip_count(h, w - slack, tmp)
            q = [(x0 + v, y0 + u, -th) for u, v, th in strip_squares(h, w - slack, tmp)]
            pieces.append(('stripT', round(w, 6), round(h, 6), len(q)))
        else:
            m, s = T['ids'][arg[2 * a + ja, 2 * b + jb]]
            Y = _sym(T['X'][m], s); hh = _half(Y[:, 2])
            sel = (Y[:, 0] + hh + EPS <= w) & (Y[:, 1] + hh + EPS <= h)
            q = [(x0 + x, y0 + y, th) for x, y, th in Y[sel]]
            pieces.append((f'crop{m}s{s}', round(w, 6), round(h, 6), len(q)))
        out.extend(q)
    if pin is None:
        rec(k, 1, k, 1, 0.0, 0.0)
    else:
        x1, x2, y1, y2 = pin
        val = lambda i: i // 2 + (i % 2) * d
        cm = lambda i: 2 * (k - i // 2) + 1 - i % 2
        def put(iw, ih, x0, y0):
            a, ja, b, jb = iw // 2, iw % 2, ih // 2, ih % 2
            if a + ja * d >= 1 - 1e-12 and b + jb * d >= 1 - 1e-12 and F[a, ja, b, jb] > 0:
                rec(a, ja, b, jb, x0, y0)
        put(x2, y1, 0.0, 0.0)                                  # A bottom-left
        put(cm(x2), y2, val(x2), 0.0)                          # B bottom-right
        put(cm(x1), cm(y2), val(x1), val(y2))                  # C top-right
        put(x1, cm(y1), 0.0, val(y1))                          # D top-left
        if x2 % 2 >= x1 % 2 and y2 % 2 >= y1 % 2:               # E centre
            put(2 * (x2 // 2 - x1 // 2) + x2 % 2 - x1 % 2, 2 * (y2 // 2 - y1 // 2) + y2 % 2 - y1 % 2,
                val(x1), val(y1))
        pieces.append(('pinwheel', x1, x2, y1, y2))
    return np.array(out, float).reshape(-1, 3), cnt, pieces


def min_side(T, n, lo, hi, tol=1e-9):
    """smallest S in (lo, hi] with count >= n for k = floor(lo) fixed (hi <= k + 1); None if none"""
    if count(T, hi) < n:
        return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if count(T, mid) >= n: hi = mid
        else: lo = mid
    return hi


def best_side(T, n, Lown, ks_back=1):
    """smallest composed side below Lown over k = floor(Lown - tiny) .. k - ks_back"""
    best = None
    k0 = int(math.floor(Lown - 1e-9))
    for k in range(k0, max(0, k0 - ks_back) - 1, -1):
        hi = min(Lown - 1e-8, k + 1 - 1e-12) if best is None else min(best - 1e-9, k + 1 - 1e-12)
        if hi <= k:
            break
        S = min_side(T, n, float(k), hi)
        if S is None:
            break
        best = S
        if S > k + 1e-6:                             # did not reach the bottom of this k
            break
    return best


def run(n: int, seconds: float, seed: int, own_dir: str):
    """candidates [(m, X)] (m = n and by-products m > n) from own-crop guillotine compositions"""
    warnings.filterwarnings('ignore')
    t0 = time.time()
    T = get_donors(own_dir)
    if n not in T['L']:
        return []
    Lown = T['L'][n]
    S = best_side(T, n, Lown)
    if S is None:
        return []
    X, cnt, _ = build(T, S + 2e-9)
    if len(X) < n:
        return []
    from pack.compact import side
    out = [(n, X[:n].copy())]
    for m in range(n + 1, min(cnt, 1000) + 1):
        if m in T['L'] and side(X[:m]) < T['L'][m] - 1e-9:
            out.append((m, X[:m].copy()))
    left = seconds - (time.time() - t0)
    if left > 2.0:
        from pack.compact import compact_rot
        try:
            Z, Lz = compact_rot(X[:n].copy(), iters=int(min(400, max(10, 2 * left))), time_limit=0.5 * left)
            if Lz < side(X[:n]) - 1e-12:
                out.append((n, Z))
        except Exception:
            pass
    return out
