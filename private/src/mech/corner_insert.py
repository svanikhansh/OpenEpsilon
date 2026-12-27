"""Corner insert: a small dense own packing P (s squares, side Ls) set into a corner of a box of side S,
the remaining L-shaped region filled by two rectangles (right: (S-Ls) x Ls, top: S x (S-Ls)).
Each rectangle is filled with the better of an upright grid or a tilted-column strip in either orientation
(pack/guillo._fill over pack/strip.strip_count), optionally with one guillotine cut (integer offset) into two
such pieces. For every s the smallest S with s + fill >= n is found by bisection; the best few layouts are
built, surplus squares are removed from the corner opposite P (that corner is kept free), and the result is
compacted with pack.compact.compact_rot.

Source credit: the "small packing in the corner of a larger layout, corner kept free" avenue reported in
GeiserX's public "forensics" notes (sizes 639, 791), read as prose only (public_methods.md #16). Our own
formulation and code; strips are our Kearney-Shiu implementation (pack/strip), no public code or packings.
Border growth (own_pipeline B2) is the special case s = n - 2L - 1 with 1-thick grid rectangles.

Expected use: mid/large n (50..1000) whose own packing is still a grid or a weak strip layout; P comes from
own sizes 5..200 with a non-integer side (grid P adds nothing). Cost per call: counting ~1-5 s
(numba, first call compiles ~10 s), then compact_rot on up to `n_build` layouts within the time budget.
"""
import os, json, math, time
import numpy as np
import pandas as pd
from numba import njit

from pack.guillo import _fill
from pack.strip import strip_count, strip_squares
from pack.compact import compact_rot, side, half_ext

EPS = 1e-9


@njit(cache=True)
def _fill_cut(w, h, tmp, cuts):
    """best count for a w x h rectangle; returns (count, type, cut, kind_a, kind_b)
    type 0 = single fill (kind_a), 1 = vertical cut at x = c, 2 = horizontal cut at y = c."""
    if w < 1.0 - EPS or h < 1.0 - EPS:
        return 0, 0, 0, 0, 0
    best, ka = _fill(w, h, tmp)
    typ = 0; cut = 0; kb = 0
    if cuts:
        for c in range(1, int(math.floor(w + EPS))):
            a, k1 = _fill(float(c), h, tmp)
            b, k2 = _fill(w - c, h, tmp)
            if a + b > best:
                best = a + b; typ = 1; cut = c; ka = k1; kb = k2
        for c in range(1, int(math.floor(h + EPS))):
            a, k1 = _fill(w, float(c), tmp)
            b, k2 = _fill(w, h - c, tmp)
            if a + b > best:
                best = a + b; typ = 2; cut = c; ka = k1; kb = k2
    return best, typ, cut, ka, kb


@njit(cache=True)
def count(S, Ls, s, cuts):
    tmp = np.zeros(6)
    t = S - Ls
    if t < -EPS:
        return 0
    a = _fill_cut(t, Ls, tmp, cuts)[0]
    b = _fill_cut(S, t, tmp, cuts)[0]
    return s + a + b


def _leaf(w, h, kind, x0, y0, slack):
    tmp = np.zeros(6)
    if kind == 0:
        return [(x0 + i + 0.5, y0 + j + 0.5, 0.0) for i in range(int(math.floor(w + EPS)))
                for j in range(int(math.floor(h + EPS)))]
    if kind == 1:
        strip_count(w, h - slack, tmp)
        return [(x0 + x, y0 + y, th) for x, y, th in strip_squares(w, h - slack, tmp)]
    strip_count(h, w - slack, tmp)       # transposed strip
    return [(x0 + v, y0 + u, -th) for u, v, th in strip_squares(h, w - slack, tmp)]


def _rect(w, h, x0, y0, cuts, slack):
    tmp = np.zeros(6)
    _, typ, c, ka, kb = _fill_cut(w, h, tmp, cuts)
    if w < 1 - EPS or h < 1 - EPS:
        return []
    if typ == 0:
        return _leaf(w, h, ka, x0, y0, slack)
    if typ == 1:
        return _leaf(float(c), h, ka, x0, y0, slack) + _leaf(w - c, h, kb, x0 + c, y0, slack)
    return _leaf(w, float(c), ka, x0, y0, slack) + _leaf(w, h - c, kb, x0, y0 + c, slack)


def load_own(m, own_dir):
    L = float(json.load(open(f'{own_dir}/n{m:04d}.json'))['L'])
    X = pd.read_csv(f'{own_dir}/n{m:04d}.csv')[['x', 'y', 'angle']].values.astype(float)
    return L, X


def _normalise(P):
    P = P.copy(); h = half_ext(P[:, 2], 0.0)
    P[:, 0] -= (P[:, 0] - h).min(); P[:, 1] -= (P[:, 1] - h).min()
    return P, side(P)


def build(n, S, P, cuts=True, slack=1e-7):
    """Layout with P (normalised to [0, Ls]^2) in the lower-left corner of side ~S; trims to n squares,
    removing fill squares nearest the opposite (upper-right) corner."""
    P, Ls = _normalise(P)
    g = slack
    Sb = S + 3 * slack
    fill = _rect(Sb - Ls - g, Ls, Ls + g, 0.0, cuts, slack) + _rect(Sb, Sb - Ls - g, 0.0, Ls + g, cuts, slack)
    F = np.array(fill, float).reshape(-1, 3)
    need = n - len(P)
    if need < 0 or len(F) < need:
        return None
    if len(F) > need:
        far = np.maximum(F[:, 0], F[:, 1]) + 1e-3 * (F[:, 0] + F[:, 1])
        F = F[np.argsort(far)[:need]]
    return np.vstack([P, F])


def search(n, own_dir, smin=5, smax=200, cuts=True, Lcap=None, deadline=None):
    """[(S, s, Ls)] sorted by S: smallest S with count >= n per usable s, only S < Lcap."""
    Ln = float(json.load(open(f'{own_dir}/n{n:04d}.json'))['L'])
    Lcap = Ln if Lcap is None else Lcap
    lo0 = math.sqrt(n)
    res = []
    for s in range(smin, min(smax, n - 1) + 1):
        if deadline is not None and time.time() > deadline:
            break
        p = f'{own_dir}/n{s:04d}.json'
        if not os.path.exists(p):
            continue
        Ls = float(json.load(open(p))['L'])
        if abs(Ls - round(Ls)) < 1e-6 or Ls >= Lcap:      # grid P: nothing gained
            continue
        hi = Lcap - 1e-9
        if count(hi, Ls, s, cuts) < n:
            continue
        lo = max(lo0, Ls)
        if count(lo, Ls, s, cuts) >= n:
            hi = lo
        while hi - lo > 1e-9:
            m = 0.5 * (lo + hi)
            if count(m, Ls, s, cuts) >= n: hi = m
            else: lo = m
        res.append((hi, s, Ls))
    res.sort()
    return res


def run(n, seconds, seed, own_dir):
    """Candidates (n, X) from the best corner-insert layouts, compacted. Empty list if none beats own L(n)
    as a raw count (no wasted compaction time)."""
    t0 = time.time()
    deadline = t0 + 0.35 * seconds
    rng = np.random.default_rng(seed)
    res = search(n, own_dir, cuts=True, deadline=deadline)
    if not res:
        return []
    # distinct s, best S first; a little seed-driven diversity among near-ties
    picks = res[:3]
    rest = res[3:12]
    if rest:
        picks += [rest[i] for i in rng.permutation(len(rest))[:2]]
    out = []
    left = seconds - (time.time() - t0)
    per = max(1.0, left / max(1, len(picks)))
    for S, s, Ls in picks:
        if time.time() - t0 > seconds:
            break
        _, P = load_own(s, own_dir)
        X = build(n, S, P)
        if X is None:
            continue
        X, L = compact_rot(X, iters=400, time_limit=min(per, seconds - (time.time() - t0)))
        out.append((n, X))
    return out
