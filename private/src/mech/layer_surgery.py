"""layer_surgery: remove a layer that follows the tilted rows, close the gap, compact (our own code).

What it does, for a target n and source packings of m > n squares:
  1. Chain: a horizontal "layer" is a chain of squares from the left wall to the right wall that follows each
     square's own row direction (for a tilted square at angle t the row runs along (cos t, sin t), so inside a
     tilted band the chain is a lattice row of the band; among uprights it is a plain row). From a square i the
     next one is the square nearest the predicted centre c_i + row_i (accepted within 0.6; across a band /
     upright interface the nearest square ahead within 1.3). One chain starts at every square touching the left
     wall; duplicate chains are dropped.
  2. Close: the chain is removed and every square above it (above the chain's piecewise-linear centre line) moves
     down by the largest delta that keeps all pairs separated (bisection on the exact SAT slack, pack.compact).
     The result is overlap-free by construction and its box is delta lower.
  3. A beam over up to `max_h` horizontal and `max_v` vertical chains (vertical = the same on the transposed
     packing), Pareto front on (squares removed, side gained). States with at least n squares are kept, surplus
     squares deleted (highest contact load), then compact_rot.
  Straight upright rows are the special case family_step already covers; the new part is the tilted chain.

Credit (idea only, from prose; no code copied): Joost de Winter's layer removal / insertion along tilted rows
(e.g. 653 -> 602, 553 = 653 - 100; github.com/JoostdeWinter/square-packing READMEs, MIT), which the public
notes credit with most of the Dec-26 gain. Chain following, the bisection close and the beam are our own.
"""
import math, time
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from pack.compact import _axes_full, half_ext, side, compact_rot
from pack.tighten import finalize

SQ2 = math.sqrt(2.0)


def load(path):
    return pd.read_csv(path, dtype=str)[['x', 'y', 'angle']].astype(float).values


def normalise(X):
    X = X.copy()
    hx, hy = half_ext(X[:, 2], 0.0), half_ext(X[:, 2], math.pi / 2)
    X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hy).min()
    return X


def extent(X):
    return (X[:, 0] + half_ext(X[:, 2], 0.0)).max(), (X[:, 1] + half_ext(X[:, 2], math.pi / 2)).max()


def row_dir(t):
    a = np.mod(t + math.pi / 4, math.pi / 2) - math.pi / 4          # in (-45, 45] deg: the row closest to +x
    return np.c_[np.cos(a), np.sin(a)]


def chains(X, tree=None):
    """all left-to-right chains (lists of indices)"""
    tree = tree or cKDTree(X[:, :2])
    hx = half_ext(X[:, 2], 0.0)
    W = (X[:, 0] + hx).max()
    R = row_dir(X[:, 2])
    out, seen = [], set()
    for i0 in np.where(X[:, 0] - hx < 0.05)[0]:
        ch, i = [int(i0)], int(i0)
        while X[i, 0] + hx[i] < W - 0.05:
            p = X[i, :2] + R[i]
            d, j = tree.query(p, k=6)
            ok = [(dd, jj) for dd, jj in zip(d, j) if X[jj, 0] > X[i, 0] + 0.3 and jj not in ch]
            if not ok or ok[0][0] > 1.3:
                ch = None; break
            i = int(ok[0][1]); ch.append(i)
            if len(ch) > 4 * W:
                ch = None; break
        if ch:
            key = tuple(sorted(ch))
            if key not in seen:
                seen.add(key); out.append(ch)
    return out


def _clear(X, A, B, delta, tree_pairs):
    """True if A moved down by delta keeps every A-B pair separated"""
    Q = X.copy(); Q[A, 1] -= delta
    pi, pj = tree_pairs
    s = _axes_full(Q, np.stack([pi, pj], 1))[0]
    return s.min() >= 1e-10


def close(X, ch):
    """remove chain ch, drop everything above it as far as possible. Returns (Y, delta) or None"""
    keep = np.ones(len(X), bool); keep[ch] = False
    C = X[ch][np.argsort(X[ch, 0])]
    line = np.interp(X[:, 0], C[:, 0], C[:, 1])
    above = keep & (X[:, 1] > line)
    below = keep & ~above
    A, B = np.where(above)[0], np.where(below)[0]
    if len(A) == 0 or len(B) == 0:
        return None
    tb = cKDTree(X[B, :2])
    nb = tb.query_ball_point(X[A, :2], SQ2 + 1.6)
    pi = np.repeat(A, [len(v) for v in nb]); pj = B[np.concatenate([np.asarray(v, np.int64) for v in nb])] if len(pi) else np.zeros(0, np.int64)
    if len(pi) == 0:
        return None
    lo, hi = 0.0, 1.6
    if not _clear(X, A, B, 0.3, (pi, pj)):
        return None
    lo = 0.3
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if _clear(X, A, B, mid, (pi, pj)):
            lo = mid
        else:
            hi = mid
    Y = X.copy(); Y[A, 1] -= lo
    return normalise(Y[keep]), lo


def T(X):
    Y = X[:, [1, 0, 2]].copy(); Y[:, 2] = math.pi / 2 - Y[:, 2]
    return Y


def steps(X, front=4):
    """Pareto front of single horizontal chain cuts: [(removed, delta, Y)]"""
    res = []
    for ch in chains(X):
        r = close(X, ch)
        if r is not None:
            res.append((len(ch), r[1], r[0]))
    res.sort(key=lambda r: (-r[1] / r[0]))
    out, best = [], -1.0
    for k, d, Y in sorted(res, key=lambda r: (r[0], -r[1])):
        if d > best + 1e-9:
            out.append((k, d, Y)); best = d
    out.sort(key=lambda r: -r[1] / r[0])
    return out[:front]


def states(X, max_h=1, max_v=1, beam=3, deadline=math.inf):
    """packings reachable by up to max_h horizontal and max_v vertical layer cuts"""
    out = []
    cur = [(normalise(X), 0, 0)]
    for _ in range(max_h + max_v):
        nxt = []
        for Y, h, v in cur:
            if time.time() > deadline:
                break
            if h < max_h:
                nxt += [(Z, h + 1, v) for _, _, Z in steps(Y)[:beam]]
            if v < max_v:
                nxt += [(T(Z), h, v + 1) for _, _, Z in steps(T(Y))[:beam]]
        nxt.sort(key=lambda s: max(extent(s[0])) - math.sqrt(len(s[0])))
        cur = nxt[:2 * beam]
        out += cur
    return [s[0] for s in out]


def trim(Y, n, rng):
    """delete surplus squares: the ones on the box's top/right faces first, then random"""
    if len(Y) <= n:
        return Y
    hx, hy = half_ext(Y[:, 2], 0.0), half_ext(Y[:, 2], math.pi / 2)
    W, H = extent(Y)
    edge = np.maximum(Y[:, 0] + hx - W, Y[:, 1] + hy - H)
    order = np.argsort(-edge + 1e-3 * rng.random(len(Y)))
    return np.delete(Y, order[:len(Y) - n], axis=0)


def improve(n, sources, seconds, seed):
    """sources: {m: X} with m > n. Returns (X, L) best for n, or (None, inf)."""
    import warnings; warnings.filterwarnings('ignore')
    rng = np.random.default_rng(seed)
    t0 = time.time(); deadline = t0 + 0.5 * seconds
    cands = []
    for m, X in sorted(sources.items()):
        if time.time() > deadline:
            break
        for Y in states(X, deadline=deadline):
            if len(Y) >= n:
                Z = trim(Y, n, rng)
                cands.append((side(Z), Z))
    if not cands:
        return None, math.inf
    cands.sort(key=lambda c: c[0])
    best_X, best_L = None, math.inf
    per = max(3.0, (seconds - (time.time() - t0)) / 3)
    for L0, Z in cands[:3]:
        W, _ = compact_rot(Z, iters=300, time_limit=per)
        try:
            Wf, Lw = finalize(W)
        except Exception:
            continue
        if Lw < best_L:
            best_X, best_L = Wf, Lw
    return best_X, best_L


def run(n, seconds, seed, own_dir):
    """mechanism interface: sources are our own packings of n+1 .. n + 2 sqrt(n) + 8"""
    hi = min(1000, n + int(2 * math.sqrt(n)) + 8)
    import os
    src = {m: load(f'{own_dir}/n{m:04d}.csv') for m in range(n + 1, hi + 1) if os.path.exists(f'{own_dir}/n{m:04d}.csv')}
    X, L = improve(n, src, seconds, seed)
    return [(n, X)] if X is not None else []
