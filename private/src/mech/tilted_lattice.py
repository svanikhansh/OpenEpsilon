"""Tilted-lattice designs with upright border rows, exact count, side bisection, compact_rot polish.

What it does
  1. Design family at side S (all own code, on top of pack/bimis.py):
       * tilted family T: a periodic lattice of unit squares at one angle t. Column q is the band
         u0 + q <= e1.p <= u0 + q + 1 (e1 = (cos t, sin t)); its cells sit at s0 + q*dl + a along
         e2 (a integer). (u0, s0, dl) are the lattice offset and the row shift; columns are in face
         contact, the rows are sheared by dl. Every lattice cell fully inside [0, S]^2 is a candidate.
       * upright family A: rows y = i (+ frac(S) above a gap row oy), each row split at its own cut
         (left part on the left wall, right part on the right wall).
     Cells of one family never overlap, so the largest overlap-free subset of T u A is a maximum
     independent set of a bipartite conflict graph: exact count = |T| + |A| - max matching (pack.bimis.mis).
     The MIS naturally leaves the lattice in the bulk and uprights in the border strips it cannot reach.
  2. Search: random starts (angles drawn half from the record angle families 17-19, 21-23, ~41 deg and
     half uniform in 5-44 deg), then hill-climbing over (t, u0, s0, dl, oy, cuts) at fixed S.
  3. Side: a descending ladder of sides S from (our side + 0.12) down; the smallest S whose design holds
     >= n squares is kept (count is not monotone in S, so a ladder plus local search, not pure bisection).
  4. Polish: keep n squares (drop the surplus with the largest summed slack), scale off the 1e-9 design
     tolerance, then pack.compact.compact_rot (rotating LP compactor) for the remaining time.

Credit: tilted strips in a square box, Kearney and Shiu, "Efficient packing of unit squares in a square",
Electron. J. Combin. 9 (2002) R14; multi-lattice window refill described in R. Wade's Kaggle dataset
"growing-packings-code-and-data" (CC BY 4.0, read as prose only, no code used). The single-angle-family
observation (records at large n tilt 17-23 deg / ~41 deg) is ours, from statistics of the published records.
No public code or coordinates are used: designs are generated from scratch; own_dir only gives our side.

Measured (2026-12-28, 4-core VM): at S = 22.85 the family reaches 495 squares (ours: 498), at
S = 20.99 it reaches 415 (ours: 419); see private/cloud/reports/tilted_lattice.md.
"""
import json, math, os, time
import numpy as np

from pack import bimis
from pack.compact import compact_rot, side

FAMILIES = (18.0, 22.0, 41.0)


def own_side(n, own_dir):
    p = f'{own_dir}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def _cells(S, p):
    t, u0, s0, dl, oy, cuts = p
    nq = bimis.n_columns(S, t, u0)
    sh = (s0 + dl * np.arange(nq)) % 1.0
    return bimis.tilted_cells(S, t, u0, sh), bimis.axis_cells(S, oy, cuts)


def count(S, p):
    T, A = _cells(S, p)
    return bimis.mis(T, A, p[0], S)


def poses(S, p):
    T, A = _cells(S, p)
    tot, kT, kA = bimis.mis(T, A, p[0], S, True)
    X = np.zeros((tot, 3))
    nt = int(kT.sum())
    X[:nt, :2] = T[kT]; X[:nt, 2] = p[0]
    X[nt:, :2] = A[kA]
    return X


def _rand_params(S, rng):
    k = int(S)
    if rng.random() < 0.5:
        deg = rng.choice(FAMILIES) + rng.uniform(-1.5, 1.5)
    else:
        deg = rng.uniform(5.0, 44.0)
    return [math.radians(deg), rng.random(), rng.random(), rng.random(), int(rng.integers(0, k + 1)),
            rng.integers(0, k + 1, size=k + 2).astype(np.int64)]


def _fit(S, p):
    """adapt a parameter set found at another side (cut arrays sized to int(S))"""
    k = int(S)
    cuts = np.resize(p[5], k + 2).clip(0, k).astype(np.int64)
    return [p[0], p[1], p[2], p[3], min(p[4], k), cuts]


def search(S, iters, rng, init=None, starts=200, target=None):
    k = int(S)
    best = (-1, None)
    if init is not None:
        for q in init:
            q = _fit(S, q); c = count(S, q)
            if c > best[0]:
                best = (c, q)
    for _ in range(starts):
        q = _rand_params(S, rng); c = count(S, q)
        if c > best[0]:
            best = (c, q)
    cur, p = best
    for _ in range(iters):
        if target is not None and cur >= target:
            break
        q = [p[0], p[1], p[2], p[3], p[4], p[5].copy()]
        r = rng.random()
        if r < 0.4:
            i = int(rng.integers(4))
            q[i] = q[i] + rng.normal() * (0.01, 0.05, 0.05, 0.05)[i] * 10 ** -rng.uniform(0, 2)
        elif r < 0.5:
            q[4] = int(rng.integers(0, k + 1))
        elif r < 0.6:   # shift a block of row cuts together
            a = int(rng.integers(k + 2)); b = min(k + 2, a + int(rng.integers(1, 6)))
            q[5][a:b] = np.clip(q[5][a:b] + rng.choice([-1, 1]), 0, k)
        else:
            i = int(rng.integers(k + 2))
            q[5][i] = rng.integers(0, k + 1) if rng.random() < 0.3 else min(k, max(0, q[5][i] + rng.choice([-2, -1, 1, 2])))
        c = count(S, q)
        if c >= cur:
            cur, p = c, q
    return cur, p


def _slack(X):
    """summed positive clearance to neighbours (cheap proxy: centre distance - 1) per square"""
    from scipy.spatial import cKDTree
    tr = cKDTree(X[:, :2])
    d, _ = tr.query(X[:, :2], k=min(9, len(X)))
    return (d[:, 1:] - 1.0).clip(0, 1).sum(1)


def trim(X, n):
    """keep n squares: drop the ones with the most free room, and prefer the outermost ones"""
    if len(X) <= n:
        return X
    s = _slack(X)
    c = X[:, :2].mean(0)
    far = np.abs(X[:, :2] - c).max(1)
    key = s + 0.05 * far
    keep = np.sort(np.argsort(-key)[len(X) - n:])
    return X[keep]


def unjam(X, eps=2e-8):
    """remove the 1e-9 design tolerance: scale centres about the box centre"""
    Y = X.copy()
    c = Y[:, :2].mean(0)
    Y[:, :2] = c + (Y[:, :2] - c) * (1.0 + eps)
    return Y


def design(n, S_hi, S_lo, seconds, rng, steps=6, iters=4000):
    """smallest side on a ladder S_hi -> S_lo whose design holds >= n squares: (S, count, params)"""
    t0 = time.time()
    ok = None; pool = []
    lo, hi = S_lo, S_hi
    # first make sure the top of the ladder works
    c, p = search(hi, iters, rng, target=n)
    pool.append(p)
    if c < n:
        return None
    ok = (hi, c, p)
    for _ in range(steps):
        if time.time() - t0 > seconds:
            break
        mid = 0.5 * (lo + hi)
        c, p = search(mid, iters, rng, init=pool[-3:], starts=60, target=n)
        if c >= n:
            ok = (mid, c, p); hi = mid; pool.append(p)
        else:
            lo = mid
    return ok


def run_design(n, seconds, seed, own_dir):
    rng = np.random.default_rng(seed)
    t0 = time.time()
    L_own = own_side(n, own_dir)
    if not math.isfinite(L_own):
        L_own = math.ceil(math.sqrt(n))
    S_hi = L_own + 0.12
    S_lo = max(math.sqrt(n), L_own - 0.12)
    d = design(n, S_hi, S_lo, 0.45 * seconds, rng)
    if d is None:
        return []
    S, c, p = d
    P = unjam(poses(S, p))
    X = trim(P, n)
    X = unjam(X)
    left = max(5.0, seconds - (time.time() - t0))
    try:
        Y, _ = compact_rot(X, time_limit=left, iters=400)
    except Exception:
        Y = X
    out = [(n, Y)]
    if c > n:
        out.append((c, P))     # the raw design is also a candidate for its own count
    return out


def _load(m, own_dir):
    import pandas as pd
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None
    d = pd.read_csv(p)
    return d[['x', 'y', 'angle']].to_numpy(float)


def refill_chain(X, L, seconds, rng, rmin=2.0, rmax=3.5):
    """random windows, keep every refill that gains; returns list of (count, X) improvements"""
    from mech import lattice_refill as lr
    t0 = time.time(); out = []
    while time.time() - t0 < seconds:
        if rng.random() < 0.5:
            cx, cy = rng.uniform(0, L, 2)
        else:   # hole-biased: the sample point farthest from every centre among a few
            P = rng.uniform(0, L, (64, 2))
            from scipy.spatial import cKDTree
            d, _ = cKDTree(X[:, :2]).query(P)
            cx, cy = P[int(np.argmax(d))]
        Y, g = lr.refill(X, L, cx, cy, rng.uniform(rmin, rmax), time_limit=3.0)
        if g > 0:
            X = Y; out.append((len(X), X.copy()))
    return out


def run(n, seconds, seed, own_dir):
    """window refill of our packings of n-1, n-2, n-3 (sides below ours for n) with their own lattices"""
    from mech import lattice_refill as lr
    rng = np.random.default_rng(seed)
    L_n = own_side(n, own_dir)
    src = [m for m in (n - 1, n - 2, n - 3) if m >= 2 and own_side(m, own_dir) < L_n - 1e-9]
    if not src:
        return []
    cands = []
    for k, m in enumerate(src):
        X = _load(m, own_dir)
        if X is None or len(X) != m:
            continue
        X, L = lr.normalise(X)
        share = seconds * (0.5 if k == 0 else 0.25)
        for c, Y in refill_chain(X, L, share, rng):
            if own_side(c, own_dir) > L + 1e-9:
                cands.append((c, Y))
    # also n itself (gains there give n + 1, n + 2 at our side of n)
    return cands
