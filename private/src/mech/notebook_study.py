"""notebook_study: "room for one more" -- insert k squares into OUR packing of n - k, local elastic quench.

Survey result (private/research/public_methods.md has the table): the strongest public pipelines that we did
not have are (a) relaxed V / two-arm bands (taken by mech/two_arm), (b) re-optimised rectangle gadgets for
compositions, and (c) basin-changing INSERTION moves: "insertion from n-1 / n-2" + "local elastic quench"
+ "criticality-guided" re-seat (amirhezekiahespanto sis_final_boss.py header, read as prose), the
"hole-fill -> drop -> LP re-jam -> LP polish" loop (kozykappa notebook title) and "room for one more"
(leoprovorov notebook title). Our closures only go DOWN (n+1 minus one square, own_pipeline B1) or add a whole
L border; nothing adds a single square to a smaller own packing. This module does that.
Idea credit: the public authors above (mechanism names only; no code, packings or coordinates were used).

What it does (own formulation and code):
  donor   our packing of m = n - k squares (k = 1, 2, 3) whose side L(m) is below our L(n);
  target  a box side S_t in (L(m), L(n)), several fractions of the jump L(n) - L(m) (largest first);
  open    centres scaled about the box centre by S_t / L(m) (uniform opening: every gap grows a little,
          which gives the quench room) or kept (variant chosen per trial);
  voids   clearance field on a 0.06 grid (numba): distance from a point to the nearest square boundary or
          wall; local maxima are void centres; the k squares go to distinct top voids (randomised among the
          best 6);
  angle   the inserted square's angle is the one of {0, 45 deg, the packing's own tilt palette, 24 uniform}
          with the smallest summed overlap depth against its neighbours (exact SAT, pack.geom.pair_sep);
  quench  L-BFGS on the overlap penalty at the fixed side S_t (pack.relax.relax), first with only the
          squares within radius 2.5-4 of the inserted ones free (local elastic quench: far squares are frozen
          by a stiff anchor term... implemented as a window relax), then the whole packing; repair to exact
          pair feasibility (pack.relax.repair);
  squeeze pack.compact.compact_rot (our rotating LP compactor) for the remaining budget.
Every result (n, X) is returned; integrate.accept keeps only verified improvements. Single process.
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
from numba import njit

from pack.geom import box, pair_sep, energy_grad
from pack.relax import relax, repair


# ----------------------------------------------------------------------------------------- geometry
@njit(cache=True)
def clearance(X, S, step):
    """grid of clearance values over [0,S]^2 (X normalised to that box)"""
    m = int(S / step) + 1
    C = np.empty((m, m))
    for a in range(m):
        for b in range(m):
            x = a * step; y = b * step
            C[a, b] = min(min(x, S - x), min(y, S - y))
    R = 1.25
    for i in range(X.shape[0]):
        xi, yi, t = X[i, 0], X[i, 1], X[i, 2]
        c, s = math.cos(t), math.sin(t)
        a0 = max(0, int((xi - 0.7071 - R) / step)); a1 = min(m - 1, int((xi + 0.7071 + R) / step) + 1)
        b0 = max(0, int((yi - 0.7071 - R) / step)); b1 = min(m - 1, int((yi + 0.7071 + R) / step) + 1)
        for a in range(a0, a1 + 1):
            for b in range(b0, b1 + 1):
                dx = a * step - xi; dy = b * step - yi
                u = abs(c * dx + s * dy) - 0.5; v = abs(-s * dx + c * dy) - 0.5
                if u <= 0 and v <= 0:
                    d = max(u, v)
                else:
                    uu = max(u, 0.0); vv = max(v, 0.0)
                    d = math.sqrt(uu * uu + vv * vv)
                if d < C[a, b]:
                    C[a, b] = d
    return C


def voids(X, S, step=0.06, k=12):
    """top-k local maxima of the clearance field: [(clearance, x, y)]"""
    C = clearance(X, S, step)
    m = C.shape[0]
    P = np.pad(C, 1, constant_values=-1.0)
    loc = np.ones_like(C, dtype=bool)
    for da in (-1, 0, 1):
        for db in (-1, 0, 1):
            if da or db:
                loc &= C >= P[1 + da:1 + da + m, 1 + db:1 + db + m]
    idx = np.argwhere(loc & (C > 0.15))
    vals = C[idx[:, 0], idx[:, 1]]
    order = np.argsort(-vals)
    out = []
    for o in order:
        a, b = idx[o]
        x, y = a * step, b * step
        if all((x - q[1]) ** 2 + (y - q[2]) ** 2 > 0.8 ** 2 for q in out):
            out.append((float(vals[o]), x, y))
        if len(out) >= k:
            break
    return out


@njit(cache=True)
def overlap_cost(X, x, y, t, S):
    """summed overlap depth of a square at (x, y, t) against X plus wall violation"""
    h = 0.5 * (abs(math.cos(t)) + abs(math.sin(t)))
    tot = max(0.0, h - x) + max(0.0, x + h - S) + max(0.0, h - y) + max(0.0, y + h - S)
    for j in range(X.shape[0]):
        dx = X[j, 0] - x; dy = X[j, 1] - y
        if dx * dx + dy * dy > 2.0:
            continue
        sep, o, k, sg = pair_sep(x, y, t, X[j, 0], X[j, 1], X[j, 2])
        if sep < 0:
            tot += -sep
    return tot


def palette(X):
    t = np.mod(X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
    tilt = np.unique(np.round(t[np.abs(t) > 0.02], 3))
    return np.concatenate([[0.0, math.pi / 4], tilt[:10], np.linspace(-math.pi / 4, math.pi / 4, 24, endpoint=False)])


def normalise(X):
    X = X.copy()
    h = 0.5 * (np.abs(np.cos(X[:, 2])) + np.abs(np.sin(X[:, 2])))
    X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    return X


def window_relax(X, free, S, maxiter):
    """relax only the squares in `free` at box side S (box [0,S]^2), others fixed"""
    idx = np.where(free)[0]
    if len(idx) == 0:
        return X, 0.0
    near = np.zeros(len(X), bool)
    P = X[idx, :2]
    for i in range(len(X)):                        # fixed squares that can touch the free ones
        if not free[i] and np.min((P[:, 0] - X[i, 0]) ** 2 + (P[:, 1] - X[i, 1]) ** 2) < 9.0:
            near[i] = True
    sub = np.where(free | near)[0]
    Y = X[sub].copy()
    fmask = free[sub]
    from scipy.optimize import minimize

    def f(v):
        Z = Y.copy(); Z[fmask] = v.reshape(-1, 3)
        E, G = energy_grad(Z, S, 0.5 * S, 0.5 * S, 1.0)
        return E, G[fmask].ravel()
    r = minimize(f, Y[fmask].ravel(), jac=True, method='L-BFGS-B',
                 options={'maxiter': maxiter, 'gtol': 1e-14, 'ftol': 1e-30, 'maxcor': 30})
    Z = X.copy(); Y[fmask] = r.x.reshape(-1, 3); Z[sub] = Y
    return Z, float(r.fun)


# ---------------------------------------------------------------------------------------------- moves
def insert_trial(Xm, Lm, k, S_t, rng, open_box=True, radius=3.0, tl=10.0):
    """one insertion trial; returns (X, side) of a pair-feasible packing of len(Xm) + k squares, or None"""
    X = normalise(Xm)
    if open_box:
        sc = S_t / Lm
        c = 0.5 * Lm
        X[:, 0] = 0.5 * S_t + (X[:, 0] - c) * sc
        X[:, 1] = 0.5 * S_t + (X[:, 1] - c) * sc
    else:
        X[:, :2] += 0.5 * (S_t - Lm)
    V = voids(X, S_t)
    if len(V) < k:
        return None
    pick = rng.choice(min(len(V), 6), size=k, replace=False)
    pal = palette(X)
    new = []
    for p in pick:
        _, x, y = V[p]
        costs = [overlap_cost(X, x, y, t, S_t) for t in pal]
        t = pal[int(np.argmin(costs))] + rng.normal(0, 0.01)
        new.append((x, y, t))
        X = np.vstack([X, [[x, y, t]]])
    nn = len(X)
    free = np.zeros(nn, bool)
    for (x, y, t) in new:
        free |= (X[:, 0] - x) ** 2 + (X[:, 1] - y) ** 2 < radius ** 2
    X, E = window_relax(X, free, S_t, 1500)
    if E > 1e-20:
        X, E = window_relax(X, np.ones(nn, bool), S_t, 2500) if nn <= 450 else window_relax(
            X, free | ((X[:, 0] - X[-1, 0]) ** 2 + (X[:, 1] - X[-1, 1]) ** 2 < (2 * radius) ** 2), S_t, 2500)
    if not np.isfinite(X).all():
        return None
    X, L = repair(X)
    return X, L, E


def _own(own_dir, m):
    p = os.path.join(own_dir, f'n{m:04d}.csv')
    j = os.path.join(own_dir, f'n{m:04d}.json')
    if not (os.path.exists(p) and os.path.exists(j)):
        return None, math.inf
    return pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float), float(json.load(open(j))['L'])


def run(n: int, seconds: float, seed: int, own_dir: str, log=None):
    """candidates [(n, X)] from insertion into own packings of n-1, n-2, n-3"""
    from pack.compact import compact_rot
    rng = np.random.default_rng(seed)
    t0 = time.time()
    _, Ln = _own(own_dir, n)
    if not math.isfinite(Ln):
        Ln = float(math.ceil(math.sqrt(n)))
    donors = []
    for k in (1, 2, 3):
        Xm, Lm = _own(own_dir, n - k)
        if Xm is not None and Lm < Ln - 2e-4:
            donors.append((k, Xm, Lm))
    if not donors:
        return []
    out = []
    best = Ln
    trial = 0
    while time.time() - t0 < seconds:
        k, Xm, Lm = donors[trial % len(donors)] if trial < 2 * len(donors) else donors[int(rng.integers(len(donors)))]
        trial += 1
        lam = [0.98, 0.9, 0.75, 0.6][int(rng.integers(4))] if trial > len(donors) else 0.98
        S_t = Lm + lam * (min(Ln, best) - Lm)
        r = insert_trial(Xm, Lm, k, S_t, rng, open_box=bool(rng.random() < 0.7),
                         radius=float(rng.choice([2.0, 3.0, 4.5])))
        if r is None:
            continue
        X, L, E = r
        left = seconds - (time.time() - t0)
        if L > best + 0.02 or left < 1.0:
            if log:
                log(f'n={n} k={k} S_t={S_t:.4f} quench E={E:.1e} repair L={L:.5f} (own {Ln:.5f}) skip')
            continue
        Z, Lz = compact_rot(X, iters=int(min(150, max(10, 2 * left))), time_limit=min(0.5 * left, 6.0 + n / 40))
        if log:
            log(f'n={n} k={k} S_t={S_t:.4f} E={E:.1e} repair {L:.5f} compact {Lz:.6f} own {Ln:.6f}')
        if Lz < best - 1e-9:
            best = Lz
            out.append((n, Z))
    return out
