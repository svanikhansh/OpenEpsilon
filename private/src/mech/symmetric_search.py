"""Symmetric search (queue item symmetric_search): shape-continuation ("hardening") restricted to a
symmetric subspace, then an unconstrained finish with our LP compactor.

Hypothesis. Our hardening search (pack/soft.py) reaches the records up to about 30 squares and falls
0.03-0.12 short at 50-90 (experiments E002/E003). Imposing a symmetry of the centred box leaves only
one representative per orbit free: half the squares for a 180-degree turn (C2) or a mirror (diagonal
or axis), a quarter for a 90-degree turn (C4). If the search difficulty is set by the number of free
squares, a symmetric run at n behaves like a free run at n/2 or n/4, inside the region where
hardening works. Many record packings are symmetric or nearly so; the final compaction is free, so a
symmetric start can still settle into an asymmetric jam.

How it works.
  * Orbit structure: every square i has a representative src[i] and an operation op[i] (identity,
    180-degree turn, diagonal mirror, 90/270-degree turns, axis mirror) about the box centre (0, 0).
    Representatives fixed by the group are constrained: the C2/C4 centre square (x = y = 0, angle free),
    a square on the mirror line (on the line, angle 0 or 45 degrees).
  * Energy: pack.soft.energy on the full configuration (rounded squares of parameter tau, walls of the
    centred box, our own numba code). By equivariance the gradient of an image is the image of the
    representative's gradient, so we step the representatives only (projected for fixed squares) and
    rebuild the images exactly: the packing is exactly symmetric at every step.
  * Schedules: cold starts (random representatives in a large box, tau 1 -> 0 under box pressure, the
    E002 schedule) and warm starts (our own packing of n, or of n + 1 / n + 2 minus the highest-load
    squares, symmetrised by an optimal assignment against its image, then re-rounded to tau0 <= 0.3
    and hardened again under pressure).
  * Finish: repair (scale to feasibility), pack.compact.compact_rot without the symmetry constraint on
    the best few distinct sides; integrate.accept does the 2e-12 margin finalize and official verify.

How it differs from the public idea. GeiserX's "methods_soft" notes (github.com/GeiserX/squares-in-squares,
avenues/methods.md, sections 3b-3c) describe "mirror islands" in a genetic algorithm: the half of the
squares below the diagonal plus their mirror images, relaxed in the symmetric subspace, as a GA seed;
they report the seed settles 0.004-0.03 above the legal side and the island never recovered (their
452 control stayed red). Here symmetry is used inside a global shape-continuation search (cold
starts), with four groups instead of one mirror, assignment-based symmetrisation instead of the
half-cut, and an unconstrained LP finish. Credits: shape continuation after Nakajima 2026
(arXiv 2610.14463), our pack/soft.py; symmetric record packings in E. Friedman's "Squares in Squares"
catalogue (erich-friedman.github.io/packing/squinsqu) and D. Ellsworth's catalogue motivated the idea
(no layouts copied); GeiserX's notes for the mirror-island lesson. No public code seen or copied.
"""
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from numba import njit

from pack.soft import energy

Q = math.pi / 2
# op codes: 0 id, 1 rot180, 2 diag mirror, 3 rot90, 4 rot270, 5 axis mirror (x -> -x),
# 6 anti-diagonal mirror, 7 axis mirror (y -> -y)
GROUPS = {'c2': (1,), 'd': (2,), 'c4': (3, 1, 4), 'm': (5,), 'dd': (2, 6, 1), 'mm': (5, 7, 1)}
# fixed-square types: centre with free angle (C2, C4), on the diagonal, on the axis x = 0, centre with
# angle 0 / 45 degrees (D2 groups), on the anti-diagonal, on the axis y = 0
FIX_CENTRE, FIX_DIAG, FIX_AXIS, FIX_CENTRE_T, FIX_ANTI, FIX_AXISY = 1, 2, 3, 4, 5, 6


@njit(cache=True)
def _apply(o, x, y, t):
    if o == 0:
        return x, y, t
    if o == 1:
        return -x, -y, t
    if o == 2:
        return y, x, -t
    if o == 3:
        return -y, x, t
    if o == 4:
        return y, -x, t
    if o == 5:
        return -x, y, -t
    if o == 6:
        return -y, -x, -t
    return x, -y, -t


@njit(cache=True)
def _project(P, src, op, fix, tfix):
    n = P.shape[0]
    for i in range(n):
        if src[i] == i:
            f = fix[i]
            if f == FIX_CENTRE:
                P[i, 0] = 0.0; P[i, 1] = 0.0
            elif f == FIX_DIAG:
                s = 0.5 * (P[i, 0] + P[i, 1]); P[i, 0] = s; P[i, 1] = s; P[i, 2] = tfix[i]
            elif f == FIX_AXIS:
                P[i, 0] = 0.0; P[i, 2] = tfix[i]
            elif f == FIX_CENTRE_T:
                P[i, 0] = 0.0; P[i, 1] = 0.0; P[i, 2] = tfix[i]
            elif f == FIX_ANTI:
                s = 0.5 * (P[i, 0] - P[i, 1]); P[i, 0] = s; P[i, 1] = -s; P[i, 2] = tfix[i]
            elif f == FIX_AXISY:
                P[i, 1] = 0.0; P[i, 2] = tfix[i]
    for i in range(n):
        r = src[i]
        if r != i:
            x, y, t = _apply(op[i], P[r, 0], P[r, 1], P[r, 2])
            P[i, 0] = x; P[i, 1] = y; P[i, 2] = t


@njit(cache=True)
def sym_run(P0, L0, src, op, fix, tfix, tau0, nC, nM, nS, mu, nz, seed, lr, mom):
    """Hardening in the symmetric subspace. Phases: C (tau = tau0, pressure 3 mu, noise nz -> 0),
    M (tau0 -> 0, pressure mu, noise 0.27 nz -> 0), S (tau 0, pressure mu -> 1e-4 mu). Returns P, L."""
    np.random.seed(seed)
    n = P0.shape[0]
    P = P0.copy(); L = L0
    _project(P, src, op, fix, tfix)
    Vel = np.zeros((n, 3)); vL = 0.0
    G = np.zeros((n, 3)); W = np.zeros((8, 2)); g = np.zeros(6)
    cap_x = 0.03; cap_t = 0.03
    total = nC + nM + nS
    for step in range(total):
        if step < nC:
            u = step / max(nC, 1); tau = tau0; press = 3 * mu; noise = nz * (1 - u)
        elif step < nC + nM:
            u = (step - nC) / max(nM, 1); tau = tau0 * (1.0 - u); press = mu; noise = 0.27 * nz * (1 - u)
        else:
            u = (step - nC - nM) / max(nS, 1); tau = 0.0; press = mu * 10.0 ** (-4 * u); noise = 0.0
        E, dEL = energy(P, L, tau, G, W, g)
        for i in range(n):
            if src[i] != i:
                continue
            f = fix[i]
            gx = G[i, 0]; gy = G[i, 1]; gt = G[i, 2]
            if f == FIX_CENTRE:
                gx = 0.0; gy = 0.0
            elif f == FIX_DIAG:
                s = 0.5 * (gx + gy); gx = s; gy = s; gt = 0.0
            elif f == FIX_AXIS:
                gx = 0.0; gt = 0.0
            elif f == FIX_CENTRE_T:
                gx = 0.0; gy = 0.0; gt = 0.0
            elif f == FIX_ANTI:
                s = 0.5 * (gx - gy); gx = s; gy = -s; gt = 0.0
            elif f == FIX_AXISY:
                gy = 0.0; gt = 0.0
            gg = (gx, gy, gt)
            for c in range(3):
                Vel[i, c] = mom * Vel[i, c] - lr * gg[c]
                cap = cap_t if c == 2 else cap_x
                st = Vel[i, c]
                if st > cap: st = cap
                elif st < -cap: st = -cap
                P[i, c] += st
                if noise > 0:
                    P[i, c] += np.random.normal() * noise * (1.5 if c == 2 else 1.0)
        _project(P, src, op, fix, tfix)
        vL = mom * vL - 0.02 * (press + dEL)
        if vL > 0.03: vL = 0.03
        elif vL < -0.03: vL = -0.03
        L += vL
    return P, L


# ---------------------------------------------------------------- orbit structures

def orbit_struct(n, group, nfix, rng):
    """Random orbit layout: arrays src, op, fix, tfix (fixed squares first). Returns None if n does
    not fit the group (e.g. C4 needs n = 0 or 1 mod 4)."""
    ops = GROUPS[group]
    k = len(ops) + 1
    src = np.arange(n, dtype=np.int64); op = np.zeros(n, np.int64)
    fix = np.zeros(n, np.int64); tfix = np.zeros(n)
    if group in ('dd', 'mm'):
        # n = c + 2 (a + b) + 4 k: c centre square, a / b two-square orbits on the two mirror lines
        c = n % 2
        r = (n - c) // 2                      # a + b + 2 k
        ab = [v for v in range(r % 2, min(r, int(math.sqrt(n))) + 1, 2)]
        if not ab:
            return None
        ab = int(rng.choice(ab[:max(1, len(ab))]))
        a = int(rng.integers(ab + 1)); b = ab - a
        f1, f2 = (FIX_DIAG, FIX_ANTI) if group == 'dd' else (FIX_AXIS, FIX_AXISY)
        i = 0
        if c:
            fix[0] = FIX_CENTRE_T; tfix[0] = 0.0 if rng.random() < 0.6 else math.pi / 4; i = 1
        for cnt, f in ((a, f1), (b, f2)):
            for _ in range(cnt):
                fix[i] = f; tfix[i] = 0.0 if rng.random() < 0.6 else math.pi / 4
                src[i + 1] = i; op[i + 1] = 1; i += 2
        while i < n:
            for q, o in enumerate(ops):
                src[i + 1 + q] = i; op[i + 1 + q] = o
            i += 4
        return src, op, fix, tfix
    if group in ('c2', 'c4'):
        nfix = n % k
        if nfix > 1:
            return None
    elif (n - nfix) % 2 or nfix < 0 or nfix > n:
        return None
    for i in range(nfix):
        fix[i] = FIX_CENTRE if group in ('c2', 'c4') else (FIX_DIAG if group == 'd' else FIX_AXIS)
        tfix[i] = 0.0 if rng.random() < 0.6 else math.pi / 4
    i = nfix
    while i < n:
        for a, o in enumerate(ops):
            src[i + 1 + a] = i; op[i + 1 + a] = o
        i += k
    return src, op, fix, tfix


def cold_start(n, group, nfix, rng, Lfac=3.2):
    s = orbit_struct(n, group, nfix, rng)
    if s is None:
        return None
    L = math.sqrt(Lfac * n)
    P = np.zeros((n, 3))
    P[:, 0] = (rng.random(n) - 0.5) * (L - 1.0)
    P[:, 1] = (rng.random(n) - 0.5) * (L - 1.0)
    P[:, 2] = rng.random(n) * Q
    return P, L, s


def _wrapq(t):
    return np.mod(t + Q / 2, Q) - Q / 2


def symmetrise(X, group):
    """Pair each square with the square nearest to its image (optimal assignment), make orbits,
    average each orbit's poses into the symmetric subspace. Returns (P centred, src, op, fix, tfix)."""
    from scipy.optimize import linear_sum_assignment
    from pack.geom import box
    if group == 'c4':
        return None
    o = GROUPS[group][0]
    _, cx, cy = box(X)
    P = X.copy(); P[:, 0] -= cx; P[:, 1] -= cy
    n = len(P)
    I = np.array([_apply(o, *P[i]) for i in range(n)])
    D = np.hypot(I[:, None, 0] - P[None, :, 0], I[:, None, 1] - P[None, :, 1])
    _, perm = linear_sum_assignment(D)                 # image of i is closest to perm[i]
    used = np.zeros(n, bool)
    reps, pairs = [], []
    for i in np.argsort(D[np.arange(n), perm]):
        if used[i]:
            continue
        j = perm[i]
        if j == i or used[j]:
            reps.append(i); used[i] = True
        else:
            pairs.append((i, j)); used[i] = used[j] = True
    # self-images: C2 allows one (the centre); mirrors any number on the line
    if group == 'c2':
        reps.sort(key=lambda i: np.hypot(P[i, 0], P[i, 1]))
        while len(reps) > 1:
            pairs.append((reps.pop(), reps.pop()))
    else:
        if (n - len(reps)) % 2:
            return None
        if len(reps) > max(2, int(1.5 * math.sqrt(n))):
            return None
    order = list(reps) + [q for pr in pairs for q in pr]
    Y = P[order]
    src = np.arange(n, dtype=np.int64); opa = np.zeros(n, np.int64)
    fix = np.zeros(n, np.int64); tfix = np.zeros(n)
    nf = len(reps)
    for a in range(nf):
        if group == 'c2':
            fix[a] = FIX_CENTRE
        else:
            fix[a] = FIX_DIAG if group == 'd' else FIX_AXIS
            t = abs(_wrapq(Y[a, 2]))
            tfix[a] = 0.0 if t < math.pi / 8 else math.pi / 4
    for b in range(len(pairs)):
        i, j = nf + 2 * b, nf + 2 * b + 1
        xj, yj, tj = _apply(o, *Y[j])                   # bring j back onto i (all ops are involutions)
        Y[i, 0] = 0.5 * (Y[i, 0] + xj); Y[i, 1] = 0.5 * (Y[i, 1] + yj)
        Y[i, 2] = Y[i, 2] + 0.5 * _wrapq(tj - Y[i, 2])
        src[j] = i; opa[j] = o
    return Y, src, opa, fix, tfix


# ---------------------------------------------------------------- driver

def _own(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None
    X = pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)
    return X if len(X) == m else None


def _side(X):
    from pack.compact import side
    return side(X)


def _legal(P):
    from pack.relax import repair
    if not np.isfinite(P).all():
        return None, math.inf
    X, L = repair(P)
    return X, L


def _drop(X, k):
    """n + k minus the k highest-load squares (no compaction; the soft run settles it)"""
    from pack.tighten import contact_loads
    for _ in range(k):
        try:
            w = contact_loads(X)
        except Exception:
            w = None
        i = int(np.argmax(w)) if w is not None and np.isfinite(w).all() else len(X) // 2
        X = np.delete(X, i, axis=0)
    return X


def _groups_for(n):
    g = ['c2', 'd', 'm']
    if n % 4 in (0, 1):
        g.append('c4')
    if n >= 60:
        g += ['dd', 'mm']
    return g


def _nfix_choices(n, group, rng):
    if group in ('c2', 'c4', 'dd', 'mm'):
        return 0
    k = int(math.sqrt(n))
    c = [f for f in range(n % 2, k + 1, 2)]
    return int(rng.choice(c))


def run(n: int, seconds: float, seed: int, own_dir: str, log=None, return_stats=False, top=4,
        cold_frac=0.6):
    """Anytime: cold and warm symmetric hardening runs for ~ (1 - finish share) of the budget, then
    compact_rot on the `top` best distinct legal sides. Returns [(n, X)] best first."""
    from pack.compact import compact_rot
    warnings.filterwarnings('ignore')
    t0 = time.time()
    rng = np.random.default_rng(seed)
    B = 1.0 if n <= 80 else 0.7
    nC, nM, nS = int(2500 * B), int(7500 * B), int(1500 * B)
    finish = min(0.45 * seconds, top * max(2.0, n / 25.0))
    warm = []
    for k in (0, 1, 2):
        X = _own(own_dir, n + k)
        if X is None:
            continue
        if k:
            X = _drop(X, k)
        for gname in ('c2', 'd', 'm'):
            s = symmetrise(X, gname)
            if s is not None:
                warm.append((f'w{k}-{gname}', s, _side(X)))
    pool = []           # (L_legal, tag, X)
    stats = dict(runs=0, cold=0, warm=0)
    groups = _groups_for(n)
    while time.time() - t0 < seconds - finish:
        stats['runs'] += 1
        sd = int(rng.integers(1 << 30))
        if warm and rng.random() > cold_frac:
            tag, (Y, src, op, fix, tfix), Lw = warm[int(rng.integers(len(warm)))]
            tau0 = float(rng.choice([0.05, 0.1, 0.2, 0.3]))
            nz = float(rng.choice([0.0, 0.001, 0.003]))
            P, L = sym_run(Y, Lw * (1 + 0.5 * tau0), src, op, fix, tfix, tau0,
                           int(800 * B), int(3000 * B), nS, 0.16, nz, sd, 0.04, 0.85)
            stats['warm'] += 1
        else:
            g = groups[int(rng.integers(len(groups)))]
            st = cold_start(n, g, _nfix_choices(n, g, rng), rng)
            if st is None:
                continue
            P0, L0, (src, op, fix, tfix) = st
            nz = 0.015 * 8.0 * float(rng.choice([0.04, 0.1, 0.15, 0.4]))
            f = float(rng.choice([1.0, 2.0]))      # round 2: also sample slower quenches
            P, L = sym_run(P0, L0, src, op, fix, tfix, 1.0, int(f * nC), int(f * nM), int(f * nS),
                           0.16, nz, sd, 0.04, 0.85)
            tag = f'c-{g}'
            stats['cold'] += 1
        X, Lr = _legal(P)
        if X is not None and Lr < 1.2 * math.sqrt(n) + 2:
            pool.append((Lr, tag, X))
            if log and len(pool) % 20 == 0:
                best = min(pool, key=lambda r: r[0])
                log(f'  {stats["runs"]} runs, best legal {best[0]:.6f} ({best[1]}) {time.time() - t0:.0f}s')
    pool.sort(key=lambda r: r[0])
    pick, seen = [], []
    for Lr, tag, X in pool:
        if all(abs(Lr - s) > 1e-5 for s in seen):
            seen.append(Lr); pick.append((Lr, tag, X))
        if len(pick) >= top:
            break
    out, fin = [], []
    for c, (Lr, tag, X) in enumerate(pick):
        left = seconds - (time.time() - t0)
        tl = max(1.0, left / (len(pick) - c) - 0.5)
        try:
            Z, Lz = compact_rot(X, iters=200, time_limit=tl, warm=n >= 80)
        except Exception:
            continue
        from pack.geom import min_sep
        if min_sep(Z)[0] < 0:
            Z, Lz = _legal(Z)
        Lz = _side(Z)
        out.append((n, Z)); fin.append((tag, Lr, Lz))
        if log:
            log(f'  finish {tag}: soft-legal {Lr:.6f} -> compact {Lz:.9f}')
    out.sort(key=lambda t: _side(t[1]))
    stats['finish'] = fin
    stats['secs'] = round(time.time() - t0, 1)
    return (out, stats) if return_stats else out
