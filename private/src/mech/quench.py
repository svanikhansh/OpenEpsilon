"""Perturb-and-squeeze ("quench") on our own packings, with a smooth augmented-Lagrangian squeeze.

What it does (queue item `quench`, private/cloud/QUEUE.md)
  A chain of many short trials per size, greedy on the side L (keep the best, restart from it):
  1. kick: shake a subset of squares of the current best packing (a contact-load-weighted cluster of 4-40
     squares displaced and re-angled, or every square jiggled slightly, or a band of squares re-angled), and
     loosen the box by a factor 1 + eps (centres scaled);
  2. squeeze: minimise the side s of the box [0, s]^2 under non-overlap with a PHR augmented Lagrangian that
     is smooth by construction (below), so the packing shrinks until it jams;
  3. restore exact feasibility (uniform scaling about the box centre, pack.relax.repair), then polish with
     the rotating LP compactor pack.compact.compact_rot; keep if the side shrank.
  Seeds: our packing for n, and our n+1 packing minus its highest-load square (compacted).

Smooth squeeze formulation (learned from Evan Daniel's "fq" fast smooth quench, the Rust engine shipped in
the public Kaggle notebook alexchilton/fault-line-dp-basin-hopping-lb-22-2620 (evand/search/packer/src/fq.rs),
read as data, its header and outer loop only; no code copied): each near pair (i, j) carries its OWN
separating line, a unit normal u = (cos phi, sin phi) and an offset d measured from the midpoint M of the two
centres; constraints u.(p - M) - d <= 0 for the 4 corners p of i and d - u.(q - M) <= 0 for the 4 corners q
of j; every corner inside [0, s]^2. All constraints are smooth in (x, y, theta, phi, d, s), so the PHR
augmented Lagrangian  s + sum_k (mu/2) max(0, g_k + lam_k/mu)^2 - lam_k^2/(2 mu)  is C^1 and L-BFGS does not
stall at the face-to-face kinks of a SAT-penetration penalty (our pack/soft.py, pack/relax.py). Outer loop:
multiplier update lam <- max(0, lam + mu g), mu *= 10 when the violation did not drop to a quarter (cap
mu_max), Verlet pair list with a skin. Defaults mu0 = 10, mu_max = 100, loosen up to 1.02 follow the
published fq defaults. "Perturb + squeeze" as a search move: Evan Daniel (fq hop) and alessandrodaldossi
("A few hints", Kaggle discussion), idea only.

Our own parts: the numba evaluator and gradient, the pair-line initialisation from the best SAT axis, the
trial kinds (load-weighted cluster shake via pack.tighten.contact_loads, palette re-angling, tilt bands), the
greedy chain, and the repair + compact_rot finish. ALM itself is standard (Hestenes-Powell-Rockafellar).

Expected use: n ~ 50-400 own packings that are jammed but not exact grids. Cost: one trial is one squeeze
(0.05-1 s at n = 50-400) plus a short compact_rot (0.2-3 s). Single process; anytime over `seconds`.
"""
import math
import os
import time
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from pack.compact import compact_rot, side, true_min_slack, _axes_full
from pack.geom import box, min_sep
from pack.relax import repair
from pack.tighten import contact_loads

SQ2 = math.sqrt(2.0)


def _guard_highs(limit=8.0):
    """A warm-started HiGHS solve inside compact_rot occasionally never returns (seen at n ~ 300). We cannot
    edit pack/compact.py, so in this process every highspy.Highs gets a time limit: a timed-out solve is
    reported as not optimal and compact_rot shrinks its trust region instead of hanging."""
    import highspy
    if getattr(highspy, '_quench_guard', False):
        return
    base = highspy.Highs

    class _Timed(base):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.setOptionValue('time_limit', float(limit))

    highspy.Highs = _Timed
    highspy._quench_guard = True


CA = np.array([0.5, -0.5, -0.5, 0.5])
CB = np.array([0.5, 0.5, -0.5, -0.5])


# ------------------------------------------------------------------ smooth ALM evaluator (numba)
@njit(cache=True)
def _psi(g, lam, mu):
    """PHR term and its derivative wrt g"""
    t = g + lam / mu
    if t > 0.0:
        return 0.5 * mu * t * t - lam * lam / (2.0 * mu), mu * t
    return -lam * lam / (2.0 * mu), 0.0


@njit(cache=True)
def alm_eval(v, n, P, lp, lw, mu, delta, G):
    """f = s + sum psi(g + delta) over pair-line corner constraints and wall corner constraints.
    v = [x_i, y_i, t_i (i < n), s, (phi_k, d_k) (k < npairs)]; fills G; returns f."""
    for q in range(v.shape[0]):
        G[q] = 0.0
    s = v[3 * n]
    f = s
    G[3 * n] = 1.0
    # walls
    for i in range(n):
        x = v[3 * i]; y = v[3 * i + 1]; t = v[3 * i + 2]
        c = math.cos(t); sn = math.sin(t)
        for k in range(4):
            qx = CA[k] * c - CB[k] * sn; qy = CA[k] * sn + CB[k] * c
            px = x + qx; py = y + qy
            # -px <= 0, px - s <= 0, -py <= 0, py - s <= 0
            for w in range(4):
                if w == 0: g = -px
                elif w == 1: g = px - s
                elif w == 2: g = -py
                else: g = py - s
                val, dg = _psi(g + delta, lw[i, 4 * k + w], mu)
                f += val
                if dg != 0.0:
                    if w == 0:
                        G[3 * i] -= dg; G[3 * i + 2] -= dg * (-qy)
                    elif w == 1:
                        G[3 * i] += dg; G[3 * i + 2] += dg * (-qy); G[3 * n] -= dg
                    elif w == 2:
                        G[3 * i + 1] -= dg; G[3 * i + 2] -= dg * qx
                    else:
                        G[3 * i + 1] += dg; G[3 * i + 2] += dg * qx; G[3 * n] -= dg
    # pairs
    base = 3 * n + 1
    for k in range(P.shape[0]):
        i = P[k, 0]; j = P[k, 1]
        phi = v[base + 2 * k]; d = v[base + 2 * k + 1]
        ux = math.cos(phi); uy = math.sin(phi)
        hx = 0.5 * (v[3 * i] - v[3 * j]); hy = 0.5 * (v[3 * i + 1] - v[3 * j + 1])   # c_i - M
        for side_ in range(2):
            o = i if side_ == 0 else j
            t = v[3 * o + 2]
            c = math.cos(t); sn = math.sin(t)
            sg = 1.0 if side_ == 0 else -1.0          # i: u.(p-M) - d ; j: d - u.(q-M)
            ox = hx if side_ == 0 else -hx; oy = hy if side_ == 0 else -hy   # c_o - M
            for cc in range(4):
                qx = CA[cc] * c - CB[cc] * sn; qy = CA[cc] * sn + CB[cc] * c
                rx = ox + qx; ry = oy + qy             # p - M
                g = sg * (ux * rx + uy * ry - d)
                val, dg = _psi(g + delta, lp[k, 4 * side_ + cc], mu)
                f += val
                if dg != 0.0:
                    a = dg * sg
                    # d(p-M)/dc_o = +1/2 I, d/dc_other = -1/2 I (since M = (c_i + c_j)/2)
                    G[3 * o] += 0.5 * a * ux; G[3 * o + 1] += 0.5 * a * uy
                    ot = j if side_ == 0 else i
                    G[3 * ot] -= 0.5 * a * ux; G[3 * ot + 1] -= 0.5 * a * uy
                    G[3 * o + 2] += a * (ux * (-qy) + uy * qx)
                    G[base + 2 * k] += a * (-uy * rx + ux * ry)
                    G[base + 2 * k + 1] -= a
    return f


@njit(cache=True)
def alm_update(v, n, P, lp, lw, mu, delta, do_update):
    """max constraint violation (of g + delta) and, if do_update, the PHR multiplier update"""
    s = v[3 * n]
    viol = 0.0
    for i in range(n):
        x = v[3 * i]; y = v[3 * i + 1]; t = v[3 * i + 2]
        c = math.cos(t); sn = math.sin(t)
        for k in range(4):
            qx = CA[k] * c - CB[k] * sn; qy = CA[k] * sn + CB[k] * c
            px = x + qx; py = y + qy
            for w in range(4):
                if w == 0: g = -px
                elif w == 1: g = px - s
                elif w == 2: g = -py
                else: g = py - s
                g += delta
                if g > viol: viol = g
                if do_update:
                    lw[i, 4 * k + w] = max(0.0, lw[i, 4 * k + w] + mu * g)
    base = 3 * n + 1
    for k in range(P.shape[0]):
        i = P[k, 0]; j = P[k, 1]
        phi = v[base + 2 * k]; d = v[base + 2 * k + 1]
        ux = math.cos(phi); uy = math.sin(phi)
        hx = 0.5 * (v[3 * i] - v[3 * j]); hy = 0.5 * (v[3 * i + 1] - v[3 * j + 1])
        for side_ in range(2):
            o = i if side_ == 0 else j
            t = v[3 * o + 2]
            c = math.cos(t); sn = math.sin(t)
            sg = 1.0 if side_ == 0 else -1.0
            ox = hx if side_ == 0 else -hx; oy = hy if side_ == 0 else -hy
            for cc in range(4):
                qx = CA[cc] * c - CB[cc] * sn; qy = CA[cc] * sn + CB[cc] * c
                g = sg * (ux * (ox + qx) + uy * (oy + qy) - d) + delta
                if g > viol: viol = g
                if do_update:
                    lp[k, 4 * side_ + cc] = max(0.0, lp[k, 4 * side_ + cc] + mu * g)
    return viol


@njit(cache=True)
def _corner_proj(x, y, t, ux, uy, mx, my):
    c = math.cos(t); sn = math.sin(t)
    lo = 1e300; hi = -1e300
    for k in range(4):
        px = x + CA[k] * c - CB[k] * sn - mx; py = y + CA[k] * sn + CB[k] * c - my
        p = ux * px + uy * py
        if p < lo: lo = p
        if p > hi: hi = p
    return lo, hi


def _init_lines(X, P):
    """phi along the best SAT axis from i to j, d halfway between the two squares' projections"""
    if len(P) == 0:
        return np.zeros((0, 2))
    s0, own, kk, sg = _axes_full(X, P)
    i, j = P[:, 0], P[:, 1]
    a = np.where(own == 0, X[i, 2], X[j, 2]) + kk * (math.pi / 2) + np.where(sg < 0, math.pi, 0.0)
    out = np.zeros((len(P), 2))
    out[:, 0] = a
    for k in range(len(P)):
        ux, uy = math.cos(a[k]), math.sin(a[k])
        mx = 0.5 * (X[i[k], 0] + X[j[k], 0]); my = 0.5 * (X[i[k], 1] + X[j[k], 1])
        _, hi_i = _corner_proj(X[i[k], 0], X[i[k], 1], X[i[k], 2], ux, uy, mx, my)
        lo_j, _ = _corner_proj(X[j[k], 0], X[j[k], 1], X[j[k], 2], ux, uy, mx, my)
        out[k, 1] = 0.5 * (hi_i + lo_j)
    return out


def _pairs(X, cut):
    return np.array(sorted(cKDTree(X[:, :2]).query_pairs(cut)), dtype=np.int64).reshape(-1, 2)


def squeeze(X, s0, mu0=10.0, mu_max=100.0, tol=1e-7, skin=0.3, max_outer=40, delta=0.0, time_limit=30.0):
    """ALM squeeze of poses X (lower-left of box at 0) from side s0. Returns (X, s, viol)."""
    t0 = time.time()
    n = len(X)
    X = X.copy()
    cut = SQ2 + skin
    P = _pairs(X, cut); lines = _init_lines(X, P)
    lp = np.zeros((len(P), 8)); lw = np.zeros((n, 16))
    v = np.concatenate([X.ravel(), [s0], lines.ravel()])
    xref = X[:, :2].copy()
    mu = mu0; prev = math.inf; viol = math.inf; s = s0
    G = np.zeros_like(v)
    outer = 0
    while outer < max_outer and time.time() - t0 < time_limit:
        outer += 1
        G = np.zeros_like(v)

        def fg(z):
            f = alm_eval(z, n, P, lp, lw, mu, delta, G)
            return f, G.copy()

        res = minimize(fg, v, jac=True, method='L-BFGS-B',
                       options={'maxiter': 3000, 'gtol': max(1e-9, 1e-3 / math.sqrt(mu)), 'ftol': 1e-15, 'maxcor': 12})
        v = res.x
        X = v[:3 * n].reshape(n, 3).copy(); s = v[3 * n]
        if np.abs(X[:, :2] - xref).max() > 0.5 * skin:
            # rebuild the pair list; keep lines and multipliers of retained pairs
            old = {(int(a), int(b)): k for k, (a, b) in enumerate(P)}
            Pn = _pairs(X, cut)
            ln = _init_lines(X, Pn); lpn = np.zeros((len(Pn), 8))
            oldl = v[3 * n + 1:].reshape(-1, 2)
            for k, (a, b) in enumerate(Pn):
                kk = old.get((int(a), int(b)))
                if kk is not None:
                    ln[k] = oldl[kk]; lpn[k] = lp[kk]
            P, lp = Pn, lpn
            v = np.concatenate([X.ravel(), [s], ln.ravel()])
            xref = X[:, :2].copy()
            if len(P) > 12 * n:        # collapsed
                break
            continue
        viol = alm_update(v, n, P, lp, lw, mu, delta, True)
        if viol < tol and mu >= mu0:
            break
        if viol > 0.25 * prev and mu < mu_max:
            mu *= 10.0
        prev = viol
    return X, s, viol


# ------------------------------------------------------------------ search
def _own(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None
    return pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)


def _feasible(X):
    return len(X) < 2 or min_sep(X)[0] >= 0.0


def _normalise(X):
    from pack.compact import half_ext
    X = X.copy()
    h = half_ext(X[:, 2], 0.0)
    X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    return X


def _compact(X, tl, iters=60):
    try:
        Z, L = compact_rot(X, iters=iters, time_limit=tl, warm=len(X) >= 80)
    except Exception:
        return None, math.inf
    if not _feasible(Z):
        Z, L = repair(Z)
        if not _feasible(Z):
            return None, math.inf
    return Z, side(Z)


def _loads(X):
    try:
        w = contact_loads(X)
    except Exception:
        w = None
    if w is None or not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones(len(X)) / len(X)
    w = w + 1e-3 * w.max()
    return w / w.sum()


def _palette(X):
    t = np.mod(X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
    tilt = np.unique(np.round(t[np.abs(t) > 0.02], 3))
    return np.concatenate([[0.0, 0.0, math.pi / 4], tilt[:10]])


def kick(X, w, rng):
    """returns (Y, loosen factor, kind)"""
    n = len(X)
    Y = _normalise(X)
    L = side(Y)
    u = rng.random()
    if u < 0.25:                                   # global jiggle
        kind = 'g'
        Y[:, :2] += rng.normal(0, rng.uniform(0.005, 0.05), (n, 2))
        Y[:, 2] += rng.normal(0, rng.uniform(0.002, 0.03), n)
        lo = 1 + rng.uniform(0.0, 0.02)
    elif u < 0.85:                                 # load-weighted cluster shake
        kind = 'c'
        i0 = rng.choice(n, p=w)
        k = int(min(n - 1, rng.integers(4, 41)))
        d = np.hypot(Y[:, 0] - Y[i0, 0], Y[:, 1] - Y[i0, 1])
        cl = np.argsort(d)[:k]
        pal = _palette(Y)
        sig = rng.choice([0.05, 0.15, 0.3])
        mode = rng.random()
        for i in cl:
            Y[i, :2] += rng.normal(0, sig, 2)
            if mode < 0.4:
                Y[i, 2] += rng.normal(0, 0.05)
            elif mode < 0.8:
                Y[i, 2] = rng.choice(pal) + rng.normal(0, 0.01)
            else:
                Y[i, 2] = rng.uniform(-math.pi / 4, math.pi / 4)
        lo = 1 + rng.uniform(0.0, 0.01)
    else:                                          # band re-angle: squares near a random line
        kind = 'b'
        a = rng.uniform(0, math.pi)
        c0 = rng.uniform(0.2, 0.8, 2) * L
        dist = np.abs(-math.sin(a) * (Y[:, 0] - c0[0]) + math.cos(a) * (Y[:, 1] - c0[1]))
        bw = rng.uniform(0.5, 2.5)
        sel = dist < bw
        th = rng.choice(_palette(Y)) if rng.random() < 0.5 else rng.uniform(-math.pi / 4, math.pi / 4)
        Y[sel, 2] = th + rng.normal(0, 0.01, sel.sum())
        Y[sel, :2] += rng.normal(0, 0.05, (sel.sum(), 2))
        lo = 1 + rng.uniform(0.005, 0.02)
    # loosen: scale centres about the box centre, clamp inside the loosened box
    cx = cy = 0.5 * L
    Y[:, 0] = cx + (Y[:, 0] - cx) * lo + 0.5 * L * (lo - 1)
    Y[:, 1] = cy + (Y[:, 1] - cy) * lo + 0.5 * L * (lo - 1)
    Y[:, :2] = np.clip(Y[:, :2], 0.5, L * lo - 0.5)
    return Y, L * lo, kind


def trial(X, w, rng, tl, Lref):
    Y, s1, kind = kick(X, w, rng)
    Z, s, viol = squeeze(Y, s1, time_limit=max(2.0, 4 * tl))
    if not np.isfinite(Z).all():
        return None, math.inf, kind
    Z, Lr = repair(Z)
    if Lr > Lref + 0.3:
        return None, Lr, kind
    Z, Lz = _compact(Z, 0.5 * tl, iters=20)
    if Z is None:
        return None, math.inf, kind
    if Lz < Lref + 0.01:
        Z, Lz = _compact(Z, tl)
    return Z, Lz, kind


def _qtime(n):
    return float(min(4.0, max(0.25, n / 100.0)))


def chain(X0, seconds, rng, log=None):
    X = X0.copy(); L = side(X)
    w = _loads(X); n = len(X); tl = _qtime(n)
    t0 = time.time(); it = 0; wins = 0
    while time.time() - t0 < seconds - 3 * tl:
        it += 1
        Z, Lz, kind = trial(X, w, rng, tl, L)
        if Z is not None and Lz < L - 1e-12:
            X, L = Z, Lz; w = _loads(X); wins += 1
            if log:
                log(f'  it {it} {kind} new best {L:.9f} {time.time() - t0:.1f}s')
    return X, L, dict(iters=it, wins=wins)


def run(n: int, seconds: float, seed: int, own_dir: str, log=None, return_stats=False):
    warnings.filterwarnings('ignore')
    _guard_highs()
    t_start = time.time()
    rng = np.random.default_rng(seed)
    seeds = []
    X = _own(own_dir, n)
    if X is not None and len(X) == n:
        seeds.append(('own', _normalise(X)))
    X1 = _own(own_dir, n + 1)
    if X1 is not None and len(X1) == n + 1 and rng.random() < 0.5:
        w = _loads(X1)
        Z, Lz = _compact(np.delete(X1, int(np.argmax(w)), axis=0), 2 * _qtime(n), iters=150)
        if Z is not None:
            seeds.append((f'own{n + 1}-1', Z))
    out, stats = [], []
    for c, (name, X0) in enumerate(seeds):
        left = seconds - (time.time() - t_start)
        budget = left / (len(seeds) - c)
        if log:
            log(f' chain {name} start L {side(X0):.9f} budget {budget:.1f}s')
        B, LB, st = chain(X0, budget, rng, log)
        out.append((n, B)); stats.append((name, side(X0), LB, st))
    out.sort(key=lambda t: side(t[1]))
    return (out, stats) if return_stats else out
