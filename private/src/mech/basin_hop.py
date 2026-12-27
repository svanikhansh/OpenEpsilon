"""Basin hopping with quench on our own packings (mechanism 15 in private/research/public_methods.md).

What it does: Metropolis chains over jammed packings. Each step kicks the current packing, quenches it
back to a jammed feasible state, and accepts or rejects on the side L:
  kick   global: open the centres by a factor (1 + eps) about the box centre, then add a small random
                 displacement / rotation to every square (the "slight box loosen");
         local:  pick a square with probability ~ LP contact load (pack.tighten.contact_loads), take its
                 3..12 nearest neighbours and displace / re-angle that cluster strongly.
  quench soft relax at a fixed, slightly loosened box (pack.resoft.squeeze: round -> shrink -> harden, or
         pack.relax.relax: L-BFGS on the overlap penalty), pack.relax.repair to exact pair feasibility,
         then pack.compact.compact_rot with a short time limit.
  accept Metropolis on L with temperature T (geometric cooling T0 -> T1 over the chain), reset to the
         chain best after `patience` steps without a new best.
Seeds (one chain each, time split evenly): our n; our n+1 minus the square of highest contact load;
our n+2 minus the two highest-load squares (deletion seeds compacted before the chain starts).

Source credit (idea only, no code seen or copied): Evan Daniel's "fq" hop (perturb + quench, Kaggle
public notebooks) and the docstrings of goodpjw2008's bh.py / fq_hop.py (basin hopping with
Metropolis acceptance and reset-to-best). Basin hopping itself is Wales & Doye (1997). All geometry,
relaxation and compaction is our own code (pack/*).

Expected use: small and mid n (about 20..300) where our own packing is a non-grid jammed layout with a
gap to the record; on exact grids (n = k^2, k^2 - 1 ...) the chain rarely finds anything. Cost per call:
the whole `seconds` budget (it is an anytime search); one hop costs about 0.15 s at n = 40, 0.6 s at
n = 120, 2-3 s at n = 250 (dominated by compact_rot). Single process.
"""
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd

from pack.compact import compact_rot, side, true_min_slack
from pack.geom import box, min_sep
from pack.relax import relax, repair
from pack.resoft import squeeze
from pack.tighten import contact_loads


def _own(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None
    return pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)


def _feasible(X):
    return len(X) < 2 or min_sep(X)[0] >= 0.0


def _loads(X):
    try:
        w = contact_loads(X)
    except Exception:
        w = None
    if w is None or not np.isfinite(w).all() or w.sum() <= 0:
        return np.ones(len(X)) / len(X)
    w = w + 1e-3 * w.max()
    return w / w.sum()


def _qtime(n):
    return float(min(4.0, max(0.25, n / 100.0)))


def _compact(X, tl, iters=60):
    Z, L = compact_rot(X, iters=iters, time_limit=tl, warm=len(X) >= 80)
    if not _feasible(Z):
        Z, L = repair(Z)
        if not _feasible(Z):
            return None, math.inf
    return Z, side(Z)


def _deletion_seed(X1, k, tl):
    """remove the k highest-load squares (one at a time, loads recomputed), compact after each"""
    X = X1
    for _ in range(k):
        w = _loads(X)
        X = np.delete(X, int(np.argmax(w)), axis=0)
        X, L = _compact(X, tl, iters=150)
        if X is None:
            return None
    return X


def _palette(X):
    t = np.mod(X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
    tilt = np.unique(np.round(t[np.abs(t) > 0.02], 3))
    return np.concatenate([[0.0, math.pi / 4], tilt[:8]])


def _kick(X, L, w, rng):
    """returns (Y, Lb): kicked packing (may overlap) and the loosened box side for the quench"""
    n = len(X)
    Lb_, cx, cy = box(X)
    Y = X.copy()
    if rng.random() < 0.4 or n < 6:
        eps = rng.uniform(0.001, 0.008)
        Y[:, 0] = cx + (Y[:, 0] - cx) * (1 + eps)
        Y[:, 1] = cy + (Y[:, 1] - cy) * (1 + eps)
        s = rng.uniform(0.005, 0.04)
        Y[:, :2] += rng.normal(0, s, (n, 2))
        Y[:, 2] += rng.normal(0, rng.uniform(0.002, 0.03), n)
        return Y, L * (1 + eps), 'g'
    i0 = rng.choice(n, p=w)
    k = int(rng.integers(3, min(12, n - 1) + 1))
    d = np.hypot(X[:, 0] - X[i0, 0], X[:, 1] - X[i0, 1])
    cl = np.argsort(d)[:k]
    pal = _palette(X)
    s = rng.choice([0.05, 0.1, 0.2])
    for i in cl:
        Y[i, :2] += rng.normal(0, s, 2)
        u = rng.random()
        if u < 0.35:
            Y[i, 2] += rng.normal(0, 0.03)
        elif u < 0.6:
            Y[i, 2] = rng.choice(pal)
        elif u < 0.8:
            Y[i, 2] += rng.normal(0, 0.15)
        else:
            Y[i, 2] = rng.uniform(-math.pi / 4, math.pi / 4)
    if rng.random() < 0.3:                   # swap two cluster members' poses
        a, b = rng.choice(cl, 2, replace=False)
        Y[[a, b], 2] = Y[[b, a], 2]
    eps = rng.uniform(0.0, 0.004)
    return Y, L * (1 + eps), 'l'


def _quench(Y, Lb, rng, tl, Lref=math.inf, gate=0.01):
    n = len(Y)
    _, cx, cy = box(Y)
    if rng.random() < 0.5:
        P = Y.copy(); P[:, 0] -= cx; P[:, 1] -= cy
        Lt = Lb * (1 - rng.uniform(0.0, 0.004))
        nB = int(rng.choice([600, 1200, 2400]))
        P, _ = squeeze(P, Lb, Lt, float(rng.uniform(0.05, 0.3)), 200, nB, 400,
                       float(rng.choice([0.0, 2e-4, 1e-3])), int(rng.integers(1 << 30)), 0.03, 0.85)
        Y = P; cx = cy = 0.0
    R, E = relax(Y, Lb, cx, cy, maxiter=800)
    for f in (0.003, 0.01, 0.03):            # still jammed: loosen the box step by step, re-relax
        if E <= 1e-22 or not np.isfinite(R).all():
            break
        R, E = relax(R, Lb * (1 + f), cx, cy, maxiter=800)
    if not np.isfinite(R).all():
        return None, math.inf
    R, Lr = repair(R)
    if Lr > Lb * 1.05 + 0.5:                 # quench failed badly: not worth compacting
        return None, math.inf
    Z, Lz = _compact(R, 0.5 * tl, iters=20)  # cheap first compaction; refine only promising hops
    if Z is None or Lz > Lref + gate:
        return Z, Lz
    return _compact(Z, tl)


def _chain(X0, seconds, rng, T0, T1, patience, log=None):
    X = X0.copy(); L = side(X)
    best, Lbest = X.copy(), L
    w = _loads(X)
    n = len(X); tl = _qtime(n)
    t0 = time.time(); stale = 0; it = 0; acc = 0
    while time.time() - t0 < seconds - tl:
        it += 1
        frac = min(1.0, (time.time() - t0) / max(seconds, 1e-9))
        T = T0 * (T1 / T0) ** frac
        Y, Lb, kind = _kick(X, L, w, rng)
        Z, Lz = _quench(Y, Lb, rng, tl, L + 5 * T)
        if Z is None:
            stale += 1
        else:
            if Lz < L - 1e-12 or rng.random() < math.exp(-(Lz - L) / T):
                X, L = Z, Lz; acc += 1
                w = _loads(X)
            if Lz < Lbest - 1e-12:
                best, Lbest = Z.copy(), Lz; stale = 0
                if log:
                    log(f'  it {it} {kind} new best {Lbest:.9f} T {T:.1e} {time.time() - t0:.1f}s')
            else:
                stale += 1
        if stale >= patience:
            X, L = best.copy(), Lbest; w = _loads(X); stale = 0
    return best, Lbest, dict(iters=it, accepted=acc)


def run(n: int, seconds: float, seed: int, own_dir: str, log=None, return_stats=False):
    warnings.filterwarnings('ignore')
    t_start = time.time()
    rng = np.random.default_rng(seed)
    tl = _qtime(n)
    seeds = []
    X = _own(own_dir, n)
    if X is not None and len(X) == n:
        seeds.append(('own', X))
    for k in (1, 2):
        X1 = _own(own_dir, n + k)
        if X1 is not None and len(X1) == n + k and time.time() - t_start < 0.3 * seconds:
            Z = _deletion_seed(X1, k, 2 * tl)
            if Z is not None:
                seeds.append((f'own{n + k}-{k}', Z))
    out, stats = [], []
    if not seeds:
        return (out, stats) if return_stats else out
    T0, T1 = 3e-3, 2e-4
    patience = 25
    for c, (name, X0) in enumerate(seeds):
        left = seconds - (time.time() - t_start)
        budget = left / (len(seeds) - c)
        if budget < 2 * tl:
            out.append((n, X0)); stats.append((name, side(X0), side(X0), {}))
            continue
        if log:
            log(f' chain {name} start L {side(X0):.9f} budget {budget:.1f}s')
        B, LB, st = _chain(X0, budget, rng, T0, T1, patience, log)
        out.append((n, B)); stats.append((name, side(X0), LB, st))
    out.sort(key=lambda t: side(t[1]))
    return (out, stats) if return_stats else out
