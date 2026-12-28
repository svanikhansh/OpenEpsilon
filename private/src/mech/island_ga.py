"""Island genetic algorithm over soft (penalty) packings, on our own packings (queue item island_ga).

What it does
  Several islands each keep a small population of *soft* packings of n squares in a fixed box of side
  B_k = (best legal side) - delta_k, i.e. a box slightly too small, so every member overlaps a little.
  A member's fitness is its relaxed overlap energy E = sum pair penetration^2 + wall violation^2
  (pack.geom.energy_grad, relaxed with pack.relax.relax, L-BFGS). Children are made by
    * crossover: cut two parents along a random line, take parent A's squares on one side and parent B's
      on the other, then fix the count to n (drop the squares that overlap most / add back the parents'
      squares that fit best) -- parents of one island live in the same centred box, so the halves join;
    * mutation, aimed with probability 0.8 at an overlapping square: jiggle, cluster shift, local twist
      (rotation of a disc that fades with distance), copy a neighbour's angle, and a "hole hop" that takes
      the most-overlapping square out and drops it at the emptiest of 64 random spots.
  The child is relaxed in the island's box; it joins the population if its energy beats the worst
  member and is not a copy (energy within 0.1% of a member). When an island's best member becomes
  overlap-free (E < 1e-22) it is legalised (pack.relax.repair -> pack.compact.compact_rot) and, if the
  legal side beats the island's anchor, the island box drops to that side minus delta. Every `mig`
  children per island the best member of island k migrates to island k+1 (ring), re-relaxed in that
  island's box. An island with no progress for `stall` children restarts from the global best with a
  fresh delta (islands use different deltas: 5e-4 .. 2e-2, so some work just below the legal side and
  some far below it).
  Seeds: our n; our n+1 minus its highest-contact-load square; our n+2 minus two (compacted first, via
  mech.basin_hop._deletion_seed); an extra island starts from our n with a strong random shake.
  Output: the best legal packing of n, plus n-1 from it (the highest-load square removed, compacted).

How it differs from the public versions
  GeiserX's methods_soft keeps ONE island, no crossover and no diversity rule; the public GPU island GA
  (grennwolf, after J. Cottaar's Santa 2025 solution) evolves islands with migration. Ours: several
  islands with *different box offsets*, a geometric line-cut crossover with count repair, a hole-hop
  move, deletion seeds from our n+1 / n+2, and legalisation through our own LP compactor (compact_rot).

Credit (ideas only, no code copied): Sergio Fernandez Rubio (GeiserX), methods_soft.py docstring and move
list, https://github.com/GeiserX/squares-in-squares (Apache-2.0 / CC BY 4.0); grennwolf's public Kaggle
island GA notebook and Jeroen Cottaar's Santa 2025 solution, as described there. Island-model GAs are
classical (Whitley et al. 1999). All geometry, relaxation and compaction is our own code (pack/*).
"""
import math
import time
import warnings

import numpy as np
from numba import njit

from pack.compact import compact_rot, side
from pack.geom import box, min_sep, pair_sep, half_extent
from pack.relax import relax, repair
from mech.basin_hop import _own, _deletion_seed, _loads

E_FREE = 1e-22
E_TRY = 1e-7
DELTAS = (5e-4, 2e-3, 6e-3, 2e-2)
DELTAS_WIDE = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 6e-2)
DIVERSE = True


@njit(cache=True)
def sq_pen(P, L):
    """per-square overlap (sum of penetrations with others + wall excess) in the centred box of side L"""
    n = P.shape[0]
    w = np.zeros(n)
    H = 0.5 * L
    for i in range(n):
        h = half_extent(P[i, 2])
        for ax in range(2):
            v = abs(P[i, ax]) + h - H
            if v > 0:
                w[i] += v
        for j in range(i + 1, n):
            dx = P[j, 0] - P[i, 0]; dy = P[j, 1] - P[i, 1]
            if dx * dx + dy * dy > 2.0 + 1e-9:
                continue
            s, o, k, sg = pair_sep(P[i, 0], P[i, 1], P[i, 2], P[j, 0], P[j, 1], P[j, 2])
            if s < 0:
                w[i] -= s; w[j] -= s
    return w


@njit(cache=True)
def pen_one(P, mask, x, y, t, L):
    """overlap of a square (x, y, t) with the squares where mask is true, plus its wall excess"""
    H = 0.5 * L
    h = half_extent(t)
    tot = 0.0
    for ax in range(2):
        v = abs(x if ax == 0 else y) + h - H
        if v > 0:
            tot += v
    for j in range(P.shape[0]):
        if not mask[j]:
            continue
        dx = P[j, 0] - x; dy = P[j, 1] - y
        if dx * dx + dy * dy > 2.0 + 1e-9:
            continue
        s, o, k, sg = pair_sep(x, y, t, P[j, 0], P[j, 1], P[j, 2])
        if s < 0:
            tot -= s
    return tot


def _centre(X):
    _, cx, cy = box(X)
    Y = X.copy(); Y[:, 0] -= cx; Y[:, 1] -= cy
    return Y


def _relax(P, B, maxiter=300):
    R, E = relax(P, B, 0.0, 0.0, maxiter=maxiter)
    if not np.isfinite(R).all():
        return None, math.inf
    return R, E


def _tilt(t):
    return np.mod(t + math.pi / 4, math.pi / 2) - math.pi / 4


def mutate(P, B, rng):
    n = len(P)
    Q = P.copy()
    w = sq_pen(Q, B)
    if rng.random() < 0.8 and w.sum() > 0:
        k = int(rng.choice(n, p=w / w.sum()))
    else:
        k = int(rng.integers(n))
    d = np.hypot(Q[:, 0] - Q[k, 0], Q[:, 1] - Q[k, 1])
    u = rng.random()
    if u < 0.30:                                   # jiggle one square
        s = 0.12 if rng.random() < 0.3 else 0.04
        Q[k, :2] += rng.uniform(-s, s, 2)
        Q[k, 2] += rng.normal(0, 0.6 if rng.random() < 0.25 else 0.08)
        mv = 'jig'
    elif u < 0.50:                                 # cluster shift
        sel = d < rng.uniform(1.0, 2.5)
        Q[sel, :2] += rng.uniform(-0.05, 0.05, 2)
        Q[sel, 2] += rng.normal(0, 0.03, sel.sum())
        mv = 'clu'
    elif u < 0.68:                                 # local twist, fades with distance
        R = rng.uniform(1.5, 4.0); a = math.radians(rng.uniform(-4, 4))
        f = np.maximum(0.0, 1 - d / R) * a
        dx, dy = Q[:, 0] - Q[k, 0], Q[:, 1] - Q[k, 1]
        Q[:, 0] = Q[k, 0] + np.cos(f) * dx - np.sin(f) * dy
        Q[:, 1] = Q[k, 1] + np.sin(f) * dx + np.cos(f) * dy
        Q[:, 2] += f
        mv = 'twi'
    elif u < 0.84:                                 # copy a neighbour's (different) angle
        t = _tilt(Q[:, 2])
        nb = np.nonzero((d < 1.6) & (np.abs(t - t[k]) > 0.01))[0]
        if len(nb):
            Q[k, 2] = Q[int(rng.choice(nb)), 2]
        else:
            Q[k, 2] = rng.choice([0.0, math.pi / 4, rng.uniform(-0.8, 0.8)])
        mv = 'ang'
    else:                                          # hole hop: move the worst square to the emptiest spot
        k = int(np.argmax(w)) if rng.random() < 0.5 else k
        mask = np.ones(n, dtype=np.bool_); mask[k] = False
        H = 0.5 * B - 0.5
        best, bp = math.inf, None
        for _ in range(64):
            x, y = rng.uniform(-H, H, 2)
            t = Q[int(rng.integers(n)), 2] if rng.random() < 0.7 else rng.uniform(-0.8, 0.8)
            p = pen_one(Q, mask, x, y, t, B)
            if p < best:
                best, bp = p, (x, y, t)
        Q[k] = bp
        mv = 'hop'
    return Q, mv


def crossover(A, Bp, B, rng):
    """line-cut crossover of two centred parents, count repaired to n"""
    n = len(A)
    a = rng.uniform(0, math.pi)
    nx, ny = math.cos(a), math.sin(a)
    c = rng.uniform(-0.3, 0.3) * B
    sa = A[:, 0] * nx + A[:, 1] * ny - c
    sb = Bp[:, 0] * nx + Bp[:, 1] * ny - c
    C = np.concatenate([A[sa < 0], Bp[sb >= 0]])
    spare = np.concatenate([A[sa >= 0], Bp[sb < 0]])
    while len(C) > n:                              # drop the most overlapping square
        w = sq_pen(C, B)
        C = np.delete(C, int(np.argmax(w)), axis=0)
    if len(C) < n:
        mask_all = np.ones(len(C), dtype=np.bool_)
        while len(C) < n and len(spare):
            pens = np.array([pen_one(C, mask_all, s[0], s[1], s[2], B) for s in spare])
            j = int(np.argmin(pens))
            C = np.concatenate([C, spare[j:j + 1]]); spare = np.delete(spare, j, axis=0)
            mask_all = np.ones(len(C), dtype=np.bool_)
    if len(C) != n:
        return None
    return C


def legalise(P, B, Lref, tl):
    """soft-free member at box B -> (legal X, side) or (None, inf)"""
    R, E = relax(P, B, 0.0, 0.0, maxiter=3000)
    if not np.isfinite(R).all():
        return None, math.inf
    R, LR = repair(R)
    if min_sep(R)[0] < 0 or LR > Lref + 0.02:
        return None, math.inf
    try:
        Z, _ = compact_rot(R, iters=60, time_limit=tl, warm=len(R) >= 80)
    except Exception:
        return R, LR
    if min_sep(Z)[0] < 0:
        return R, LR
    return Z, side(Z)


class Island:
    def __init__(self, X, L, delta, pop, rng, shake=0.0):
        self.delta = delta
        self.anchor = L
        self.B = L - delta
        P0 = _centre(X)
        self.pop = []
        for q in range(pop):
            Q = P0.copy()
            if q or shake:
                s = shake if shake else 0.01 * q / pop
                Q[:, :2] += rng.normal(0, s, Q[:, :2].shape)
                Q[:, 2] += rng.normal(0, 0.3 * s, len(Q))
            R, E = _relax(Q * (self.B / max(L, 1e-9)), self.B)
            if R is not None:
                self.pop.append((E, R))
        self.pop.sort(key=lambda z: z[0])
        self.kids = 0; self.last_gain = 0; self.last_try = math.inf

    def add(self, E, Q, size):
        if any(abs(E - e) <= 1e-3 * max(e, 1e-30) for e, _ in self.pop):
            return False
        if len(self.pop) < size or E < self.pop[-1][0]:
            self.pop.append((E, Q)); self.pop.sort(key=lambda z: z[0]); del self.pop[size:]
            return True
        return False


def run(n: int, seconds: float, seed: int, own_dir: str, log=None, return_stats=False,
        n_islands=4, pop=10, pc=0.25, mig=60, stall=400):
    warnings.filterwarnings('ignore')
    t0 = time.time()
    rng = np.random.default_rng(seed)
    tl = float(min(4.0, max(0.3, n / 60.0)))
    seeds = []
    X = _own(own_dir, n)
    if X is not None and len(X) == n:
        seeds.append(('own', X))
    for k in (1, 2):
        X1 = _own(own_dir, n + k)
        if X1 is not None and len(X1) == n + k:
            Z = _deletion_seed(X1, k, tl)
            if Z is not None and len(Z) == n:
                seeds.append((f'own{n + k}-{k}', Z))
    if not seeds:
        return ([], {}) if return_stats else []
    best = min(seeds, key=lambda s: side(s[1]))[1].copy(); Lbest = side(best); L0 = Lbest
    islands = []
    for k in range(n_islands):
        name, Xs = seeds[k % len(seeds)]
        shake = 0.04 if k >= len(seeds) else 0.0
        d = DELTAS[(k + seed) % len(DELTAS)]
        islands.append(Island(Xs, side(Xs), d, pop, rng, shake))
    stats = dict(kids=0, cross=0, finds=0, legal_tries=0, restarts=0)
    while time.time() - t0 < seconds - tl:
        for k, isl in enumerate(islands):
            if not isl.pop:
                isl.__init__(best, Lbest, DELTAS[int(rng.integers(len(DELTAS)))], pop, rng, 0.01)
                continue
            if len(isl.pop) >= 2 and rng.random() < pc:
                i, j = rng.choice(len(isl.pop), 2, replace=False)
                Q = crossover(isl.pop[i][1], isl.pop[j][1], isl.B, rng); stats['cross'] += 1
                if Q is None:
                    continue
            else:
                Q, _ = mutate(isl.pop[int(rng.integers(len(isl.pop)))][1], isl.B, rng)
            Q, E = _relax(Q, isl.B)
            isl.kids += 1; stats['kids'] += 1
            if Q is not None and isl.add(E, Q, pop) and E < isl.pop[0][0] * 0.98:
                isl.last_gain = isl.kids
            if isl.pop[0][0] < E_FREE:              # soft-free: legalise and drop the box
                stats['legal_tries'] += 1
                Z, LZ = legalise(isl.pop[0][1], isl.B, isl.anchor, tl)
                isl.last_gain = isl.kids
                if Z is not None and LZ < Lbest - 1e-12:
                    best, Lbest = Z.copy(), LZ; stats['finds'] += 1
                    if log:
                        log(f'  island {k} d={isl.delta:.0e} find {Lbest:.9f} kids {stats["kids"]} {time.time() - t0:.0f}s')
                base = min(LZ, isl.B + isl.delta * 0.5)
                isl.anchor = base; isl.B = base - isl.delta; isl.last_try = math.inf
                isl.pop = [(e, P) for e, P in ((lambda r: (r[1], r[0]))(_relax(m[1] * (isl.B / (isl.B + isl.delta)), isl.B))
                                               for m in isl.pop) if np.isfinite(e)]
                isl.pop.sort(key=lambda z: z[0])
            elif isl.pop[0][0] < E_TRY and isl.pop[0][0] < 0.5 * isl.last_try:
                # nearly soft-free and better than at the last try: repair + compact may already beat the best
                isl.last_try = isl.pop[0][0]; stats['legal_tries'] += 1
                Z, LZ = legalise(isl.pop[0][1], isl.B, Lbest, tl)
                if Z is not None and LZ < Lbest - 1e-12:
                    best, Lbest = Z.copy(), LZ; stats['finds'] += 1
                    if log:
                        log(f'  island {k} d={isl.delta:.0e} near-free find {Lbest:.9f} E {isl.last_try:.1e} {time.time() - t0:.0f}s')
            if isl.kids - isl.last_gain > stall:    # stalled: restart from the global best
                stats['restarts'] += 1
                if DIVERSE:
                    # diversity: restart from the best with a random shake, or from a seed, at a random offset
                    u = rng.random()
                    Xr = best if u < 0.6 else seeds[int(rng.integers(len(seeds)))][1]
                    sh = 0.0 if u < 0.3 else float(rng.choice([0.01, 0.03, 0.06]))
                    isl.__init__(Xr, side(Xr), DELTAS_WIDE[int(rng.integers(len(DELTAS_WIDE)))], pop, rng, sh)
                else:
                    isl.__init__(best, Lbest, DELTAS[int(rng.integers(len(DELTAS)))], pop, rng, 0.0)
            if isl.kids % mig == 0 and len(islands) > 1 and isl.pop:
                tgt = islands[(k + 1) % len(islands)]
                R, E = _relax(isl.pop[0][1] * (tgt.B / isl.B), tgt.B)
                if R is not None:
                    tgt.add(E, R, pop)
    out = [(n, best)]
    if n >= 2:
        w = _loads(best)
        Y = np.delete(best, int(np.argmax(w)), axis=0)
        try:
            Y, _ = compact_rot(Y, iters=60, time_limit=tl, warm=len(Y) >= 80)
            if min_sep(Y)[0] >= 0:
                out.append((n - 1, Y))
        except Exception:
            pass
    stats.update(L0=L0, L=Lbest, secs=round(time.time() - t0, 1))
    return (out, stats) if return_stats else out
