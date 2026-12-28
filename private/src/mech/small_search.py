"""small_search: four-corner lattice designs with an exact (MILP) count, then compaction (own code).

Target: small and mid n (20..250) where the record layouts are ONE tilted family plus upright squares.
Statistics of the published records (angle histograms / position maps only, nothing copied) show two
shapes: (i) a 45 deg 'diamond' block in the middle with upright staircases in all FOUR corners
(65, 66, 82, 85, 126, 40, 89); (ii) a corner-to-corner band at 32..42 deg with uprights in the two
triangles (50, 54, 70, 88, 107, 153, 179). Our pack/bandseed only models (ii) with two corners and a
bipartite count, so (i) is out of its reach.

Design space (box [0,S]^2):
  T  tilted sheared lattice at angle t centred on the box centre: centres c + (i+a) e1 + (j+b+sh*i) e2,
     e1 = (cos t, sin t), e2 = (-sin t, cos t); column strips are disjoint, so T never self-overlaps.
     Cells fully inside the box are kept, anywhere in the box (the solver picks diamond, band or none).
  U  upright cells on the union of the four corner-aligned grids: x in {i+1/2} u {S-i-1/2},
     y likewise (frac(S) != 0 makes these four different grids).
  count(S, t, a, b, sh) = maximum independent set of the conflict graph on T u U. The graph is not
     bipartite (different corner grids conflict), so it is solved exactly as a 0/1 MILP (scipy/HiGHS)
     with point-cover clique rows (all cells containing a common point) instead of edge rows.
Search: for side S between the best published side and our own side, random + local search over
(t, a, b, sh) with t from {45 deg} u U(18, 45 deg); a design with count >= n at S gives a feasible
packing of side <= S; the extras are dropped and pack.compact.compact_rot (our rotating LP compactor)
squeezes it, then a short perturb + compact polish (pack.relax/compact) runs on the best.

Credit (ideas only, no code or coordinates used): Goebel (1979) and E. Friedman's 'Packing unit squares
in squares' survey for the 45 deg diamond / diagonal band families; public Kaggle notes describing
'two arms of rigid stacks'; our own pack/bandseed (Hopcroft-Karp band count) generalized here from 2 to 4
corners and from bipartite to MILP counting. Single process.
"""
import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

from pack.compact import compact_rot, side
from pack.geom import min_sep, pair_sep
from pack.relax import repair

R2 = math.sqrt(2.0)
GAP = 1e-9


def tilted_cells(S, t, a, b, sh):
    c, s = math.cos(t), math.sin(t)
    h = 0.5 * (abs(c) + abs(s))
    K = int(S * 0.75) + 3
    i = np.arange(-K, K + 1)[:, None].astype(float)
    j = np.arange(-K, K + 1)[None, :].astype(float)
    u = i + a + 0.5
    v = j + b + sh * i + 0.5
    x = 0.5 * S + u * c - v * s
    y = 0.5 * S + u * s + v * c
    x = x.ravel(); y = y.ravel()
    ok = (x - h >= GAP) & (x + h <= S - GAP) & (y - h >= GAP) & (y + h <= S - GAP)
    return np.stack([x[ok], y[ok]], 1)


def upright_cells(S):
    k = int(math.floor(S + 1e-12))
    xs = np.concatenate([np.arange(k) + 0.5, S - np.arange(k) - 0.5])
    xs = np.unique(np.round(xs, 12))
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    return np.stack([X.ravel(), Y.ravel()], 1)


def _contains(P, Cu, Ct, t):
    """boolean (len(P), len(Cu)+len(Ct)): point inside the cell (closed-open with tiny shrink)"""
    e = 1e-9
    inU = (np.abs(P[:, None, 0] - Cu[None, :, 0]) < 0.5 - e) & (np.abs(P[:, None, 1] - Cu[None, :, 1]) < 0.5 - e)
    c, s = math.cos(t), math.sin(t)
    dx = P[:, None, 0] - Ct[None, :, 0]; dy = P[:, None, 1] - Ct[None, :, 1]
    inT = (np.abs(c * dx + s * dy) < 0.5 - e) & (np.abs(-s * dx + c * dy) < 0.5 - e)
    return np.concatenate([inU, inT], 1)


def _tu_conflicts(Cu, Ct, t):
    """pairs (iu, it) whose squares overlap or are closer than GAP"""
    if len(Ct) == 0:
        return np.zeros((0, 2), int)
    d = np.hypot(Cu[:, None, 0] - Ct[None, :, 0], Cu[:, None, 1] - Ct[None, :, 1])
    iu, it = np.nonzero(d < R2 - 1e-12)
    keep = []
    for p, q in zip(iu, it):
        sp = pair_sep(Cu[p, 0], Cu[p, 1], 0.0, Ct[q, 0], Ct[q, 1], t)[0]
        if sp < GAP:
            keep.append((p, q))
    return np.array(keep, int).reshape(-1, 2)


def count(S, t, a, b, sh, want=False, time_limit=10.0):
    Ct = tilted_cells(S, t, a, b, sh)
    Cu = upright_cells(S)
    nu, nt = len(Cu), len(Ct)
    N = nu + nt
    # conflict edges
    dx = np.abs(Cu[:, None, 0] - Cu[None, :, 0]); dy = np.abs(Cu[:, None, 1] - Cu[None, :, 1])
    uu = np.argwhere(np.triu((dx < 1 - 1e-9) & (dy < 1 - 1e-9), 1))
    tu = _tu_conflicts(Cu, Ct, t)
    E = np.concatenate([uu, np.stack([tu[:, 0], tu[:, 1] + nu], 1)]) if len(tu) else uu
    if len(E) == 0:
        sel = np.ones(N, bool)
    else:
        # clique rows from points: edge midpoints and pairwise-cell-overlap witnesses
        P = np.zeros((len(E), 2))
        allC = np.concatenate([Cu, Ct])
        P = 0.5 * (allC[E[:, 0]] + allC[E[:, 1]])
        P = np.unique(np.round(P, 9), axis=0)
        M = _contains(P, Cu, Ct, t)
        rows = {}
        for r in range(len(M)):
            idx = np.nonzero(M[r])[0]
            if len(idx) >= 2:
                rows[tuple(idx)] = 1
        cl = list(rows.keys())
        covered = set()
        for idx in cl:
            st = set(idx)
            for p in idx:
                for q in idx:
                    if p < q:
                        covered.add((p, q))
        extra = [(int(p), int(q)) for p, q in E if (min(p, q), max(p, q)) not in covered]
        cl += extra
        ri, ci = [], []
        for r, idx in enumerate(cl):
            ri += [r] * len(idx); ci += list(idx)
        A = coo_matrix((np.ones(len(ri)), (ri, ci)), shape=(len(cl), N)).tocsr()
        res = milp(-np.ones(N), constraints=LinearConstraint(A, -np.inf, 1.0), integrality=np.ones(N),
                   bounds=Bounds(0, 1), options={'time_limit': time_limit, 'disp': False})
        if res.x is None:
            return (0, None) if want else 0
        sel = res.x > 0.5
    tot = int(sel.sum())
    if not want:
        return tot
    X = np.zeros((tot, 3))
    su, stt = sel[:nu], sel[nu:]
    ku = int(su.sum())
    X[:ku, :2] = Cu[su]
    X[ku:, :2] = Ct[stt]; X[ku:, 2] = t
    X[:, :2] = 0.5 * S + (X[:, :2] - 0.5 * S) * (1 + 1e-11)   # exact grid contacts -> tiny positive gaps
    return tot, X


def _own(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None
    return pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)


def _own_L(own_dir, m):
    p = f'{own_dir}/n{m:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else float(math.ceil(math.sqrt(m)))


def _bk_L(m):
    """best published side (data only: a number per n, used as the lower end of the side range)"""
    p = os.path.join(os.path.dirname(__file__), '..', '..', '..', 'public', 'best_known.csv')
    try:
        d = pd.read_csv(p, dtype={'L': str})
        return float(d.loc[d['n'] == m, 'L'].iloc[0])
    except Exception:
        return math.sqrt(m)


def _feasible(X):
    return len(X) < 2 or min_sep(X)[0] >= 0.0


def _compact(X, tl, iters=150):
    Z, _ = compact_rot(X, iters=iters, time_limit=tl, warm=len(X) >= 80)
    if not _feasible(Z):
        Z, _ = repair(Z)
        if not _feasible(Z):
            return None, math.inf
    return Z, side(Z)


def _trim(X, n, rng):
    """drop extras: prefer cells nearest the box centre of mass of the slack (random among boundary-free)"""
    k = len(X) - n
    if k <= 0:
        return X
    idx = rng.choice(len(X), k, replace=False)
    return np.delete(X, idx, axis=0)


# rational-slope angles atan(p/q): tilted rows then meet the upright grid commensurately
# (idea credit: public notes on 'exact rational slopes' in band designs; the angles are classical)
TSET = [math.pi / 4] + [math.atan(p / q) for p, q in
                        [(3, 4), (2, 3), (5, 7), (7, 8), (4, 5), (5, 6), (1, 2), (3, 5), (6, 7), (8, 9)]]


def design_search(S, n, deadline, rng, want=1, tset=TSET):
    """symmetric + random + local search over (t, a, b, sh) at side S.
    Returns (best count, list of up to `want` distinct params with count >= n)."""
    best = (-1, None)
    hits = []
    cur = None

    def ev(p):
        nonlocal best, cur
        v = count(S, *p, time_limit=2.0)
        if cur is None or v >= cur[0]:
            cur = (v, list(p))
        if v > best[0]:
            best = (v, list(p))
        if v >= n and all(max(abs(p[0] - q[0]), abs(p[1] - q[1]), abs(p[2] - q[2])) > 1e-3 for q in hits):
            hits.append(list(p))
        return v
    for t in tset[:3]:
        for a in (0.5, 0.0):
            for b in (0.5, 0.0):
                for sh in (0.0, 0.5):
                    ev([t, a, b, sh])
                    if len(hits) >= want or time.time() > deadline:
                        return best[0], hits
    while time.time() < deadline and len(hits) < want:
        if cur is None or rng.random() < 0.25:
            u = rng.random()
            t = float(rng.choice(tset)) if u < 0.6 else rng.uniform(math.radians(18), math.pi / 4)
            if rng.random() < 0.35:
                p = [t, float(rng.choice([0.0, 0.5])), float(rng.choice([0.0, 0.5])), float(rng.choice([0.0, 0.5]))]
            else:
                p = [t, rng.random(), rng.random(), 0.0 if rng.random() < 0.5 else rng.random()]
        else:
            p = list(cur[1]); k = int(rng.integers(4))
            p[k] += rng.normal(0, [0.01, 0.08, 0.08, 0.1][k])
            p[0] = min(max(p[0], 0.05), math.pi / 4); p[1] %= 1; p[2] %= 1; p[3] %= 1
        ev(p)
    return best[0], hits


def run(n: int, seconds: float, seed: int, own_dir: str, log=None, hop=True):
    """design (<= 45% of time) -> trim + compact_rot -> basin-hop polish (mech.basin_hop._chain) of the best"""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    L0 = _own_L(own_dir, n)
    Lb = _bk_L(n)
    out = []
    lo = Lb + 1e-3
    if L0 <= lo:
        return out
    # side schedule: lowest first; above our own side as a fallback (compaction must then win)
    Ss = list(np.linspace(lo, L0 - 1e-4, 6)[:-1]) + [L0 + 0.02, L0 + 0.06]
    per = 0.45 * seconds / len(Ss)
    designs = []
    for S in Ss:
        if time.time() - t0 > 0.45 * seconds:
            break
        v, hits = design_search(S, n, time.time() + per, rng, want=3)
        if log:
            log(f'  n={n} S={S:.4f} best count {v} hits {len(hits)}')
        if hits:
            for p in hits:
                _, X = count(S, *p, want=True, time_limit=10.0)
                designs.append((S, X, p))
            break
    comp = []
    for S, X, p in designs:
        for rep in range(3 if len(X) > n else 1):
            if time.time() - t0 > 0.7 * seconds:
                break
            Y = _trim(X, n, rng)
            if not _feasible(Y):
                continue
            Z, L = _compact(Y, tl=max(2.0, 0.06 * seconds))
            if Z is None:
                continue
            if log:
                log(f'  n={n} design S={S:.4f} t={math.degrees(p[0]):.2f} -> compact {L:.6f} (own {L0:.6f}, pub {Lb:.6f})')
            comp.append((L, Z))
    comp.sort(key=lambda c: c[0])
    for L, Z in comp[:2]:
        if L < L0 - 1e-9:
            out.append((n, Z))
    if hop and comp and comp[0][0] < L0 + 0.05 and comp[0][0] > Lb + 1e-7:
        from mech.basin_hop import _chain
        left = seconds - (time.time() - t0)
        if left > 5:
            B, LB, st = _chain(comp[0][1], left, rng, 3e-3, 2e-4, 25)
            if log:
                log(f'  n={n} hop {comp[0][0]:.6f} -> {LB:.6f} {st}')
            if LB < L0 - 1e-9 and LB < comp[0][0] - 1e-12:
                out.append((n, B))
    return out
