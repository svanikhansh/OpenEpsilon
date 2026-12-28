"""Fast force-guided hopper with a local Lagrangian LP predictor.

What it does
  1. Normalises our own packing, solves the global first-order min-side LP once (same exact-at-current-point
     formulation as pack/compact.compact_rot: best separating axis per pair, kink pieces, trust region) and keeps
     its row duals y (the contact "forces") and reduced costs.
  2. Trial: pick a loaded square (weights = summed duals of its rows, i.e. the contact_loads idea on the
     compact_rot formulation), take a cluster of 1-9 squares near it, translate and re-angle them (palette of
     the packing's own angles), L-BFGS relax the window with a frozen ring (pack/hopper.local_relax) at the
     current side, and check exact SAT slack of the moved squares against everybody.
  3. Local predictor: a window S of ~40-120 squares around the move. Rows touching S are rebuilt at the new
     pose; every other row is priced by its OLD dual (Lagrangian relaxation). The resulting small LP over
     S + its contact ring + dL gives a LOWER bound on the new global first-order LP. If even this bound is not
     below the old optimum the trial cannot shrink the side at first order: rejected without any global work.
  4. Survivors get one global LP (exact first-order value); only those that predict dL < 0 get a full
     compact_rot. A win (smaller side) is accepted and the model is rebuilt.

Credit: hopper idea (perturb a cluster where contact forces concentrate, relax locally, LP-predict, compact,
keep if the side shrinks) from R. Wade's "Hopper" (Kaggle dataset rosswade/growing-packings-code-and-data,
CC BY 4.0), used from his prose description only; no code copied. The windowed Lagrangian bound (old duals
pricing the rows outside the window) is our own formulation. LP rows follow our own pack/compact.compact_rot.

Expected use: jammed non-grid own packings (tightened / strip / guillotine / compact_rot families), n ~ 50-1000.
Useless on exact grids (no loose square to hop). Cost: one global LP per reset (0.1-1 s at n = 300-600),
then ~10-40 ms per trial; a compact_rot only for the few trials both predictors pass.
"""
import math, time, json, os
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix
from scipy.spatial import cKDTree

from pack.compact import _axes_full, _pieces, half_ext, side, compact_rot, true_min_slack
from pack.geom import box
from pack.hopper import local_relax
from pack.tighten import finalize

SQ2 = math.sqrt(2.0)


def normalise(X):
    X = X.astype(float).copy()
    h = half_ext(X[:, 2], 0.0)
    X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    return X


def build_rows(X, pairs, wall_ids, L, r, rt, margin=0.0):
    """Rows of the compact_rot first-order LP (A z <= B) for the given pairs and wall squares, in global
    columns (x: k, y: n+k, theta: 2n+k, L: 3n). Returns R, C, V, B, owner_i, owner_j (-1 for walls).
    Logic follows our pack/compact.compact_rot (non-warm path)."""
    n = len(X)
    reach = SQ2 + 2 * r + 0.1
    R, C, V, B, OI, OJ = [], [], [], [], [], []
    nr = 0
    if len(pairs):
        s0, own, kk, sg = _axes_full(X, pairs)
        keep = s0 < 2 * SQ2 * r + (reach + 1) * 2 * rt + 1e-9
        pairs, own, kk, sg = pairs[keep], own[keep], kk[keep], sg[keep]
    if len(pairs):
        i, j = pairs[:, 0], pairs[:, 1]
        o = np.where(own == 0, i, j); q = np.where(own == 0, j, i)
        a = X[o, 2] + kk * (math.pi / 2)
        ux, uy = np.cos(a) * sg, np.sin(a) * sg
        dvec = X[j, :2] - X[i, :2]
        p0 = ux * dvec[:, 0] + uy * dvec[:, 1]
        dp = sg * (-np.sin(a) * dvec[:, 0] + np.cos(a) * dvec[:, 1])
        dv = a - X[q, 2]
        for mask, s1, s2 in _pieces(dv, 2.5 * rt):
            k = np.where(mask)[0]
            if len(k) == 0:
                continue
            hp = 0.5 * (s1[k] * np.cos(dv[k]) + s2[k] * np.sin(dv[k]))
            g = 0.5 * (-s1[k] * np.sin(dv[k]) + s2[k] * np.cos(dv[k]))
            rows = nr + np.arange(len(k)); nr += len(k)
            for cc, vv in ((i[k], ux[k]), (n + i[k], uy[k]), (j[k], -ux[k]), (n + j[k], -uy[k]),
                           (2 * n + o[k], -(dp[k] - g)), (2 * n + q[k], -g)):
                R.append(rows); C.append(cc); V.append(vv)
            B.append(p0[k] - 0.5 - hp - margin); OI.append(i[k]); OJ.append(j[k])
    ids = np.asarray(wall_ids, dtype=np.int64)
    if len(ids):
        th = X[ids, 2]
        for mask, s1, s2 in _pieces(-th, 2.5 * rt):
            k = ids[mask]; tk = th[mask]
            if len(k) == 0:
                continue
            hp = 0.5 * (s1[mask] * np.cos(-tk) + s2[mask] * np.sin(-tk))
            g = -0.5 * (-s1[mask] * np.sin(-tk) + s2[mask] * np.cos(-tk))
            for axis in (0, 1):
                pos = X[k, axis]
                rows = nr + np.arange(len(k)); nr += len(k)
                R += [rows, rows]; C += [axis * n + k, 2 * n + k]; V += [-np.ones(len(k)), g]
                B.append(pos - hp - margin); OI.append(k); OJ.append(np.full(len(k), -1))
                rows = nr + np.arange(len(k)); nr += len(k)
                R += [rows, rows, rows]; C += [axis * n + k, 2 * n + k, np.full(len(k), 3 * n)]
                V += [np.ones(len(k)), g, -np.ones(len(k))]
                B.append(L - pos - hp - margin); OI.append(k); OJ.append(np.full(len(k), -1))
    cat = lambda z, dt=float: np.concatenate(z).astype(dt) if z else np.zeros(0, dt)
    return cat(R, np.int64), cat(C, np.int64), cat(V), cat(B), cat(OI, np.int64), cat(OJ, np.int64)


class Model:
    """Global first-order LP of a packing, its duals, and the windowed Lagrangian predictor."""

    def __init__(self, X, r=0.02, rt=0.01):
        self.r, self.rt = r, rt
        self.X = normalise(X)
        n = self.n = len(self.X)
        self.L = side(self.X)
        self.reach = SQ2 + 2 * r + 0.1
        self.tree = cKDTree(self.X[:, :2])
        pairs = np.array(sorted(self.tree.query_pairs(self.reach)), dtype=np.int64).reshape(-1, 2)
        R, C, V, B, OI, OJ = build_rows(self.X, pairs, np.arange(n), self.L, r, rt)
        m = len(B)
        self.A = coo_matrix((V, (R, C)), shape=(m, 3 * n + 1)).tocsr()
        self.b = B; self.oi, self.oj = OI, OJ
        self.c = np.zeros(3 * n + 1); self.c[-1] = 1.0
        self.bnd = np.concatenate([np.full(2 * n, r), np.full(n, rt), [1.0]])
        res = linprog(self.c, A_ub=self.A, b_ub=B, bounds=list(zip(-self.bnd, self.bnd)), method='highs-ds')
        self.ok = res.success
        if not self.ok:
            return
        self.v0 = float(res.fun)
        self.y = np.maximum(-res.ineqlin.marginals, 0.0)
        self.rc = self.c + self.A.T @ self.y
        self.yb = float(self.y @ self.b)
        # square -> rows incidence
        ri = np.concatenate([np.arange(m), np.arange(m)[OJ >= 0]])
        sq = np.concatenate([OI, OJ[OJ >= 0]])
        self.inc = csr_matrix((np.ones(len(sq)), (sq, ri)), shape=(n, m))
        load = np.asarray(self.inc @ self.y).ravel()
        self.w = load + 1e-3 * (load.max() if load.max() > 0 else 1.0)
        t = np.mod(self.X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
        self.palette = np.concatenate([[0.0], np.unique(np.round(t[np.abs(t) > 0.02], 3))[:8]])

    def rows_of(self, S):
        return np.unique(self.inc[S].indices)

    def bound(self, Q, S):
        """Lagrangian lower bound on the first-order LP value of pose Q, which differs from self.X only on
        squares in S. Rows touching S rebuilt at Q, the others priced by their old duals."""
        n, r, rt = self.n, self.r, self.rt
        W = self.rows_of(S)
        AW = self.A[W]
        g = self.rc - AW.T @ self.y[W]
        const = -self.yb + float(self.y[W] @ self.b[W])
        inS = np.zeros(n, bool); inS[S] = True
        # candidate partners: anything within reach of a square of S (at Q)
        tq = cKDTree(Q[:, :2])
        nb = tq.query_ball_point(Q[S, :2], self.reach)
        pi = np.repeat(S, [len(v) for v in nb]); pj = np.concatenate([np.asarray(v, np.int64) for v in nb])
        keep = (pi != pj) & ~(inS[pj] & (pj < pi))   # one copy of S-S pairs, all S-outside pairs
        a, bb = pi[keep], pj[keep]
        pairs = np.stack([np.minimum(a, bb), np.maximum(a, bb)], 1)
        R, C, V, B, OI, OJ = build_rows(Q, pairs, S, self.L, r, rt)
        sq = np.unique(np.concatenate([S, OI, OJ[OJ >= 0]]))
        cols = np.concatenate([sq, n + sq, 2 * n + sq, [3 * n]])
        loc = -np.ones(3 * n + 1, np.int64); loc[cols] = np.arange(len(cols))
        A = coo_matrix((V, (R, loc[C])), shape=(len(B), len(cols))).tocsr() if len(B) else None
        rest = np.ones(3 * n + 1, bool); rest[cols] = False
        free_part = -float((self.bnd[rest] * np.abs(g[rest])).sum())
        if A is None:
            return const + free_part - float((self.bnd[cols] * np.abs(g[cols])).sum()), len(cols)
        res = linprog(g[cols], A_ub=A, b_ub=B, bounds=list(zip(-self.bnd[cols], self.bnd[cols])),
                      method='highs-ds')
        if not res.success:
            return -np.inf, len(cols)
        return float(res.fun) + const + free_part, len(cols)


def global_value(Q, L, r, rt):
    n = len(Q)
    pairs = np.array(sorted(cKDTree(Q[:, :2]).query_pairs(SQ2 + 2 * r + 0.1)), dtype=np.int64).reshape(-1, 2)
    R, C, V, B, _, _ = build_rows(Q, pairs, np.arange(n), L, r, rt)
    A = coo_matrix((V, (R, C)), shape=(len(B), 3 * n + 1)).tocsr()
    c = np.zeros(3 * n + 1); c[-1] = 1.0
    bnd = np.concatenate([np.full(2 * n, r), np.full(n, rt), [1.0]])
    res = linprog(c, A_ub=A, b_ub=B, bounds=list(zip(-bnd, bnd)), method='highs-ds')
    return float(res.fun) if res.success else np.inf


def moved_ok(Q, moved, L, tol=1e-7):
    """exact SAT slack of the moved squares against all near squares, and the box walls"""
    h = half_ext(Q[moved, 2], 0.0)
    if (Q[moved, :2] - h[:, None]).min() < -tol or (Q[moved, :2] + h[:, None]).max() > L + tol:
        return False
    tq = cKDTree(Q[:, :2])
    nb = tq.query_ball_point(Q[moved, :2], SQ2 + 1e-6)
    pi = np.repeat(moved, [len(v) for v in nb]); pj = np.concatenate([np.asarray(v, np.int64) for v in nb])
    k = pi != pj
    if not k.any():
        return True
    s = _axes_full(Q, np.stack([pi[k], pj[k]], 1))[0]
    return s.min() >= -tol


class FastHopper:
    def __init__(self, X, seed=0, r=0.02, rt=0.01, pred_tol=1e-7, compact_secs=20.0, wide=8.0):
        self.rng = np.random.default_rng(seed); self.wide = wide
        self.r, self.rt, self.pred_tol, self.compact_secs = r, rt, pred_tol, compact_secs
        self.stats = dict(trials=0, cluster=0, relaxed=0, local_pass=0, wide_pass=0, global_pass=0, compactions=0, wins=0,
                          t_relax=0.0, t_local=0.0, t_global=0.0, t_compact=0.0, t_reset=0.0)
        self.reset(X)

    def reset(self, X):
        t = time.time()
        self.M = Model(X, self.r, self.rt)
        self.X, self.L = self.M.X, self.M.L
        self.stats['t_reset'] += time.time() - t

    def propose(self):
        rng, X, M = self.rng, self.X, self.M
        i0 = rng.choice(len(X), p=M.w / M.w.sum())
        c0 = X[i0, :2] + rng.normal(0, 0.4, 2)
        rho = rng.uniform(0.8, 2.3)
        d = np.hypot(X[:, 0] - c0[0], X[:, 1] - c0[1])
        cluster = np.where(d < rho)[0]
        if len(cluster) == 0 or len(cluster) > 9:
            return None
        sub = np.where(d < rho + 3.0)[0]
        free = d[sub] < rho + 1.2
        Q = X.copy()
        for i in cluster:
            Q[i, :2] += rng.normal(0, 0.12 if rng.random() < 0.5 else 0.3, 2)
            u = rng.random()
            if u < 0.35:
                pass
            elif u < 0.6:
                Q[i, 2] = rng.choice(M.palette)
            elif u < 0.8:
                Q[i, 2] += rng.normal(0, 0.05)
            else:
                Q[i, 2] = rng.uniform(-0.78, 0.78)
        return Q, sub, free

    def trial(self, deadline):
        st = self.stats; st['trials'] += 1
        p = self.propose()
        if p is None:
            return False
        st['cluster'] += 1
        Q, sub, free = p
        t = time.time()
        Rr, E = local_relax(Q, sub, free, self.L, 0.5 * self.L, 0.5 * self.L)
        st['t_relax'] += time.time() - t
        if E > 1e-15:
            return False
        Q[sub] = Rr
        moved = sub[np.abs(Q[sub] - self.X[sub]).max(1) > 1e-9]
        if len(moved) == 0 or np.abs(Q[sub] - self.X[sub]).max() < 1e-3 or not moved_ok(Q, moved, self.L):
            return False
        st['relaxed'] += 1
        t = time.time()
        v, _ = self.M.bound(Q, sub)
        st['t_local'] += time.time() - t
        if not (v < self.M.v0 - self.pred_tol):
            return False
        st['local_pass'] += 1
        # second, wider window (~2-3x squares): a tighter bound for ~3x the cost of the first, still << global LP
        t = time.time()
        c0 = Q[sub, :2].mean(0)
        S2 = np.where(np.hypot(Q[:, 0] - c0[0], Q[:, 1] - c0[1]) < self.wide)[0]
        v2, _ = self.M.bound(Q, np.union1d(S2, sub))
        st['t_local'] += time.time() - t
        if not (v2 < self.M.v0 - self.pred_tol):
            return False
        st['wide_pass'] += 1
        t = time.time()
        vg = global_value(Q, self.L, self.r, self.rt)
        st['t_global'] += time.time() - t
        if not (vg < self.M.v0 - self.pred_tol):
            return False
        st['global_pass'] += 1
        secs = min(self.compact_secs, max(0.0, deadline - time.time()))
        if secs < 1.0:
            return False
        st['compactions'] += 1
        t = time.time()
        Z, _ = compact_rot(Q, iters=300, time_limit=secs)
        st['t_compact'] += time.time() - t
        Zf, Lz = finalize(Z)
        if Lz < self.L - 1e-9:
            st['wins'] += 1
            self.reset(Zf)
            return True
        return False

    def run(self, seconds, log=None):
        t0 = time.time(); deadline = t0 + seconds
        while time.time() < deadline:
            if self.trial(deadline) and log:
                log(self.L, time.time() - t0)
        return self.X, self.L


def run(n: int, seconds: float, seed: int, own_dir: str):
    """Hop on our own packing of size n for ~seconds. Returns [(n, X)] if the side shrank, else []."""
    import warnings; warnings.filterwarnings('ignore')
    t0 = time.time()
    X0 = pd.read_csv(f'{own_dir}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)
    X, L_start = finalize(X0)
    # a short compact_rot first: the dual model wants a (nearly) jammed packing
    Z, _ = compact_rot(X, iters=200, time_limit=min(30.0, 0.15 * seconds))
    Zf, Lz = finalize(Z)
    if Lz < L_start:
        X = Zf
    H = FastHopper(X, seed=seed, compact_secs=min(30.0, max(5.0, 0.1 * seconds)))
    if not H.M.ok:
        return []
    Xb, Lb = H.run(max(0.0, seconds - (time.time() - t0)))
    run.last = dict(L_start=L_start, L_precompact=side(X), L_end=Lb, stats=dict(H.stats))
    return [(n, Xb.copy())] if Lb < L_start - 1e-12 else []
