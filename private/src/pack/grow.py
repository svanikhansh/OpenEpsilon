"""Own hole-growing SLP: with the side S fixed, grow a phantom square (size sigma) until it is a unit
square, moving/rotating all others. Same exact-at-current-point model as pack/compact.compact_rot
(fixed best SAT axis per pair, sign pieces of the support function), extended with size variables."""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree
from .compact import half_ext, _pieces


def _slacks(X, sz, pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    d = X[j, :2] - X[i, :2]
    m = len(pairs)
    best = np.full(m, -np.inf); own = np.zeros(m, int); kk = np.zeros(m, int); sgn = np.ones(m)
    for o in (0, 1):
        for k in (0, 1):
            a = (X[i, 2] if o == 0 else X[j, 2]) + k * (math.pi / 2)
            p = np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1]
            sg = np.where(p >= 0, 1.0, -1.0)
            s = sg * p - sz[i] * half_ext(X[i, 2], a) - sz[j] * half_ext(X[j, 2], a)
            b = s > best
            best[b] = s[b]; own[b] = o; kk[b] = k; sgn[b] = sg[b]
    return best, own, kk, sgn


def min_slack(X, sz, S):
    pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(1.6)), dtype=np.int64)
    ms = _slacks(X, sz, pairs)[0].min() if len(pairs) else np.inf
    h = sz * half_ext(X[:, 2], 0.0)
    w = min((X[:, 0] - h).min(), (X[:, 1] - h).min(), (S - X[:, 0] - h).min(), (S - X[:, 1] - h).min())
    return min(ms, w)


def grow(X, S, ph, sigma0, r=0.02, rt=0.01, iters=300, margin=1e-11, verbose=False, time_limit=1e9, mu=10.0, polish_iters=80):
    """X: (n,3) incl. phantom row ph; returns X, sigma reached (stops at 1)."""
    import time as _t
    t0 = _t.time()
    X = X.astype(float).copy(); n = len(X)
    sz = np.ones(n); sz[ph] = sigma0
    ov = max(0.0, -min_slack(X, sz, S)); pol = 0
    for it in range(iters + polish_iters):
        polish = sz[ph] >= 1.0 or it >= iters or _t.time() - t0 > time_limit or rt < 1e-10
        if polish:
            pol += 1
            if ov <= 0 or pol > polish_iters:
                break
            r, rt = min(r, 1e-4), min(rt, 1e-5)
        reach = math.sqrt(2) + 2 * r + 0.1
        pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(reach)), dtype=np.int64)
        # the phantom grows: all its neighbours within reach + its size matter
        extra = cKDTree(X[:, :2]).query_ball_point(X[ph, :2], reach + 1.0)
        pe = np.array(sorted({(min(ph, q), max(ph, q)) for q in extra if q != ph}), dtype=np.int64).reshape(-1, 2)
        pairs = np.unique(np.vstack([pairs, pe]), axis=0)
        s0, own, kk, sg = _slacks(X, sz, pairs)
        keep = (s0 < 2 * math.sqrt(2) * r + (reach + 1) * 2 * rt + 2 * r + 1e-9) | (pairs[:, 0] == ph) | (pairs[:, 1] == ph)
        pairs, s0, own, kk, sg = pairs[keep], s0[keep], own[keep], kk[keep], sg[keep]
        i, j = pairs[:, 0], pairs[:, 1]
        o = np.where(own == 0, i, j); q = np.where(own == 0, j, i)
        a = X[o, 2] + kk * (math.pi / 2)
        ux, uy = np.cos(a) * sg, np.sin(a) * sg
        dvec = X[j, :2] - X[i, :2]
        p0 = ux * dvec[:, 0] + uy * dvec[:, 1]
        dp = sg * (-np.sin(a) * dvec[:, 0] + np.cos(a) * dvec[:, 1])
        dv = a - X[q, 2]
        iS = 3 * n   # sigma variable
        R, C, V, B = [], [], [], []; nr = 0
        for mask, s1, s2 in _pieces(dv, 2.5 * rt):
            k = np.where(mask)[0]
            if len(k) == 0: continue
            hpu = 0.5 * (s1[k] * np.cos(dv[k]) + s2[k] * np.sin(dv[k]))
            g = 0.5 * (-s1[k] * np.sin(dv[k]) + s2[k] * np.cos(dv[k]))
            so, sq = sz[o[k]], sz[q[k]]
            rows = nr + np.arange(len(k)); nr += len(k)
            # slack piece = p - 0.5*s_o - s_q*hpu ; d/dth_o = dp - s_q g ; d/dth_q = s_q g
            # d/dsigma: -0.5 if owner is phantom, -hpu if other is phantom
            dsig = np.where(o[k] == ph, -0.5, 0.0) + np.where(q[k] == ph, -hpu, 0.0)
            for cc, vv in ((i[k], ux[k]), (n + i[k], uy[k]), (j[k], -ux[k]), (n + j[k], -uy[k]),
                           (2 * n + o[k], -(dp[k] - sq * g)), (2 * n + q[k], -sq * g), (np.full(len(k), iS), -dsig)):
                R.append(rows); C.append(cc); V.append(vv)
            B.append(p0[k] - 0.5 * so - sq * hpu - margin)
        ids = np.arange(n)
        for mask, s1, s2 in _pieces(-X[:, 2], 2.5 * rt):
            k = ids[mask]
            if len(k) == 0: continue
            hpu = 0.5 * (s1[k] * np.cos(-X[k, 2]) + s2[k] * np.sin(-X[k, 2]))
            g = -0.5 * (-s1[k] * np.sin(-X[k, 2]) + s2[k] * np.cos(-X[k, 2])) * sz[k]
            dsg = np.where(k == ph, hpu, 0.0)
            for axis in (0, 1):
                pos = X[k, axis]
                for sgn_w, rhs in ((-1.0, pos - sz[k] * hpu - margin), (1.0, S - pos - sz[k] * hpu - margin)):
                    rows = nr + np.arange(len(k)); nr += len(k)
                    R += [rows, rows, rows]; C += [axis * n + k, 2 * n + k, np.full(len(k), iS)]
                    V += [sgn_w * np.ones(len(k)), g, dsg]; B.append(rhs)
        A = coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(nr, 3 * n + 1)).tocsr()
        c = np.zeros(3 * n + 1); c[iS] = -1.0
        bounds = [(-r, r)] * (2 * n) + [(-rt, rt)] * n + [(0.0, 0.0 if polish else min(2 * r, 1.0 - sz[ph]))]
        res = linprog(c, A_ub=A, b_ub=np.concatenate(B), bounds=bounds, method='highs-ds')
        if not res.success:
            r *= 0.5; rt *= 0.5; continue
        z = res.x
        Y = X.copy(); Y[:, 0] += z[:n]; Y[:, 1] += z[n:2 * n]; Y[:, 2] += z[2 * n:3 * n]
        sz2 = sz.copy(); sz2[ph] = min(1.0, sz[ph] + z[iS])
        ov2 = max(0.0, -min_slack(Y, sz2, S))
        if (polish and ov2 < ov) or (not polish and sz2[ph] - mu * ov2 > sz[ph] - mu * ov + 1e-13):
            X, sz, ov = Y, sz2, ov2
            if verbose: print(it, f'sigma {sz[ph]:.6f} overlap {ov:.1e} r {r:.1e} {_t.time()-t0:.0f}s', flush=True)
            if not polish:
                r = min(r * 1.5, 0.05); rt = min(rt * 1.5, 0.02)
        else:
            r *= 0.5; rt *= 0.5
            if polish: r, rt = max(r, 1e-9), max(rt, 1e-10)
    return X, (sz[ph] if ov <= 0 else -sz[ph])


def largest_hole(X, S, grid=0.05):
    """point of the square farthest from every centre-square (proxy: max distance to centres, inside)"""
    from scipy.spatial import cKDTree
    t = cKDTree(X[:, :2])
    g = np.arange(0.3, S - 0.3, grid)
    P = np.array([(x, y) for x in g for y in g])
    dist, _ = t.query(P)
    k = np.argmax(dist)
    return P[k], dist[k]
