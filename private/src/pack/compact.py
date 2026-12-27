"""Own translation-only LP compaction with fixed separating axes.
Mechanism credit: LP compaction of a jammed packing with a move limit and a contact reach (the idea is
standard in packing literature, e.g. Torquato-Jiao's adaptive shrinking cell, and is used by R. Wade's
public Compactor). This is our implementation; no code copied.

With angles fixed, two squares are disjoint iff some face normal u of either square separates them:
u.(c_j - c_i) >= h_i(u) + h_j(u). Fixing the currently best axis per pair gives a convex inner
approximation, so every LP solution is overlap-free (no trust-region repair needed). Re-pick axes, repeat.
"""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.spatial import cKDTree


def half_ext(t, u):
    """support half-width of a unit square at angle t along direction angle u"""
    d = u - t
    return 0.5 * (np.abs(np.cos(d)) + np.abs(np.sin(d)))


def pick_axes(X, pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    d = X[j, :2] - X[i, :2]
    cands = np.stack([X[i, 2], X[i, 2] + math.pi / 2, X[j, 2], X[j, 2] + math.pi / 2], 1)  # (m,4)
    best_s = np.full(len(pairs), -np.inf); best_u = np.zeros((len(pairs), 2)); best_h = np.zeros(len(pairs))
    for k in range(4):
        a = cands[:, k]
        u = np.stack([np.cos(a), np.sin(a)], 1)
        p = (u * d).sum(1)
        sg = np.where(p >= 0, 1.0, -1.0)
        u = u * sg[:, None]; p = p * sg
        h = half_ext(X[i, 2], a) + half_ext(X[j, 2], a)
        s = p - h
        b = s > best_s
        best_s[b] = s[b]; best_u[b] = u[b]; best_h[b] = h[b]
    return best_u, best_h, best_s


def compact(X, r=0.25, margin=1e-11, iters=60, tol=1e-12, verbose=False):
    """Minimise the bounding square side by moving centres (angles fixed). Returns (X, L)."""
    X = X.astype(float).copy()
    n = len(X)
    hx = half_ext(X[:, 2], 0.0); hy = half_ext(X[:, 2], math.pi / 2)
    X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hy).min()
    L = max((X[:, 0] + hx).max(), (X[:, 1] + hy).max())
    for it in range(iters):
        pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(math.sqrt(2) + 2 * r + 0.05)), dtype=np.int64)
        u, h, s = pick_axes(X, pairs)
        m = len(pairs); i, j = pairs[:, 0], pairs[:, 1]
        # rows: u.(d_i - d_j) <= s - margin   (vars: dx 0..n-1, dy n..2n-1, L 2n)
        rows = np.repeat(np.arange(m), 4)
        cols = np.stack([i, n + i, j, n + j], 1).ravel()
        vals = np.stack([u[:, 0], u[:, 1], -u[:, 0], -u[:, 1]], 1).ravel()
        rhs = [s - margin]
        r0 = m
        idx = np.arange(n)
        # walls: -dx <= x - hx ; dx - L <= -(x + hx) ; same for y
        rows = np.concatenate([rows, r0 + idx, r0 + n + idx, r0 + n + idx, r0 + 2 * n + idx, r0 + 3 * n + idx, r0 + 3 * n + idx])
        cols = np.concatenate([cols, idx, idx, np.full(n, 2 * n), n + idx, n + idx, np.full(n, 2 * n)])
        vals = np.concatenate([vals, -np.ones(n), np.ones(n), -np.ones(n), -np.ones(n), np.ones(n), -np.ones(n)])
        rhs += [X[:, 0] - hx - margin, -(X[:, 0] + hx) - margin, X[:, 1] - hy - margin, -(X[:, 1] + hy) - margin]
        A = coo_matrix((vals, (rows, cols)), shape=(m + 4 * n, 2 * n + 1)).tocsr()
        c = np.zeros(2 * n + 1); c[-1] = 1.0
        c[:2 * n] = 1e-9  # tiny pull towards the origin breaks ties, keeps the LP bounded/stable
        bounds = [(-r, r)] * (2 * n) + [(0, None)]
        res = linprog(c, A_ub=A, b_ub=np.concatenate(rhs), bounds=bounds, method='highs')
        if not res.success:
            if verbose: print('lp failed', res.message)
            break
        z = res.x
        Xn = X.copy(); Xn[:, 0] += z[:n]; Xn[:, 1] += z[n:2 * n]
        Ln = max((Xn[:, 0] + hx).max(), (Xn[:, 1] + hy).max()) - min((Xn[:, 0] - hx).min(), (Xn[:, 1] - hy).min())
        if verbose: print(it, m, f'{Ln:.12f}', f'{L - Ln:.2e}')
        X = Xn
        X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hy).min()
        if L - Ln < tol:
            L = min(L, Ln); break
        L = Ln
    return X, max((X[:, 0] + hx).max(), (X[:, 1] + hy).max())


# ---------------------------------------------------------------- with rotations
def _pair_slack(X, pairs, owner, k, sg):
    """slack of each pair along a fixed axis choice (owner square, face k, sign)"""
    i, j = pairs[:, 0], pairs[:, 1]
    a = np.where(owner == 0, X[i, 2], X[j, 2]) + k * (math.pi / 2)
    u = np.stack([np.cos(a), np.sin(a)], 1) * sg[:, None]
    p = (u * (X[j, :2] - X[i, :2])).sum(1)
    return p - half_ext(X[i, 2], a) - half_ext(X[j, 2], a), u


def _axes_full(X, pairs):
    i, j = pairs[:, 0], pairs[:, 1]
    d = X[j, :2] - X[i, :2]
    m = len(pairs)
    best = np.full(m, -np.inf); own = np.zeros(m, int); kk = np.zeros(m, int); sgn = np.ones(m)
    for o in (0, 1):
        for k in (0, 1):
            a = (X[i, 2] if o == 0 else X[j, 2]) + k * (math.pi / 2)
            p = np.cos(a) * d[:, 0] + np.sin(a) * d[:, 1]
            sg = np.where(p >= 0, 1.0, -1.0)
            s = sg * p - half_ext(X[i, 2], a) - half_ext(X[j, 2], a)
            b = s > best
            best[b] = s[b]; own[b] = o; kk[b] = k; sgn[b] = sg[b]
    return best, own, kk, sgn


def true_min_slack(X, reach=1.5):
    pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(reach)), dtype=np.int64)
    return _axes_full(X, pairs)[0].min() if len(pairs) else np.inf


def side(X):
    hx = half_ext(X[:, 2], 0.0); hy = half_ext(X[:, 2], math.pi / 2)
    return max((X[:, 0] + hx).max() - (X[:, 0] - hx).min(), (X[:, 1] + hy).max() - (X[:, 1] - hy).min())


def _solve_warm(c, A, b, bounds, basis):
    """HiGHS dual simplex through highspy, warm-started from the previous basis (same sparsity)."""
    import highspy
    A = A.tocsc()
    h = highspy.Highs(); h.setOptionValue('output_flag', False)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = A.shape[1], A.shape[0]
    lp.col_cost_ = c
    lp.col_lower_ = np.array([lo for lo, hi in bounds], float); lp.col_upper_ = np.array([hi for lo, hi in bounds], float)
    lp.row_lower_ = np.full(A.shape[0], -highspy.kHighsInf); lp.row_upper_ = np.where(np.isinf(b), highspy.kHighsInf, b)
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_ = A.indptr; lp.a_matrix_.index_ = A.indices; lp.a_matrix_.value_ = A.data
    h.passModel(lp)
    if basis is not None:
        h.setBasis(basis)
    h.run()
    ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    if not ok and basis is not None:      # a stale basis can stall the solver: retry cold
        h.clearSolver(); h.run()
        ok = h.getModelStatus() == highspy.HighsModelStatus.kOptimal
    if not ok:
        import os
        if os.environ.get('COMPACT_DEBUG'): print('  highs status', h.modelStatusToString(h.getModelStatus()))
    return (np.array(h.getSolution().col_value) if ok else None), (h.getBasis() if ok else None), ok


def find_bodies(X, pairs, s0, own, kk, sg, tol=1e-7, max_body=None, direction=None):
    """Rigid bodies: squares welded face to face (contact slack < tol, equal angle mod 90 deg, shared edge
    longer than 0.05). Mechanism credit: R. Wade's body compaction (Kaggle dataset, described there);
    our own implementation. Returns labels, body centroids, offsets rho_i = c_i - G_b, body radii."""
    from scipy.sparse.csgraph import connected_components
    n = len(X)
    i, j = pairs[:, 0], pairs[:, 1]
    dth = np.abs(np.mod(X[i, 2] - X[j, 2] + math.pi / 4, math.pi / 2) - math.pi / 4)
    a = np.where(own == 0, X[i, 2], X[j, 2]) + kk * (math.pi / 2)
    d = X[j, :2] - X[i, :2]
    lateral = np.abs(-np.sin(a) * d[:, 0] + np.cos(a) * d[:, 1])
    w = (s0 < tol) & (dth < tol) & (lateral < 0.95)
    if direction is not None:   # weld only contacts whose normal is along the folded local axis `direction`
        f = np.mod(np.where(own == 0, X[i, 2], X[j, 2]), math.pi / 2)
        cls = (np.abs(np.mod(a - f + math.pi / 4, math.pi) - math.pi / 4) > math.pi / 4).astype(int)
        w &= cls == direction
    g = coo_matrix((np.ones(w.sum()), (i[w], j[w])), shape=(n, n))
    nb, lab = connected_components(g, directed=False)
    if max_body is not None:   # split oversized bodies back into singles
        cnt = np.bincount(lab, minlength=nb)
        big = cnt[lab] > max_body
        lab = lab.copy(); lab[big] = nb + np.arange(big.sum())
        _, lab = np.unique(lab, return_inverse=True); nb = lab.max() + 1
    cnt = np.bincount(lab, minlength=nb)
    G = np.stack([np.bincount(lab, X[:, 0], nb), np.bincount(lab, X[:, 1], nb)], 1) / cnt[:, None]
    rho = X[:, :2] - G[lab]
    Rb = np.zeros(nb); np.maximum.at(Rb, lab, np.hypot(rho[:, 0], rho[:, 1]))
    return lab, G, rho, Rb


def _pieces(dv, reach):
    """sign pieces (s1, s2) of h(d) = 0.5(|cos d| + |sin d|) = max 0.5(s1 cos d + s2 sin d) that can become
    active within |delta d| <= reach. Returns list of (mask, s1, s2) arrays."""
    c, sn = np.cos(dv), np.sin(dv)
    s1 = np.where(c >= 0, 1.0, -1.0); s2 = np.where(sn >= 0, 1.0, -1.0)
    out = [(np.ones(len(dv), bool), s1, s2)]
    near_c = np.abs(c) < reach; near_s = np.abs(sn) < reach
    out.append((near_c, -s1, s2)); out.append((near_s, s1, -s2))
    return out


def compact_rot(X, r=0.05, rt=0.02, margin=1e-11, iters=200, verbose=False, time_limit=1e9, min_gain=1e-12, mu=50.0, method='highs-ds', safe=False, warm=False, bodies=False, weld_tol=1e-7, max_body=None):
    """SLP over (x, y, theta, L) with an exact-at-current-point inner model: fixed best separating axis
    per pair, the non-owner support term written as a max of smooth sign pieces (one row per piece the
    trust region can reach). Steps are accepted only if exactly overlap-free; else trust radii shrink."""
    import time as _t
    t0 = _t.time()
    X = X.astype(float).copy(); n = len(X)
    L = side(X); ms_cur = min(0.0, true_min_slack(X)); stall = 0
    epoch_pairs = None; epoch_X = None; basis = None
    for it in range(iters + 40):
        polish = it >= iters or _t.time() - t0 > time_limit or rt < 1e-10 or stall >= 3
        if polish:
            if ms_cur >= 0:
                break
            r, rt = min(r, 1e-4), min(rt, 1e-5)
        reach = math.sqrt(2) + 2 * r + 0.1
        hx = half_ext(X[:, 2], 0.0)
        X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hx).min()
        if warm:
            if epoch_pairs is None or np.abs(X[:, :2] - epoch_X).max() > 0.04 or r > 0.04:
                epoch_X = X[:, :2].copy(); basis = None
                epoch_pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(math.sqrt(2) + 0.2)), dtype=np.int64)
            pairs = epoch_pairs
            s0, own, kk, sg = _axes_full(X, pairs)
            live = s0 < 2 * math.sqrt(2) * r + (reach + 1) * 2 * rt + 1e-9
        else:
            pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(reach)), dtype=np.int64)
            s0, own, kk, sg = _axes_full(X, pairs)
            # rows that the trust region cannot violate are dropped (|ds| <= 2*sqrt2*r + (|d|+1)*2*rt)
            keep = s0 < 2 * math.sqrt(2) * r + (reach + 1) * 2 * rt + 1e-9
            pairs, s0, own, kk, sg = pairs[keep], s0[keep], own[keep], kk[keep], sg[keep]
            live = np.ones(len(pairs), bool)
        if bodies:
            lab, G, rho, Rb = find_bodies(X, pairs, s0, own, kk, sg, weld_tol, max_body,
                                          None if bodies is True else it % 2)
            nb = len(G)
            inter = lab[pairs[:, 0]] != lab[pairs[:, 1]]
            pairs, s0, own, kk, sg, live = pairs[inter], s0[inter], own[inter], kk[inter], sg[inter], live[inter]
        i, j = pairs[:, 0], pairs[:, 1]
        o = np.where(own == 0, i, j); q = np.where(own == 0, j, i)       # owner, other
        a = X[o, 2] + kk * (math.pi / 2)
        ux, uy = np.cos(a) * sg, np.sin(a) * sg
        dvec = X[j, :2] - X[i, :2]
        p0 = ux * dvec[:, 0] + uy * dvec[:, 1]
        dp = sg * (-np.sin(a) * dvec[:, 0] + np.cos(a) * dvec[:, 1])     # d p / d theta_owner
        dv = a - X[q, 2]                                                  # argument of the other's h
        R, C, V, B = [], [], [], []; nr = 0
        for mask, s1, s2 in _pieces(dv, 2.5 * rt):
            if warm:
                use = mask & live; k = np.arange(len(dv))
            else:
                k = np.where(mask)[0]
                if len(k) == 0: continue
            hp = 0.5 * (s1[k] * np.cos(dv[k]) + s2[k] * np.sin(dv[k]))   # piece value (<= h)
            g = 0.5 * (-s1[k] * np.sin(dv[k]) + s2[k] * np.cos(dv[k]))   # d piece / d dv
            # slack piece: p - 0.5 - hp >= margin; d/dth_o = dp - g ; d/dth_q = +g
            rows = nr + np.arange(len(k)); nr += len(k)
            for cc, vv in ((i[k], ux[k]), (n + i[k], uy[k]), (j[k], -ux[k]), (n + j[k], -uy[k]),
                           (2 * n + o[k], -(dp[k] - g)), (2 * n + q[k], -g)):
                R.append(rows); C.append(cc); V.append(vv)
            sig = (2 * math.sqrt(2) * r * rt + 0.5 * (np.hypot(dvec[k, 0], dvec[k, 1]) + 1.0) * (2 * rt) ** 2) if safe else 0.0
            bb = p0[k] - 0.5 - hp - margin - sig
            B.append(np.where(use, bb, np.inf) if warm else bb)
        ids = np.arange(n)
        for mask, s1, s2 in _pieces(-X[:, 2], 2.5 * rt):        # hx = hy = h(-theta)
            k = ids if warm else ids[mask]
            wl = np.where(mask[k], 0.0, np.inf) if warm else 0.0
            if len(k) == 0: continue
            hp = 0.5 * (s1[k] * np.cos(-X[k, 2]) + s2[k] * np.sin(-X[k, 2]))
            g = -0.5 * (-s1[k] * np.sin(-X[k, 2]) + s2[k] * np.cos(-X[k, 2]))   # d piece / d theta
            for axis in (0, 1):
                pos = X[k, axis]
                rows = nr + np.arange(len(k)); nr += len(k)   # low wall: -d + g dth <= pos - hp
                R += [rows, rows]; C += [axis * n + k, 2 * n + k]; V += [-np.ones(len(k)), g]; B.append(pos - hp - margin - (0.5 * rt * rt if safe else 0.0) + wl)
                rows = nr + np.arange(len(k)); nr += len(k)   # high wall: d + g dth - dL <= L - pos - hp
                R += [rows, rows, rows]; C += [axis * n + k, 2 * n + k, np.full(len(k), 3 * n)]
                V += [np.ones(len(k)), g, -np.ones(len(k))]; B.append(L - pos - hp - margin - (0.5 * rt * rt if safe else 0.0) + wl)
        A = coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(nr, 3 * n + 1)).tocsr()
        c = np.zeros(3 * n + 1); c[-1] = 1.0
        bounds = [(-r, r)] * (2 * n) + [(-rt, rt)] * n + [(-1.0, 1.0)]
        if bodies:
            ids_ = np.arange(n)
            Tr = np.concatenate([ids_, ids_, n + ids_, n + ids_, 2 * n + ids_, [3 * n]])
            Tc = np.concatenate([lab, 2 * nb + lab, nb + lab, 2 * nb + lab, 2 * nb + lab, [3 * nb]])
            Tv = np.concatenate([np.ones(n), -rho[:, 1], np.ones(n), rho[:, 0], np.ones(n), [1.0]])
            T = coo_matrix((Tv, (Tr, Tc)), shape=(3 * n + 1, 3 * nb + 1)).tocsr()
            A = (A @ T).tocsr()
            c = np.zeros(3 * nb + 1); c[-1] = 1.0
            bounds = [(-r, r)] * (2 * nb) + [(-rt / max(1.0, rb), rt / max(1.0, rb)) for rb in Rb] + [(-1.0, 1.0)]
        if warm:
            z, basis, ok = _solve_warm(c, A, np.concatenate(B), bounds, basis)
            class _R: pass
            res = _R(); res.success = ok; res.x = z; res.message = 'highspy not optimal'
        else:
            res = linprog(c, A_ub=A, b_ub=np.concatenate(B), bounds=bounds, method=method)
        if not res.success:
            r *= 0.5; rt *= 0.5
            if verbose: print(it, 'lp fail', res.message[:50])
            continue
        z = res.x
        if bodies:
            phi = z[2 * nb:3 * nb][lab]; cph, sph = np.cos(phi), np.sin(phi)
            Y = X.copy()
            Y[:, 0] = G[lab, 0] + z[:nb][lab] + cph * rho[:, 0] - sph * rho[:, 1]
            Y[:, 1] = G[lab, 1] + z[nb:2 * nb][lab] + sph * rho[:, 0] + cph * rho[:, 1]
            Y[:, 2] = X[:, 2] + phi
            z = np.concatenate([np.zeros(3 * n), [z[3 * nb]]])
        else:
            Y = X.copy(); Y[:, 0] += z[:n]; Y[:, 1] += z[n:2 * n]; Y[:, 2] += z[2 * n:3 * n]
        Ly = side(Y); ms = min(0.0, true_min_slack(Y, reach))
        old_m, new_m = L - mu * ms_cur, Ly - mu * ms
        if (polish and ms > ms_cur) or (not polish and new_m < old_m - 1e-13):
            gain = old_m - new_m; X, L, ms_cur = Y, Ly, ms
            if verbose: print(it, f'L {L:.12f} merit gain {gain:.2e} overlap {-ms:.1e} r {r:.1e} rt {rt:.1e} rows {nr} {_t.time()-t0:.1f}s', flush=True)
            stall = stall + 1 if gain < min_gain else 0
            if not polish:
                r = min(r * 1.5, 0.1); rt = min(rt * 1.5, 0.05)
        else:
            r *= 0.5; rt *= 0.5
            if verbose and it % 4 == 0: print(it, f'reject overlap={-ms:.1e} pred dL={z[3 * n]:.1e} real dL={Ly - L:.1e}')
    return X, L
