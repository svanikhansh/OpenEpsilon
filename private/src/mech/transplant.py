"""Transplant by slab insertion: grow an own packing of m < n squares by duplicating a slab of it.

What it does
  A source P (our own packing of m squares, side Lm) is cut by a full-length line a = c (a = x or y).
  The slab of squares whose centres lie in (c - d, c] is copied, the copy is shifted by +d along a, and
  every square with centre above c is shifted by +d as well. The interface between the copy and the shifted
  upper part is the original (feasible) interface at c, so the only new contacts are slab-vs-copy and the
  copy against the unchanged lower part. For each level c the smallest feasible thickness d is found
  (coarse scan, then bisection, exact float SAT on the pairs that changed). A slab that crosses a tilted
  band at its own period (1/cos theta for a band of tilted columns) and upright rows at period 1 lengthens the
  band and the rows at once, which is what makes this different from adding an upright border.
  One cut per axis (x then y, so the box stays square), a small beam over (level x, level y), count
  m + kx + ky >= n, surplus squares removed at the corner opposite the origin, then pack.compact.compact_rot
  closes the gaps (it accepts slightly infeasible starts through its overlap merit). The side before
  compaction is exact: max(Lm + dx, Lm + dy).
  Mode 'cross' (second operator): a region transplant. Source A = own(n) packing, donor B = own(m) with
  side close to Ln: the part of B left of a vertical cut x = c is joined to the part of A right of the same
  cut (shifted by the exact gap that makes the seam feasible), when the counts add up to >= n.

Credit (ideas only, no code copied): R. Wade, "transplant" / change_length in the Kaggle dataset
  rosswade/growing-packings-code-and-data (CC BY 4.0): lengthen every tilted bar and upright row crossing a
  grid line by one unit, in both axes, then compact. Read as data only. Wade finds the cut from welded bodies
  of one tilt; our version needs no band detection: it duplicates an arbitrary slab and solves for the
  thinnest feasible thickness, so it also works on mixed and loose packings, any level, any source size.
  Seam joining of two packings: the cut-and-join crossover idea from GeiserX's island GA notes
  (public_methods.md #17), here used deterministically across sizes. lucifer19's warning that cut-and-paste
  ends one square short motivated searching all source sizes m and letting compaction absorb surplus.

Expected use: n in 100..1000 where some own(m), m ~ n - 2 sqrt(n), has a periodic tilted core.
Cost per call: scan ~1-5 s per source (numba; first call compiles ~10 s), compact_rot on the best picks.
"""
import os, sys, math, json, time
import numpy as np
from numba import njit

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pack.compact import half_ext, side, compact_rot  # noqa: E402
from pack.geom import pair_sep  # noqa: E402

GAP = 1e-9          # required clearance on new contacts during the scan


def _load(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None, math.inf
    import pandas as pd
    X = pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)
    return _normalize(X), float(json.load(open(f'{own_dir}/n{m:04d}.json'))['L'])


def own_L(own_dir, n):
    p = f'{own_dir}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def _normalize(X):
    X = X.copy(); h = half_ext(X[:, 2], 0.0)
    X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    return X


@njit(cache=True)
def _he(t):
    return 0.5 * (abs(math.cos(t)) + abs(math.sin(t)))


@njit(cache=True)
def insert_slab(P, axis, c, d):
    """new configuration (rows of P first, then the copies) and the copy count"""
    n = P.shape[0]
    k = 0
    for i in range(n):
        if c - d < P[i, axis] <= c:
            k += 1
    Q = np.empty((n + k, 3))
    j = n
    for i in range(n):
        Q[i] = P[i]
        if P[i, axis] > c:
            Q[i, axis] += d
        elif P[i, axis] > c - d:
            Q[j] = P[i]; Q[j, axis] += d; j += 1
    return Q, k


@njit(cache=True)
def seam_sep(P, axis, c, d):
    """(min separation over pairs whose relative position changed, copy count)"""
    Q, k = insert_slab(P, axis, c, d)
    n = P.shape[0]; N = Q.shape[0]
    # class: 0 lower (unchanged), 1 upper (shifted), 2 copy
    cls = np.zeros(N, np.int64)
    for i in range(n):
        if P[i, axis] > c:
            cls[i] = 1
    for i in range(n, N):
        cls[i] = 2
    lo = c - d - 1.5; hi = c + d + 1.5
    idx = np.empty(N, np.int64); m = 0
    for i in range(N):
        if lo < Q[i, axis] < hi:
            idx[m] = i; m += 1
    worst = 1e300
    for a in range(m):
        i = idx[a]
        for b in range(a + 1, m):
            j = idx[b]
            ci = cls[i]; cj = cls[j]
            if ci == cj:
                continue
            if (ci == 2 and cj == 1) or (ci == 1 and cj == 2):
                # copy vs upper keeps the original slab-vs-upper geometry only for slab members;
                # check anyway (cheap) since a copy can meet an upper square of another column
                pass
            dx = Q[j, 0] - Q[i, 0]; dy = Q[j, 1] - Q[i, 1]
            if dx * dx + dy * dy > 2.0 + 1e-9:
                continue
            s = pair_sep(Q[i, 0], Q[i, 1], Q[i, 2], Q[j, 0], Q[j, 1], Q[j, 2])[0]
            if s < worst:
                worst = s
    return worst, k


@njit(cache=True)
def min_thickness(P, axis, c, d0, d1, step, thr):
    """smallest d in [d0, d1] with a feasible seam (scan + bisection); returns (d, k) or (-1, 0)"""
    prev = d0 - step
    d = d0
    while d <= d1 + 1e-12:
        s, k = seam_sep(P, axis, c, d)
        if s >= thr and k > 0:
            a = max(prev, d0 - 1e-9); b = d
            for _ in range(40):
                mid = 0.5 * (a + b)
                s2, k2 = seam_sep(P, axis, c, mid)
                if s2 >= thr and k2 == k:
                    b = mid
                else:
                    a = mid
            return b, seam_sep(P, axis, c, b)[1]
        prev = d
        d += step
    return -1.0, 0


@njit(cache=True)
def scan_levels(P, axis, L, dl, d0, d1, step, thr):
    """for levels c = 1, 1 + dl, ..., L - 1: (c, d, k)"""
    nl = int((L - 2.0) / dl) + 1
    out = np.zeros((max(nl, 0), 3))
    for t in range(nl):
        c = 1.0 + t * dl
        d, k = min_thickness(P, axis, c, d0, d1, step, thr)
        out[t, 0] = c; out[t, 1] = d; out[t, 2] = k
    return out


def _pareto(rows, keep):
    """best levels: drop infeasible, then for each k the thinnest d; top `keep` by density k / d"""
    rows = rows[rows[:, 1] > 0]
    if len(rows) == 0:
        return rows
    best = {}
    for c, d, k in rows:
        if k not in best or d < best[k][1] - 1e-12:
            best[k] = (c, d, k)
    r = np.array(list(best.values()))
    r = r[np.argsort(-(r[:, 2] / r[:, 1]))]
    return r[:keep]


def plans(P, Lm, need, Lcap, keep=6, dl=0.05, d1=1.6, thr=GAP):
    """[(side, cx, dx, cy, dy, count)] with count >= need, side < Lcap"""
    out = []
    xs = _pareto(scan_levels(P, 0, Lm, dl, 0.9, d1, 0.01, thr), keep)
    for cx, dx, kx in xs:
        if Lm + dx >= Lcap:
            continue
        Q, _ = insert_slab(P, 0, cx, dx)
        ys = scan_levels(Q, 1, Lm, dl, 0.9, d1, 0.01, thr)
        ys = ys[ys[:, 1] > 0]
        for cy, dy, ky in ys:
            S = Lm + max(dx, dy)
            cnt = len(P) + int(kx) + int(ky)
            if cnt >= need and S < Lcap:
                out.append((S, cx, dx, cy, dy, cnt))
    out.sort()
    # one plan per (rounded side, count) to keep diversity
    seen, res = set(), []
    for p in out:
        key = (round(p[0], 6), p[5])
        if key not in seen:
            seen.add(key); res.append(p)
    return res


def build(P, plan, n):
    S, cx, dx, cy, dy, cnt = plan
    Q, _ = insert_slab(P, 0, cx, dx + GAP)
    Q, _ = insert_slab(Q, 1, cy, dy + GAP)
    if len(Q) > n:          # surplus: drop squares nearest the far corner
        far = np.maximum(Q[:, 0], Q[:, 1]) + 1e-3 * (Q[:, 0] + Q[:, 1])
        Q = Q[np.sort(np.argsort(far)[:n])]
    return _normalize(Q)


@njit(cache=True)
def _pair_seps(X, pairs):
    out = np.empty(len(pairs))
    for t in range(len(pairs)):
        i = pairs[t, 0]; j = pairs[t, 1]
        out[t] = pair_sep(X[i, 0], X[i, 1], X[i, 2], X[j, 0], X[j, 1], X[j, 2])[0]
    return out


def repair(X, radii=(1.2, 2.2, 3.5), grow=(0.0, 1e-3, 3e-3)):
    """remove seam overlaps locally: L-BFGS on the overlap penalty of the squares near overlapping pairs
    (frozen ring around them), inside the current box; widen the free zone / box if it does not clear"""
    from scipy.spatial import cKDTree
    from pack.hopper import local_relax
    from pack.geom import box
    X = X.copy()
    L, cx, cy = box(X)
    tree = cKDTree(X[:, :2])
    for r in radii:
        for g in grow:
            pairs = np.array(sorted(tree.query_pairs(1.42)), dtype=np.int64).reshape(-1, 2)
            sep = _pair_seps(X, pairs)
            bad = np.unique(pairs[sep < GAP].ravel())
            if len(bad) == 0:
                return X
            tree = cKDTree(X[:, :2])
            fr = np.unique(np.concatenate(tree.query_ball_point(X[bad, :2], r)))
            sub = np.unique(np.concatenate(tree.query_ball_point(X[fr, :2], 1.5)))
            free = np.isin(sub, fr)
            Y, E = local_relax(X, sub, free, L * (1 + g), cx, cy, maxiter=3000)
            X[sub] = Y
    return X


def candidates(n, own_dir, tol=0.02, mspan=None, deadline=None, Lcap=None, thr=GAP):
    """all slab plans for n over source sizes m < n; [(side, m, plan)] sorted"""
    Ln = own_L(own_dir, n) if Lcap is None else Lcap
    mspan = mspan or (2 * int(math.ceil(math.sqrt(n))) + 8)
    res = []
    for m in range(n - 1, max(1, n - mspan) - 1, -1):
        if deadline is not None and time.time() > deadline:
            break
        P, Lm = _load(own_dir, m)
        if P is None or abs(Lm - round(Lm)) < 1e-9:
            continue                      # grid source: row copies only reproduce the grid
        if Lm + 0.9 >= Ln + tol:
            continue
        for p in plans(P, Lm, n, Ln + tol, thr=thr):
            res.append((p[0], m, p))
    res.sort(key=lambda r: r[0])
    return res


# ----------------------------------------------------------------------------------------------------
# Region transplant ("cross"): left part of own(a) + right part of own(b), any orientations, exact seam.
# ----------------------------------------------------------------------------------------------------
DY = 0.05            # envelope bin height


def dihedral(X, L, k):
    """k in 0..7: rotations by k%4 quarter turns, mirrored in x when k >= 4 (box [0, L]^2)"""
    Y = X.copy()
    if k >= 4:
        Y[:, 0] = L - Y[:, 0]; Y[:, 2] = -Y[:, 2]
    for _ in range(k % 4):
        x, y = Y[:, 0].copy(), Y[:, 1].copy()
        Y[:, 0] = L - y; Y[:, 1] = x          # quarter turn; a square's angle is unchanged mod pi/2
    return Y


@njit(cache=True)
def _xrange_in_slab(x, y, t, y0, y1):
    """x-range of a unit square (centre x, y, angle t) clipped to y0 <= Y <= y1; (inf, -inf) if empty"""
    c = 0.5 * math.cos(t); s = 0.5 * math.sin(t)
    vx = np.array([x + c - s, x - c - s, x - c + s, x + c + s])
    vy = np.array([y + s + c, y - s + c, y - s - c, y + s - c])
    lo = 1e300; hi = -1e300
    for a in range(4):
        b = (a + 1) % 4
        if y0 <= vy[a] <= y1:
            lo = min(lo, vx[a]); hi = max(hi, vx[a])
        for yl in (y0, y1):
            if (vy[a] - yl) * (vy[b] - yl) < 0:
                u = (yl - vy[a]) / (vy[b] - vy[a])
                xi = vx[a] + u * (vx[b] - vx[a])
                lo = min(lo, xi); hi = max(hi, xi)
    return lo, hi


@njit(cache=True)
def envelopes(X, nb, cuts):
    """for each cut c: R[c, bin] = max x of squares with centre x < c, Lft[c, bin] = min x of squares with
    centre x >= c, cnt[c] = number with centre x < c"""
    n = X.shape[0]; nc = len(cuts)
    lo = np.empty((n, nb)); hi = np.empty((n, nb))
    for i in range(n):
        for b in range(nb):
            y0 = b * DY; y1 = y0 + DY
            if abs(X[i, 1] - 0.5 * (y0 + y1)) > 0.75 + DY:
                lo[i, b] = 1e300; hi[i, b] = -1e300
            else:
                lo[i, b], hi[i, b] = _xrange_in_slab(X[i, 0], X[i, 1], X[i, 2], y0, y1)
    R = np.full((nc, nb), -1e300); Lf = np.full((nc, nb), 1e300); cnt = np.zeros(nc, np.int64)
    for ci in range(nc):
        c = cuts[ci]
        for i in range(n):
            if X[i, 0] < c:
                cnt[ci] += 1
                for b in range(nb):
                    if hi[i, b] > R[ci, b]: R[ci, b] = hi[i, b]
            else:
                for b in range(nb):
                    if lo[i, b] < Lf[ci, b]: Lf[ci, b] = lo[i, b]
    return R, Lf, cnt


@njit(cache=True)
def best_joins(RA, cA, nA, LA, LB, cB, nB, LbSide, need, Scap, out, nout, cutsA, cutsB, win, ostep, omax):
    """for every cut ca of A, cut cb of B and vertical offset o of B (bins, |o| <= omax, step ostep):
    t = max_b(RA[b] - LB[b - o]) + GAP; count = cA + (nB - cB); side = max(width, height); keep the best
    nout plans (side, ca, cb, t, count, o) with count >= need and side < Scap. nA is unused (kept for API)."""
    nca = RA.shape[0]; ncb = LB.shape[0]; nb = RA.shape[1]
    for i in range(nca):
        mx = -1e300
        for b in range(nb):
            if RA[i, b] > mx: mx = RA[i, b]
        for j in range(ncb):
            if abs(cutsA[i] - cutsB[j]) > win:
                continue
            cnt = cA[i] + nB - cB[j]
            if cnt < need or cA[i] == 0 or cB[j] == nB:
                continue
            for o in range(-omax, omax + 1, ostep):
                oy = o * DY
                H = max(LA, oy + LbSide) - min(0.0, oy)
                if H >= Scap:
                    continue
                t = -1e300
                for b in range(nb):
                    bb = b - o
                    if bb < 0 or bb >= nb:
                        continue
                    v = RA[i, b] - LB[j, bb]
                    if v > t: t = v
                t += GAP
                S = max(max(mx, t + LbSide), H)
                if S >= Scap:
                    continue
                w = 0
                for q in range(nout):
                    if out[q, 0] > out[w, 0]: w = q
                if S < out[w, 0]:
                    out[w, 0] = S; out[w, 1] = i; out[w, 2] = j; out[w, 3] = t; out[w, 4] = cnt; out[w, 5] = oy
    return out


def cross_plans(n, own_dir, tol=0.0, lo_off=0.8, cut_step=0.5, nout=8, deadline=None, win=1.01, ostep=2, omax=0):
    """[(side, a, ka, ca, b, kb, cb, t, count)]: left of dihedral_ka(own a) cut at ca joined to the right
    of dihedral_kb(own b) cut at cb, shifted by t, with count >= n and side < own(n) + tol"""
    Ln = own_L(own_dir, n)
    Scap = Ln + tol
    sizes = []
    for m in range(max(2, n - 4 * int(math.sqrt(n)) - 10), min(1000, n + 4 * int(math.sqrt(n)) + 10) + 1):
        Lm = own_L(own_dir, m)
        if Ln - lo_off < Lm < Scap:
            sizes.append(m)
    nb = int(math.ceil((Scap + 0.5) / DY)) + omax
    env = {}

    def get(m, k):
        if (m, k) not in env:
            P, Lm = _load(own_dir, m)
            Lm = side(P)
            Q = dihedral(P, Lm, k)
            cuts = np.arange(1.0, Lm - 0.99, cut_step)
            R, Lf, cnt = envelopes(Q, nb, cuts)
            env[(m, k)] = (Q, Lm, cuts, R, Lf, cnt)
        return env[(m, k)]
    plans_ = []
    out = np.full((nout, 5), np.inf)
    for a in sizes:
        if deadline is not None and time.time() > deadline:
            break
        for ka in range(4):
            QA, La, cutsA, RA, _, cA = get(a, ka)
            for b in sizes:
                if a + b < n:
                    continue
                for kb in range(8):
                    QB, Lb, cutsB, _, LB, cB = get(b, kb)
                    o = np.full((nout, 6), np.inf)
                    best_joins(RA, cA, max(La, Lb), La, LB, cB, len(QB), Lb, n, Scap, o, nout, cutsA, cutsB, win,
                               ostep, omax)
                    for S, i, j, t, cnt, oy in o:
                        if np.isfinite(S) and not (a == b and ka == kb and abs(cutsA[int(i)] - cutsB[int(j)]) < 1e-9):
                            plans_.append((float(S), a, ka, float(cutsA[int(i)]), b, kb, float(cutsB[int(j)]),
                                           float(t), int(cnt), float(oy)))
    plans_.sort()
    return plans_, env


def cross_build(plan, env, n):
    S, a, ka, ca, b, kb, cb, t, cnt = plan[:9]
    oy = plan[9] if len(plan) > 9 else 0.0
    QA = env[(a, ka)][0]; QB = env[(b, kb)][0]
    left = QA[QA[:, 0] < ca]
    right = QB[QB[:, 0] >= cb].copy(); right[:, 0] += t; right[:, 1] += oy
    X = np.vstack([left, right])
    if len(X) > n:          # surplus: drop squares nearest the top-right corner
        far = np.maximum(X[:, 0], X[:, 1]) + 1e-3 * (X[:, 0] + X[:, 1])
        X = X[np.sort(np.argsort(far)[:n])]
    return _normalize(X)


def run(n, seconds, seed, own_dir, slab=False):
    """region transplants first (cheap scan, exact seams), then slab insertions if time is left.
    Candidates are compacted with compact_rot; a raw plan below own L(n) is returned uncompacted too."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    out = []
    pl, env = cross_plans(n, own_dir, tol=0.03 if seconds >= 20 else 0.0, nout=4,
                          cut_step=0.5 if seed % 2 == 0 else 0.25, deadline=t0 + 0.6 * seconds)
    picks = pl[:3]
    rest = pl[3:20]
    if rest:
        picks += [rest[i] for i in rng.permutation(len(rest))[:1]]
    Ln = own_L(own_dir, n)
    for p in picks:
        X = cross_build(p, env, n)
        if side(X) < Ln - 1e-9:
            out.append((n, X.copy()))
        left = seconds - (time.time() - t0)
        if left <= 1:
            break
        Y, _ = compact_rot(X, iters=400, time_limit=max(1.0, left / 3))
        out.append((n, Y))
    left = seconds - (time.time() - t0)
    if slab and left > 0.4 * seconds:
        res = candidates(n, own_dir, deadline=time.time() + 0.3 * left, thr=-0.05)
        for S, m, p in res[:2]:
            left = seconds - (time.time() - t0)
            if left <= 1:
                break
            P, _ = _load(own_dir, m)
            X = repair(build(P, p, n))
            X, _ = compact_rot(X, iters=400, time_limit=max(1.0, left / 2))
            out.append((n, X))
    return out
