"""below_square: a tilted rectangular lattice block inside an upright row filling (generalized Goebel).

Target family: sizes whose own side is still the whole number k (grid) while a side just below k is known
to be possible, and nearby sizes in the lower part of a gap.

Idea credit: Goebel (1979) 45-degree construction "2a^2 + 2a + b^2 squares in side a + 1 + b/sqrt2" (a b x b
block tilted 45 degrees in the centre, the four corner triangles filled by upright staircases), as described in
Erich Friedman's survey "Packing unit squares in squares" (EJC Dynamic Survey DS7); see
private/research/literature.md A1. Public notes describing record layouts as "tilted stacks plus upright
blocks" were read as prose only. Own formulation and code; no public code, packings or coordinates used.

Generalization (ours):
  * the tilted block is an arbitrary b x c lattice rectangle at ANY angle t (not only 45 deg), at any position;
    lattice cells that leave the box are dropped (so the block may be clipped into a hexagon/octagon);
  * the rest of the box is filled exactly by upright ROW BANDS: R = floor(S) horizontal bands of height 1,
    J stacked from the bottom wall and R - J from the top wall (the fractional slack sits between them).
    In a band, an upright square conflicts with a tilted cell iff its x-interval meets the x-range of that
    cell clipped to the band, so the best count in a band is sum(floor(free gap)) -- exact, no MIS needed.
    The Goebel staircases are the special case t = 45 deg, block touching the four lines x +- y = const;
  * an optional second orientation (columns instead of rows) by transposition.
For a size n the smallest S with count >= n is found by bisection over S with a random + local search over
(t, b, c, position, J) at each S; the layout is built, surplus squares removed, then polished by
pack.compact.compact_rot (rotating LP compactor). Designs with N > n squares also yield every m < N.

run(n, seconds, seed, own_dir) -> [(m, X)], X = (m, 3) x, y, angle.
"""
import os, json, math, time
import numpy as np
from numba import njit

from pack.compact import compact_rot, side

EPS = 1e-9


@njit(cache=True)
def _cells(S, t, b, c, bx, by):
    """centres of tilted lattice cells (b along e1, c along e2) of the block whose bbox lower-left corner is
    (bx, by); only cells fully inside [0,S]^2 are kept."""
    ct, st = math.cos(t), math.sin(t)
    h = 0.5 * (abs(ct) + abs(st))
    p0x = bx + c * st; p0y = by           # lowest vertex (t in [0, pi/2])
    out = np.empty((b * c, 2)); m = 0
    for i in range(b):
        for j in range(c):
            u = i + 0.5; v = j + 0.5
            x = p0x + u * ct - v * st; y = p0y + u * st + v * ct
            if x - h >= -EPS and x + h <= S + EPS and y - h >= -EPS and y + h <= S + EPS:
                out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def _xrange_in_band(x, y, t, y0, y1):
    """x-range of the unit square (centre x, y, angle t) clipped to the slab y0 <= Y <= y1; (1, 0) if empty."""
    ct, st = math.cos(t), math.sin(t)
    vx = np.empty(4); vy = np.empty(4)
    sx = (0.5, 0.5, -0.5, -0.5); sy = (-0.5, 0.5, 0.5, -0.5)
    for k in range(4):
        vx[k] = x + sx[k] * ct - sy[k] * st
        vy[k] = y + sx[k] * st + sy[k] * ct
    lo = 1e300; hi = -1e300
    for k in range(4):
        ax, ay = vx[k], vy[k]
        bx_, by_ = vx[(k + 1) % 4], vy[(k + 1) % 4]
        # clip segment a->b to the slab
        t0, t1 = 0.0, 1.0
        dy = by_ - ay
        if abs(dy) < 1e-15:
            if ay < y0 or ay > y1:
                continue
        else:
            ta = (y0 - ay) / dy; tb = (y1 - ay) / dy
            if ta > tb: ta, tb = tb, ta
            if ta > t0: t0 = ta
            if tb < t1: t1 = tb
            if t0 > t1: continue
        for tt in (t0, t1):
            xx = ax + tt * (bx_ - ax)
            if xx < lo: lo = xx
            if xx > hi: hi = xx
    if hi - lo < 0: return 1.0, 0.0
    return lo, hi


@njit(cache=True)
def _band_fill(S, T, t, y0, want, out, m0, xlo, xhi):
    """free x-gaps of band [y0, y0+1] after the tilted cells T, restricted to [xlo, xhi]; returns the count
    (and writes the uprights to out)."""
    nT = T.shape[0]
    h = 0.5 * (abs(math.cos(t)) + abs(math.sin(t)))
    los = np.empty(nT + 2); his = np.empty(nT + 2); q = 0
    los[q] = -1e9; his[q] = max(0.0, xlo); q += 1
    los[q] = min(S, xhi); his[q] = 1e9; q += 1
    for k in range(nT):
        if T[k, 1] - h < y0 + 1.0 - 1e-12 and T[k, 1] + h > y0 + 1e-12:
            lo, hi = _xrange_in_band(T[k, 0], T[k, 1], t, y0 + 1e-12, y0 + 1.0 - 1e-12)
            if hi > lo:
                los[q] = lo; his[q] = hi; q += 1
    order = np.argsort(los[:q])
    cnt = 0; cur = -1e9
    for r in range(q):
        lo = los[order[r]]; hi = his[order[r]]
        gap = lo - cur
        if gap >= 1.0 - EPS:
            g = int(math.floor(gap + EPS))
            if want:
                for z in range(g):
                    out[m0 + cnt + z, 0] = cur + z + 0.5; out[m0 + cnt + z, 1] = y0 + 0.5
            cnt += g
        if hi > cur: cur = hi
    return cnt


@njit(cache=True)
def _count(S, t, b, c, bx, by, J, mode, D, want):
    """mode 0: J bottom-aligned bands, R - J top-aligned bands, full width.
    mode 1: anti-diagonal divider x + y = D: R bottom-aligned bands restricted to x + y <= D (whole square),
    R top-aligned bands restricted to x + y >= D; the two systems can never meet."""
    T = _cells(S, t, b, c, bx, by)
    R = int(math.floor(S + EPS))
    if mode == 1 and T.shape[0] > 0:      # D is an offset from the lowest x + y reached by a tilted cell
        hu = 0.5 * (abs(math.cos(t - math.pi / 4)) + abs(math.sin(t - math.pi / 4)))
        D = D + (T[:, 0] + T[:, 1]).min() - math.sqrt(2) * hu
    out = np.empty((2 * R * (R + 1) + 4, 2)); m = 0
    if mode == 0:
        for j in range(R):
            y0 = float(j) if j < J else S - (R - j)
            m += _band_fill(S, T, t, y0, want, out, m, 0.0, S)
    else:
        for j in range(R):
            y0 = float(j)
            m += _band_fill(S, T, t, y0, want, out, m, 0.0, D - y0 - 1.0)
            y0 = S - 1.0 - j
            m += _band_fill(S, T, t, y0, want, out, m, D - y0, S)
    return T.shape[0] + m, T, out[:m]


def _geom(S, p):
    t, b, c, fx, fy, J = p[:6]
    mode = int(p[6]) if len(p) > 6 else 0
    dD = p[7] if len(p) > 7 else 0.0
    ct, st = math.cos(t), math.sin(t)
    W = b * ct + c * st; H = b * st + c * ct
    bx, by = fx * (S - W), fy * (S - H)
    D = dD                                    # mode 1: offset of the divider from the block's lower edge
    return t, int(b), int(c), bx, by, int(J), mode, D


def count(S, p):
    return _count(S, *_geom(S, p), False)[0]


def build(S, p):
    g = _geom(S, p)
    _, T, U = _count(S, *g, True)
    return np.vstack([np.column_stack([T, np.full(len(T), g[0])]), np.column_stack([U, np.zeros(len(U))])])


T_SET = [math.pi / 4, math.atan(0.5), math.atan(1 / 3), math.atan(2 / 3), math.atan(0.75), math.atan(0.25)]


def _rand(S, rng):
    t = T_SET[rng.integers(len(T_SET))] if rng.random() < 0.5 else rng.uniform(0.15, math.pi / 4)
    ct, st = math.cos(t), math.sin(t)
    # block roughly inscribed: b ct + c st ~ S
    b = int(rng.integers(2, int(S / (ct + st) * 1.3) + 3)); c = int(rng.integers(2, int(S / (ct + st) * 1.3) + 3))
    R = int(math.floor(S + EPS))
    mode = int(rng.random() < 0.5)
    if mode == 1:
        t = rng.uniform(0.15, math.pi / 2 - 0.15)
        b = int(rng.integers(1, 5)); c = int(S * 1.5)
    return [t, b, c, rng.random(), rng.random(), int(rng.integers(0, R + 1)), mode, 0.0 if rng.random() < 0.5 else rng.normal(0, 0.3)]


def _mutate(S, p, rng):
    q = list(p) + [0, 0.0][len(p) - 6:] if len(p) < 8 else list(p)
    R = int(math.floor(S + EPS))
    k = rng.integers(8 if q[6] == 1 else 6)
    if k == 0: q[0] = float(np.clip(q[0] + rng.normal(0, 0.01 if rng.random() < .7 else 0.06), 0.05, math.pi / 2 - 0.05))
    elif k == 1: q[1] = max(1, q[1] + int(rng.choice([-1, 1])))
    elif k == 2: q[2] = max(1, q[2] + int(rng.choice([-1, 1])))
    elif k == 3: q[3] = float(np.clip(q[3] + rng.normal(0, 0.05), -0.2, 1.2))
    elif k == 4: q[4] = float(np.clip(q[4] + rng.normal(0, 0.05), -0.2, 1.2))
    elif k == 5: q[5] = int(np.clip(q[5] + rng.choice([-2, -1, 1, 2]), 0, R))
    else: q[7] = 0.0 if rng.random() < 0.2 else q[7] + rng.normal(0, 0.1)
    return q


def goebel_params(S):
    """Exact Goebel-2 instances that fit in S (a, b with a-1 < b/sqrt2 < a+1)."""
    out = []
    r2 = math.sqrt(2)
    for a in range(0, 40):
        for b in range(1, 50):
            if a - 1 < b / r2 < a + 1 and a + 1 + b / r2 <= S + 1e-12:
                R = int(math.floor(S + EPS))
                for J in (a - 1, a, a + 1, R // 2):
                    out.append([math.pi / 4, b, b, 0.5, 0.5, J])
    return out


def search(S, budget, rng, starts=()):
    best = (-1, None)
    t_end = time.time() + budget
    pool = sorted(((count(S, list(p)), list(p)) for p in starts), key=lambda z: z[0])
    if pool and pool[-1][0] > best[0]:
        best = pool[-1]
    pool = [p for _, p in pool[-3:]]
    while time.time() < t_end:
        p = pool.pop() if pool else _rand(S, rng)
        v = count(S, p)
        stall = 0
        while stall < 150 and time.time() < t_end:
            q = _mutate(S, p, rng); w = count(S, q)
            if w >= v:
                stall = 0 if w > v else stall + 1
                p, v = q, w
            else:
                stall += 1
        if v > best[0]:
            best = (v, p)
    return best


def _own_L(m, own_dir):
    f = f'{own_dir}/n{m:04d}.json'
    return float(json.load(open(f))['L']) if os.path.exists(f) else math.inf


def _trim(X, m, rng):
    """remove surplus squares: drop uprights farthest from the box centre-diagonal first (keeps corners free)."""
    if len(X) <= m: return X
    S = side(X)
    up = np.where(np.abs(X[:, 2]) < 1e-12)[0]
    cand = up if len(up) >= len(X) - m else np.arange(len(X))
    # drop those touching the top-right corner region (largest x + y) -> frees one corner for compaction
    score = X[cand, 0] + X[cand, 1]
    drop = cand[np.argsort(-score)[:len(X) - m]]
    keep = np.setdiff1d(np.arange(len(X)), drop)
    return X[keep]


def _polish(X, seconds):
    X = X.copy()
    X[:, :2] *= 1 + 2e-9                       # open exact contacts before the LP compactor
    try:
        Y = compact_rot(X, time_limit=seconds, iters=300)[0]
    except Exception:
        return X
    return Y if side(Y) <= side(X) else X


def run(n, seconds, seed, own_dir):
    rng = np.random.default_rng(seed)
    count(5.5, [0.5, 2, 2, 0.5, 0.5, 2, 1, 0.0])       # numba warm-up outside the budget
    t0 = time.time()
    Lown = _own_L(n, own_dir)
    lo, hi = math.sqrt(n), min(Lown, math.ceil(math.sqrt(n)))
    best = None
    n_bis = 14
    per = max(0.2, 0.55 * seconds / n_bis)
    for it in range(n_bis):
        S = hi - 1e-6 if it == 0 else 0.5 * (lo + hi)
        if hi - lo < 1e-5: break
        starts = goebel_params(S) + ([best[1]] if best else [])
        v, p = search(S, per, rng, starts)
        if v >= n:
            hi = S; best = (S, p, v)
        elif it == 0:
            return []
        else:
            lo = S
        if time.time() - t0 > 0.6 * seconds: break
    if best is None:
        return []
    S, p, v = best
    X = build(S, p)
    out = []
    left = seconds - (time.time() - t0)
    targets = [m for m in range(max(1, n - 3), min(v, 1000) + 1) if m == n or S < _own_L(m, own_dir) - 1e-6]
    targets = sorted(targets, key=lambda m: (m != n, m))[:4]
    for m in targets:
        Xm = _trim(X, m, rng)
        Y = _polish(Xm, max(1.0, left / (len(targets) + 1)))
        out.append((m, Y))
    return out
