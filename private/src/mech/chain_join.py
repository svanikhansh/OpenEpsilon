"""chain_join: put two packings in opposite corners of one box, overlapping in a small empty corner square
(our own code).

Geometry. P1 (side L1 = a1 + f1, a1 = floor L1) sits in the lower-left corner, P2 (side L2 = a2 + f2) in the
upper-right one, and the two boxes overlap in a g x g square, g <= min(f1, f2). If P1 has no square in its
top-right g x g corner (or P2 none in its bottom-left one) the two cannot collide. The box has side
L = L1 + L2 - g, and the two leftover rectangles (L1 - g) x (L2 - g) and (L2 - g) x (L1 - g) take a1 x a2 upright
squares each:  n = m1 + m2 + 2 a1 a2.  Squares may then be dropped for the sizes just below n (same side).
Each packing can be reflected so that its emptiest corner faces the overlap.

Credit (idea only, from prose; no code copied): the "chain" move of Emanuele Miranda's notebook "45-degree
diamonds, rebuilt from nothing" (two packings with the same fractional part in opposite corners, e.g.
65 + 82 -> 291). The corner-emptiness measure, the unequal-f generalisation (g = min f, either corner empty),
the vectorised pair scan and the trailing deletions are our own.

  run(n, seconds, seed, own_dir)    best chain for n from our own packings (library = own_dir)
  scan(lib, best)                   all improving (n, L, m1, m2, g, side1) over a library {m: X}
"""
import math, os, json
import numpy as np
import pandas as pd

from pack.compact import half_ext


def load(path):
    return pd.read_csv(path, dtype=str)[['x', 'y', 'angle']].astype(float).values


def normalise(X):
    X = X.copy()
    hx, hy = half_ext(X[:, 2], 0.0), half_ext(X[:, 2], math.pi / 2)
    X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hy).min()
    return X


def side_of(X):
    hx, hy = half_ext(X[:, 2], 0.0), half_ext(X[:, 2], math.pi / 2)
    return max((X[:, 0] + hx).max() - (X[:, 0] - hx).min(), (X[:, 1] + hy).max() - (X[:, 1] - hy).min())


def corners(X):
    """(n, 4, 2) corner points of every square"""
    c, s = np.cos(X[:, 2]), np.sin(X[:, 2])
    off = np.array([[0.5, 0.5], [-0.5, 0.5], [-0.5, -0.5], [0.5, -0.5]])
    px = X[:, None, 0] + c[:, None] * off[None, :, 0] - s[:, None] * off[None, :, 1]
    py = X[:, None, 1] + s[:, None] * off[None, :, 0] + c[:, None] * off[None, :, 1]
    return np.stack([px, py], -1)


def empty_corner(X, L):
    """largest g such that the top-right g x g corner square [L-g, L]^2 meets no square (X normalised, side L).
    For each square: min over its polygon of max(L - x, L - y), exact on vertices and on edges."""
    P = corners(X)
    u, v = L - P[..., 0], L - P[..., 1]                  # (n, 4)
    best = np.maximum(u, v).min(1)
    for k in range(4):                                    # edges: max of two linear functions, min at crossing
        u0, v0, u1, v1 = u[:, k], v[:, k], u[:, (k + 1) % 4], v[:, (k + 1) % 4]
        den = (u1 - u0) - (v1 - v0)
        with np.errstate(divide='ignore', invalid='ignore'):
            t = np.where(np.abs(den) > 1e-15, (v0 - u0) / den, -1.0)
        ok = (t > 0) & (t < 1)
        val = u0 + t * (u1 - u0)
        best = np.where(ok, np.minimum(best, val), best)
    return max(0.0, float(best.min()))


def reflect(X, L, fx, fy):
    Y = X.copy()
    if fx:
        Y[:, 0] = L - Y[:, 0]; Y[:, 2] = -Y[:, 2]
    if fy:
        Y[:, 1] = L - Y[:, 1]; Y[:, 2] = -Y[:, 2]
    return Y


def corner_table(X):
    """(L, [(empty size, fx, fy) for the 4 corners turned to the top-right])"""
    X = normalise(X); L = side_of(X)
    return L, [(empty_corner(reflect(X, L, fx, fy), L), fx, fy) for fx in (0, 1) for fy in (0, 1)]


def scan(lib, best, drop=8):
    """lib: {m: X}; best: {n: current side}. Returns improving candidates [(gain_score, n, L, m1, m2, g, p1_corner)],
    p1_corner True when P1's corner is the empty one."""
    ms = sorted(lib)
    tab = {m: corner_table(lib[m]) for m in ms}
    Ls = np.array([tab[m][0] for m in ms]); a = np.floor(Ls + 1e-12); f = Ls - a
    E = np.array([max(e for e, _, _ in tab[m][1]) for m in ms])
    mm = np.array(ms)
    out = []
    for i in range(len(ms)):
        j = np.arange(i, len(ms))
        g = np.minimum(np.minimum(f[i], f[j]), np.maximum(E[i], E[j]))
        n = mm[i] + mm[j] + 2 * a[i] * a[j]
        L = Ls[i] + Ls[j] - g
        for d in range(drop + 1):
            nn = (n - d).astype(int)
            ok = (nn >= 2) & (nn <= 1000)
            for k in np.where(ok)[0]:
                cur = best.get(int(nn[k]), math.inf)
                if L[k] < cur - 1e-9:
                    out.append(((cur - L[k]) / math.sqrt(nn[k]), int(nn[k]), float(L[k]), int(ms[i]), int(mm[j[k]]), float(g[k]),
                                bool(E[i] >= E[j[k]])))
    out.sort(reverse=True)
    seen, res = set(), []
    for c in out:                      # best candidate per n
        if c[1] not in seen:
            seen.add(c[1]); res.append(c)
    return res


def build(lib, n, m1, m2, g, p1_corner):
    """the packing for candidate (n, m1, m2, g): n squares (extra squares dropped from the upright fill)"""
    X1 = normalise(lib[m1]); L1 = side_of(X1)
    X2 = normalise(lib[m2]); L2 = side_of(X2)
    t1, t2 = corner_table(X1)[1], corner_table(X2)[1]
    if p1_corner:
        e, fx, fy = max(t1); X1 = reflect(X1, L1, fx, fy)      # P1's emptiest corner to its top-right
    else:
        e, fx, fy = max(t2); X2 = reflect(X2, L2, fx, fy)      # P2's emptiest corner to its top-right ...
        X2 = reflect(X2, L2, 1, 1)                               # ... then to its bottom-left
    L = L1 + L2 - g
    X2 = X2.copy(); X2[:, 0] += L - L2; X2[:, 1] += L - L2
    a1, a2 = int(math.floor(L1 + 1e-12)), int(math.floor(L2 + 1e-12))
    up = [(x + 0.5, L1 + y + 0.5, 0.0) for x in range(a1) for y in range(a2)]           # top-left rectangle
    up += [(L1 + x + 0.5, y + 0.5, 0.0) for x in range(a2) for y in range(a1)]          # bottom-right rectangle
    U = np.array(up).reshape(-1, 3)
    extra = len(X1) + len(X2) + len(U) - n
    if extra > 0:                       # drop uprights farthest from the centre (their removal keeps the side)
        dc = -np.hypot(U[:, 0] - L / 2, U[:, 1] - L / 2)
        U = np.delete(U, np.argsort(dc)[:extra], axis=0)
    return np.vstack([X1, X2, U])


def run(n, seconds, seed, own_dir):
    lib = {m: load(f'{own_dir}/n{m:04d}.csv') for m in range(2, n) if os.path.exists(f'{own_dir}/n{m:04d}.csv')}
    best = {k: float(json.load(open(f'{own_dir}/n{k:04d}.json'))['L']) for k in [n]}
    cands = [c for c in scan(lib, best) if c[1] == n]
    if not cands:
        return []
    _, _, L, m1, m2, g, p1 = cands[0]
    return [(n, build(lib, n, m1, m2, g, p1))]
