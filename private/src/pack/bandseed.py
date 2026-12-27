"""Corner-to-corner band seeds with an exact count (own method).
Square [0,S]^2. Tilted lattice (angle t, offset a,b) cells whose centres lie in the diagonal band
|nu.(p - centre) - c| <= w/2, nu = (1,-1)/sqrt2. Upright grid UL aligned to corner (0,S), kept only
if fully on the side nu.p <= c; upright grid LR aligned to (S,0), fully on nu.p >= c. UL and LR never
overlap, so the best overlap-free subset is a bipartite MIS (tilted vs upright), solved exactly by
Hopcroft-Karp (pack/bimis.mis). Returns the count and the poses.
"""
import math
import numpy as np
from numba import njit
from .bimis import mis

R2 = math.sqrt(2.0)


@njit(cache=True)
def band_cells(S, t, a, b, w, c):
    ct, st = math.cos(t), math.sin(t)
    h = 0.5 * (abs(ct) + abs(st))
    out = np.empty((100000, 2)); m = 0
    K = int(S * 1.5) + 3
    mid = 0.5 * S
    for i in range(-K, K + 1):
        for j in range(-K, K + 1):
            u = i + a + 0.5; v = j + b + 0.5
            x = mid + u * ct - v * st; y = mid + u * st + v * ct
            if x - h < -1e-12 or x + h > S + 1e-12 or y - h < -1e-12 or y + h > S + 1e-12:
                continue
            q = ((x - mid) - (y - mid)) / R2 - c
            if abs(q) <= 0.5 * w:
                out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def corner_cells(S, c):
    k = int(math.floor(S + 1e-12))
    out = np.empty((4 * k * k + 4, 2)); m = 0
    mid = 0.5 * S
    for i in range(k):
        for j in range(k):
            # UL: x in [i, i+1], y in [S-1-j, S-j]; farthest corner from UL side is (i+1, S-1-j)
            x0 = i; y1 = S - j
            qmax = ((x0 + 1 - mid) - (y1 - 1 - mid)) / R2
            if qmax <= c + 1e-12:
                out[m, 0] = x0 + 0.5; out[m, 1] = y1 - 0.5; m += 1
            # LR: x in [S-1-i, S-i], y in [j, j+1]; nearest corner (S-1-i, j+1)
            x1 = S - i; y0 = j
            qmin = ((x1 - 1 - mid) - (y0 + 1 - mid)) / R2
            if qmin >= c - 1e-12:
                out[m, 0] = x1 - 0.5; out[m, 1] = y0 + 0.5; m += 1
    return out[:m]


def count(S, t, a, b, w, c, want=False):
    T = band_cells(S, t, a, b, w, c)
    A = corner_cells(S, c)
    if not want:
        return mis(T, A, t, S)
    tot, kT, kA = mis(T, A, t, S, True)
    X = np.zeros((tot, 3)); nt = int(kT.sum())
    X[:nt, :2] = T[kT]; X[:nt, 2] = t; X[nt:, :2] = A[kA]
    return tot, X


def search(S, iters=3000, rng=None, t_range=(0.1, 0.785)):
    rng = rng or np.random.default_rng(0)
    best = (0, None)
    cur = None
    for it in range(iters):
        if cur is None or rng.random() < 0.3:
            p = [rng.uniform(*t_range), rng.random(), rng.random(), rng.uniform(1.5, 0.9 * S), rng.uniform(-1.5, 1.5)]
        else:
            p = list(cur[1]); k = rng.integers(5)
            sc = [0.01, 0.1, 0.1, 0.3, 0.2][k]
            p[k] += rng.normal(0, sc)
            p[0] = min(max(p[0], 0.05), math.pi / 4); p[1] %= 1; p[2] %= 1; p[3] = max(p[3], 0.5)
        v = count(S, *p)
        if cur is None or v >= cur[0]:
            cur = (v, p)
        if v > best[0]:
            best = (v, p)
    return best
