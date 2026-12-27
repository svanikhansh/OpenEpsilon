"""Own guillotine layout search (option 1 of the gap attack). The square S = k + d is cut recursively by
straight cuts at positions i + j*d (j in {0,1}); each piece is filled with the better of an upright grid
or a tilted-column strip (pack/strip.strip_count, generalised Kearney-Shiu) in either orientation.
Our L designs (strip kinds 1/2) are special cases; this adds shortened strips and upright corner blocks,
which is what the large-n public layouts look like. DP over (width, height) classes."""
import math
import numpy as np
from numba import njit
from .strip import strip_count, strip_squares


@njit(cache=True)
def _fill(w, h, tmp):
    best = int(math.floor(w + 1e-9)) * int(math.floor(h + 1e-9)); kind = 0
    a = strip_count(w, h, tmp)
    if a > best: best = a; kind = 1
    b = strip_count(h, w, tmp)
    if b > best: best = b; kind = 2
    return best, kind


@njit(cache=True)
def dp(S):
    """F[a, ja, b, jb] = best count for a rectangle (a + ja*d) x (b + jb*d). Choice arrays for rebuild."""
    k = int(math.floor(S + 1e-12)); d = S - k
    F = np.zeros((k + 1, 2, k + 1, 2), np.int64)
    C = np.zeros((k + 1, 2, k + 1, 2, 4), np.int64)   # (type, cut a, cut j, fill kind)
    tmp = np.zeros(6)
    for a in range(k + 1):
        for ja in range(2):
            w = a + ja * d
            if w < 1 - 1e-12: continue
            for b in range(k + 1):
                for jb in range(2):
                    h = b + jb * d
                    if h < 1 - 1e-12: continue
                    best, kind = _fill(w, h, tmp)
                    C[a, ja, b, jb, 0] = 0; C[a, ja, b, jb, 3] = kind
                    # vertical cuts: left piece (x, jx), right (a - x, ja - jx)
                    for x in range(1, a + 1):
                        for jx in range(ja + 1):
                            if x == a and jx == ja: continue
                            r = a - x; jr = ja - jx
                            if r + jr * d < 1 - 1e-12 or x + jx * d < 1 - 1e-12: continue
                            v = F[x, jx, b, jb] + F[r, jr, b, jb]
                            if v > best:
                                best = v; C[a, ja, b, jb, 0] = 1; C[a, ja, b, jb, 1] = x; C[a, ja, b, jb, 2] = jx
                    for y in range(1, b + 1):
                        for jy in range(jb + 1):
                            if y == b and jy == jb: continue
                            r = b - y; jr = jb - jy
                            if r + jr * d < 1 - 1e-12 or y + jy * d < 1 - 1e-12: continue
                            v = F[a, ja, y, jy] + F[a, ja, r, jr]
                            if v > best:
                                best = v; C[a, ja, b, jb, 0] = 2; C[a, ja, b, jb, 1] = y; C[a, ja, b, jb, 2] = jy
                    F[a, ja, b, jb] = best
    return F, C


def count(S):
    k = int(math.floor(S + 1e-12)); F, _ = dp(S)
    return int(F[k, 1, k, 1])


def build(S, slack=1e-9):
    """Coordinates of the best guillotine layout at side S."""
    k = int(math.floor(S + 1e-12)); d = S - k
    F, C = dp(S)
    out = []

    def rec(a, ja, b, jb, x0, y0):
        w = a + ja * d; h = b + jb * d
        t, cut, jc, kind = C[a, ja, b, jb]
        if t == 1:
            rec(cut, jc, b, jb, x0, y0); rec(a - cut, ja - jc, b, jb, x0 + cut + jc * d, y0); return
        if t == 2:
            rec(a, ja, cut, jc, x0, y0); rec(a, ja, b - cut, jb - jc, x0, y0 + cut + jc * d); return
        tmp = np.zeros(6)
        if kind == 0:
            out.extend((x0 + i + 0.5, y0 + j + 0.5, 0.0) for i in range(int(math.floor(w + 1e-9))) for j in range(int(math.floor(h + 1e-9))))
        elif kind == 1:
            strip_count(w, h - slack, tmp)
            out.extend((x0 + x, y0 + y, th) for x, y, th in strip_squares(w, h - slack, tmp))
        else:   # transposed strip: local (u, v) in h x w  ->  (x0 + v, y0 + u), mirrored angle
            strip_count(h, w - slack, tmp)
            out.extend((x0 + v, y0 + u, -th) for u, v, th in strip_squares(h, w - slack, tmp))
    rec(k, 1, k, 1, 0.0, 0.0)
    return np.array(out, float), int(F[k, 1, k, 1])


def min_side(n, lo, hi, tol=1e-7):
    if count(hi) < n: return None
    while hi - lo > tol:
        m = 0.5 * (lo + hi)
        if count(m) >= n: hi = m
        else: lo = m
    return hi
