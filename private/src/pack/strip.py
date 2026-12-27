"""Idea 1: tilted-column strips (generalised Kearney-Shiu 2002, EJC 9 R14, sec 5-6).

Own formulation and code. A strip is a W x H rectangle (H = m + delta, m = floor(H)):
  - K tilted columns, each c = m + j unit squares (j >= 1) stacked along u = (sin t, cos t),
    with c cos t + sin t = H (height condition) and horizontal pitch sec t (unit gap);
    the first column's leftmost point is at x = x0, every column's lowest point at y = 0;
  - left of them a stepped region filled with axis columns (top-aligned) or rows
    (left-aligned), whichever holds more; right of them bottom-aligned columns or
    right-aligned rows.
A square of side S = k + d is: grid; or one bottom strip (S x (m1+d)) + axis block; or an L:
bottom strip + right strip ((k-m1) x (m2+d)) + axis block (k-m2) x (k-m1).
Counts are analytic (numba). Coordinates come from `strip_squares` and are then tightened.
"""
import math
import numpy as np
from numba import njit

EPS = 1e-9
JMAX = 3


@njit(cache=True)
def solve_theta(c, H):
    if H >= math.hypot(c, 1.0) or H <= 1.0:
        return -1.0
    lo = math.atan(1.0 / c); hi = math.pi / 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if c * math.cos(mid) + math.sin(mid) > H:
            lo = mid
        else:
            hi = mid
    return hi


@njit(cache=True)
def left_count(x0, H, m, t):
    s = math.sin(t); tn = math.tan(t)
    cols = 0; i = 0
    while i < 10000:
        X = i + 1.0
        if X <= x0 + EPS:
            cnt = m
        else:
            cnt = int(math.floor(H - (s + (X - x0) / tn) + EPS))
            if cnt > m: cnt = m
        if cnt <= 0:
            break
        cols += cnt; i += 1
    rows = 0
    for r in range(m):
        y = float(r)
        xb = x0 + max(0.0, y - s) * tn
        v = int(math.floor(xb + EPS))
        if v > 0: rows += v
    if cols >= rows:
        return cols, 0
    return rows, 1


@njit(cache=True)
def right_count(xr, W, H, m, t, c):
    tn = math.tan(t); ctop = c * math.cos(t)
    cols = 0; i = 0
    while i < 10000:
        X = W - 1.0 - i
        if X < xr - EPS:
            break
        yhi = (X - xr) / tn
        if yhi > H: yhi = H
        cnt = int(math.floor(yhi + EPS))
        if cnt > m: cnt = m
        if cnt <= 0:
            break
        cols += cnt; i += 1
    rows = 0
    for r in range(m):
        yt = r + 1.0
        if yt > ctop: yt = ctop
        xb = xr + yt * tn
        v = int(math.floor(W - xb + EPS))
        if v > 0: rows += v
    if cols >= rows:
        return cols, 0
    return rows, 1


@njit(cache=True)
def strip_count(W, H, out):
    """Best count; out[:] = (kind 0=grid/1=tilt, j, K, x0, lk, rk)."""
    m = int(math.floor(H + EPS))
    best = int(math.floor(W + EPS)) * m
    out[0] = 0
    if m < 1:
        return best
    for j in range(1, JMAX + 1):
        c = m + j
        t = solve_theta(c, H)
        if t < 0:
            continue
        sec = 1.0 / math.cos(t); cs = math.cos(t); sn = math.sin(t)
        span1 = cs + c * sn
        Kmax = int(math.floor((W - span1) / sec + EPS)) + 1
        for K in range(max(1, Kmax - 3), Kmax + 1):
            free = W - span1 - (K - 1) * sec
            if free < -EPS:
                continue
            if free < 0: free = 0.0
            nx = 17
            for q in range(nx + int(free) + 1):
                if q < nx:
                    x0 = free * q / (nx - 1)
                else:
                    x0 = float(q - nx)  # integer offsets
                    if x0 > free: x0 = free
                L, lk = left_count(x0, H, m, t)
                xr = x0 + (K - 1) * sec + cs
                R, rk = right_count(xr, W, H, m, t, c)
                tot = L + K * c + R
                if tot > best:
                    best = tot
                    out[0] = 1; out[1] = j; out[2] = K; out[3] = x0; out[4] = lk; out[5] = rk
    return best


@njit(cache=True)
def square_count(S, out):
    """out = (kind 0 grid/1 one/2 L, m1, m2, n1, n2)."""
    k = int(math.floor(S + EPS)); d = S - k
    best = k * k
    out[0] = 0
    if d < 1e-6:
        return best
    tmp = np.zeros(6)
    A = np.zeros(k + 1, dtype=np.int64)
    for m1 in range(1, k):
        A[m1] = strip_count(S, m1 + d, tmp)
        tot = k * (k - m1) + A[m1]
        if tot > best:
            best = tot; out[0] = 1; out[1] = m1
    # right strips: length k - m1 (integer), thickness m2 + d
    B = np.zeros((k + 1, k + 1), dtype=np.int64)
    for w in range(1, k):
        for m2 in range(1, k - 0):
            B[w, m2] = strip_count(float(w), m2 + d, tmp)
    for m1 in range(1, k):
        w = k - m1
        for m2 in range(1, k):
            tot = (k - m2) * (k - m1) + A[m1] + B[w, m2]
            if tot > best:
                best = tot; out[0] = 2; out[1] = m1; out[2] = m2
    return best


@njit(cache=True)
def count_curve(k, ds):
    out = np.zeros(5)
    res = np.zeros(ds.shape[0], dtype=np.int64)
    for i in range(ds.shape[0]):
        res[i] = square_count(k + ds[i], out)
    return res


def min_delta(k, r, lo=0.0, hi=0.999, tol=1e-9):
    """Smallest d with square_count(k + d) >= k^2 + r, by bisection (monotone in practice)."""
    out = np.zeros(5)
    if square_count(k + hi, out) < k * k + r:
        return None
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if square_count(k + mid, out) >= k * k + r:
            hi = mid
        else:
            lo = mid
    square_count(k + hi, out)
    return hi, out.copy()


def strip_squares(W, H, design, x_off=0.0, y_off=0.0):
    """Coordinates (x, y, theta) of the strip design returned by strip_count (kind 1),
    or of a grid strip (kind 0), placed with its lower-left corner at (x_off, y_off)."""
    m = int(math.floor(H + EPS))
    out = []
    if design[0] == 0:
        for i in range(int(math.floor(W + EPS))):
            for r in range(m):
                out.append((x_off + i + 0.5, y_off + r + 0.5, 0.0))
        return out
    j, K, x0, lk, rk = int(design[1]), int(design[2]), design[3], int(design[4]), int(design[5])
    c = m + j
    t = solve_theta(c, H)
    s, cs, tn, sec = math.sin(t), math.cos(t), math.tan(t), 1 / math.cos(t)
    ux, uy, vx, vy = s, cs, cs, -s
    for q in range(K):
        p0x, p0y = x0 + q * sec, s  # leftmost corner
        for a in range(c):
            cx = p0x + (a + 0.5) * ux + 0.5 * vx
            cy = p0y + (a + 0.5) * uy + 0.5 * vy
            # rotation: local x axis = v (angle -t)
            out.append((x_off + cx, y_off + cy, -t))
    # left region
    if lk == 0:
        i = 0
        while True:
            X = i + 1.0
            cnt = m if X <= x0 + EPS else min(m, int(math.floor(H - (s + (X - x0) / tn) + EPS)))
            if cnt <= 0: break
            for a in range(cnt):
                out.append((x_off + i + 0.5, y_off + H - a - 0.5, 0.0))
            i += 1
    else:
        for r in range(m):
            xb = x0 + max(0.0, r - s) * tn
            for i in range(int(math.floor(xb + EPS))):
                out.append((x_off + i + 0.5, y_off + r + 0.5, 0.0))
    xr = x0 + (K - 1) * sec + cs
    ctop = c * cs
    if rk == 0:
        i = 0
        while True:
            X = W - 1.0 - i
            if X < xr - EPS: break
            cnt = min(m, int(math.floor(min(H, (X - xr) / tn) + EPS)))
            if cnt <= 0: break
            for a in range(cnt):
                out.append((x_off + X + 0.5, y_off + a + 0.5, 0.0))
            i += 1
    else:
        for r in range(m):
            xb = xr + min(r + 1.0, ctop) * tn
            for i in range(int(math.floor(W - xb + EPS))):
                out.append((x_off + W - i - 0.5, y_off + r + 0.5, 0.0))
    return out


def build_one(k, d, m1, slack=1e-6):
    """Square side k + d: bottom strip of height m1 + d + full axis block above. Returns X (n x 3)."""
    S = k + d + slack
    des = np.zeros(6)
    strip_count(S, m1 + d + slack, des)
    sq = strip_squares(S, m1 + d + slack, des)
    for r in range(k - m1):
        for i in range(k):
            sq.append((i + 0.5, m1 + d + slack + r + 0.5, 0.0))
    return np.array(sq)


def build_square(k, d, slack=1e-9):
    """Coordinates for the best design square_count finds at side k + d (+ slack)."""
    S = k + d + slack
    out = np.zeros(5)
    cnt = square_count(S, out)
    kind = int(out[0])
    if kind == 0:
        return np.array([(i + 0.5, j + 0.5, 0.0) for i in range(k) for j in range(k)]), cnt
    m1 = int(out[1]); H1 = m1 + d + slack
    des1 = np.zeros(6); strip_count(S, H1, des1)
    sq = strip_squares(S, H1, des1)
    if kind == 1:
        for r in range(k - m1):
            for i in range(k):
                sq.append((i + 0.5, H1 + r + 0.5, 0.0))
    else:
        m2 = int(out[2]); H2 = m2 + d + slack; W2 = float(k - m1)
        des2 = np.zeros(6); strip_count(W2, H2, des2)
        # right strip: local (x', y') in W2 x H2, mapped to x = S - y', y = H1 + x'
        for (x, y, a) in strip_squares(W2, H2, des2):
            sq.append((S - y, H1 + x, a + math.pi / 2))
        for r in range(k - m1):
            for i in range(k - m2):
                sq.append((i + 0.5, H1 + r + 0.5, 0.0))
    return np.array(sq), cnt
