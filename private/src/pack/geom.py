"""Numba geometry for unit squares. Pose array X has shape (n, 3): x, y, theta.

Pair separation (all four SAT axes share the same required distance):
    r_ij = (1 + |cos(dt)| + |sin(dt)|) / 2,  dt = theta_j - theta_i
    sep_ij = max over the 4 face normals a of (|a . d| - r_ij),  d = c_j - c_i
sep >= 0  <=>  interiors disjoint; -sep is the SAT penetration depth when < 0.
(The shared r_ij along face normals is noted in reference nb3, cell 1 text.)
Half extent of a square along x or y: h = (|cos t| + |sin t|) / 2.
Everything here is float64 and NON-AUTHORITATIVE; src/verify.py decides validity.
"""
import math
import numpy as np
from numba import njit

SQRT2 = math.sqrt(2.0)


@njit(cache=True)
def half_extent(t):
    return 0.5 * (abs(math.cos(t)) + abs(math.sin(t)))


@njit(cache=True)
def box(X):
    """(side, cx, cy): axis-aligned bounding square of all corners."""
    n = X.shape[0]
    x0 = 1e300; x1 = -1e300; y0 = 1e300; y1 = -1e300
    for i in range(n):
        h = half_extent(X[i, 2])
        if X[i, 0] - h < x0: x0 = X[i, 0] - h
        if X[i, 0] + h > x1: x1 = X[i, 0] + h
        if X[i, 1] - h < y0: y0 = X[i, 1] - h
        if X[i, 1] + h > y1: y1 = X[i, 1] + h
    return max(x1 - x0, y1 - y0), 0.5 * (x0 + x1), 0.5 * (y0 + y1)


@njit(cache=True)
def pair_sep(xi, yi, ti, xj, yj, tj):
    """Return (sep, axis_owner(0=i,1=j), axis_k(0/1), sign) for the best separating face normal."""
    dx = xj - xi; dy = yj - yi
    dt = tj - ti
    r = 0.5 * (1.0 + abs(math.cos(dt)) + abs(math.sin(dt)))
    best = -1e300; bo = 0; bk = 0; bs = 1.0
    for o in range(2):
        t = ti if o == 0 else tj
        c = math.cos(t); s = math.sin(t)
        for k in range(2):
            ax = c if k == 0 else -s
            ay = s if k == 0 else c
            p = ax * dx + ay * dy
            v = abs(p) - r
            if v > best:
                best = v; bo = o; bk = k; bs = 1.0 if p >= 0 else -1.0
    return best, bo, bk, bs


@njit(cache=True)
def energy_grad(X, L, cx, cy, wall_w):
    """Penalty E = sum pen^2 over pairs + wall_w * sum wall violations^2, and dE/dX.

    Container: square of side L centred at (cx, cy).
    """
    n = X.shape[0]
    G = np.zeros((n, 3))
    E = 0.0
    H = 0.5 * L
    lim = SQRT2 + 1e-9
    for i in range(n):
        xi = X[i, 0]; yi = X[i, 1]; ti = X[i, 2]
        # walls
        h = half_extent(ti)
        ci = math.cos(ti); si = math.sin(ti)
        dh = 0.5 * (-math.copysign(1.0, ci) * si + math.copysign(1.0, si) * ci)
        for ax in range(2):
            p = xi - cx if ax == 0 else yi - cy
            v1 = p + h - H
            if v1 > 0:
                E += wall_w * v1 * v1
                G[i, ax] += 2 * wall_w * v1
                G[i, 2] += 2 * wall_w * v1 * dh
            v2 = -p + h - H
            if v2 > 0:
                E += wall_w * v2 * v2
                G[i, ax] -= 2 * wall_w * v2
                G[i, 2] += 2 * wall_w * v2 * dh
        for j in range(i + 1, n):
            dx = X[j, 0] - xi; dy = X[j, 1] - yi
            if abs(dx) > lim or abs(dy) > lim or dx * dx + dy * dy > 2.0 + 1e-9:
                continue
            sep, o, k, sg = pair_sep(xi, yi, ti, X[j, 0], X[j, 1], X[j, 2])
            if sep >= 0:
                continue
            pen = -sep
            E += pen * pen
            # d(sep): sep = sg * (a . d) - r
            t = ti if o == 0 else X[j, 2]
            c = math.cos(t); s = math.sin(t)
            if k == 0:
                ax_ = c; ay_ = s; dax = -s; day = c
            else:
                ax_ = -s; ay_ = c; dax = -c; day = -s
            dt = X[j, 2] - ti
            cd = math.cos(dt); sd = math.sin(dt)
            drd = 0.5 * (-math.copysign(1.0, cd) * sd + math.copysign(1.0, sd) * cd)
            g = -2.0 * pen  # dE/dsep
            G[j, 0] += g * sg * ax_; G[j, 1] += g * sg * ay_
            G[i, 0] -= g * sg * ax_; G[i, 1] -= g * sg * ay_
            dproj = sg * (dax * dx + day * dy)
            if o == 0:
                G[i, 2] += g * dproj
            else:
                G[j, 2] += g * dproj
            G[j, 2] += g * (-drd)
            G[i, 2] += g * drd
    return E, G


@njit(cache=True)
def min_sep(X):
    """Most negative pair separation (overlap depth) and the pair."""
    n = X.shape[0]
    worst = 1e300; wi = -1; wj = -1
    for i in range(n):
        for j in range(i + 1, n):
            dx = X[j, 0] - X[i, 0]; dy = X[j, 1] - X[i, 1]
            if dx * dx + dy * dy > 2.0 + 1e-9:
                continue
            sep, o, k, sg = pair_sep(X[i, 0], X[i, 1], X[i, 2], X[j, 0], X[j, 1], X[j, 2])
            if sep < worst:
                worst = sep; wi = i; wj = j
    return worst, wi, wj


@njit(cache=True)
def admissible_scale(X, cx, cy, margin):
    """Smallest s >= 1 such that scaling centres about (cx, cy) by s gives every
    near pair a separation >= margin along its current best axis.
    (Idea follows reference nb3 cell 10 'admissible_scale'; own implementation.)"""
    n = X.shape[0]
    s_need = 1.0
    for i in range(n):
        for j in range(i + 1, n):
            dx = X[j, 0] - X[i, 0]; dy = X[j, 1] - X[i, 1]
            if dx * dx + dy * dy > 2.2:
                continue
            dt = X[j, 2] - X[i, 2]
            r = 0.5 * (1.0 + abs(math.cos(dt)) + abs(math.sin(dt)))
            best = 1e300  # min over axes of required scale
            for o in range(2):
                t = X[i, 2] if o == 0 else X[j, 2]
                c = math.cos(t); s = math.sin(t)
                for k in range(2):
                    ax = c if k == 0 else -s
                    ay = s if k == 0 else c
                    p = abs(ax * dx + ay * dy)
                    if p > 1e-15:
                        req = (r + margin) / p
                        if req < best:
                            best = req
            if best > s_need:
                s_need = best
    return s_need
