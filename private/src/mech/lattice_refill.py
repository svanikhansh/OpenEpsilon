"""Window refill of our own packings from their own lattices (helper for mech.tilted_lattice, own code).

A window (disk of radius r) of an own packing is emptied and refilled with the largest overlap-free set of
candidate cells, where the candidates are the integer translates of every square near the window along its own
two face directions (c + a*e1 + b*e2): each tilt family extends its own lattice (every sheared column of it)
into the window, and the upright squares extend their grids (all fractional offsets present). Candidates must
lie in the box [0, L]^2 and miss every fixed square outside the window. The best subset is an exact maximum
independent set over the candidate conflict graph (MIP, scipy.optimize.milp / HiGHS). If it holds more squares
than were removed, the packing of m squares at side L becomes one of m + g squares at the same side.

Credit: "multi-lattice re-fill of a window" from R. Wade's Kaggle dataset growing-packings-code-and-data
(CC BY 4.0), read as prose only (one docstring line); "room for one more" framing from leoprovorov's public
dataset title. The candidate construction, conflict test and MIP formulation here are ours.
"""
import math
import numpy as np
from numba import njit
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

TOL = 1e-9


@njit(cache=True)
def sep(xi, yi, ti, xj, yj, tj):
    """largest SAT separation over the 4 face normals (negative = overlap depth)"""
    dx = xj - xi; dy = yj - yi
    best = -1e300
    for o in range(2):
        a0 = ti if o == 0 else tj
        for k in range(2):
            a = a0 + k * 0.5 * math.pi
            ux = math.cos(a); uy = math.sin(a)
            p = abs(ux * dx + uy * dy)
            hi = 0.5 * (abs(math.cos(a - ti)) + abs(math.sin(a - ti)))
            hj = 0.5 * (abs(math.cos(a - tj)) + abs(math.sin(a - tj)))
            s = p - hi - hj
            if s > best:
                best = s
    return best


@njit(cache=True)
def candidates(X, src, cx, cy, r, L, R):
    """translates of the source squares by integer face steps, centre within r of (cx, cy), inside [0, L]^2"""
    out = np.empty((len(src) * (2 * R + 1) ** 2, 3)); m = 0
    for q in range(len(src)):
        i = src[q]
        x, y, t = X[i, 0], X[i, 1], X[i, 2]
        c = math.cos(t); s = math.sin(t)
        h = 0.5 * (abs(c) + abs(s))
        for a in range(-R, R + 1):
            for b in range(-R, R + 1):
                px = x + a * c - b * s; py = y + a * s + b * c
                if (px - cx) ** 2 + (py - cy) ** 2 > r * r:
                    continue
                if px - h < -TOL or py - h < -TOL or px + h > L + TOL or py + h > L + TOL:
                    continue
                out[m, 0] = px; out[m, 1] = py; out[m, 2] = t; m += 1
    return out[:m]


@njit(cache=True)
def dedupe(C):
    keep = np.ones(len(C), np.bool_)
    for i in range(len(C)):
        if not keep[i]:
            continue
        for j in range(i + 1, len(C)):
            if keep[j] and abs(C[i, 0] - C[j, 0]) < 1e-7 and abs(C[i, 1] - C[j, 1]) < 1e-7 \
                    and abs(math.sin(2 * (C[i, 2] - C[j, 2]))) < 1e-9 and abs(math.cos(C[i, 2] - C[j, 2])) > 0.9:
                keep[j] = False
    return C[keep]


@njit(cache=True)
def free_of(C, F):
    ok = np.ones(len(C), np.bool_)
    for i in range(len(C)):
        for j in range(len(F)):
            if (C[i, 0] - F[j, 0]) ** 2 + (C[i, 1] - F[j, 1]) ** 2 < 2.0 + 1e-9:
                if sep(C[i, 0], C[i, 1], C[i, 2], F[j, 0], F[j, 1], F[j, 2]) < -TOL:
                    ok[i] = False; break
    return ok


@njit(cache=True)
def edges(C):
    ei = np.empty(len(C) * 40, np.int64); ej = np.empty(len(C) * 40, np.int64); m = 0
    for i in range(len(C)):
        for j in range(i + 1, len(C)):
            if (C[i, 0] - C[j, 0]) ** 2 + (C[i, 1] - C[j, 1]) ** 2 < 2.0 + 1e-9:
                if sep(C[i, 0], C[i, 1], C[i, 2], C[j, 0], C[j, 1], C[j, 2]) < -TOL:
                    if m >= len(ei):
                        ei2 = np.empty(2 * len(ei), np.int64); ej2 = np.empty(2 * len(ej), np.int64)
                        ei2[:m] = ei[:m]; ej2[:m] = ej[:m]; ei = ei2; ej = ej2
                    ei[m] = i; ej[m] = j; m += 1
    return ei[:m], ej[:m]


def mis(C, time_limit=5.0):
    """exact maximum independent set of the candidate conflict graph (or best found in the time limit)"""
    K = len(C)
    ei, ej = edges(C)
    if len(ei) == 0:
        return np.ones(K, bool), True
    rows = np.repeat(np.arange(len(ei)), 2)
    cols = np.stack([ei, ej], 1).ravel()
    A = coo_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(ei), K)).tocsr()
    res = milp(-np.ones(K), constraints=LinearConstraint(A, -np.inf, 1.0), integrality=np.ones(K),
               bounds=Bounds(0, 1), options=dict(time_limit=time_limit, disp=False))
    if res.x is None:
        return None, False
    return res.x > 0.5, res.status == 0


def normalise(X):
    X = X.astype(float).copy()
    h = 0.5 * (np.abs(np.cos(X[:, 2])) + np.abs(np.sin(X[:, 2])))
    X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    L = max((X[:, 0] + h).max(), (X[:, 1] + h).max())
    return X, L


def refill(X, L, cx, cy, r, R=None, time_limit=5.0):
    """returns (new X, gain) for the window disk (cx, cy, r); gain = refilled count - removed count"""
    d2 = (X[:, 0] - cx) ** 2 + (X[:, 1] - cy) ** 2
    win = d2 <= r * r
    nrem = int(win.sum())
    if nrem == 0:
        return X, 0
    src = np.where(d2 <= (r + 2.5) ** 2)[0]
    R = R or int(math.ceil(2 * r + 3))
    F = X[~win]
    near = (F[:, 0] - cx) ** 2 + (F[:, 1] - cy) ** 2 <= (r + 2.5) ** 2
    C = candidates(X, src, cx, cy, r + 0.75, L, R)
    C = C[free_of(C, F[near])]
    C = dedupe(np.vstack([X[win], C]))      # the removed squares first: dedupe keeps them, so gain >= 0
    if len(C) <= nrem:
        return X, 0
    sel, _ = mis(C, time_limit)
    if sel is None:
        return X, 0
    g = int(sel.sum()) - nrem
    if g <= 0:
        return X, min(g, 0)
    return np.vstack([F, C[sel]]), g
