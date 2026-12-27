"""Local relaxation at fixed box side (L-BFGS on the overlap penalty) and a shrink loop.

Own code. scipy's L-BFGS-B is a standard optimizer.
"""
import math
import numpy as np
from scipy.optimize import minimize
from .geom import energy_grad, box, admissible_scale


def relax(X, L, cx, cy, wall_w=1.0, maxiter=3000, gtol=1e-13):
    n = X.shape[0]

    def f(v):
        E, G = energy_grad(v.reshape(n, 3), L, cx, cy, wall_w)
        return E, G.ravel()

    res = minimize(f, X.ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': maxiter, 'gtol': gtol, 'ftol': 1e-30, 'maxcor': 30})
    return res.x.reshape(n, 3), float(res.fun)


def repair(X):
    """Make X strictly feasible (pairs) by scaling centres about the box centre. Returns X, side."""
    L, cx, cy = box(X)
    s = admissible_scale(X, cx, cy, 0.0)
    if s > 1.0:
        X = X.copy()
        X[:, 0] = cx + (X[:, 0] - cx) * (s + 4e-16)
        X[:, 1] = cy + (X[:, 1] - cy) * (s + 4e-16)
    return X, box(X)[0]


def compress(X, L0=None, step0=0.05, min_step=1e-6, e_ok=1e-20, max_rounds=400):
    """Shrink the box until relaxation can no longer remove overlaps.

    Returns (best feasible X, its side). Feasibility of the returned X is exact in
    float64 pair separations (via repair), not certified.
    """
    X = X.copy()
    if L0 is None:
        L0 = box(X)[0]
    best, bestL = None, math.inf
    L, step = L0, step0
    for _ in range(max_rounds):
        _, cx, cy = box(X)
        Y, E = relax(X, L, cx, cy)
        if E < e_ok:
            Y, Ly = repair(Y)
            if Ly < bestL:
                best, bestL = Y, Ly
            X = Y
            L = min(L, Ly) - step
        else:
            if best is None:
                L += step  # never feasible yet: open up
                X = Y
                continue
            step *= 0.5
            if step < min_step:
                break
            X = best.copy()
            L = bestL - step
    return best, bestL
