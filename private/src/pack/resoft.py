"""Re-softening squeeze (own method, extends Nakajima 2026 shape continuation to warm starts).

Start from a strong packing X0 (side L0). Phase A: at fixed box L0, round the squares
(tau 0 -> tau_max): pieces shrink into spheropolygons, so the jammed contact network
loosens. Phase B: shrink the box linearly L0 -> Lt while hardening (tau_max -> 0) with
decaying noise. Phase C: rigid settle at Lt. Energy and pieces: pack/soft.py (same model:
core square of side 1-tau Minkowski-summed with a disk of radius tau/2).
"""
import math
import numpy as np
from numba import njit
from .soft import energy


@njit(cache=True)
def squeeze(P0, L0, Lt, tau_max, nA, nB, nC, noise, seed, lr, mom):
    np.random.seed(seed)
    n = P0.shape[0]
    P = P0.copy()
    V = np.zeros((n, 3)); G = np.zeros((n, 3)); W = np.zeros((8, 2)); g = np.zeros(6)
    total = nA + nB + nC
    Emin = 1e300
    for step in range(total):
        if step < nA:
            u = step / max(nA, 1); tau = tau_max * u; L = L0; nz = noise * u
        elif step < nA + nB:
            u = (step - nA) / max(nB, 1); tau = tau_max * (1 - u); L = L0 + (Lt - L0) * u; nz = noise * (1 - u)
        else:
            tau = 0.0; L = Lt; nz = 0.0
        E, dEL = energy(P, L, tau, G, W, g)
        for i in range(n):
            for c in range(3):
                V[i, c] = mom * V[i, c] - lr * G[i, c]
                st = V[i, c]
                cap = 0.01
                if st > cap: st = cap
                elif st < -cap: st = -cap
                P[i, c] += st
                if nz > 0:
                    P[i, c] += np.random.normal() * nz
        if step >= nA + nB:
            if E < Emin:
                Emin = E
    return P, Emin


def center(X):
    from .geom import box
    L, cx, cy = box(X)
    Y = X.copy(); Y[:, 0] -= cx; Y[:, 1] -= cy
    return Y, L
