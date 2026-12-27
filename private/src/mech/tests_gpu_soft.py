"""Checks for mech/gpu_soft.py (numpy backend): energy equals pack/soft.energy, gradients match finite
differences, batched replicas are independent. Run: python3 private/src/mech/tests_gpu_soft.py"""
import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mech import gpu_soft as gs
from pack import soft


def _rand_state(rng, n, R, L, spread=0.9):
    P = np.empty((R, n, 3))
    P[:, :, :2] = (rng.random((R, n, 2)) - 0.5) * (L - 1.0) * spread
    P[:, :, 2] = rng.random((R, n)) * math.pi
    return P


def check(n=12, R=3, seed=1):
    rng = np.random.default_rng(seed)
    B = gs._NumpyB(seed)
    worst_e = worst_g = worst_l = 0.0
    for tau in (1.0, 0.7, 0.3, 0.05, 0.0):
        L = math.sqrt(1.6 * n)
        P = _rand_state(rng, n, R, L)
        Ls = np.full(R, L) * (1 + 0.05 * rng.random(R))
        Pf = P.reshape(-1, 3)
        I, J = gs.neighbour_pairs(B, Pf, R, n, gs.SQRT2 + 0.5)
        E, G, dEL = gs.energy(B, Pf, Ls, I, J, tau, R, n)
        for r in range(R):
            Gr = np.zeros((n, 3)); V = np.zeros((8, 2)); g = np.zeros(6)
            Er, dLr = soft.energy(P[r].copy(), Ls[r], tau, Gr, V, g)
            worst_e = max(worst_e, abs(Er - E[r]) / max(1.0, abs(Er)))
            worst_g = max(worst_g, np.abs(Gr - G[r * n:(r + 1) * n]).max())
            worst_l = max(worst_l, abs(dLr - dEL[r]))
        # finite differences on a few coordinates
        h = 1e-6
        fd_err = 0.0
        for _ in range(12):
            q = rng.integers(0, R * n); c = rng.integers(0, 3)
            Pp = Pf.copy(); Pp[q, c] += h
            Pm = Pf.copy(); Pm[q, c] -= h
            Ep = gs.energy(B, Pp, Ls, I, J, tau, R, n)[0].sum()
            Em = gs.energy(B, Pm, Ls, I, J, tau, R, n)[0].sum()
            fd = (Ep - Em) / (2 * h)
            fd_err = max(fd_err, abs(fd - G[q, c]) / max(1.0, abs(fd)))
        print(f'tau {tau:.2f}: |E - soft.E| {worst_e:.2e}  |G - soft.G| {worst_g:.2e}  '
              f'|dEL - soft| {worst_l:.2e}  FD rel err {fd_err:.2e}  pairs {len(I)}')
    return worst_e, worst_g, worst_l


if __name__ == '__main__':
    e, g, l = check()
    assert e < 1e-9 and g < 1e-7 and l < 1e-9, (e, g, l)
    print('ok')
