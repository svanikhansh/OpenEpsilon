"""quick test of mech.band_anneal: seed holds n squares overlap-free, the anneal returns a near-feasible packing"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np


def test_band_anneal_small():
    from mech import band_anneal as B
    from pack.geom import box, min_sep
    n = 60
    rng = np.random.default_rng(0)
    sd = B.band_seed(n, 8.6, rng, (0.1, 0.785), iters=300)
    assert sd is not None
    S, X, p = sd
    assert len(X) == n and min_sep(X)[0] > -1e-9 and box(X)[0] <= S + 1e-9
    P, L, E = B.relax_seed(X, S, rng, 4000, Lmin=S - 1.0)
    Y = B.scale_to_margin(P, 0.0)
    assert len(Y) == n and min_sep(Y)[0] >= -1e-12
    assert box(Y)[0] < S + 0.2


def test_pairs_complete():
    from mech.band_anneal import build_pairs
    rng = np.random.default_rng(1)
    P = rng.uniform(-4, 4, (200, 3))
    pr = build_pairs(P, 8.0, 1.7)
    got = {(int(a), int(b)) for a, b in pr}
    want = {(i, j) for i in range(200) for j in range(i + 1, 200) if np.hypot(*(P[j, :2] - P[i, :2])) < 1.7}
    assert got == want


if __name__ == '__main__':
    test_band_anneal_small(); test_pairs_complete(); print('ok')
