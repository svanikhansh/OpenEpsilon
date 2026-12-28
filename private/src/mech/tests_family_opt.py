"""quick tests for mech/family_opt (own code): exact counts are overlap-free, decode is consistent, run() works"""
import os, sys, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from mech import family_opt as F
from pack.compact import true_min_slack, side


def test_counts_are_overlap_free():
    rng = np.random.default_rng(0)
    for K in (1, 2):
        for _ in range(30):
            S = rng.uniform(12.3, 12.99)
            x = F.init_vec(S, rng.uniform(0.05, 0.7), list(rng.choice([0.0, math.pi / 4, -math.pi / 4, 1.1], K)), rng)
            assert len(x) == F.dim(K)
            c, X = F.count(S, x, K, want=True)
            assert c == F.count(S, x, K) == len(X)
            assert c > 0
            assert side(X) <= S + 1e-9
            assert true_min_slack(X) >= -1e-9


def test_two_lattices_overlap_free():
    rng = np.random.default_rng(1)
    for _ in range(30):
        S = rng.uniform(12.3, 12.99)
        x = F.init_vec2(S, rng.uniform(0.05, 0.7), rng.uniform(0.05, 0.7), rng)
        assert len(x) == F.D2
        c, X = F.count2(S, x, want=True)
        assert c == F.count2(S, x) == len(X) > 0
        assert side(X) <= S + 1e-9 and true_min_slack(X) >= -1e-9


def test_full_box_small_angle_beats_grid():
    S = 24.967
    t = F.ks_angle(S, 25)
    p = np.array([t + 0.003, 0.5, 0, 0, 0, 0, 0.5, -0.5, 0.0, 0.0, 100.0, 0, 0, 0, 0])
    assert F.count(S, p, 1) > 576


def test_run_returns_candidates():
    import tempfile, json
    d = tempfile.mkdtemp()
    json.dump({'L': '10.0'}, open(f'{d}/n0090.json', 'w'))
    out = F.run(90, 6, 1, d)
    for m, X in out:
        assert m == 90 and X.shape == (90, 3)
        assert true_min_slack(X) >= -1e-9


if __name__ == '__main__':
    t = time.time()
    test_counts_are_overlap_free(); test_two_lattices_overlap_free(); test_full_box_small_angle_beats_grid(); test_run_returns_candidates()
    print('ok', round(time.time() - t, 1), 's')
