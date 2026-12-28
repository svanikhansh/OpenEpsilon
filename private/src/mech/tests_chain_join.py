import sys, os, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import chain_join as cj
from pack.compact import _axes_full


def grid(k):
    return np.array([(i + 0.5, j + 0.5, 0.0) for i in range(k) for j in range(k)])


def five():
    """5 squares in side 2 + 1/sqrt2 (classic: 4 corners + a 45-degree centre)"""
    L = 2 + 1 / math.sqrt(2)
    return np.array([(0.5, 0.5, 0), (L - 0.5, 0.5, 0), (0.5, L - 0.5, 0), (L - 0.5, L - 0.5, 0), (L / 2, L / 2, math.pi / 4)])


def test_empty_corner_of_grid_is_zero():
    assert cj.empty_corner(grid(3), 3.0) == 0.0


def test_empty_corner_with_a_missing_square():
    X = grid(3)[:-1]                    # drop (2.5, 2.5)
    assert abs(cj.empty_corner(X, 3.0) - 1.0) < 1e-12


def test_chain_counts_and_no_overlap():
    lib = {5: five(), 4: grid(2)}
    X = cj.build(lib, 5 + 5 + 2 * 2 * 2, 5, 5, 0.0, True)
    assert len(X) == 18
    from scipy.spatial import cKDTree
    pairs = np.array(sorted(cKDTree(X[:, :2]).query_pairs(1.5)))
    s0 = _axes_full(X, pairs)[0]
    assert s0.min() > -1e-9
    assert abs(cj.side_of(X) - 2 * (2 + 1 / math.sqrt(2))) < 1e-9
