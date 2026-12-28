"""Smoke tests for mech/layer_surgery and mech/delete_hop on small exact grids (run with pytest)."""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import layer_surgery as ls
from mech import delete_hop as dh
from pack.compact import side, _axes_full


def grid(k, t=0.0):
    c = np.arange(k) + 0.5
    X = np.array([[x, y, t] for y in c for x in c])
    return X


def overlap_free(X):
    i, j = np.triu_indices(len(X), 1)
    near = np.hypot(X[i, 0] - X[j, 0], X[i, 1] - X[j, 1]) < 1.5
    return _axes_full(X, np.stack([i[near], j[near]], 1))[0].min() >= -1e-9


def test_chains_on_grid_are_rows():
    X = grid(6)
    ch = ls.chains(X)
    assert len(ch) == 6 and all(len(c) == 6 for c in ch)
    for c in ch:
        assert np.ptp(X[c, 1]) < 1e-9          # a chain on an upright grid is one row


def test_close_removes_a_row_and_drops_by_one():
    X = grid(6)
    ch = [c for c in ls.chains(X) if abs(X[c[0], 1] - 2.5) < 1e-9][0]
    Y, d = ls.close(X, ch)
    assert len(Y) == 30 and abs(d - 1.0) < 1e-6
    assert overlap_free(Y) and abs(ls.extent(Y)[1] - 5.0) < 1e-6


def test_tilted_band_chain_follows_the_tilt():
    t = math.radians(20)
    R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    P = np.array([[i, j] for i in range(8) for j in range(4)], float) @ R.T
    X = ls.normalise(np.c_[P, np.full(len(P), t)])
    # the step a chain takes from a band square is one lattice row step along the tilt
    nxt = X[:, :2] + ls.row_dir(X[:, 2])
    hit = np.hypot(*(nxt[:, None, :] - X[None, :, :2]).transpose(2, 0, 1)).min(1)
    assert (hit < 1e-9).sum() == 7 * 4      # every square but the last of each row lands on its neighbour


def test_delete_hop_screen_returns_feasible_n_minus_one():
    X = grid(5)
    rng = np.random.default_rng(0)
    res = dh.screen(X, 6, 1.0, rng, 1e18)
    assert res and all(len(Z) == 24 for _, _, Z in res)
    assert overlap_free(res[0][2]) and res[0][0] <= 5.0 + 1e-9
