"""Tests for mech/notebook_study (insertion + local elastic quench). Run: python3 -m pytest -q private/src/mech/tests_notebook_study.py"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import notebook_study as M
from pack.geom import min_sep, box


def _grid_minus_one(k, hole):
    X = [(i + 0.5, j + 0.5, 0.0) for i in range(k) for j in range(k) if (i, j) != hole]
    return np.array(X, float)


def test_voids_find_the_hole():
    X = _grid_minus_one(4, (2, 1))
    V = M.voids(X, 4.0)
    c, x, y = V[0]
    assert abs(c - 0.5) < 0.07 and abs(x - 2.5) < 0.07 and abs(y - 1.5) < 0.07


def test_insert_fills_the_hole_feasibly():
    X = _grid_minus_one(3, (1, 1))
    r = M.insert_trial(X, 3.0, 1, 3.0, np.random.default_rng(0), open_box=False)
    assert r is not None
    Y, L, E = r
    assert len(Y) == 9 and min_sep(Y)[0] >= 0.0 and L < 3.0 + 1e-6


def test_run_interface(tmp_path):
    import pandas as pd, json
    for n, X in ((8, _grid_minus_one(3, (1, 1))), (9, _grid_minus_one(4, (9, 9))[:9])):
        pd.DataFrame({'x': X[:, 0], 'y': X[:, 1], 'angle': X[:, 2]}).to_csv(tmp_path / f'n{n:04d}.csv', index=False)
        json.dump({'L': '3.0' if n == 8 else '4.0'}, open(tmp_path / f'n{n:04d}.json', 'w'))
    out = M.run(9, 3.0, 0, str(tmp_path))
    assert out and all(m == 9 and len(X) == 9 for m, X in out)
    assert min(box(X)[0] for _, X in out) < 3.0 + 1e-6
