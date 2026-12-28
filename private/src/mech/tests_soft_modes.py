import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import soft_modes as sm


def test_modes_shape_and_scale():
    X = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(4) for j in range(4)])
    D = sm.modes(X, 5)
    assert D.shape[1:] == (16, 3) and len(D) >= 1
    assert np.allclose(np.abs(D[:, :, :2]).max(axis=(1, 2)), 1.0)
    assert np.isfinite(D).all()


def test_kicks_count():
    X = np.array([(i + 0.5, j + 0.5, 0.0) for i in range(3) for j in range(3)])
    S, tags = sm.kicks(X, k=3, amps=(0.01, 0.02))
    assert len(S) == len(tags) == 2 * 2 * len(sm.modes(X, 3))
