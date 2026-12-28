"""soft_modes: collective "soft-mode" kicks of a jammed packing (our idea for this competition).

Why. Record packings beat the next-best public ones by 1e-3..1e-2 in side on hundreds of sizes, and their tilted
arms bend smoothly (3-5 degree angle spread). Local searches (delete-one hoppers on <= 18 squares, ALM polish,
first-order LP compaction) cannot produce such coordinated moves. In jammed-matter physics the directions along
which a whole packing can move while barely loading its contacts are the low-stiffness ("soft") modes of the
contact network; activation along them is how glasses rearrange (cf. the activation-relaxation technique). No
public notebook we have read moves along these modes.

What. From the first-order contact LP of the packing (mech/hopper_fast.Model: one row per near pair and per wall
contact, in centre x, y and angle variables), take the ACTIVE rows (slack < tol), J = their gradients, weighted by
1 + the LP's dual load (contacts that carry the side are stiffer), and the stiffness H = J^T W J + eps I. Its lowest
eigenvectors are the soft modes. A kick moves every square along one mode, scaled so the largest centre
displacement is `amp`; the kicked (slightly overlapping) packing is then re-jammed elsewhere (GPU soft dynamics or
CPU repair + compact_rot) and kept if the side shrank.

  modes(X, k)                           (k, n, 3) unit-max soft modes, lowest stiffness first
  kicks(X, k, amps, rng)                kicked starts [X + s * a * mode] for the k modes, both signs
"""
import math
import numpy as np


def modes(X, k=10, r=0.02, rt=0.01, tol=2e-3):
    from mech.hopper_fast import Model
    from scipy.linalg import eigh
    X = np.asarray(X, float)
    M = Model(X, r=r, rt=rt)
    n = len(X)
    if not M.ok:
        return np.zeros((0, n, 3))
    act = np.where(M.b < tol)[0]
    if len(act) == 0:
        return np.zeros((0, n, 3))
    J = M.A[act][:, :3 * n].tocsr()
    w = 1.0 + M.y[act] / (M.y[act].max() + 1e-12)
    H = (J.T @ J.multiply(w[:, None])).toarray() if hasattr(J, 'multiply') else None
    H = 0.5 * (H + H.T) + 1e-6 * np.eye(3 * n)
    vals, vecs = eigh(H, subset_by_index=[0, min(3 * n - 1, k - 1)])
    out = []
    for i in range(vecs.shape[1]):
        v = vecs[:, i]
        D = np.stack([v[:n], v[n:2 * n], v[2 * n:3 * n]], 1)
        s = np.abs(D[:, :2]).max()
        if s > 0:
            out.append(D / s)
    return np.array(out)


def kicks(X, k=8, amps=(0.03, 0.08), rng=None, mode_list=None):
    X = np.asarray(X, float)
    Ms = modes(X, k) if mode_list is None else mode_list
    starts, tags = [], []
    for i, D in enumerate(Ms):
        for a in amps:
            for s in (1, -1):
                Y = X + s * a * D
                starts.append(Y); tags.append(f'mode{i}:{s * a:+.2f}')
    return starts, tags
