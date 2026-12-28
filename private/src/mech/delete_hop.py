"""delete_hop: delete-one screen from a packing of n+1, then a wide hopper (our own code).

What it does, for a target size n and a donor packing D of n+1 squares:
  1. Screen: rank D's squares by contact load (the duals of our first-order min-side LP, hopper_fast.Model):
     about half the candidates are the most loaded TILTED squares, a quarter the most loaded upright ones and a
     quarter random. Each candidate is deleted and the remaining n squares get a short compact_rot.
  2. Hop: our FastHopper runs from the best few screened packings with WIDER moves than hopper_fast
     (clusters of up to 18 squares, larger kicks) and a ROOM move: with probability p_room the squares beyond a
     random cut line are shifted by U(0.03, 0.28) along one axis, the cluster at the cut is re-placed in the gap
     and relaxed, and the whole packing is compacted from there (no local predictor, the box changed).
  The best result is returned; integrate / store re-verify it.

Credit (ideas only, from prose; no code copied): the delete-one screen followed by hopping from the best deletion,
and the wide-move / room-insertion hopper variant, as described in public notes on R. Wade's hopper (Kaggle dataset
rosswade/growing-packings-code-and-data, CC BY 4.0) and in goodpjw's run notes, where they produced the records at
654, 904 and 992. The LP-dual load ranking, the candidate mix and the room move geometry are our own.
"""
import time, math
import numpy as np
import pandas as pd

from mech.hopper_fast import FastHopper, Model, moved_ok, global_value
from pack.compact import compact_rot, side
from pack.hopper import local_relax
from pack.tighten import finalize


def load(path):
    return pd.read_csv(path, dtype=str)[['x', 'y', 'angle']].astype(float).values


def candidates(D, k, rng):
    """indices of up to k squares of D to try deleting"""
    M = Model(D)
    w = M.w if M.ok else np.ones(len(D))
    t = np.abs(np.mod(D[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4) > 1e-3
    tilted = np.where(t)[0][np.argsort(-w[t])]
    upright = np.where(~t)[0][np.argsort(-w[~t])]
    out = list(tilted[:k // 2]) + list(upright[:k // 4])
    rest = np.setdiff1d(np.arange(len(D)), out)
    out += list(rng.choice(rest, min(len(rest), k - len(out)), replace=False))
    return out[:k]


def screen(D, k, secs_each, rng, deadline):
    res = []
    for i in candidates(D, k, rng):
        if time.time() > deadline:
            break
        Y = np.delete(D, i, axis=0)
        Z, _ = compact_rot(Y, iters=80, time_limit=secs_each)
        try:
            Zf, L = finalize(Z)
        except Exception:
            continue
        res.append((L, int(i), Zf))
    res.sort(key=lambda r: r[0])
    return res


class WideHopper(FastHopper):
    """FastHopper with clusters up to 18 squares, larger kicks and a room move."""

    def __init__(self, X, seed=0, p_room=0.12, **kw):
        super().__init__(X, seed=seed, **kw)
        self.p_room = p_room
        self.stats.update(room=0, room_wins=0)

    def propose(self):
        rng, X, M = self.rng, self.X, self.M
        i0 = rng.choice(len(X), p=M.w / M.w.sum())
        c0 = X[i0, :2] + rng.normal(0, 0.4, 2)
        rho = rng.uniform(1.0, 3.0)
        d = np.hypot(X[:, 0] - c0[0], X[:, 1] - c0[1])
        cluster = np.where(d < rho)[0]
        if len(cluster) == 0 or len(cluster) > 18:
            return None
        sub = np.where(d < rho + 3.9)[0]
        free = d[sub] < rho + 1.5
        Q = X.copy()
        for i in cluster:
            Q[i, :2] += rng.normal(0, 0.4, 2)
            u = rng.random()
            if u < 0.25:
                Q[i, 2] = rng.choice(M.palette)
            elif u < 0.45:
                Q[i, 2] += rng.normal(0, 0.05)
            elif u < 0.65:
                Q[i, 2] = rng.uniform(-0.78, 0.78)
        return Q, sub, free

    def room_trial(self, deadline):
        rng, X, L = self.rng, self.X, self.L
        st = self.stats; st['room'] += 1
        ax = int(rng.integers(2)); cut = rng.uniform(1.0, L - 1.0); room = rng.uniform(0.03, 0.28)
        Q = X.copy()
        Q[Q[:, ax] > cut, ax] += room
        Lr = L + room
        c0 = np.array([L / 2, L / 2]); c0[ax] = cut + room / 2; c0[1 - ax] = rng.uniform(1.0, L - 1.0)
        d = np.hypot(Q[:, 0] - c0[0], Q[:, 1] - c0[1])
        cluster = np.where(d < rng.uniform(1.0, 2.5))[0]
        if len(cluster) == 0 or len(cluster) > 18:
            return False
        for i in cluster:
            Q[i, ax] = c0[ax] + rng.normal(0, 0.15)
            if rng.random() < 0.4:
                Q[i, 2] = rng.choice(self.M.palette)
        sub = np.where(d < 5.0)[0]; free = d[sub] < 3.0
        mid = Q[:, :2].min(0) + Lr / 2
        R, E = local_relax(Q, sub, free, Lr, mid[0], mid[1])
        if E > 1e-15:
            return False
        Q[sub] = R
        moved = sub[np.abs(Q[sub] - X[sub]).max(1) > 1e-9]
        if len(moved) == 0 or not moved_ok(Q, moved, Lr + 1e-9):   # X is normalised to [0, L]: box is [0, Lr]
            return False
        secs = min(self.compact_secs, max(0.0, deadline - time.time()))
        if secs < 2.0:
            return False
        Z, _ = compact_rot(Q, iters=400, time_limit=secs)
        Zf, Lz = finalize(Z)
        if Lz < L - 1e-9:
            st['wins'] += 1; st['room_wins'] += 1
            self.reset(Zf)
            return True
        return False

    def trial(self, deadline):
        if self.rng.random() < self.p_room:
            return self.room_trial(deadline)
        return super().trial(deadline)


def improve(D, seconds, seed, keep=3, k=None):
    """delete-one screen of D (n+1 squares), then wide hopping. Returns (X, L, info) for n squares."""
    import warnings; warnings.filterwarnings('ignore')
    rng = np.random.default_rng(seed)
    t0 = time.time(); n1 = len(D)
    k = k or (60 if n1 <= 400 else 40)
    each = 1.0 if n1 <= 300 else 2.0 if n1 <= 600 else 3.0
    scr = screen(D, k, each, rng, t0 + 0.4 * seconds)
    if not scr:
        return None, math.inf, {}
    best_L, best_X = scr[0][0], scr[0][2]
    starts = scr[:keep]
    per = max(5.0, (seconds - (time.time() - t0)) / max(1, len(starts)))
    hop = {}
    for j, (L0, i, Z) in enumerate(starts):
        H = WideHopper(Z, seed=seed * 7 + j, compact_secs=min(30.0, max(5.0, 0.15 * per)))
        if not H.M.ok:
            continue
        Xh, Lh = H.run(min(per, max(0.0, seconds - (time.time() - t0))))
        hop[i] = (L0, Lh, dict(H.stats))
        if Lh < best_L:
            best_L, best_X = Lh, Xh.copy()
    return best_X, best_L, dict(screened=len(scr), best_delete=scr[0][1], screen_L=scr[0][0], hops=hop)


def run(n, seconds, seed, own_dir):
    """mechanism interface: donor = our own packing of n+1"""
    if n >= 1000:
        return []
    X, L, info = improve(load(f'{own_dir}/n{n + 1:04d}.csv'), seconds, seed)
    run.last = info
    return [(n, X)] if X is not None else []
