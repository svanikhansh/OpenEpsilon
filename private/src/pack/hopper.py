"""Own cluster-move hopper. Idea credit: R. Wade's force-guided "Hopper" (Kaggle dataset
rosswade/growing-packings-code-and-data, CC BY 4.0), described there in prose: pick a small cluster
where contact forces concentrate, perturb it, relax locally, compact globally, keep if the side
shrinks. This is an independent implementation on our geometry (pack/geom), our LP duals
(pack/tighten.contact_loads) and our SLP compaction (pack/tighten.tighten); no code was copied.
"""
import math, time
import numpy as np
from scipy.optimize import minimize
from .geom import energy_grad, box, min_sep
from .tighten import tighten, contact_loads, scale_to_margin


def local_relax(Q, sub, free, L, cx, cy, maxiter=300):
    """L-BFGS-B on the overlap penalty of Q[sub]; rows with free=False are frozen by bounds."""
    Y = Q[sub].copy()
    m = len(sub)
    lo = Y.ravel().copy(); hi = Y.ravel().copy()
    fb = np.repeat(free, 3)
    bounds = [(None, None) if fb[k] else (lo[k], hi[k]) for k in range(3 * m)]

    def f(v):
        E, G = energy_grad(v.reshape(m, 3), L, cx, cy, 1.0)
        G = G.ravel(); G[~fb] = 0.0
        return E, G
    r = minimize(f, Y.ravel(), jac=True, method='L-BFGS-B', bounds=bounds,
                 options={'maxiter': maxiter, 'gtol': 1e-14, 'ftol': 1e-30})
    return r.x.reshape(m, 3), float(r.fun)


class Hopper:
    def __init__(self, X, seed=0):
        self.rng = np.random.default_rng(seed)
        self.stats = dict(trials=0, fit=0, wins=0)
        self.reset(X)

    def reset(self, X):
        self.X = X.copy()
        self.L, self.cx, self.cy = box(self.X)
        w = contact_loads(self.X)
        self.w = np.ones(len(X)) if w is None or w.sum() <= 0 else w + 1e-3 * w.max()
        t = np.mod(self.X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
        self.palette = np.concatenate([[0.0], np.unique(np.round(t[np.abs(t) > 0.02], 3))[:8]])

    def trial(self, compact_iter=40):
        rng, X = self.rng, self.X
        self.stats['trials'] += 1
        i0 = rng.choice(len(X), p=self.w / self.w.sum())
        c0 = X[i0, :2] + rng.normal(0, 0.4, 2)
        rho = rng.uniform(1.0, 2.3)
        d = np.hypot(X[:, 0] - c0[0], X[:, 1] - c0[1])
        cluster = np.where(d < rho)[0]
        if len(cluster) == 0 or len(cluster) > 9:
            return False
        sub = np.where(d < rho + 3.5)[0]
        free = d[sub] < rho + 1.5
        Q = X.copy()
        for i in cluster:
            Q[i, :2] += rng.normal(0, 0.12 if rng.random() < 0.5 else 0.3, 2)
            u = rng.random()
            if u < 0.35:
                pass
            elif u < 0.6:
                Q[i, 2] = rng.choice(self.palette)
            elif u < 0.8:
                Q[i, 2] += rng.normal(0, 0.05)
            else:
                Q[i, 2] = rng.uniform(-0.78, 0.78)
        R, E = local_relax(Q, sub, free, self.L + 1e-9, self.cx, self.cy)
        if E > 1e-16:
            return False
        Q[sub] = R
        if np.abs(Q[sub] - X[sub]).max() < 1e-3:
            return False
        self.stats['fit'] += 1
        Q = scale_to_margin(Q, 0.0)
        Z, Lz = tighten(Q, max_iter=compact_iter)
        if Lz < self.L - 1e-9:
            self.stats['wins'] += 1
            self.reset(Z)
            return True
        return False

    def run(self, seconds, log=None):
        t = time.time()
        while time.time() - t < seconds:
            if self.trial() and log:
                log(self.L)
        return self.X, self.L
