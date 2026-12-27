"""gpu_soft: batched soft-to-rigid multistart (shape continuation) for GPUs (Kaggle T4 x2), numpy fallback.

What it does
    Simulates R independent replicas of the n-square system at once (flattened into one array of R*n
    poses), with the same energy model and dynamics as our pack/soft.py:
      piece = core square of side 1 - tau Minkowski-summed with a disk of radius tau/2,
      E = sum_pairs (tau - sd_ij)_+^2 + sum_core_vertices (wall violation)_+^2,  box [-L/2, L/2]^2,
      sd = SAT penetration (negative) when the cores overlap, Euclidean core distance when apart;
      momentum gradient descent with capped steps, decaying Gaussian noise, and a box side L with its
      own momentum driven by the pressure mu against dE/dL.
    Gradients are analytic (no autograd), written once against a tiny array backend so the SAME code
    runs on numpy (CPU, float64) and on torch (CUDA, float32 by default). Pairs come from a per-replica
    Verlet neighbour list (cutoff sqrt2 + skin, rebuilt on displacement), so cost per step is O(R*n).
    Wave modes (alternating):
      'cold'  random start, tau 1 -> 0 (compress / path / settle, Nakajima's schedule shape);
      'warm'  start at our own packing n (private/own), re-soften tau 0 -> tau_max at fixed L,
              then harden under pressure with decaying noise (batched version of our pack/resoft.py);
      'drop'  start at our own packing n+1 with one random square removed, then like 'warm'.
    After the soft schedule a batched rigid shrink-the-box loop runs (fixed L per replica, try
    L - step, accept if the penalty clears, else revert and halve the step).
    The best replicas (by side) go to the CPU: pack.relax.relax (L-BFGS, float64) -> pack.relax.repair
    -> pack.compact.compact_rot, and are returned as candidates.
    Replicas are split over torch.cuda.device_count() devices, one Python thread per device (torch
    kernels release the GIL, so both T4s run concurrently).

Credit
    Shape continuation / hardening energy and schedule: H. Nakajima 2026 (arXiv 2610.14463), via our own
    numba implementation pack/soft.py; re-softening warm start: our pack/resoft.py. Batched GPU
    multistart is the generic "many replicas per device" idea (public notebooks run soft/penalty
    searches on GPU; see private/research/public_methods.md rows 6 and 17); no public code was used.

Expected use
    n roughly 10..200. Cold waves can find classical optima at n <= ~40; for larger n the warm/drop
    waves (perturb-and-reharden our own packing) are the useful part.

Cost per call
    Respects `seconds`: ~65% GPU waves, rest CPU polish. On a T4 one wave of 1024 replicas at n = 100
    with the default schedule (~14k steps) is expected to take on the order of a minute (python launch
    overhead dominates at small n). On the numpy fallback use small n (<= 40) and R = 4..16.

Interface
    run(n, seconds, seed, own_dir) -> list[(m, X)] with X (m, 3) float64 (x, y, angle radians).
    Candidates are not finalized: the integrator runs pack.tighten.finalize + verify.
"""
import math
import os
import sys
import time
import threading

import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

SQRT2 = math.sqrt(2.0)
HALF_PI = 0.5 * math.pi


# ----------------------------------------------------------------------------------------- backends
class _NumpyB:
    kind = 'numpy'

    def __init__(self, seed, dtype=np.float64):
        self.dt = dtype
        self.rng = np.random.default_rng(seed)
        self.xp = np

    def asarray(self, a):
        return np.asarray(a, dtype=self.dt)

    def zeros(self, shape):
        return np.zeros(shape, dtype=self.dt)

    def arange(self, n):
        return np.arange(n, dtype=np.int64)

    def rand(self, shape):
        return self.rng.random(shape).astype(self.dt, copy=False)

    def randn(self, shape):
        return self.rng.standard_normal(shape).astype(self.dt, copy=False)

    def stack(self, xs, ax):
        return np.stack(xs, axis=ax)

    def cat(self, xs, ax=0):
        return np.concatenate(xs, axis=ax)

    def argmax(self, a, ax):
        return np.argmax(a, axis=ax)

    def argmin(self, a, ax):
        return np.argmin(a, axis=ax)

    def clip(self, a, lo, hi):
        return np.clip(a, lo, hi)

    def relu(self, a):
        return np.maximum(a, 0.0)

    def nonzero(self, m):
        return np.nonzero(m)

    def scatter_rows(self, N, idx, vals):
        out = np.empty((N, vals.shape[1]), dtype=self.dt)
        for c in range(vals.shape[1]):
            out[:, c] = np.bincount(idx, vals[:, c], minlength=N)
        return out

    def scatter1(self, N, idx, vals):
        return np.bincount(idx, vals, minlength=N).astype(self.dt, copy=False)

    def tonp(self, a):
        return np.asarray(a, dtype=np.float64)

    def item(self, a):
        return float(a)

    def copy(self, a):
        return a.copy()

    def long(self, a):
        return np.asarray(a, dtype=np.int64)


class _TorchB:
    kind = 'torch'

    def __init__(self, seed, device, dtype=None):
        import torch
        self.t = torch
        self.xp = torch
        self.dev = torch.device(device)
        if dtype is None:
            dtype = torch.float32 if self.dev.type == 'cuda' else torch.float64
        self.dt = dtype
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(int(seed))

    def asarray(self, a):
        return self.t.as_tensor(np.asarray(a), dtype=self.dt, device=self.dev)

    def zeros(self, shape):
        return self.t.zeros(shape, dtype=self.dt, device=self.dev)

    def arange(self, n):
        return self.t.arange(n, dtype=self.t.long, device=self.dev)

    def rand(self, shape):
        return self.t.rand(shape, generator=self.gen, dtype=self.dt, device=self.dev)

    def randn(self, shape):
        return self.t.randn(shape, generator=self.gen, dtype=self.dt, device=self.dev)

    def stack(self, xs, ax):
        return self.t.stack(xs, dim=ax)

    def cat(self, xs, ax=0):
        return self.t.cat(xs, dim=ax)

    def argmax(self, a, ax):
        return self.t.argmax(a, dim=ax)

    def argmin(self, a, ax):
        return self.t.argmin(a, dim=ax)

    def clip(self, a, lo, hi):
        return self.t.clamp(a, lo, hi)

    def relu(self, a):
        return self.t.clamp(a, min=0.0)

    def nonzero(self, m):
        return self.t.nonzero(m, as_tuple=True)

    def scatter_rows(self, N, idx, vals):
        out = self.t.zeros((N, vals.shape[1]), dtype=self.dt, device=self.dev)
        out.index_add_(0, idx, vals)
        return out

    def scatter1(self, N, idx, vals):
        out = self.t.zeros(N, dtype=self.dt, device=self.dev)
        out.index_add_(0, idx, vals)
        return out

    def tonp(self, a):
        return a.detach().to('cpu', self.t.float64).numpy()

    def item(self, a):
        return float(a)

    def copy(self, a):
        return a.clone()

    def long(self, a):
        return self.t.as_tensor(np.asarray(a), dtype=self.t.long, device=self.dev)


def _where(B, c, a, b):
    return B.xp.where(c, a, b)


# ------------------------------------------------------------------------------------------ physics
def neighbour_pairs(B, P, R, n, cut, chunk_pairs=2.0e7):
    """All (I, J) flat indices with centre distance < cut, per replica (replicas stored contiguously)."""
    iu, ju = np.triu_indices(n, 1)
    if len(iu) == 0:
        e = B.long(np.zeros(0, np.int64))
        return e, e
    iu_b = B.long(iu); ju_b = B.long(ju)
    P3 = P.reshape(R, n, 3)
    step = max(1, int(chunk_pairs // max(1, len(iu))))
    Is, Js = [], []
    c2 = cut * cut
    for r0 in range(0, R, step):
        Pc = P3[r0:r0 + step]
        dx = Pc[:, iu_b, 0] - Pc[:, ju_b, 0]
        dy = Pc[:, iu_b, 1] - Pc[:, ju_b, 1]
        rr, pp = B.nonzero(dx * dx + dy * dy < c2)
        base = (rr + r0) * n
        Is.append(base + iu_b[pp]); Js.append(base + ju_b[pp])
    return B.cat(Is), B.cat(Js)


def _core_verts(B, x, y, t, h):
    c = B.xp.cos(t) * h; d = B.xp.sin(t) * h
    vx = B.stack([x + c - d, x - c - d, x - c + d, x + c + d], 1)
    vy = B.stack([y + d + c, y - d + c, y - d - c, y + d - c], 1)
    return B.stack([vx, vy], 2)  # (m, 4, 2)


def _pt_seg_all(B, Pt, A):
    """Pt (m,4,2) points, A (m,4,2) polygon (edges A[e] -> A[e+1]). Returns d (m,16), q (m,16,2)."""
    xp = B.xp
    Bv = B.cat([A[:, 1:], A[:, :1]], 1)
    e = (Bv - A)[:, None, :, :]                      # (m,1,4,2)
    w = Pt[:, :, None, :] - A[:, None, :, :]         # (m,4,4,2)
    L2 = (e * e).sum(-1)
    L2 = _where(B, L2 > 1e-30, L2, L2 * 0 + 1e-30)
    u = B.clip((w * e).sum(-1) / L2, 0.0, 1.0)
    q = A[:, None, :, :] + u[..., None] * e
    diff = Pt[:, :, None, :] - q
    d = xp.sqrt((diff * diff).sum(-1) + 1e-300)
    m = Pt.shape[0]
    return d.reshape(m, 16), q.reshape(m, 16, 2)


def energy(B, P, L, I, J, tau, R, n):
    """Batched E per replica (R,), dE/dP (R*n, 3), dE/dL (R,). P flat (R*n, 3), L (R,)."""
    xp = B.xp
    N = R * n
    s = 1.0 - tau
    rr = 0.5 * tau
    G = B.zeros((N, 3))
    Er = B.zeros(R)
    if len(I) > 0:
        xi, yi, ti = P[I, 0], P[I, 1], P[I, 2]
        xj, yj, tj = P[J, 0], P[J, 1], P[J, 2]
        dx = xj - xi; dy = yj - yi; dt = tj - ti
        cdt = xp.cos(dt); sdt = xp.sin(dt)
        rc = 0.5 * s * (1.0 + xp.abs(cdt) + xp.abs(sdt))
        ci, si, cj, sj = xp.cos(ti), xp.sin(ti), xp.cos(tj), xp.sin(tj)
        Pm = B.stack([ci * dx + si * dy, -si * dx + ci * dy, cj * dx + sj * dy, -sj * dx + cj * dy], 1)
        Vv = xp.abs(Pm) - rc[:, None]
        k = B.argmax(Vv, 1)
        ar = B.arange(len(I))
        best = Vv[ar, k]
        pk = Pm[ar, k]
        # ---- case A: cores overlap (SAT) -> sd = best
        ia, = B.nonzero(best < 0.0)  # empty when s == 0 (point cores: best = max |p| >= 0)
        if len(ia) > 0:
            kA = k[ia]; o = kA // 2; kk = kA % 2
            co = _where(B, o == 0, ci[ia], cj[ia]); so = _where(B, o == 0, si[ia], sj[ia])
            ax = _where(B, kk == 0, co, -so); ay = _where(B, kk == 0, so, co)
            dax = _where(B, kk == 0, -so, -co); day = _where(B, kk == 0, co, -so)
            bs = _where(B, pk[ia] >= 0, 1.0 + 0 * ax, -1.0 + 0 * ax)
            dxa, dya = dx[ia], dy[ia]
            cd, sd_ = cdt[ia], sdt[ia]
            sgc = _where(B, cd >= 0, 1.0 + 0 * cd, -1.0 + 0 * cd)
            sgs = _where(B, sd_ >= 0, 1.0 + 0 * sd_, -1.0 + 0 * sd_)
            drd = 0.5 * s * (-sgc * sd_ + sgs * cd)
            dproj = bs * (dax * dxa + day * dya)
            zero = 0 * dproj
            gti = drd + _where(B, o == 0, dproj, zero)
            gtj = -drd + _where(B, o == 1, dproj, zero)
            v = tau - best[ia]
            f = -2.0 * v
            gI = B.stack([-f * bs * ax, -f * bs * ay, f * gti], 1)
            gJ = B.stack([f * bs * ax, f * bs * ay, f * gtj], 1)
            G = G + B.scatter_rows(N, I[ia], gI) + B.scatter_rows(N, J[ia], gJ)
            Er = Er + B.scatter1(R, I[ia] // n, v * v)
        # ---- case B: cores apart but closer than tau (Euclidean core distance)
        if tau > 0:
            if s > 1e-12:
                ib, = B.nonzero((best >= 0.0) & (best < tau))
            else:
                ib = ar  # point cores: every listed pair
            if len(ib) > 0:
                Ib, Jb = I[ib], J[ib]
                if s > 1e-12:
                    h = 0.5 * s
                    Vi = _core_verts(B, xi[ib], yi[ib], ti[ib], h)
                    Vj = _core_verts(B, xj[ib], yj[ib], tj[ib], h)
                    d0, q0 = _pt_seg_all(B, Vi, Vj)   # points of i vs edges of j
                    d1, q1 = _pt_seg_all(B, Vj, Vi)
                    D = B.cat([d0, d1], 1)
                    Q = B.cat([q0, q1], 1)
                    Pall = B.cat([Vi[:, :, None, :].expand(-1, 4, 4, 2).reshape(-1, 16, 2) if B.kind == 'torch'
                                  else np.broadcast_to(Vi[:, :, None, :], (len(ib), 4, 4, 2)).reshape(-1, 16, 2),
                                  Vj[:, :, None, :].expand(-1, 4, 4, 2).reshape(-1, 16, 2) if B.kind == 'torch'
                                  else np.broadcast_to(Vj[:, :, None, :], (len(ib), 4, 4, 2)).reshape(-1, 16, 2)], 1)
                    a = B.argmin(D, 1)
                    m_ = B.arange(len(ib))
                    d = D[m_, a]
                    p = Pall[m_, a]; q = Q[m_, a]
                    side0 = a < 16
                else:
                    ddx = dx[ib]; ddy = dy[ib]
                    d = xp.sqrt(ddx * ddx + ddy * ddy + 1e-300)
                    p = B.stack([xj[ib], yj[ib]], 1); q = B.stack([xi[ib], yi[ib]], 1)
                    side0 = ddx < -1e300  # all False: owner of p is j
                keep = (d < tau) & (d > 1e-12)
                ik, = B.nonzero(keep)
                if len(ik) > 0:
                    d = d[ik]; p = p[ik]; q = q[ik]; side0 = side0[ik]; Ib = Ib[ik]; Jb = Jb[ik]
                    ux = (p[:, 0] - q[:, 0]) / d; uy = (p[:, 1] - q[:, 1]) / d
                    ox = _where(B, side0, P[Ib, 0], P[Jb, 0]); oy = _where(B, side0, P[Ib, 1], P[Jb, 1])
                    rx = _where(B, side0, P[Jb, 0], P[Ib, 0]); ry = _where(B, side0, P[Jb, 1], P[Ib, 1])
                    gpt = ux * (-(p[:, 1] - oy)) + uy * (p[:, 0] - ox)
                    gqt = -(ux * (-(q[:, 1] - ry)) + uy * (q[:, 0] - rx))
                    v = tau - d
                    f = -2.0 * v
                    gO = B.stack([f * ux, f * uy, f * gpt], 1)    # owner of p
                    gT = B.stack([-f * ux, -f * uy, f * gqt], 1)  # owner of q
                    own = _where(B, side0, Ib, Jb); oth = _where(B, side0, Jb, Ib)
                    G = G + B.scatter_rows(N, own, gO) + B.scatter_rows(N, oth, gT)
                    Er = Er + B.scatter1(R, Ib // n, v * v)
    # ---- walls: core vertices inside [-H + rr, H - rr]
    H = (0.5 * L)[:, None].expand(R, n).reshape(N) if B.kind == 'torch' else np.repeat(0.5 * L, n)
    h = 0.5 * s
    c = xp.cos(P[:, 2]) * h; d_ = xp.sin(P[:, 2]) * h
    vx = B.stack([c - d_, -c - d_, -c + d_, c + d_], 1)
    vy = B.stack([d_ + c, -d_ + c, -d_ - c, d_ - c], 1)
    Ew = B.zeros(N); dELn = B.zeros(N); gx = B.zeros(N); gy = B.zeros(N); gt = B.zeros(N)
    for axis in (0, 1):
        pv = P[:, axis][:, None] + (vx if axis == 0 else vy)
        dvt = -vy if axis == 0 else vx
        over = B.relu(pv + rr - H[:, None])
        under = B.relu(-H[:, None] + rr - pv)
        Ew = Ew + (over * over + under * under).sum(1)
        g = (2 * over - 2 * under)
        if axis == 0:
            gx = g.sum(1)
        else:
            gy = g.sum(1)
        gt = gt + (g * dvt).sum(1)
        dELn = dELn - (over + under).sum(1)
    G = G + B.stack([gx, gy, gt], 1)
    Er = Er + Ew.reshape(R, n).sum(1)
    dEL = dELn.reshape(R, n).sum(1)
    return Er, G, dEL


def box_sides(B, P, R, n):
    xp = B.xp
    h = 0.5 * (xp.abs(xp.cos(P[:, 2])) + xp.abs(xp.sin(P[:, 2])))
    x0 = (P[:, 0] - h).reshape(R, n); x1 = (P[:, 0] + h).reshape(R, n)
    y0 = (P[:, 1] - h).reshape(R, n); y1 = (P[:, 1] + h).reshape(R, n)
    if B.kind == 'torch':
        X0, X1, Y0, Y1 = x0.min(1).values, x1.max(1).values, y0.min(1).values, y1.max(1).values
        S = B.t.maximum(X1 - X0, Y1 - Y0)
    else:
        X0, X1, Y0, Y1 = x0.min(1), x1.max(1), y0.min(1), y1.max(1)
        S = np.maximum(X1 - X0, Y1 - Y0)
    return S, 0.5 * (X0 + X1), 0.5 * (Y0 + Y1)


# ----------------------------------------------------------------------------------------- the sim
class Sim:
    """R replicas of n squares on one backend."""

    def __init__(self, B, n, R, P0, L0, mu, ns, skin=0.5):
        self.B, self.n, self.R = B, n, R
        self.P = B.asarray(P0).reshape(R * n, 3)
        self.L = B.asarray(L0)
        self.Vel = B.zeros((R * n, 3)); self.vL = B.zeros(R)
        self.mu = B.asarray(mu); self.ns = B.asarray(ns)
        self.ns_rows = B.asarray(np.repeat(np.asarray(ns, float), n))
        self.skin = skin
        self.cut = SQRT2 + skin
        self.rebuild()
        self.steps = 0

    def rebuild(self):
        self.I, self.J = neighbour_pairs(self.B, self.P, self.R, self.n, self.cut)
        self.Pref = self.B.copy(self.P[:, :2])

    def maybe_rebuild(self):
        dmax = self.B.item(self.B.xp.abs(self.P[:, :2] - self.Pref).max())
        if dmax > 0.12:
            self.rebuild()

    def step(self, tau, press, noise, dynamic_L=True, lr=0.04, mom=0.85, cap_x=0.03, cap_t=0.03):
        B = self.B
        E, G, dEL = energy(B, self.P, self.L, self.I, self.J, tau, self.R, self.n)
        self.Vel = mom * self.Vel - lr * G
        stx = B.clip(self.Vel[:, :2], -cap_x, cap_x)
        stt = B.clip(self.Vel[:, 2:], -cap_t, cap_t)
        st = B.cat([stx, stt], 1)
        if noise > 0:
            z = B.randn(self.P.shape) * (noise * self.ns_rows)[:, None]
            z = B.cat([z[:, :2], 1.5 * z[:, 2:]], 1)
            st = st + B.clip(z, -0.03, 0.03)
        self.P = self.P + st
        if dynamic_L:
            self.vL = B.clip(0.85 * self.vL - 0.02 * (press * self.mu + dEL), -0.03, 0.03)
            self.L = self.L + self.vL
        self.steps += 1
        if self.steps % 2 == 0:
            self.maybe_rebuild()
        return E

    def center(self):
        B = self.B
        S, cx, cy = box_sides(B, self.P, self.R, self.n)
        off = B.stack([cx, cy], 1)
        off = off[:, None, :].expand(self.R, self.n, 2).reshape(-1, 2) if B.kind == 'torch' else np.repeat(off, self.n, 0)
        self.P = B.cat([self.P[:, :2] - off, self.P[:, 2:]], 1)
        self.rebuild()
        return S

    def shrink(self, rounds, K, step0=0.02, eps=None, deadline=None):
        """Batched rigid shrink-the-box: per replica try L - step at fixed L, accept iff E < eps."""
        B = self.B
        if eps is None:
            eps = 1e-14 if B.dt in (np.float64,) or str(B.dt).endswith('float64') else 1e-9
        S = self.center()
        # relax at the current side first
        self.L = S * 1.0
        Pb = B.copy(self.P); Lb = B.copy(S) + 0.0
        stp = B.zeros(self.R) + step0
        okb = None
        for rd in range(rounds):
            if deadline is not None and time.time() > deadline:
                break
            Ltry = Lb - stp
            self.L = Ltry
            self.P = B.copy(Pb); self.Vel = B.zeros(self.P.shape)
            self.rebuild()
            for _ in range(K):
                E = self.step(0.0, 0.0, 0.0, dynamic_L=False, lr=0.05, mom=0.8, cap_x=0.01, cap_t=0.01)
            E, _, _ = energy(B, self.P, self.L, self.I, self.J, 0.0, self.R, self.n)
            ok = E < eps
            okf = ok[:, None].expand(self.R, self.n).reshape(-1) if B.kind == 'torch' else np.repeat(ok, self.n)
            Pb = _where(B, okf[:, None], self.P, Pb)
            Lb = _where(B, ok, Ltry, Lb)
            stp = _where(B, ok, stp * 1.3, stp * 0.5)
        self.P = Pb; self.L = Lb
        self.rebuild()
        return Lb

    def poses(self):
        return self.B.tonp(self.P).reshape(self.R, self.n, 3)


# ----------------------------------------------------------------------------------------- helpers
def load_own(own_dir, m):
    path = os.path.join(own_dir, f'n{m:04d}.csv')
    if not os.path.exists(path):
        return None
    a = np.genfromtxt(path, delimiter=',', skip_header=1)
    a = np.atleast_2d(a)
    X = a[np.argsort(a[:, 1]), 2:5].astype(float)
    return X


def own_side(own_dir, m):
    import json
    p = os.path.join(own_dir, f'n{m:04d}.json')
    if os.path.exists(p):
        return float(json.load(open(p))['L'])
    return math.inf


def _side_np(X):
    h = 0.5 * (np.abs(np.cos(X[:, 2])) + np.abs(np.sin(X[:, 2])))
    return max((X[:, 0] + h).max() - (X[:, 0] - h).min(), (X[:, 1] + h).max() - (X[:, 1] - h).min())


def _centred(X):
    h = 0.5 * (np.abs(np.cos(X[:, 2])) + np.abs(np.sin(X[:, 2])))
    Y = X.copy()
    Y[:, 0] -= 0.5 * ((X[:, 0] + h).max() + (X[:, 0] - h).min())
    Y[:, 1] -= 0.5 * ((X[:, 1] + h).max() + (X[:, 1] - h).min())
    return Y


def _wrap(t):
    return t - HALF_PI * np.round(t / HALF_PI)


def make_backends(seed, prefer=None):
    """List of backends, one per CUDA device; numpy (or torch CPU if prefer='torch') otherwise."""
    prefer = prefer or os.environ.get('GPU_SOFT_BACKEND', 'auto')
    if prefer in ('auto', 'torch', 'cuda'):
        try:
            import torch
            nd = torch.cuda.device_count()
            if nd > 0:
                return [_TorchB(seed + 7919 * d, f'cuda:{d}') for d in range(nd)]
            if prefer == 'torch':
                return [_TorchB(seed, 'cpu')]
        except Exception:
            if prefer == 'torch':
                raise
    return [_NumpyB(seed)]


def default_R(B, n):
    if B.kind == 'torch' and B.dev.type == 'cuda':
        R = int(2.0e6 // (8 * n))
        R = min(R, int(3.0e7 // max(1, n * (n - 1) // 2)))
        return int(max(64, min(2048, 2 ** int(math.log2(max(R, 1))))))
    return int(max(4, min(16, 600 // n)))


def init_wave(mode, n, R, rng, own_dir, mu0=0.16):
    """Initial poses (R, n, 3), sides (R,), mu (R,), noise scales (R,), schedule params."""
    ns_choices = np.array([0.04, 0.15, 0.4])
    ns = ns_choices[rng.integers(0, 3, R)]
    mu = mu0 * np.exp(rng.uniform(-0.5, 0.5, R))
    if mode == 'cold':
        L = math.sqrt(3.2 * n)
        P = np.empty((R, n, 3))
        P[:, :, 0] = (rng.random((R, n)) - 0.5) * (L - 1.0)
        P[:, :, 1] = (rng.random((R, n)) - 0.5) * (L - 1.0)
        P[:, :, 2] = rng.random((R, n)) * HALF_PI
        return P, np.full(R, L), mu, ns
    src = load_own(own_dir, n if mode == 'warm' else n + 1)
    if src is None:
        return None
    P = np.empty((R, n, 3)); Ls = np.empty(R)
    for r in range(R):
        X = src
        if mode == 'drop':
            k = rng.integers(0, len(src))
            X = np.delete(src, k, axis=0)
        X = _centred(X)
        X[:, 2] = _wrap(X[:, 2])
        P[r] = X
        Ls[r] = _side_np(X)
    # small jitter so replicas differ before re-softening
    P[:, :, :2] += rng.normal(0, 1e-3, (R, n, 2))
    P[:, :, 2] += rng.normal(0, 1e-3, (R, n))
    return P, Ls, mu * 0.5, ns


def run_wave(B, mode, n, R, rng, own_dir, Bs, tau_max=0.35, shrink_rounds=24, shrink_K=120, deadline=None):
    init = init_wave(mode, n, R, rng, own_dir)
    if init is None:
        return None
    P0, L0, mu, ns = init
    sim = Sim(B, n, R, P0, L0, mu, ns)
    if mode == 'cold':
        nC, nM, nS = int(2500 * Bs), int(7500 * Bs), int(1500 * Bs)
        sched = []
        for st in range(nC):
            u = st / max(nC, 1); sched.append((1.0, 3.0, 0.015 * 8 * (1 - u), True))
        for st in range(nM):
            u = st / max(nM, 1); sched.append((1.0 - u, 1.0, 0.004 * 8 * (1 - u), True))
        for st in range(nS):
            u = st / max(nS, 1); sched.append((0.0, 10.0 ** (-4 * u), 0.0, True))
    else:
        nA, nM, nS = int(1000 * Bs), int(5000 * Bs), int(1500 * Bs)
        sched = []
        for st in range(nA):
            u = st / max(nA, 1); sched.append((tau_max * u, 0.0, 0.004 * 8 * u, False))
        for st in range(nM):
            u = st / max(nM, 1); sched.append((tau_max * (1 - u), 1.0, 0.004 * 8 * (1 - u), True))
        for st in range(nS):
            u = st / max(nS, 1); sched.append((0.0, 10.0 ** (-4 * u), 0.0, True))
    for k, (tau, press, noise, dyn) in enumerate(sched):
        sim.step(tau, press, noise, dynamic_L=dyn)
        if deadline is not None and (k & 255) == 0 and time.time() > deadline:
            break
    rounds = int(shrink_rounds * min(1.0, Bs) + 0.5)
    Ls = sim.shrink(max(rounds, 4), shrink_K, deadline=deadline)
    X = sim.poses()
    S = B.tonp(box_sides(B, sim.P, R, n)[0])
    E = B.tonp(energy(B, sim.P, sim.L + 0.0, sim.I, sim.J, 0.0, R, n)[0])
    return X, S, E


def _time_steps(B, n, R, nsteps=40):
    rng = np.random.default_rng(0)
    P0, L0, mu, ns = init_wave('cold', n, R, rng, None)
    sim = Sim(B, n, R, P0, L0, mu, ns)
    for k in range(5):
        sim.step(0.5, 1.0, 0.01)
    if B.kind == 'torch' and B.dev.type == 'cuda':
        B.t.cuda.synchronize(B.dev)
    t0 = time.time()
    for k in range(nsteps):
        sim.step(0.5 if k < nsteps // 2 else 0.0, 1.0, 0.01)
    if B.kind == 'torch' and B.dev.type == 'cuda':
        B.t.cuda.synchronize(B.dev)
    return (time.time() - t0) / nsteps


def polish(X, time_limit):
    """CPU float64: relax at the current side, repair, compact_rot."""
    from pack.relax import relax, repair
    from pack.compact import compact_rot
    from pack.geom import box
    t0 = time.time()
    X = _centred(np.ascontiguousarray(X, dtype=float))
    X[:, 2] = _wrap(X[:, 2])
    L, cx, cy = box(X)
    Y, E = relax(X, L, cx, cy, maxiter=2000)
    Y, _ = repair(Y)
    try:
        Z, Lz = compact_rot(Y, iters=200, time_limit=max(1.0, 0.7 * time_limit - (time.time() - t0)))
        Z, _ = repair(Z)
    except Exception:
        Z = Y
    if time.time() - t0 < time_limit:
        try:  # SLP polish to the contact limit (pack/tighten); keep it only if it helps
            from pack.tighten import tighten
            W, Lw = tighten(Z, max_iter=200 if len(Z) <= 60 else 60)
            if _side_np(W) < _side_np(Z):
                Z = W
        except Exception:
            pass
    return Z


def run(n, seconds, seed, own_dir, R=None, top_k=None, modes=None, Bs=None, backends=None, verbose=False):
    """See module docstring. Returns [(n, X)] candidates (best first)."""
    t_start = time.time()
    if n < 2:
        return []
    Bk = backends or make_backends(seed)
    gpu = Bk[0].kind == 'torch' and Bk[0].dev.type == 'cuda'
    gpu_budget = seconds * (0.65 if gpu else 0.6)
    deadline = t_start + gpu_budget
    if modes is None:
        if load_own(own_dir, n) is None:
            modes = ['cold']
        else:  # cold restarts only pay at small n; warm/drop (re-soften our packing) at larger n
            modes = ['warm', 'cold', 'drop'] if n <= 30 else ['warm', 'drop', 'warm', 'cold']
        if load_own(own_dir, n + 1) is None and 'drop' in modes:
            modes.remove('drop')
    Rs = [R or default_R(b, n) for b in Bk]
    # schedule length from a timing probe: one wave ~ (11500 + shrink) * Bs steps
    if Bs is None:
        dt = _time_steps(Bk[0], n, Rs[0])
        steps_avail = max(500.0, (deadline - time.time()) / dt)
        per_wave = steps_avail / max(1, len(modes))
        Bs = float(min(1.0, max(0.05, per_wave / (11500 + 24 * 120))))
    if verbose:
        print(f'gpu_soft n={n} backends={[b.kind for b in Bk]} R={Rs} Bs={Bs:.3f} modes={modes}', flush=True)
    pool = []  # (side, energy, X)
    lock = threading.Lock()

    def worker(d):
        b = Bk[d]
        rng = np.random.default_rng(seed * 1000003 + d)
        w = 0; wave_dur = 0.0
        while time.time() + 0.7 * wave_dur < deadline:
            mode = modes[(w + d) % len(modes)]
            w += 1
            tw = time.time()
            out = run_wave(b, mode, n, Rs[d], rng, own_dir, Bs, deadline=deadline + 0.15 * gpu_budget)
            wave_dur = max(wave_dur, time.time() - tw)
            if out is None:
                continue
            X, S, E = out
            with lock:
                for r in range(len(S)):
                    pool.append((float(S[r]) + 10.0 * math.sqrt(max(float(E[r]), 0.0)), mode, X[r]))
            if verbose:
                ok = E < 1e-8
                print(f'  dev{d} wave {w} {mode}: best side {S[ok].min() if ok.any() else np.nan:.6f} '
                      f'(raw min {S.min():.6f}) {time.time() - t_start:.1f}s', flush=True)

    if len(Bk) == 1:
        worker(0)
    else:
        ths = [threading.Thread(target=worker, args=(d,)) for d in range(len(Bk))]
        for t in ths: t.start()
        for t in ths: t.join()
    if not pool:
        return []
    pool.sort(key=lambda z: z[0])
    if top_k is None:
        top_k = 6 if n <= 60 else 4
    # distinct sides (1e-5) and at least one per mode when available
    chosen, seen = [], []
    for mode in set(z[1] for z in pool):
        z = next(z for z in pool if z[1] == mode)
        chosen.append(z); seen.append(round(z[0], 5))
    for z in pool:
        if len(chosen) >= top_k:
            break
        key = round(z[0], 5)
        if key in seen:
            continue
        chosen.append(z); seen.append(key)
    chosen.sort(key=lambda z: z[0])
    out = []
    for i, (sc, mode, X) in enumerate(chosen):
        tl = max(1.0, (seconds - (time.time() - t_start)) / max(1, len(chosen) - i))
        try:
            Z = polish(X, tl)
        except Exception as e:  # keep going; one bad replica must not kill the call
            if verbose:
                print('polish failed', e)
            continue
        out.append((n, Z))
        if verbose:
            print(f'  polished {mode}: soft {sc:.6f} -> {_side_np(Z):.9f}', flush=True)
    out.sort(key=lambda t: _side_np(t[1]))
    return out
