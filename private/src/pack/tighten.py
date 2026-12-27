"""Exact-ish tightening: sequential LP on the active contacts with a trust region,
always restored to strict pair feasibility by centre scaling.

Variables per step: dx, dy, dtheta per square, dL, plus |.| auxiliaries at kinks.
Constraints (current best SAT axis per near pair, own derivation):
  pair:  sg*(a.d) - r(dt) >= 0, linearised; near dt = 0 mod pi/2 we use r ~ 1 + |dt~|/2
  wall:  L/2 -/+ (x - cx) - h(theta) >= 0; near theta = 0 mod pi/2, h ~ (1 + |theta~|)/2
The fixed-angle version of this LP and the scaling repair follow reference nb3
(cell 10: fixed_angle_lp, admissible_scale, guard_pose); angles, kinks and the
trust-region loop here are our own. Solver: HiGHS via scipy.optimize.linprog.
"""
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from .geom import box, pair_sep, admissible_scale, half_extent

HALF_PI = math.pi / 2
KINK = 0.05


def _wrap(t):
    """theta reduced to (-pi/4, pi/4]."""
    return t - HALF_PI * round(t / HALF_PI)


def _lp_step(X, rho, rho_t, want_loads=False):
    n = X.shape[0]
    L, cx, cy = box(X)
    rows, cols, vals, rhs = [], [], [], []
    nv = 3 * n + 1  # dx, dy, dt, dL  (scaled: physical = rho*z for xy, rho_t*z for theta)
    iL = 3 * n
    aux_bounds = []
    r_ = 0
    owners = []  # (row, i, j) for pair rows, (row, i, -1) for wall rows

    def add(entries, b):
        nonlocal r_
        for c, v in entries:
            rows.append(r_); cols.append(c); vals.append(v)
        rhs.append(b); r_ += 1

    def new_aux():
        nonlocal nv
        nv += 1
        aux_bounds.append((0.0, None))
        return nv - 1

    # A_ub z <= b form. Pairs: -(f0 + J z) <= 0
    lim2 = (math.sqrt(2.0) + 2 * rho + 0.02) ** 2
    xs, ys, ts = X[:, 0], X[:, 1], X[:, 2]
    order = np.argsort(xs)
    for ii in range(n):
        i = order[ii]
        for jj in range(ii + 1, n):
            j = order[jj]
            dx = xs[j] - xs[i]
            if dx > math.sqrt(lim2):
                break
            dy = ys[j] - ys[i]
            if dx * dx + dy * dy > lim2:
                continue
            sep, o, k, sg = pair_sep(xs[i], ys[i], ts[i], xs[j], ys[j], ts[j])
            t = ts[i] if o == 0 else ts[j]
            c, s = math.cos(t), math.sin(t)
            if k == 0:
                ax, ay, dax, day = c, s, -s, c
            else:
                ax, ay, dax, day = -s, c, -c, -s
            proj0 = sg * (ax * dx + ay * dy)
            dproj_dt = sg * (dax * dx + day * dy)
            io = i if o == 0 else j
            dt0 = ts[j] - ts[i]
            w0 = _wrap(dt0)
            # -(proj0 + J z - r) <= 0  ->  -J z + [r terms] <= proj0 - r0
            ent = [(j, -sg * ax * rho), (n + j, -sg * ay * rho), (i, sg * ax * rho), (n + i, sg * ay * rho),
                   (2 * n + io, -dproj_dt * rho_t)]
            if abs(w0) < KINK:
                # r ~ 1 + 0.5*w,  w >= +-(w0 + dtj - dti)
                a = new_aux()
                ent.append((a, 0.5))
                owners.append((r_, i, j))
                r0x = 0.5 * (1 + abs(math.cos(dt0)) + abs(math.sin(dt0)))
                add(ent, proj0 - (r0x - 0.5 * abs(w0)))  # exact at the current point
                add([(2 * n + j, rho_t), (2 * n + i, -rho_t), (a, -1.0)], -w0)
                add([(2 * n + j, -rho_t), (2 * n + i, rho_t), (a, -1.0)], w0)
            else:
                cd, sd = math.cos(dt0), math.sin(dt0)
                r0 = 0.5 * (1 + abs(cd) + abs(sd))
                drd = 0.5 * (-math.copysign(1, cd) * sd + math.copysign(1, sd) * cd)
                ent += [(2 * n + j, drd * rho_t), (2 * n + i, -drd * rho_t)]
                owners.append((r_, i, j))
                add(ent, proj0 - r0)
    # walls: h(theta) + sgn*(p - c) - (L + dL)/2 <= 0
    for i in range(n):
        th = ts[i]
        w0 = _wrap(th)
        if abs(w0) < KINK:
            a = new_aux()  # h ~ 0.5*(1 + a), a >= +-(w0 + dt)
            add([(2 * n + i, rho_t), (a, -1.0)], -w0)
            add([(2 * n + i, -rho_t), (a, -1.0)], w0)
            hterm = [(a, 0.5)]; h0 = half_extent(th) - 0.5 * abs(w0)  # exact at the current point
        else:
            ci, si = math.cos(th), math.sin(th)
            h0 = half_extent(th)
            dh = 0.5 * (-math.copysign(1, ci) * si + math.copysign(1, si) * ci)
            hterm = [(2 * n + i, dh * rho_t)]
        for axis, cc in ((0, cx), (1, cy)):
            p = X[i, axis] - cc
            for sgn in (1.0, -1.0):
                ent = [(axis * n + i, sgn * rho), (iL, -0.5 * rho)] + hterm
                owners.append((r_, i, -1))
                add(ent, 0.5 * L - sgn * p - h0)
    A = coo_matrix((vals, (rows, cols)), shape=(r_, nv)).tocsr()
    obj = np.zeros(nv); obj[iL] = 1.0
    bounds = [(-1.0, 1.0)] * (3 * n) + [(-1.0, 1.0)] + aux_bounds
    res = linprog(obj, A_ub=A, b_ub=np.array(rhs), bounds=bounds, method='highs',
                  options={'primal_feasibility_tolerance': 1e-10, 'dual_feasibility_tolerance': 1e-10})
    if not res.success:
        return None
    z = res.x
    Y = X.copy()
    Y[:, 0] += rho * z[:n]
    Y[:, 1] += rho * z[n:2 * n]
    Y[:, 2] += rho_t * z[2 * n:3 * n]
    if want_loads:
        m = np.abs(res.ineqlin.marginals)
        load = np.zeros(n)
        for r, i, j in owners:
            load[i] += m[r]
            if j >= 0:
                load[j] += m[r]
        return Y, load
    return Y


def contact_loads(X, rho=1e-2):
    """Dual multipliers of the min-side LP, summed per square: which squares carry the
    critical contact chains (the 'force' that a cluster move should relieve)."""
    r = _lp_step(X, rho, rho, want_loads=True)
    return None if r is None else r[1]


def scale_to_margin(X, margin):
    L, cx, cy = box(X)
    s = admissible_scale(X, cx, cy, margin)
    Y = X.copy()
    if s > 1.0:
        Y[:, 0] = cx + (X[:, 0] - cx) * (s + 4e-16)
        Y[:, 1] = cy + (X[:, 1] - cy) * (s + 4e-16)
    return Y


def tighten(X, rho=1e-2, rho_t=1e-2, min_rho=1e-13, max_iter=400, verbose=False):
    """Return (X, L): strictly pair-feasible (float64) and as small as the SLP can make it."""
    X = scale_to_margin(X, 0.0)
    L = box(X)[0]
    it = 0
    while rho > min_rho and it < max_iter:
        it += 1
        Y = _lp_step(X, rho, rho_t)
        if Y is not None:
            Y = scale_to_margin(Y, 0.0)
            LY = box(Y)[0]
            if LY < L - 1e-15:
                if verbose:
                    print(f'it {it} rho {rho:.1e} L {LY:.15f} (-{L - LY:.2e})')
                X, L = Y, LY
                rho = min(rho * 1.5, 0.05); rho_t = min(rho_t * 1.5, 0.05)
                continue
        rho *= 0.4; rho_t *= 0.4
    return X, L


def finalize(X, margin=2e-12):
    """Apply the clearance margin required by the CSV round trip (CLAUDE.md)."""
    Y = scale_to_margin(X, margin)
    return Y, box(Y)[0]
