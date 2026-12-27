"""Idea 4: shape continuation ("hardening"), after Nakajima 2026, arXiv 2610.14463.

Our own numba implementation of the published method. Piece = core square of side
(1 - tau) Minkowski-summed with a disk of radius tau/2 (tau = 1: inscribed disk,
tau = 0: unit square). Energy (paper sec. 3):
    E = sum_pairs (tau - sd_ij)_+^2 + sum_core_vertices (wall violation)_+^2 + mu * L
sd = Euclidean distance between cores when apart, minus SAT penetration when overlapping.
Dynamics: momentum gradient descent with decaying Gaussian noise; constants are the
paper's "lowest-point tuned" values (Appendix A); schedule = compress / path / settle.
"""
import math
import numpy as np
from numba import njit

SQRT2 = math.sqrt(2.0)


@njit(cache=True)
def _verts(x, y, t, s, out, base):
    c = math.cos(t) * 0.5 * s; d = math.sin(t) * 0.5 * s
    # corners: (+,+), (-,+), (-,-), (+,-) in body frame
    out[base + 0, 0] = x + c - d; out[base + 0, 1] = y + d + c
    out[base + 1, 0] = x - c - d; out[base + 1, 1] = y - d + c
    out[base + 2, 0] = x - c + d; out[base + 2, 1] = y - d - c
    out[base + 3, 0] = x + c + d; out[base + 3, 1] = y + d - c


@njit(cache=True)
def _pt_seg(px, py, ax, ay, bx, by):
    """closest point on segment ab to p: (dist, qx, qy)"""
    ex = bx - ax; ey = by - ay
    L2 = ex * ex + ey * ey
    u = 0.0
    if L2 > 1e-300:
        u = ((px - ax) * ex + (py - ay) * ey) / L2
        if u < 0: u = 0.0
        elif u > 1: u = 1.0
    qx = ax + u * ex; qy = ay + u * ey
    return math.sqrt((px - qx) ** 2 + (py - qy) ** 2), qx, qy


@njit(cache=True)
def pair_sd(P, i, j, s, V, g):
    """Signed core distance and its gradient g[0:6] wrt (xi, yi, ti, xj, yj, tj)."""
    xi = P[i, 0]; yi = P[i, 1]; ti = P[i, 2]
    xj = P[j, 0]; yj = P[j, 1]; tj = P[j, 2]
    for q in range(6): g[q] = 0.0
    dx = xj - xi; dy = yj - yi
    if s > 1e-12:
        dt = tj - ti
        rc = 0.5 * s * (1.0 + abs(math.cos(dt)) + abs(math.sin(dt)))
        best = -1e300; bo = 0; bk = 0; bs = 1.0
        for o in range(2):
            t = ti if o == 0 else tj
            c = math.cos(t); sn = math.sin(t)
            for k in range(2):
                ax = c if k == 0 else -sn
                ay = sn if k == 0 else c
                p = ax * dx + ay * dy
                v = abs(p) - rc
                if v > best:
                    best = v; bo = o; bk = k; bs = 1.0 if p >= 0 else -1.0
        if best < 0.0:  # overlapping cores: sd = SAT gap (negative)
            t = ti if bo == 0 else tj
            c = math.cos(t); sn = math.sin(t)
            if bk == 0:
                ax = c; ay = sn; dax = -sn; day = c
            else:
                ax = -sn; ay = c; dax = -c; day = -sn
            cd = math.cos(dt); sd_ = math.sin(dt)
            drd = 0.5 * s * (-math.copysign(1.0, cd) * sd_ + math.copysign(1.0, sd_) * cd)
            g[3] = bs * ax; g[4] = bs * ay; g[0] = -bs * ax; g[1] = -bs * ay
            dproj = bs * (dax * dx + day * dy)
            if bo == 0: g[2] += dproj
            else: g[5] += dproj
            g[5] -= drd; g[2] += drd
            return best
        # separated cores: Euclidean distance between the two quads
        _verts(xi, yi, ti, s, V, 0)
        _verts(xj, yj, tj, s, V, 4)
        bestd = 1e300; bpx = 0.0; bpy = 0.0; bqx = 0.0; bqy = 0.0; bown = 0
        for side in range(2):
            pa = 0 if side == 0 else 4
            qa = 4 if side == 0 else 0
            for a in range(4):
                px = V[pa + a, 0]; py = V[pa + a, 1]
                for e in range(4):
                    e2 = (e + 1) % 4
                    d, qx, qy = _pt_seg(px, py, V[qa + e, 0], V[qa + e, 1], V[qa + e2, 0], V[qa + e2, 1])
                    if d < bestd:
                        bestd = d; bpx = px; bpy = py; bqx = qx; bqy = qy; bown = side
        if bestd < 1e-300:
            return 0.0
        ux = (bpx - bqx) / bestd; uy = (bpy - bqy) / bestd
        # P belongs to owner (i if bown==0), Q to the other piece; both move rigidly
        if bown == 0:
            ox, oy, rx, ry = xi, yi, xj, yj
        else:
            ox, oy, rx, ry = xj, yj, xi, yi
        gpx = ux; gpy = uy
        gpt = ux * (-(bpy - oy)) + uy * (bpx - ox)
        gqx = -ux; gqy = -uy
        gqt = -(ux * (-(bqy - ry)) + uy * (bqx - rx))
        if bown == 0:
            g[0] = gpx; g[1] = gpy; g[2] = gpt; g[3] = gqx; g[4] = gqy; g[5] = gqt
        else:
            g[3] = gpx; g[4] = gpy; g[5] = gpt; g[0] = gqx; g[1] = gqy; g[2] = gqt
        return bestd
    # tau = 1: point cores
    d = math.sqrt(dx * dx + dy * dy)
    if d < 1e-300:
        return 0.0
    g[3] = dx / d; g[4] = dy / d; g[0] = -dx / d; g[1] = -dy / d
    return d


@njit(cache=True)
def energy(P, L, tau, G, V, g):
    """E without the mu*L term; fills G (n x 3); returns (E, dE/dL)."""
    n = P.shape[0]
    s = 1.0 - tau
    rr = 0.5 * tau
    H = 0.5 * L
    E = 0.0; dEL = 0.0
    for i in range(n):
        G[i, 0] = 0.0; G[i, 1] = 0.0; G[i, 2] = 0.0
    lim = SQRT2 + 1e-9
    for i in range(n):
        for j in range(i + 1, n):
            dx = P[j, 0] - P[i, 0]; dy = P[j, 1] - P[i, 1]
            if abs(dx) > lim or abs(dy) > lim:
                continue
            if dx * dx + dy * dy > 2.0 + 1e-9:
                continue
            sd = pair_sd(P, i, j, s, V, g)
            v = tau - sd
            if v > 0:
                E += v * v
                f = -2.0 * v
                G[i, 0] += f * g[0]; G[i, 1] += f * g[1]; G[i, 2] += f * g[2]
                G[j, 0] += f * g[3]; G[j, 1] += f * g[4]; G[j, 2] += f * g[5]
        # walls: core vertices inside [-H + rr, H - rr]
        c = math.cos(P[i, 2]) * 0.5 * s; d = math.sin(P[i, 2]) * 0.5 * s
        for q in range(4):
            if q == 0: vx = c - d; vy = d + c
            elif q == 1: vx = -c - d; vy = -d + c
            elif q == 2: vx = -c + d; vy = -d - c
            else: vx = c + d; vy = d - c
            for ax in range(2):
                p = (P[i, 0] + vx) if ax == 0 else (P[i, 1] + vy)
                dvt = -vy if ax == 0 else vx  # d(vertex coord)/dtheta
                over = p + rr - H
                if over > 0:
                    E += over * over
                    G[i, ax] += 2 * over; G[i, 2] += 2 * over * dvt; dEL -= over
                under = -H + rr - p
                if under > 0:
                    E += under * under
                    G[i, ax] -= 2 * under; G[i, 2] -= 2 * under * dvt; dEL -= under
    return E, dEL


@njit(cache=True)
def run_cfg(n, seed, B, mu, nu, path, noise_scale):
    """One shape-continuation run. path: 0 = harden (tau 1 -> 0), 1 = rigid (tau = 0).
    Returns poses (n x 3) and container side."""
    np.random.seed(seed)
    L = math.sqrt(3.2 * n)
    P = np.empty((n, 3))
    for i in range(n):
        P[i, 0] = (np.random.random() - 0.5) * (L - 1.0)
        P[i, 1] = (np.random.random() - 0.5) * (L - 1.0)
        P[i, 2] = np.random.random() * math.pi / 2
    Vel = np.zeros((n, 3)); vL = 0.0
    G = np.zeros((n, 3)); V = np.zeros((8, 2)); g = np.zeros(6)
    nC = int(2500 * B); nM = int(7500 * B); nS = int(1500 * B)
    cap_x = 0.03 * SQRT2 * (SQRT2 / 2); cap_t = 0.03
    total = nC + nM + nS
    for step in range(total):
        if step < nC:
            u = step / nC; tau = 1.0 if path == 0 else 0.0; press = 3 * mu; noise = 0.015 * nu * (1 - u)
        elif step < nC + nM:
            u = (step - nC) / nM; tau = (1.0 - u) if path == 0 else 0.0; press = mu; noise = 0.004 * nu * (1 - u)
        else:
            u = (step - nC - nM) / nS; tau = 0.0; press = mu * 10.0 ** (-4 * u); noise = 0.0
        E, dEL = energy(P, L, tau, G, V, g)
        for i in range(n):
            for c in range(3):
                Vel[i, c] = 0.85 * Vel[i, c] - 0.04 * G[i, c]
                cap = cap_t if c == 2 else cap_x
                st = Vel[i, c]
                if st > cap: st = cap
                elif st < -cap: st = -cap
                P[i, c] += st
                if noise > 0:
                    P[i, c] += np.random.normal() * noise * (1.5 if c == 2 else 1.0) * noise_scale
        vL = 0.85 * vL - 0.02 * (press + dEL)
        if vL > 0.03: vL = 0.03
        elif vL < -0.03: vL = -0.03
        L += vL
    return P, L


def run(n, seed, B=1.0, mu=0.16, nu=8.0, path=0, noise_scale=0.01):
    return run_cfg(n, seed, B, mu, nu, path, noise_scale)
