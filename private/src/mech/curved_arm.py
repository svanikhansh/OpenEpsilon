"""curved_arm: two-arm designs whose arms BEND: the column angle varies smoothly along each arm (our idea).

Why. At the record side the rigid two-arm lattice (mech/two_arm, two_arm2) holds 1-3 squares fewer than the record;
record arms show a 3-5 degree angle spread along their length (our angle statistics of bank packings). Here each
KS column q of a strip gets its own angle t_q = t0 + a1 (u - 1/2) + a2 ((u - 1/2)^2 - 1/12), u = foot / S, where t0
solves c cos t0 + sin t0 = w (the rigid strip). Columns whose top would leave the strip lose that square; the column
pitch is max(sec t_q, sec t_q+1) plus a fan allowance (c/2) |t_q+1 - t_q|, and any remaining tilted-tilted conflict
(adjacent columns, or the two arms in the corner) is removed by a greedy vertex cover before the exact
tilted-vs-upright maximum independent set (two_arm/_mis). (a1, a2) per strip are two new knobs of the design search
of mech/two_arm2 (all other knobs and the bisection on the side are reused).

  count(S, P, want)      exact count of the design at side S (and the packing when want)
  search(S, n, rng, ...) design search with the curvature knobs
  run(n, seconds, seed, own_dir)   mechanism interface (bisection on S, then compact_rot)
"""
import math, time
import numpy as np

from mech import two_arm2 as t2
from mech.two_arm import sat_pairs, uprights, solve_theta, _mis

TOL = 1e-9


def strip_cols(S, w, c, t0, phi, a1, a2):
    """columns of a bottom strip [0,S] x [0,w]; returns list of (cells (k,2), angle) with angle = -t_q"""
    cols = []
    fx = phi - c * math.sin(t0) - 1.0
    while fx < S + 2:
        u = fx / S - 0.5
        t = t0 + a1 * u + a2 * (u * u - 1.0 / 12)
        if t <= 0.02 or t >= 0.75:
            fx += 1.0; continue
        ct, st = math.cos(t), math.sin(t); h = 0.5 * (ct + st)
        P = []
        for k in range(c):
            x = fx - 0.5 * (ct - st) + k * st
            y = 0.5 * (ct + st) + k * ct
            if x - h >= -TOL and x + h <= S + TOL and y + h <= w + 1e-7 and y - h >= -TOL:
                P.append((x, y))
        if P:
            cols.append((np.array(P), -t, fx, t))
        # next foot: pitch from this angle and the next (predicted) angle
        u2 = (fx + 1.0 / ct) / S - 0.5
        t_next = t0 + a1 * u2 + a2 * (u2 * u2 - 1.0 / 12)
        fx += max(1.0 / ct, 1.0 / math.cos(max(0.02, min(0.75, t_next)))) + 0.5 * c * abs(t_next - t)
    return cols


def arm(S, side, P, d):
    strips = P['strips' + side]
    if not strips:
        return []
    out = []; y0 = 0.0
    tot = sum(s for _, _, s, _ in strips) or 1.0
    for j, (m, g, s, phi) in enumerate(strips):
        w = m + d * s / tot; c = m + g
        t0 = solve_theta(c, w)
        if m <= 0 or t0 <= 0 or c * math.cos(t0) <= m + 1e-9:
            return None
        a1, a2 = P.get(f'a1{side}{j}', 0.0), P.get(f'a2{side}{j}', 0.0)
        for T, ang, _, _ in strip_cols(S, w, c, t0, phi, a1, a2):
            if P.get('lean' + side, 1) < 0:
                T = T.copy(); T[:, 0] = S - T[:, 0]; ang = -ang
            T = T.copy(); T[:, 1] += y0
            if side == 'l':
                T = T[:, ::-1].copy(); ang = -ang
            out.append((T, ang))
        y0 += w
    return out


def _bbox(T):
    return T[:, 0].min() - 0.75, T[:, 0].max() + 0.75, T[:, 1].min() - 0.75, T[:, 1].max() + 0.75


def design_cells(S, P):
    k = int(math.floor(S + 1e-12)); d = S - k
    B = arm(S, 'b', P, d); Lf = arm(S, 'l', P, d)
    if B is None or Lf is None:
        return None, None
    B = [(T[T[:, 0] - T[:, 1] >= P['delta']], a) for T, a in B]
    Lf = [(T[T[:, 1] - T[:, 0] >= P['delta'] + P.get('asym', 0.0)], a) for T, a in Lf]
    blocks = [b for b in B if len(b[0])] + [b for b in Lf if len(b[0])]
    nb = len([b for b in B if len(b[0])])
    keep = [np.ones(len(T), bool) for T, _ in blocks]
    bb = [_bbox(T) for T, _ in blocks]
    E = []
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            if (i < nb) == (j < nb) and j > i + 2:          # same arm: only nearby columns can touch
                continue
            if bb[i][1] < bb[j][0] or bb[j][1] < bb[i][0] or bb[i][3] < bb[j][2] or bb[j][3] < bb[i][2]:
                continue
            ei, ej = sat_pairs(blocks[i][0], blocks[i][1], blocks[j][0], blocks[j][1])
            E += [((i, a), (j, b)) for a, b in zip(ei.tolist(), ej.tolist())]
    while E:
        deg = {}
        for u, v in E:
            deg[u] = deg.get(u, 0) + 1; deg[v] = deg.get(v, 0) + 1
        x = max(deg, key=deg.get)
        keep[x[0]][x[1]] = False
        E = [e for e in E if x not in e]
    blocks = [(T[kp], a) for (T, a), kp in zip(blocks, keep) if kp.any()]
    U = uprights(S, P['p'], P['clipA'], P['clipB'])
    return blocks, U


def count(S, P, want=False):
    blocks, U = design_cells(S, P)
    if blocks is None:
        return (0, None) if want else 0
    if not want:
        return _mis(blocks, U, S, False)
    tot, kT, kA = _mis(blocks, U, S, True)
    X = []; off = 0
    for T, t in blocks:
        sel = kT[off:off + len(T)]
        X += [(x, y, t) for x, y in T[sel]]; off += len(T)
    X += [(x, y, 0.0) for x, y in U[kA]]
    return tot, np.array(X, float)


def mutate(P, S, rng):
    if rng.random() < 0.35:                               # curvature knob
        Q = {kk: (list(v) if isinstance(v, list) else v) for kk, v in P.items()}
        side = 'b' if rng.random() < 0.5 else 'l'
        j = int(rng.integers(len(Q['strips' + side]) or 1))
        key = f'a{1 + int(rng.random() < 0.4)}{side}{j}'
        Q[key] = float(np.clip(Q.get(key, 0.0) + rng.normal(0, 0.03), -0.15, 0.15))
        return Q
    return t2.mutate(P, S, rng)


def search(S, n, rng, evals, starts=None, deadline=math.inf):
    starts = starts or [P for P in t2.base_designs(S) if len(P['stripsb']) == 1][:12]
    scored = []
    for P in starts:
        if time.time() > deadline and scored:
            break
        scored.append((count(S, P), P))
    scored.sort(key=lambda z: -z[0])
    best = scored[0]
    per = max(50, evals // max(1, min(6, len(scored))))
    for v, P in scored[:6]:
        cur = (v, P)
        for _ in range(per):
            if time.time() > deadline:
                return best
            Q = mutate(cur[1], S, rng)
            c = count(S, Q)
            if c >= cur[0]:
                cur = (c, Q)
            if cur[0] > best[0]:
                best = cur
            if best[0] >= n:
                return best
    return best


def designs_near(n, S_hi, seconds, seed, k=6):
    """CPU start maker for the notebook: the design search at a few sides just below S_hi; returns up to k
    packings with exactly n squares (surplus squares dropped, missing ones left out = n - deficit is skipped)."""
    rng = np.random.default_rng(seed)
    t0 = time.time(); out = []
    for S in (S_hi, S_hi + 0.015):
        if time.time() - t0 > seconds:
            break
        v, P = search(S, n, rng, 4000, deadline=t0 + seconds)
        if v >= n:
            tot, X = count(S, P, want=True)
            if len(X) > n:
                up = np.where(np.abs(X[:, 2]) < 1e-12)[0]
                drop = up[np.argsort(-(X[up, 0] + X[up, 1]))[:len(X) - n]] if len(up) >= len(X) - n else np.arange(len(X) - n)
                X = np.delete(X, drop, 0)
            out.append(X)
        if len(out) >= k:
            break
    return out


def run(n, seconds, seed, own_dir):
    import warnings; warnings.filterwarnings('ignore')
    from pack.compact import compact_rot
    from mech import two_arm as ta
    Lo = ta.own_L(own_dir, n)
    out = []
    for X in designs_near(n, Lo, 0.5 * seconds, seed):
        try:
            Z, _ = compact_rot(X, iters=300, time_limit=0.4 * seconds)
            out.append((n, Z))
        except Exception:
            out.append((n, X))
    return out
