"""two_arm2: two-arm designs with up to TWO stacked strips per arm, each with its own column count and angle.

What record packings showed (our measurements, angle/position statistics of bank packings at n = 459, 690, 853):
  * the two arms have different angles (690: 22.5 and 24.9 degrees; 459: 18.9 and 22.6);
  * large-n arms are 11-12 units thick with a 5-7 degree angle spread: two strips at two angles, not one;
  * arms start ~1-2 units closer to the shared corner than ours.
mech/two_arm.py builds one KS-column strip per arm, of thickness m + frac(S), with c - m tied to the start design.
Here an arm is a stack of strips along its wall: strip i has m_i rows of upright-equivalent thickness, c_i
squares per tilted column (c_i - m_i in 1..3) and takes a share s_i of the fractional part d = frac(S), so its
thickness is m_i + s_i d and its angle solves c_i cos t + sin t = m_i + s_i d (pack/strip.solve_theta). Strips
sit in disjoint bands [w_1, w_1 + w_2], so they never collide; arm-vs-arm conflicts in the corner are resolved by
a greedy vertex cover as in two_arm, and the exact count is the maximum independent set against the uprights
(two_arm/_mis, Konig on the bipartite tilted-upright graph).

The design search is cheap (milliseconds per evaluation), so it runs many coordinate sweeps from many starts;
the selected design is compacted with compact_rot. Ours: the stacked-strip generalisation and the knobs; the
single-strip arm, the corner staircase and the MIS are mech/two_arm.py (credits there).
"""
import math, time, os, json
import numpy as np

from mech import two_arm as ta
from mech.two_arm import arm_bottom, sat_pairs, uprights, solve_theta, _mis


def arm(S, side, P, d):
    """list of (cells, angle) strips for one arm ('b' bottom, 'l' left)"""
    strips = P['strips' + side]
    if not strips:
        return []
    out = []
    y0 = 0.0
    tot_share = sum(s for _, _, s, _ in strips) or 1.0
    for (m, g, s, phi) in strips:
        w = m + d * s / tot_share
        c = m + g
        t = solve_theta(c, w)
        if m <= 0 or t <= 0 or c * math.cos(t) <= m + 1e-9:
            return None
        T = arm_bottom(S, w, c, t, phi)
        ang = -t
        if P.get('lean' + side, 1) < 0:
            T = T.copy(); T[:, 0] = S - T[:, 0]; ang = t
        T = T.copy(); T[:, 1] += y0
        y0 += w
        if side == 'l':
            T = T[:, ::-1].copy(); ang = -ang
        out.append((T, ang))
    return out


def design_cells(S, P):
    k = int(math.floor(S + 1e-12)); d = S - k
    B = arm(S, 'b', P, d); Lf = arm(S, 'l', P, d)
    if B is None or Lf is None:
        return None, None
    B = [(T[T[:, 0] - T[:, 1] >= P['delta']], a) for T, a in B]
    Lf = [(T[T[:, 1] - T[:, 0] >= P['delta'] + P.get('asym', 0.0)], a) for T, a in Lf]
    blocks = [b for b in B + Lf if len(b[0])]
    nb = len([b for b in B if len(b[0])])
    # cross conflicts between bottom strips and left strips: greedy vertex cover
    keep = [np.ones(len(T), bool) for T, _ in blocks]
    E = []
    for i in range(nb):
        for j in range(nb, len(blocks)):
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


def base_designs(S, rng=None, k_extra=0):
    k = int(math.floor(S + 1e-12))
    out = []
    for m in range(1, k // 2 + 1):
        for g in (1, 2):
            one = [(m, g, 1.0, 0.0)]
            out.append(dict(stripsb=list(one), stripsl=list(one), delta=0.0, p=2 * m, clipA=k, clipB=k, asym=0.0))
            for m2 in range(1, m):                     # two strips per arm, same split both arms
                two = [(m - m2, g, 0.5, 0.0), (m2, g, 0.5, 0.0)]
                out.append(dict(stripsb=list(two), stripsl=list(two), delta=0.0, p=2 * m, clipA=k, clipB=k, asym=0.0))
    return out


def mutate(P, S, rng):
    k = int(math.floor(S + 1e-12))
    Q = {kk: (list(v) if isinstance(v, list) else v) for kk, v in P.items()}
    r = rng.random()
    side = 'b' if rng.random() < 0.5 else 'l'
    st = Q['strips' + side]
    if r < 0.45 and st:                                # one strip knob
        i = int(rng.integers(len(st))); m, g, s, phi = st[i]
        j = rng.integers(4)
        if j == 0: phi = (phi + rng.normal(0, 0.3)) % 1.2 if rng.random() < 0.6 else rng.random() * 1.2
        elif j == 1: g = int(np.clip(g + rng.choice([-1, 1]), 1, 3))
        elif j == 2: s = float(np.clip(s + rng.normal(0, 0.25), 0.02, 1.0))
        else: m = int(np.clip(m + rng.choice([-1, 1]), 1, k // 2))
        st[i] = (m, g, s, phi)
    elif r < 0.55:                                     # split / merge a strip
        if len(st) == 1 and st[0][0] >= 2:
            m, g, s, phi = st[0]; m2 = int(rng.integers(1, m))
            Q['strips' + side] = [(m - m2, g, 0.5, phi), (m2, int(rng.integers(1, 4)), 0.5, rng.random())]
        elif len(st) == 2:
            Q['strips' + side] = [(st[0][0] + st[1][0], st[0][1], 1.0, st[0][3])]
    elif r < 0.65:
        Q['delta'] = Q['delta'] + rng.normal(0, 0.7)
    elif r < 0.72:
        Q['asym'] = Q.get('asym', 0.0) + rng.normal(0, 0.7)
    elif r < 0.82:
        Q['p'] = int(np.clip(Q['p'] + rng.integers(-3, 4), 0, 2 * k))
    elif r < 0.92:
        key = 'clipA' if rng.random() < 0.5 else 'clipB'
        Q[key] = int(np.clip(Q[key] + rng.integers(-3, 4), 0, k))
    else:
        Q['lean' + side] = -Q.get('lean' + side, 1)
    return Q


def search(S, n, rng, evals, starts=None, deadline=math.inf):
    """best (count, P) at side S; stops early at count >= n. Coordinate search from the best starts, with
    acceptance of equal counts (plateau moves)."""
    starts = starts or base_designs(S)
    scored = sorted(((count(S, P), P) for P in starts), key=lambda z: -z[0])
    best = scored[0]
    per = max(50, evals // max(1, min(8, len(scored))))
    for v, P in scored[:8]:
        cur = (v, P)
        for _ in range(per):
            if time.time() > deadline:
                break
            Q = mutate(cur[1], S, rng)
            c = count(S, Q)
            if c >= cur[0]:
                cur = (c, Q)
            if cur[0] > best[0]:
                best = cur
            if best[0] >= n:
                return best
    return best


def run(n, seconds, seed, own_dir, evals=20000):
    """Smallest side (bisection) at which a stacked-strip two-arm design holds >= n squares, then compact_rot."""
    import warnings; warnings.filterwarnings('ignore')
    from pack.compact import compact_rot, side
    t0 = time.time(); rng = np.random.default_rng(seed)
    Lo = ta.own_L(own_dir, n)
    if not math.isfinite(Lo):
        Lo = math.ceil(math.sqrt(n))
    cap = math.floor(Lo + 1e-12) + 1 - 1e-6
    lo = max(math.sqrt(n), Lo - 0.12)
    found = None; hi = None
    for extra in (0.0, 0.03, 0.08):
        S_try = min(Lo + extra, cap)
        v, P = search(S_try, n, rng, evals, deadline=t0 + 0.3 * seconds)
        if v >= n:
            found = (S_try, P); hi = S_try; break
    if found is None:
        run.last = dict(Lo=Lo, feasible=False, secs=time.time() - t0)
        return []
    while hi - lo > 2e-4 and time.time() - t0 < 0.55 * seconds:
        mid = 0.5 * (lo + hi)
        v, P = search(mid, n, rng, evals, starts=[found[1]] + base_designs(mid), deadline=t0 + 0.55 * seconds)
        if v >= n:
            hi = mid; found = (mid, P)
        else:
            lo = mid
    S, P = found
    tot, X = count(S, P, want=True)
    if len(X) > n:
        up = np.where(np.abs(X[:, 2]) < 1e-12)[0]
        drop = up[np.argsort(-(X[up, 0] + X[up, 1]))[:len(X) - n]] if len(up) >= len(X) - n else np.arange(len(X) - n)
        X = np.delete(X, drop, 0)
    out = [(n, X.copy())]
    rem = seconds - (time.time() - t0)
    if rem > 2:
        try:
            Z, _ = compact_rot(X, iters=400, time_limit=0.9 * rem)
            out.append((n, Z))
        except Exception:
            pass
    run.last = dict(Lo=Lo, S_design=S, count=tot, strips=(len(P['stripsb']), len(P['stripsl'])),
                    L_compact=min(side(Y) for _, Y in out), secs=time.time() - t0)
    return out
