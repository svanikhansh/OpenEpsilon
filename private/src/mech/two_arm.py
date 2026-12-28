"""two_arm: own generator of "two arms of rigid stacks" layouts for large n (fractional side 0.6-0.97).

Idea credits (mechanisms only, no code or coordinates copied):
  - tilted-column strips: Kearney & Shiu 2002 (EJC 9, R14); our pack/strip.solve_theta is reused;
  - "two arms of rigid stacks" / two-band large-n layouts: public Kaggle discussion notes (Boxed In two-band
    designs, forum 761325) and the oceanwang525 arm_gadget README, which reports that the arm/grid interface is a
    "corner-point zipper": arm squares poke through holes of the corner grids, so flat-walled arm models fail;
  - exact upright refill around fixed tilted squares by a maximum independent set: Evan Daniel's fillfast idea,
    here an own bipartite (Konig) version reused from pack/lband._mis and pack/bimis.conflicts.
Structure learned from statistics of record packings (angle histograms, tilt-location maps only): two arms
along two adjacent edges, mirror images across the diagonal (+t / -t), thickness ~ m + frac(S), meeting along
the diagonal; uprights in two grids, a top-right aligned block and a bottom-left aligned STAIRCASE in the corner.

What our earlier pack/lband got wrong (and this module changes):
  1. arms were clipped to flat rectangles, the left arm stopped at y = cy >= w2: the arm ends never entered the
     corner, so every arm end lost a triangle. Here each arm is a full slab (whole edge length) of KS columns that
     span the thickness exactly (c cos t + sin t = w), and the MIS decides cell by cell where the arm ends;
  2. the corner grid was a rectangle box; here it is a staircase (i + j <= p, optionally clipped), the shape seen
     in records, so arm ends can follow the diagonal;
  3. the two arms overlap in the corner; we cut them along the diagonal (offset delta) and resolve the remaining
     tilted-tilted conflicts greedily, keeping the graph bipartite and the count exact;
  4. lband searched 12 continuous parameters by random walk at the bank side; here the design space is small
     and discrete-ish (m, c, phases, delta, p), searched by coordinate sweeps, with bisection on the side S.
The selected set is then compacted with pack/compact.compact_rot (rotations free), which is where the rigid
lattice gives up its slack (the records' arm angles spread 3-5 degrees, i.e. they are relaxed lattices).
"""
import os, sys, math, json, time
import numpy as np
from numba import njit
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pack.strip import solve_theta
from pack.lband import _mis

TOL = 1e-9


# ---------------------------------------------------------------- cells
@njit(cache=True)
def arm_bottom(S, w, c, t, phi):
    """KS columns of c squares at angle -t, feet on y=0, tops at y=w, pitch sec t along x, first foot at phi.
    Returns centres (m,2) of cells fully inside [0,S] x [0,w]."""
    ct, st = math.cos(t), math.sin(t)
    sec = 1.0 / ct
    h = 0.5 * (ct + st)
    out = np.empty((int(S / sec + 4) * c + 8, 2)); m = 0
    q0 = -int(c * st / sec) - 3
    for q in range(q0, int(S / sec) + 4):
        fx = phi + q * sec
        for k in range(c):
            x = fx - 0.5 * (ct - st) + k * st
            y = 0.5 * (ct + st) + k * ct
            if x - h >= -TOL and x + h <= S + TOL and y + h <= w + 1e-7 and y - h >= -TOL:
                out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def sat_pairs(A, ta, B, tb):
    """index pairs (i in A, j in B) of overlapping unit squares (angles ta, tb), SAT with tolerance."""
    ca, sa, cb, sb = math.cos(ta), math.sin(ta), math.cos(tb), math.sin(tb)
    axes = np.array([[ca, sa], [-sa, ca], [cb, sb], [-sb, cb]])
    out_i = np.empty(8 * (A.shape[0] + B.shape[0]) + 8, np.int64); out_j = np.empty_like(out_i); m = 0
    for i in range(A.shape[0]):
        for j in range(B.shape[0]):
            dx = B[j, 0] - A[i, 0]; dy = B[j, 1] - A[i, 1]
            if dx * dx + dy * dy >= 2.0 - 1e-12:
                continue
            sep = False
            for a in range(4):
                ux, uy = axes[a, 0], axes[a, 1]
                p = abs(ux * dx + uy * dy)
                ha = 0.5 * (abs(ux * ca + uy * sa) + abs(-ux * sa + uy * ca))
                hb = 0.5 * (abs(ux * cb + uy * sb) + abs(-ux * sb + uy * cb))
                if p >= ha + hb - TOL:
                    sep = True; break
            if not sep and m < out_i.shape[0]:
                out_i[m] = i; out_j[m] = j; m += 1
    return out_i[:m], out_j[:m]


def uprights(S, p, clipA, clipB):
    """G2 (bottom-left aligned) staircase i + j <= p - 1 inside [0,clipA) x [0,clipB) cells; G1 (top-right
    aligned) everywhere it does not overlap an allowed G2 cell."""
    k = int(math.floor(S + 1e-12)); d = S - k
    ii, jj = np.meshgrid(np.arange(k), np.arange(k), indexing='ij')
    g2 = (ii + jj <= p - 1) & (ii < clipA) & (jj < clipB)
    G2 = np.stack([ii[g2] + 0.5, jj[g2] + 0.5], 1)
    if d < 1e-9:
        blocked = g2
    else:  # G1 cell (a,b) has lower-left (d + a, d + b); overlaps G2 (i,j) iff a in {i-1,i}, b in {j-1,j}
        blocked = g2.copy()
        blocked[:-1, :] |= g2[1:, :]
        b2 = blocked.copy(); b2[:, :-1] |= blocked[:, 1:]
        blocked = b2
    G1 = np.stack([d + ii[~blocked] + 0.5, d + jj[~blocked] + 0.5], 1)
    return np.concatenate([G2, G1]) if len(G2) else G1


def design_cells(S, P):
    """P = dict(mb, cb, ml, cl, phib, phil, delta, p, clipA, clipB, lean). Returns blocks [(T, angle)], U."""
    k = int(math.floor(S + 1e-12)); d = S - k
    blocks = []
    arms = []
    for side in ('b', 'l'):
        m, c, phi = P['m' + side], P['c' + side], P['phi' + side]
        if m <= 0:
            arms.append(None); continue
        w = m + d
        t = solve_theta(c, w)
        if t <= 0:
            arms.append(None); continue
        T = arm_bottom(S, w, c, t, phi)
        ang = -t
        if P.get('lean' + side, 1) < 0:      # columns lean toward the corner: mirror x -> S - x
            T = T.copy(); T[:, 0] = S - T[:, 0]; ang = t
        if side == 'l':
            T = T[:, ::-1].copy(); ang = -ang
        arms.append((T, ang))
    # diagonal cut: bottom arm keeps x - y >= delta, left arm keeps y - x >= delta (delta may be negative)
    if arms[0] is not None and arms[1] is not None:
        Tb, tb = arms[0]; Tl, tl = arms[1]
        Tb = Tb[Tb[:, 0] - Tb[:, 1] >= P['delta']]
        Tl = Tl[Tl[:, 1] - Tl[:, 0] >= P['delta'] + P.get('asym', 0.0)]
        ei, ej = sat_pairs(Tb, tb, Tl, tl)
        if len(ei):  # greedy vertex cover of the cross conflicts: drop the endpoint with more conflicts
            kb = np.ones(len(Tb), bool); kl = np.ones(len(Tl), bool)
            E = list(zip(ei.tolist(), ej.tolist()))
            while E:
                db = np.bincount([a for a, b in E], minlength=len(Tb))
                dl = np.bincount([b for a, b in E], minlength=len(Tl))
                if db.max() >= dl.max():
                    v = int(db.argmax()); kb[v] = False; E = [e for e in E if e[0] != v]
                else:
                    v = int(dl.argmax()); kl[v] = False; E = [e for e in E if e[1] != v]
            Tb = Tb[kb]; Tl = Tl[kl]
        arms = [(Tb, tb), (Tl, tl)]
    blocks = [a for a in arms if a is not None and len(a[0])]
    U = uprights(S, P['p'], P['clipA'], P['clipB'])
    return blocks, U


def count(S, P, want=False):
    blocks, U = design_cells(S, P)
    if not want:
        return _mis(blocks, U, S, False)
    tot, kT, kA = _mis(blocks, U, S, True)
    X = []; off = 0
    for T, t in blocks:
        sel = kT[off:off + len(T)]
        X += [(x, y, t) for x, y in T[sel]]; off += len(T)
    X += [(x, y, 0.0) for x, y in U[kA]]
    return tot, np.array(X, float)


# ---------------------------------------------------------------- search
def base_designs(S):
    """Starting designs: symmetric arms, m = 1..k//2, c = m + 1 or m + 2, if the tilted column beats upright."""
    k = int(math.floor(S + 1e-12)); d = S - k
    out = []
    for m in range(1, k // 2 + 1):
        for j in (1, 2):
            c = m + j
            t = solve_theta(c, m + d)
            if t <= 0 or c * math.cos(t) <= m + 1e-9:   # density per unit length must beat the upright m
                continue
            out.append(dict(mb=m, cb=c, ml=m, cl=c, phib=0.0, phil=0.0, delta=0.0, p=2 * m, clipA=k, clipB=k,
                            asym=0.0, t=t))
    return out


def local_search(S, P, rng, evals):
    """Coordinate sweeps over the discrete/continuous knobs. Returns (count, P)."""
    best = count(S, P); P = dict(P)
    sec = 1.0 / math.cos(P['t'])
    k = int(math.floor(S + 1e-12))
    knobs = ['phib', 'phil', 'delta', 'p', 'asym', 'clipA', 'clipB', 'mb', 'ml', 'leanb', 'leanl']
    used = 1
    while used < evals:
        key = knobs[int(rng.integers(len(knobs)))]
        Q = dict(P)
        if key in ('phib', 'phil'):
            Q[key] = (Q[key] + rng.normal(0, 0.25) * sec) % sec if rng.random() < 0.6 else rng.random() * sec
        elif key in ('delta', 'asym'):
            Q[key] = Q[key] + rng.normal(0, 0.7)
        elif key == 'p':
            Q['p'] = int(np.clip(Q['p'] + rng.integers(-3, 4), 0, 2 * k))
        elif key in ('leanb', 'leanl'):
            Q[key] = -Q.get(key, 1)
        elif key in ('clipA', 'clipB'):
            Q[key] = int(np.clip(Q[key] + rng.integers(-3, 4), 0, k))
        else:  # asymmetric arm thickness (same column angle family if c - m kept)
            jgap = Q['c' + key[1]] - Q[key]
            m2 = int(np.clip(Q[key] + rng.integers(-1, 2), 0, k // 2 + 1))
            Q[key] = m2; Q['c' + key[1]] = m2 + jgap
        v = count(S, Q); used += 1
        if v >= best:
            best, P = v, Q
    return best, P


def best_at(S, n, rng, evals, starts=None):
    """best design count at side S (stop early when >= n)."""
    cands = starts or base_designs(S)
    # rank starts by a cheap evaluation
    scored = []
    for P in cands:
        P = dict(P)
        k = int(math.floor(S + 1e-12)); d = S - k
        P['t'] = solve_theta(P['cb'], P['mb'] + d) if P['mb'] > 0 else 0.3
        if P['t'] <= 0:
            continue
        scored.append((count(S, P), P))
    if not scored:
        return 0, None
    scored.sort(key=lambda z: -z[0])
    best = scored[0]
    per = max(10, evals // max(1, min(4, len(scored))))
    for v, P in scored[:4]:
        r = local_search(S, P, rng, per)
        if r[0] > best[0]:
            best = r
        if best[0] >= n:
            break
    return best


def own_L(own_dir, n):
    p = f'{own_dir}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def run(n: int, seconds: float, seed: int, own_dir: str):
    """Bisection on S for the smallest side at which a two-arm design holds >= n squares; then compact_rot.
    Returns [(n, X)] candidates (may be empty). Uses only own packings' side as the upper bracket."""
    import warnings; warnings.filterwarnings('ignore')
    from pack.compact import compact_rot, side
    t0 = time.time(); rng = np.random.default_rng(seed)
    Lo = own_L(own_dir, n)
    if not math.isfinite(Lo):
        Lo = math.ceil(math.sqrt(n))
    lo = max(math.sqrt(n), Lo - 0.25)
    evals = 1500
    # find a feasible upper bracket; never cross the next integer (no arm design exists at frac ~ 0)
    cap = math.floor(Lo + 1e-12) + 1 - 1e-6
    found = None; hi = None
    for extra in (0.03, 0.06, 0.12):
        S_try = min(Lo + extra, cap)
        v, P = best_at(S_try, n, rng, evals)
        if v >= n:
            found = (S_try, P); hi = S_try; break
        if S_try == cap:
            break
    if found is None:
        run.last = dict(Lo=Lo, feasible=False)
        return []
    budget_design = 0.45 * seconds
    while hi - lo > 2e-4 and time.time() - t0 < budget_design:
        mid = 0.5 * (lo + hi)
        v, P = best_at(mid, n, rng, evals, starts=[found[1]] + base_designs(mid))
        if v >= n:
            hi = mid; found = (mid, P)
        else:
            lo = mid
    S, P = found
    tot, X = count(S, P, want=True)
    if len(X) > n:   # drop surplus squares: uprights nearest the top-right corner first (they block nothing)
        up = np.where(np.abs(X[:, 2]) < 1e-12)[0]
        sc = X[up, 0] + X[up, 1]
        drop = up[np.argsort(-sc)[:len(X) - n]] if len(up) >= len(X) - n else np.arange(len(X) - n)
        X = np.delete(X, drop, 0)
    out = [(n, X.copy())]
    rem = seconds - (time.time() - t0)
    if rem > 2:
        try:
            Z, _ = compact_rot(X, iters=400, time_limit=rem * (0.9 if n < 600 else 0.55))
            out.append((n, Z))
        except Exception:
            pass
    run.last = dict(Lo=Lo, S_design=S, design=P, count=tot,
                    L_compact=min(side(Y) for _, Y in out), secs=time.time() - t0)
    return out
