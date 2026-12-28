"""band_anneal: rigid corner-to-corner band seeds, then a soft annealing squeeze that lets the band settle.

What it does (per size n)
  1. Seeds. For a side S a little above our side, pack/bandseed.search (our exact bipartite-MIS count of a
     tilted diagonal band + two upright corner grids) finds band angle, lattice offset, width and offset that
     hold >= n squares. S is lowered in steps until the band no longer holds n, so the seed is the tightest
     rigid band; surplus squares are removed (random band squares, which leaves room for the band to move).
     Angle ranges are sampled per seed: the full 6-45 degree range, and the 15-25 / 38-45 degree windows in
     which published large-n records tilt their squares (an observation from their statistics only).
  2. Anneal. A penalty energy over rounded squares (core square of side 1 - tau Minkowski-summed with a
     disk of radius tau/2, pair term from pack/soft.pair_sd) with a neighbour list (cell grid, rebuilt
     every few steps), a box side L that moves under a constant inward pressure, decaying Gaussian noise
     and momentum descent. Schedule: (a) loosen at the seed side (tau 0 -> tau_max), (b) shrink under
     pressure while hardening (tau_max -> 0, noise decays), (c) rigid settle while the pressure is switched
     off. Rounding lets the band squares slip past each other and take several slightly different angles,
     which a rigid relaxer cannot do (the reason our earlier bandseed + LP compaction stalled 0.01-0.10
     above the public results).
  3. Polish. Scale centres to remove the residual overlap (pack/tighten.scale_to_margin), then our rotating
     LP compactor pack/compact.compact_rot; the best side found is returned for integrate.accept.

Credit / sources (studied as data, no code copied):
  - Kaggle forum thread 755628 (pjmathematician's reply): for n > 300 one thick corner-to-corner band whose
    width and offset are per-n search variables; build several rigid seeds and relax each with an
    annealing-style optimiser; the multi-angle bands come out of the relaxation.
  - Perturb-and-shrink: A. Gensane, P. Ryckelynck, "Improved dense packings of congruent squares in a
    square", Discrete Comput. Geom. 34 (2005), https://link.springer.com/article/10.1007/s00454-004-1129-z
  - Rounded-square continuation (tau): Nakajima 2026, arXiv 2610.14463, as implemented in our pack/soft.py.
Differences from the public idea: the seed count is exact (bipartite MIS), the seed side is the smallest
side at which the band still holds n, and the relaxation is a pressure-driven rounded-square anneal with a
cell list, finished by our exact-at-current-point rotating SLP compactor.
"""
import math, json, os, time
import numpy as np
from numba import njit

from pack import bandseed
from pack.soft import pair_sd
from pack.geom import box, min_sep
from pack.tighten import scale_to_margin
from pack.compact import compact_rot, side

SQ2 = math.sqrt(2.0)


@njit(cache=True)
def build_pairs(P, L, cut):
    """all pairs with centre distance < cut, by a cell grid over [-L/2 - 1, L/2 + 1]^2"""
    n = P.shape[0]
    cs = cut
    org = -0.5 * L - 2.0
    nc = int((L + 4.0) / cs) + 1
    cell = np.empty(n, np.int64)
    cnt = np.zeros(nc * nc + 1, np.int64)
    for i in range(n):
        cx = int((P[i, 0] - org) / cs); cy = int((P[i, 1] - org) / cs)
        cx = min(max(cx, 0), nc - 1); cy = min(max(cy, 0), nc - 1)
        cell[i] = cx * nc + cy
        cnt[cell[i] + 1] += 1
    for k in range(nc * nc):
        cnt[k + 1] += cnt[k]
    order = np.empty(n, np.int64)
    fill = cnt[:-1].copy()
    for i in range(n):
        order[fill[cell[i]]] = i; fill[cell[i]] += 1
    out = np.empty((n * 12 + 16, 2), np.int64); m = 0
    c2 = cut * cut
    for i in range(n):
        cx = cell[i] // nc; cy = cell[i] % nc
        for ax in range(cx - 1, cx + 2):
            if ax < 0 or ax >= nc: continue
            for ay in range(cy - 1, cy + 2):
                if ay < 0 or ay >= nc: continue
                k = ax * nc + ay
                for q in range(cnt[k], cnt[k + 1]):
                    j = order[q]
                    if j <= i: continue
                    dx = P[j, 0] - P[i, 0]; dy = P[j, 1] - P[i, 1]
                    if dx * dx + dy * dy < c2:
                        if m >= out.shape[0]:
                            big = np.empty((out.shape[0] * 2, 2), np.int64)
                            big[:m] = out[:m]; out = big
                        out[m, 0] = i; out[m, 1] = j; m += 1
    return out[:m]


@njit(cache=True)
def energy_nb(P, L, tau, pairs, G, V, g):
    """soft.energy over a pair list; box [-L/2, L/2]^2. Returns (E, dE/dL); fills G."""
    n = P.shape[0]
    s = 1.0 - tau; rr = 0.5 * tau; H = 0.5 * L
    E = 0.0; dEL = 0.0
    for i in range(n):
        G[i, 0] = 0.0; G[i, 1] = 0.0; G[i, 2] = 0.0
    for p in range(pairs.shape[0]):
        i = pairs[p, 0]; j = pairs[p, 1]
        dx = P[j, 0] - P[i, 0]; dy = P[j, 1] - P[i, 1]
        if dx * dx + dy * dy > 2.0 + 1e-9:
            continue
        sd = pair_sd(P, i, j, s, V, g)
        v = tau - sd
        if v > 0:
            E += v * v
            f = -2.0 * v
            G[i, 0] += f * g[0]; G[i, 1] += f * g[1]; G[i, 2] += f * g[2]
            G[j, 0] += f * g[3]; G[j, 1] += f * g[4]; G[j, 2] += f * g[5]
    for i in range(n):
        c = math.cos(P[i, 2]) * 0.5 * s; d = math.sin(P[i, 2]) * 0.5 * s
        for q in range(4):
            if q == 0: vx = c - d; vy = d + c
            elif q == 1: vx = -c - d; vy = -d + c
            elif q == 2: vx = -c + d; vy = -d - c
            else: vx = c + d; vy = d - c
            for ax in range(2):
                pp = (P[i, 0] + vx) if ax == 0 else (P[i, 1] + vy)
                dvt = -vy if ax == 0 else vx
                over = pp + rr - H
                if over > 0:
                    E += over * over
                    G[i, ax] += 2 * over; G[i, 2] += 2 * over * dvt; dEL -= over
                under = -H + rr - pp
                if under > 0:
                    E += under * under
                    G[i, ax] -= 2 * under; G[i, 2] -= 2 * under * dvt; dEL -= under
    return E, dEL


@njit(cache=True)
def anneal(P0, L0, nA, nB, nC, tau_max, mu, noise, seed, lr, mom, Lmin):
    """(a) loosen at L0, (b) shrink under pressure mu while hardening, (c) rigid settle, pressure off.
    Returns poses, final side variable, final energy."""
    np.random.seed(seed)
    n = P0.shape[0]
    P = P0.copy(); Vel = np.zeros((n, 3)); G = np.zeros((n, 3)); W = np.zeros((8, 2)); g = np.zeros(6)
    L = L0; vL = 0.0
    cut = SQ2 + 0.35
    pairs = build_pairs(P, L, cut)
    ref = P[:, :2].copy()
    total = nA + nB + nC
    E = 0.0
    for step in range(total):
        if step < nA:
            u = step / max(nA, 1); tau = tau_max * u; press = 0.0; nz = noise * u; moveL = False
        elif step < nA + nB:
            u = (step - nA) / max(nB, 1); tau = tau_max * (1.0 - u); press = mu; nz = noise * (1.0 - u); moveL = True
        else:
            u = (step - nA - nB) / max(nC, 1); tau = 0.0; press = mu * 10.0 ** (-6.0 * u); nz = 0.0; moveL = True
        # rebuild the pair list when some centre moved more than 0.15 since the last build
        dm = 0.0
        for i in range(n):
            d = abs(P[i, 0] - ref[i, 0]) + abs(P[i, 1] - ref[i, 1])
            if d > dm: dm = d
        if dm > 0.15:
            pairs = build_pairs(P, L, cut); ref[:, :] = P[:, :2]
        E, dEL = energy_nb(P, L, tau, pairs, G, W, g)
        for i in range(n):
            for c in range(3):
                Vel[i, c] = mom * Vel[i, c] - lr * G[i, c]
                st = Vel[i, c]
                cap = 0.01
                if st > cap: st = cap
                elif st < -cap: st = -cap
                P[i, c] += st
                if nz > 0:
                    P[i, c] += np.random.normal() * nz * (1.5 if c == 2 else 1.0)
        if moveL:
            vL = mom * vL - 0.5 * lr * (press + dEL)
            if vL > 0.002: vL = 0.002
            elif vL < -0.002: vL = -0.002
            L += vL
            if L < Lmin:
                L = Lmin; vL = 0.0
    return P, L, E


def _own(n, own_dir):
    p = f'{own_dir}/n{n:04d}.json'
    if not os.path.exists(p):
        return math.inf
    return float(json.load(open(p))['L'])


T_RANGES = [(0.1, 0.785), (0.26, 0.44), (0.66, 0.785)]


def band_seed(n, S_hi, rng, t_range, iters=1500, step=0.02):
    """tightest rigid band: lower S from S_hi while the band still holds n; returns (S, X centred) or None"""
    best = None
    S = S_hi
    for _ in range(40):
        v, p = bandseed.search(S, iters=iters, rng=rng, t_range=t_range)
        if v < n:
            break
        best = (S, p)
        S -= step
    if best is None:
        return None
    S, p = best
    tot, X = bandseed.count(S, *p, want=True)
    if tot > n:   # drop surplus band squares at random
        tilted = np.where(np.abs(X[:, 2]) > 1e-9)[0]
        pool = tilted if len(tilted) >= tot - n else np.arange(tot)
        drop = rng.choice(pool, tot - n, replace=False)
        X = np.delete(X, drop, axis=0)
    X = X.copy(); X[:, 0] -= 0.5 * S; X[:, 1] -= 0.5 * S
    return S, X, p


def relax_seed(X, S, rng, steps, tau_max=0.25, mu=0.05, noise=0.003, Lmin=0.0):
    nA = int(0.15 * steps); nB = int(0.6 * steps); nC = steps - nA - nB
    P, L, E = anneal(X.astype(float), float(S), nA, nB, nC, tau_max, mu, noise, int(rng.integers(1 << 30)),
                     0.04, 0.85, float(Lmin))
    return P, L, E


def polish(P, time_limit):
    Y = scale_to_margin(P, 0.0)
    if time_limit > 0:
        try:
            Y, _ = compact_rot(Y, time_limit=time_limit)
        except Exception:
            pass
    return Y, side(Y)


def run(n, seconds, seed, own_dir):
    """(sampling ranges tuned on 118 logged trials at n 300-900: tau <= 0.15 and a start within 0.03 of the
    seed side were best; pressure and noise mattered little)
    repeated trials: tightest rigid band seed at a random start side, one long slow pressure anneal
    (about 1.2e8 / n steps, ~1 min), LP polish when the repaired side is within 0.01 of ours"""
    rng = np.random.default_rng(seed)
    t0 = time.time()
    Lown = _own(n, own_dir)
    if not math.isfinite(Lown):
        Lown = math.ceil(math.sqrt(n))
    best = (math.inf, None)
    k = int(seed)
    steps = int(min(400000, max(60000, 1.2e8 / n)))
    per = None
    trials = []
    while True:
        el = time.time() - t0
        if el > seconds or (per is not None and el + per > seconds * 1.1):
            break
        ts = time.time()
        tr = T_RANGES[[0, 2][k % 2]] if rng.random() < 0.8 else T_RANGES[1]; k += 1
        sd = band_seed(n, Lown + rng.uniform(0.04, 0.12), rng, tr)
        if sd is None:
            continue
        S, X, p = sd
        prm = dict(t=round(float(p[0]), 3), dS=round(S - Lown, 3), up=round(float(rng.uniform(0.0, 0.03)), 3),
                   tau=float(rng.choice([0.05, 0.1, 0.15])), mu=float(rng.choice([0.1, 0.2, 0.4])),
                   nz=float(rng.choice([0.001, 0.002, 0.003])))
        P, L, E = relax_seed(X, S + prm['up'], rng, steps, tau_max=prm['tau'], mu=prm['mu'], noise=prm['nz'],
                             Lmin=Lown - 0.25)
        pre = box(scale_to_margin(P, 0.0))[0]
        if pre < Lown + 0.01:
            Y, Ly = polish(P, 90.0)
        else:
            Y, Ly = P, pre
        if Ly < best[0]:
            best = (Ly, Y)
        prm.update(pre=round(pre - Lown, 5), fin=round(Ly - Lown, 5)); trials.append(prm)
        per = time.time() - ts if per is None else max(per, time.time() - ts)
    lp = os.environ.get('BAND_ANNEAL_LOG')
    if lp:
        with open(lp, 'a') as f:
            f.write(json.dumps(dict(n=n, seed=int(seed), own=Lown, best=best[0], trials=trials,
                                    secs=round(time.time() - t0, 1))) + '\n')
    return [(n, best[1])] if best[1] is not None else []
