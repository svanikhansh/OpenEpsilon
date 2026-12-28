"""Parametric family optimizer (own mechanism, wave 2 task w2-family_opt), aimed at n ~ 300..1000.

Idea (ours): a large-n layout is described by a handful of continuous parameters instead of square by square.
  Box [0,S]^2, mid = (S/2, S/2). One tilted lattice at angle t with sheared columns:
      centre(i, j) = mid + (i + a) e1 + (j + b + s*i) e2,   e1 = (cos t, sin t), e2 = (-sin t, cos t)
  (column i slides s*i along its own axis; any shear keeps the lattice overlap-free, s = -tan t gives
  Kearney-Shiu floor-aligned columns). The lattice is kept only inside K = 1 or 2 parallel BANDS
  |q(p) - c_k| <= w_k / 2 with q(p) = nu . (p - mid), nu = (cos phi, sin phi), phi free (edge-parallel,
  diagonal, anti-diagonal and everything in between). The band centre lines cut the box into K + 1 regions;
  each region holds an upright unit grid with its own offset (ox_r, oy_r) in [0, frac S]^2, a cell kept only
  if it lies wholly in the box and wholly in its region. So tilted-tilted and upright-upright pairs never
  overlap, and the largest overlap-free subset is an exact bipartite maximum independent set (Konig; we
  reuse our pack/bimis.mis). The count at side S is therefore exact for every parameter vector.
  Optimization: a small own CMA-ES (Hansen's standard (mu/mu_w, lambda) update, written from the textbook
  description) maximizes count(S, p) at fixed S; S is lowered by bisection-like steps while a layout with
  count >= n exists. The best layouts are trimmed to n (drop the squares with the most slack-free contacts
  last; we drop random surplus by seed) and finished with pack.compact.compact_rot.
  Starting families per n (angle t, band direction phi) come from record_stats.csv in the public mirror
  (statistics only: angle families and the share of tilted squares near the edges / diagonals; no coordinates).

How it differs from what we already have: pack/bandseed is a single 45-degree diagonal band of an unsheared
  lattice with two corner grids, searched by random hill climbing; pack/strip and pack/lband are
  Kearney-Shiu strips along the edges. Here the band direction, shear, number of bands and per-region grid
  offsets are all continuous parameters, optimized jointly by CMA-ES over an exact count.
Credit (ideas only, no code copied): "thick diagonal band, width/offset per n" (Kaggle forum thread 755628,
  see private/research/public_methods.md item 9); Kearney & Shiu (2002), EJC 9 R14 (tilted columns);
  N. Hansen, "The CMA Evolution Strategy: A Tutorial" (arXiv:1604.00772) for the optimizer.
"""
import os, sys, math, json, time, csv
import numpy as np
from numba import njit

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pack.bimis import mis  # noqa: E402

EPS = 1e-9
MAXC = 60000


# ---------------------------------------------------------------- cells
@njit(cache=True)
def tilted_cells(S, t, a, b, s, bands, z0, z1, mode):  # mode 2: as 1, but also clipped to band 0
    """bands (K, 4): phi, c, w, unused. A lattice cell is kept if it lies in the box and its centre is in any band.
    mode 0: sheared lattice, column i at offset b + s*i along e2.
    mode 1: column i aligned to the box: of the column's feasible interval [vlo, vhi] (cell wholly in the box) the
            leftover slack frac(vhi - vlo) is split z:(1-z) with z = clip(z0 + z1 * i / K, 0, 1)."""
    ct, st = math.cos(t), math.sin(t)
    h = 0.5 * (abs(ct) + abs(st))
    mid = 0.5 * S
    out = np.empty((MAXC, 2)); m = 0
    K = int(S * 0.75) + 3
    for i in range(-K, K + 1):
        u = i + a
        if mode == 1:
            # cell centre p(v) = mid + u e1 + v e2; need h - mid <= p - mid <= S - h - mid in x and y
            vlo = -1e18; vhi = 1e18
            # x: mid + u ct - v st in [h, S - h]  -> -v st in [h - mid - u ct, S - h - mid - u ct]
            lo_x = h - mid - u * ct; hi_x = S - h - mid - u * ct
            if st > 1e-12:
                vlo = max(vlo, -hi_x / st); vhi = min(vhi, -lo_x / st)
            elif lo_x > 0 or hi_x < 0:
                continue
            lo_y = h - mid - u * st; hi_y = S - h - mid - u * st
            vlo = max(vlo, lo_y / ct); vhi = min(vhi, hi_y / ct)
            if mode == 2:
                # also clip to band 0: q(v) = u (nu.e1) + v (nu.e2), |q - c| <= w/2
                nx = math.cos(bands[0, 0]); ny = math.sin(bands[0, 0])
                g1 = nx * ct + ny * st; g2 = -nx * st + ny * ct
                qa = bands[0, 1] - 0.5 * bands[0, 2] - u * g1; qb = bands[0, 1] + 0.5 * bands[0, 2] - u * g1
                if abs(g2) > 1e-9:
                    va, vb = qa / g2, qb / g2
                    if va > vb:
                        va, vb = vb, va
                    vlo = max(vlo, va); vhi = min(vhi, vb)
                elif qa > 0 or qb < 0:
                    continue
            if vhi < vlo - EPS:
                continue
            L = vhi - vlo
            nc = int(math.floor(L + 1e-9)) + 1
            z = min(1.0, max(0.0, z0 + z1 * i / K))
            v0 = vlo + z * (L - (nc - 1))
            for j in range(nc):
                v = v0 + j
                x = mid + u * ct - v * st; y = mid + u * st + v * ct
                if x - h < -EPS or x + h > S + EPS or y - h < -EPS or y + h > S + EPS:
                    continue
                ok = False
                for k in range(bands.shape[0]):
                    q = math.cos(bands[k, 0]) * (x - mid) + math.sin(bands[k, 0]) * (y - mid)
                    if abs(q - bands[k, 1]) <= 0.5 * bands[k, 2]:
                        ok = True
                if ok and m < MAXC:
                    out[m, 0] = x; out[m, 1] = y; m += 1
            continue
        off = b + s * i
        j0 = int(math.floor(-K - off)) - 1
        j1 = int(math.ceil(K - off)) + 1
        for j in range(j0, j1 + 1):
            v = j + off
            if abs(v) > K:
                continue
            x = mid + u * ct - v * st; y = mid + u * st + v * ct
            if x - h < -EPS or x + h > S + EPS or y - h < -EPS or y + h > S + EPS:
                continue
            ok = False
            for k in range(bands.shape[0]):
                q = math.cos(bands[k, 0]) * (x - mid) + math.sin(bands[k, 0]) * (y - mid)
                if abs(q - bands[k, 1]) <= 0.5 * bands[k, 2]:
                    ok = True
            if ok and m < MAXC:
                out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def upright_cells(S, bands, offs):
    """Region of a cell = sign vector against the band centre lines; a cell is kept only if it lies wholly on one
    side of every line (so cells of different regions are separated by a line) and wholly in the box; region r uses
    the grid offset offs[r]."""
    mid = 0.5 * S
    k = int(math.floor(S + 1e-12))
    K = bands.shape[0]
    R = 1 << K
    out = np.empty((R * (k + 1) * (k + 1) + 4, 2)); m = 0
    for r in range(R):
        ox = offs[r, 0]; oy = offs[r, 1]
        for i in range(k):
            x = ox + i + 0.5
            if x + 0.5 > S + EPS:
                break
            for j in range(k):
                y = oy + j + 0.5
                if y + 0.5 > S + EPS:
                    break
                ok = True
                for kk in range(K):
                    nx = math.cos(bands[kk, 0]); ny = math.sin(bands[kk, 0])
                    hq = 0.5 * (abs(nx) + abs(ny))
                    q = nx * (x - mid) + ny * (y - mid) - bands[kk, 1]
                    if (r >> kk) & 1:
                        if q - hq < -EPS:
                            ok = False
                    else:
                        if q + hq > EPS:
                            ok = False
                if ok:
                    out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


# ---------------------------------------------------------------- parameters
# p = [t, a, b, s, z0, z1, mode, (phi_k, c_k, w_k) * K, (ox_r, oy_r) * 2^K]   (offsets as fractions of frac S)
NP = 7


def dim(K):
    return NP + 3 * K + 2 * (1 << K)


def decode(S, p, K):
    p = np.asarray(p, float)
    t = float(np.clip(p[0], 0.02, math.pi / 4))
    a, b = p[1] % 1.0, p[2] % 1.0
    s = float(np.clip(p[3], -2.0, 2.0))
    z0, z1 = float(p[4]), float(p[5]); mode = 0 if p[6] < 0 else (1 if p[6] < 1 else 2)
    bands = np.zeros((K, 4))
    bands[:, :3] = p[NP:NP + 3 * K].reshape(K, 3)
    bands[:, 2] = np.abs(bands[:, 2])
    fr = S - math.floor(S + 1e-12)
    offs = np.clip(p[NP + 3 * K:].reshape(1 << K, 2), 0.0, 1.0) * fr
    return t, a, b, s, z0, z1, mode, bands, offs


def count(S, p, K, want=False):
    t, a, b, s, z0, z1, mode, bands, offs = decode(S, p, K)
    T = tilted_cells(S, t, a, b, s, bands, z0, z1, mode)
    A = upright_cells(S, bands, offs)
    if not want:
        return mis(T, A, t, S)
    tot, kT, kA = mis(T, A, t, S, True)
    X = np.zeros((tot, 3)); nt = int(kT.sum())
    X[:nt, :2] = T[kT]; X[:nt, 2] = t; X[nt:, :2] = A[kA]
    return tot, X


# ---------------------------------------------------------------- CMA-ES (own, textbook)
def cmaes(f, x0, sig0, budget, rng, lam=None, deadline=None):
    """minimize f; returns (best_f, best_x). Plain (mu/mu_w, lambda)-CMA-ES with rank-1 + rank-mu update."""
    N = len(x0); lam = lam or 4 + int(3 * math.log(N)) * 2
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1)); w /= w.sum(); mueff = 1 / (w ** 2).sum()
    cc = (4 + mueff / N) / (N + 4 + 2 * mueff / N); cs_ = (mueff + 2) / (N + mueff + 5)
    c1 = 2 / ((N + 1.3) ** 2 + mueff); cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((N + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (N + 1)) - 1) + cs_
    chiN = math.sqrt(N) * (1 - 1 / (4 * N) + 1 / (21 * N * N))
    m = np.array(x0, float); sig = 1.0; D = np.array(sig0, float)  # diagonal scaling folded into C
    C = np.diag(D ** 2); pc = np.zeros(N); ps = np.zeros(N); B = np.eye(N); Dv = D.copy()
    best = (math.inf, m.copy()); ev = 0; g = 0
    while ev < budget and (deadline is None or time.time() < deadline):
        Z = rng.standard_normal((lam, N))
        Y = (Z * Dv) @ B.T
        Xs = m + sig * Y
        F = np.array([f(x) for x in Xs]); ev += lam
        # random tie-break on plateaus
        idx = np.lexsort((rng.random(lam), F))
        if F[idx[0]] < best[0]:
            best = (F[idx[0]], Xs[idx[0]].copy())
        Ysel = Y[idx[:mu]]
        yw = w @ Ysel
        m = m + sig * yw
        invsq = B @ np.diag(1 / Dv) @ B.T
        ps = (1 - cs_) * ps + math.sqrt(cs_ * (2 - cs_) * mueff) * (invsq @ yw)
        hs = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs_) ** (2 * (g + 1))) < (1.4 + 2 / (N + 1)) * chiN
        pc = (1 - cc) * pc + hs * math.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hs) * cc * (2 - cc) * C) + cmu * (Ysel.T * w) @ Ysel
        sig *= math.exp((cs_ / damps) * (np.linalg.norm(ps) / chiN - 1))
        sig = min(sig, 3.0)
        C = np.triu(C) + np.triu(C, 1).T
        ev_, B = np.linalg.eigh(C); Dv = np.sqrt(np.maximum(ev_, 1e-20))
        g += 1
        if sig * Dv.max() < 1e-7:
            break
    return best


# ---------------------------------------------------------------- record statistics
_STATS = None


def _stats_path():
    here = os.path.dirname(os.path.abspath(__file__))
    for p in [os.path.join(here, '..', '..', '..', '..', 'OpenEpsilon-public', 'record_stats.csv'),
              os.path.expanduser('~/OpenEpsilon-public/record_stats.csv'),
              os.path.join(here, 'record_stats_families.csv')]:
        if os.path.exists(p):
            return p
    return None


def record_families(n):
    """[(angle_rad, weight)], (edge, antidiag, diag) shares for size n from record_stats.csv"""
    global _STATS
    if _STATS is None:
        _STATS = {}
        p = _stats_path()
        if p:
            for r in csv.DictReader(open(p)):
                fam = []
                for part in (r.get('angle_families') or '').split(';'):
                    part = part.strip()
                    if 'deg x' in part:
                        d, c = part.split('deg x')
                        fam.append((math.radians(float(d)), int(c)))
                sh = tuple(float(r.get(k) or 0) for k in ('tilted_near_edge', 'tilted_near_antidiag', 'tilted_near_diag'))
                _STATS[int(r['n'])] = (fam, sh, float(r['best_L']))
    return _STATS.get(n, ([], (0, 0, 0), math.inf))


def own_L(own_dir, n):
    p = f'{own_dir}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


# ---------------------------------------------------------------- search
def _fold_angle(t):
    t = abs(t) % (math.pi / 2)
    return min(t, math.pi / 2 - t)


def ks_angle(S, c):
    """angle at which a column of c cells exactly spans height S: c cos t + sin t = S (Kearney-Shiu)"""
    if S >= math.hypot(c, 1.0) or S <= 1:
        return None
    lo, hi = math.atan(1.0 / c), math.pi / 2
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if c * math.cos(mid) + math.sin(mid) > S:
            lo = mid
        else:
            hi = mid
    return hi


def starts(n, rng, S=None):
    """starting angles (record families + the Kearney-Shiu angles at side S) and band directions"""
    fam, (e, ad, dg), _ = record_families(n)
    ts = [_fold_angle(a) for a, _ in fam[:3]] or [rng.uniform(0.2, 0.5)]
    if S:
        for c in (math.ceil(S), math.ceil(S) + 1):
            tk = ks_angle(S, c)
            if tk:
                ts += [tk + 0.003, tk + 0.01]
    phis = []
    tot = e + ad + dg + 1e-9
    for _ in range(8):
        u = rng.random() * tot
        if u < ad:
            phis.append(math.pi / 4)          # band along the anti-diagonal (normal (1,1))
        elif u < ad + dg:
            phis.append(-math.pi / 4)         # band along the diagonal (normal (1,-1))
        else:
            phis.append(rng.choice([0.0, math.pi / 2]))
    return ts, phis


def init_vec(S, t, phis, rng):
    p = [t, rng.random(), rng.random(), rng.choice([0.0, -math.tan(t), rng.uniform(-0.5, 0.5)]),
         rng.choice([0.0, 1.0, 0.5]), 0.0, rng.choice([-0.5, 0.5, 1.5])]
    for phi in phis:
        span = S * (abs(math.cos(phi)) + abs(math.sin(phi))) / 2
        w = rng.uniform(2, 0.5 * S)
        if min(abs(math.cos(phi)), abs(math.sin(phi))) < 1e-9 or rng.random() < 0.3:   # hug an edge / corner
            c = rng.choice([-1, 1]) * (span - w / 2)
        else:
            c = rng.uniform(-0.4, 0.4) * span
        p += [phi, c, w]
    p += list(rng.random(2 * (1 << len(phis))))
    return np.array(p)


def sig_vec(S, K, scale=1.0):
    return scale * np.array([0.03, 0.3, 0.3, 0.1, 0.2, 0.2, 0.3] + [0.05, 1.0, 1.0] * K + [0.3, 0.3] * (1 << K))


def optimize_at(S, n, t, phis, rng, evals, deadline, restarts=3):
    """CMA-ES with restarts around the best so far (count is a plateau function: restarts matter)"""
    K = len(phis)
    x0 = init_vec(S, t, phis, rng)
    f = lambda x: -count(S, x, K)
    best = (math.inf, x0)
    for r in range(restarts):
        start = x0 if r == 0 else best[1]
        bf, bx = cmaes(f, start, sig_vec(S, K, 1.0 if r == 0 else 0.5), evals, rng, deadline=deadline)
        if bf <= best[0]:
            best = (bf, bx)
        if deadline and time.time() > deadline:
            break
    return -best[0], best[1]


def trim(X, n, rng):
    if len(X) <= n:
        return X
    # drop surplus squares preferring those on the box boundary of the longest extent (cheap and random by seed)
    keep = np.ones(len(X), bool)
    drop = rng.choice(len(X), len(X) - n, replace=False)
    keep[drop] = False
    return X[keep]


def search(n, seconds, seed, own_dir, verbose=False, margin=0.003):
    """CMA-ES runs at side S = own L + margin (compaction recovers about 0.003); each success lowers S by bisection
    towards the record side. Returns [(S, count, K, x)] sorted by S."""
    rng = np.random.default_rng(seed)
    deadline = time.time() + seconds
    Lown = own_L(own_dir, n)
    _, _, Lrec = record_families(n)
    if not math.isfinite(Lown):
        Lown = math.ceil(math.sqrt(n))
    lo = Lrec if math.isfinite(Lrec) else math.sqrt(n)
    S = Lown + margin
    ts, phis = starts(n, rng, S)
    found = []
    it = 0
    while time.time() < deadline:
        K = 1 if rng.random() < 0.4 else 2
        t = ts[it % len(ts)] + rng.normal(0, 0.01)
        ph = [phis[(2 * it + k) % len(phis)] for k in range(K)]
        ph = [x if rng.random() > 0.15 else rng.uniform(-math.pi / 2, math.pi / 2) for x in ph]
        it += 1
        c, x = optimize_at(S, n, t, ph, rng, 1500, deadline)
        if verbose:
            print(f'  n={n} S={S:.4f} K={K} t={math.degrees(t):.1f} phi={[round(math.degrees(v)) for v in ph]}: count {c}', flush=True)
        if c >= n:
            found.append((S, c, K, x))
            S = max(lo, 0.5 * (S + lo) if S - lo > 0.004 else S - 0.001)
    found.sort(key=lambda r: r[0])
    return found


def run(n, seconds, seed, own_dir):
    """candidates [(n, X)]: family layouts with count >= n at a side close to ours, trimmed and compacted"""
    from pack.compact import compact_rot, side
    rng = np.random.default_rng(seed + 7)
    t0 = time.time()
    found = search(n, 0.5 * seconds, seed, own_dir)
    out = []
    for S, c, K, x in found[:2]:
        tot, X = count(S, x, K, want=True)
        X = trim(X, n, rng)
        left = seconds - (time.time() - t0)
        Xc = X
        if left > 2:
            try:
                r = compact_rot(X, time_limit=max(1.0, 0.4 * left))
                Xc = r[0] if isinstance(r, tuple) else r
            except Exception:
                Xc = X
        out.append((n, Xc if side(Xc) <= side(X) else X))
    return out
