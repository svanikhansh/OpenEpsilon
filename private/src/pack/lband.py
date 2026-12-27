"""Own L-band layouts with interlocked joints (exact count by bipartite MIS, pack/bimis machinery).
Left arm  [0,w1] x [cy,S] and bottom arm [cx,S] x [0,w2] (cy >= w2 keeps them disjoint), each a tilted
column lattice: angle t, offsets (a, b), column shear s (column i slides s*i along its axis; s = -tan t is
the Kearney-Shiu floor-aligned strip). Upright grid G1 aligned to the top-right corner everywhere outside
the corner box [0,cx] x [0,cy]; grid G2 aligned to the bottom-left inside it. Only tilted-upright pairs can
conflict, so the best subset is an exact bipartite maximum independent set (Konig)."""
import math
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching
from .bimis import conflicts


@njit(cache=True)
def arm_cells(x0, x1, y0, y1, t, a, b, s):
    ct, st = math.cos(t), math.sin(t)
    h = 0.5 * (abs(ct) + abs(st))
    out = np.empty((20000, 2)); m = 0
    span = (x1 - x0) + (y1 - y0) + 3.0
    K = int(span) + 3
    for i in range(-K, K + 1):
        for j in range(-K, K + 1):
            u = i + a + 0.5; v = j + b + 0.5 + s * i
            x = x0 + u * ct - v * st; y = y0 + u * st + v * ct
            if x - h >= x0 - 1e-12 and x + h <= x1 + 1e-12 and y - h >= y0 - 1e-12 and y + h <= y1 + 1e-12:
                if m < 20000:
                    out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def upright_cells(S, cx, cy):
    k = int(math.floor(S + 1e-12))
    out = np.empty((2 * (k + 1) * (k + 1), 2)); m = 0
    for i in range(k):
        for j in range(k):
            x = S - i - 0.5; y = S - j - 0.5      # G1, top-right aligned, must not enter the corner box
            if not (x - 0.5 < cx - 1e-12 and y - 0.5 < cy - 1e-12):
                out[m, 0] = x; out[m, 1] = y; m += 1
    for i in range(int(math.floor(cx + 1e-12))):
        for j in range(int(math.floor(cy + 1e-12))):
            out[m, 0] = i + 0.5; out[m, 1] = j + 0.5; m += 1   # G2 inside the box
    return out[:m]


def _mis(blocks, A, S, want):
    """blocks: list of (T_k, t_k). Edges from each tilted block to A; MIS by Konig."""
    E_i, E_j, off = [], [], 0
    for T, t in blocks:
        ei, ej = conflicts(T, A, t, S)
        E_i.append(ei + off); E_j.append(ej); off += len(T)
    nT, nA = off, len(A)
    ei = np.concatenate(E_i) if E_i else np.zeros(0, np.int64); ej = np.concatenate(E_j) if E_j else np.zeros(0, np.int64)
    if nT == 0 or len(ei) == 0:
        return (nT + nA, np.ones(nT, bool), np.ones(nA, bool)) if want else nT + nA
    G = csr_matrix((np.ones(len(ei), np.int8), (ei, ej)), shape=(nT, nA))
    match = maximum_bipartite_matching(G, perm_type='column')
    tot = nT + nA - int((match >= 0).sum())
    if not want:
        return tot
    matchA = -np.ones(nA, np.int64)
    for i, j in enumerate(match):
        if j >= 0: matchA[j] = i
    visT = np.zeros(nT, bool); visA = np.zeros(nA, bool)
    stack = [i for i in range(nT) if match[i] < 0]
    visT[stack] = True
    ip, ix = G.indptr, G.indices
    while stack:
        i = stack.pop()
        for j in ix[ip[i]:ip[i + 1]]:
            if not visA[j]:
                visA[j] = True; i2 = matchA[j]
                if i2 >= 0 and not visT[i2]:
                    visT[i2] = True; stack.append(i2)
    return tot, visT, ~visA


def unpack(S, p):
    w1, cy, w2, cx = p[0], p[1], p[2], p[3]
    cy = max(cy, w2)
    return w1, cy, w2, cx, p[4:8], p[8:12]


def count(S, p, want=False):
    w1, cy, w2, cx, A1, A2 = unpack(S, p)
    blocks = []
    if w1 > 0.5: blocks.append((arm_cells(0.0, w1, cy, S, *A1), A1[0]))
    if w2 > 0.5: blocks.append((arm_cells(cx, S, 0.0, w2, *A2), A2[0]))
    U = upright_cells(S, cx, cy)
    if not want:
        return _mis(blocks, U, S, False)
    tot, kT, kA = _mis(blocks, U, S, True)
    X = []; off = 0
    for T, t in blocks:
        sel = kT[off:off + len(T)]; X += [(x, y, t) for x, y in T[sel]]; off += len(T)
    X += [(x, y, 0.0) for x, y in U[kA]]
    return tot, np.array(X, float)


def random_params(S, rng):
    w1 = rng.uniform(1.2, 0.5 * S); w2 = rng.uniform(1.2, 0.5 * S)
    cy = w2 + rng.uniform(-1.0, 4.0); cx = rng.uniform(0.0, max(0.1, w1 + 2))
    arm = lambda: [rng.uniform(-0.785, 0.785), rng.random(), rng.random(), rng.uniform(-1, 1)]
    return np.array([w1, cy, w2, cx] + arm() + arm())


def search(S, iters=2000, rng=None, start=None):
    rng = rng or np.random.default_rng(0)
    cur = (count(S, start), start.copy()) if start is not None else None
    best = cur
    sc = np.array([0.3, 0.5, 0.3, 0.5, 0.02, 0.1, 0.1, 0.1, 0.02, 0.1, 0.1, 0.1])
    for it in range(iters):
        if cur is None or (start is None and rng.random() < 0.15):
            p = ks_params(S, rng)
        else:
            p = cur[1].copy(); k = rng.integers(12)
            p[k] += rng.normal(0, sc[k]) * (3 if rng.random() < 0.2 else 1)
            p[[0, 2]] = np.clip(p[[0, 2]], 0.0, S); p[[1, 3]] = np.clip(p[[1, 3]], 0.0, S)
            p[[4, 8]] = np.clip(p[[4, 8]], -math.pi / 2, math.pi / 2)
        v = count(S, p)
        if cur is None or v >= cur[0]:
            cur = (v, p)
        if best is None or v > best[0]:
            best = (v, p.copy())
    return best


def ks_params(S, rng):
    """Kearney-Shiu-seeded arms: thickness m + d, columns of m + j squares tilted so they span the
    thickness exactly (pack/strip.solve_theta), shear -tan t (feet on the arm's inner edge).
    Bottom arm: columns near-vertical (angle t). Left arm: columns near-horizontal (angle t + pi/2)."""
    from .strip import solve_theta
    k = int(math.floor(S + 1e-12)); d = S - k
    def arm(w, horizontal_cols):
        m = int(math.floor(w + 1e-9))
        for _ in range(10):
            j = int(rng.integers(1, 4)); t = solve_theta(m + j, w)
            if t > 0: break
        else:
            t = rng.uniform(0.2, 0.6)
        sg = 1.0 if rng.random() < 0.5 else -1.0
        t = sg * t
        ang = t + (math.pi / 2 if horizontal_cols else 0.0)
        if ang > math.pi / 2: ang -= math.pi
        return [ang, rng.random(), rng.random(), -math.tan(t) * (1 if rng.random() < 0.8 else -1)]
    m1 = int(rng.integers(1, max(2, k // 2))); m2 = int(rng.integers(1, max(2, k // 2)))
    w1 = m1 + d; w2 = m2 + d
    cy = w2 + float(rng.integers(0, 5)) * (rng.random() < 0.7)
    cx = float(rng.integers(0, int(w1) + 3)) if rng.random() < 0.8 else rng.uniform(0, w1 + 2)
    if rng.random() < 0.25: w1 = 0.0          # single-arm designs
    elif rng.random() < 0.25: w2 = 0.0
    return np.array([w1, cy, w2, cx] + arm(w1, True) + arm(w2, False))
