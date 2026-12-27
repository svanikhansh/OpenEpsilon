"""Two-family design search with an exact count (bipartite maximum independent set).

Own method. Family T: tilted 'sheared columns' at angle t: column q is the band
u0 + q <= e1 . p <= u0 + q + 1 (e1 = (cos t, sin t)); its cells sit at positions
s_q + a along e2 = (-sin t, cos t), a integer, with a free shift s_q per column
(Kearney-Shiu strips are the special case of equal column bottoms). Family A: axis rows
oy + i <= y <= oy + i + 1, cells at rx_i + b with a free shift rx_i per row.
Cells of one family never overlap each other, so the largest overlap-free subset of
T u A is a maximum independent set of a BIPARTITE conflict graph:
    count = |T| + |A| - max matching   (Konig),
computed exactly with scipy's Hopcroft-Karp. Shifts, angle and offsets are searched;
the chosen independent set is then tightened by the SLP (src/pack/tighten.py).
"""
import math
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

TOL = 1e-9


@njit(cache=True)
def tilted_cells(S, t, u0, shifts):
    """Centres of tilted cells fully inside [0,S]^2."""
    c, s = math.cos(t), math.sin(t)
    h = 0.5 * (abs(c) + abs(s))
    out = np.empty((200000, 2))
    m = 0
    # e1.p ranges over [0, S(c+s)] for p in square (t in [0, pi/2))
    umax = S * (c + s)
    vmin = -S * s
    vmax = S * c
    q0 = int(math.floor(-u0)) - 1
    q1 = int(math.ceil(umax - u0)) + 1
    for q in range(q0, q1 + 1):
        uc = u0 + q + 0.5
        sq = shifts[(q - q0) % shifts.shape[0]]
        a0 = int(math.floor(vmin - sq)) - 1
        a1 = int(math.ceil(vmax - sq)) + 1
        for a in range(a0, a1 + 1):
            vc = sq + a + 0.5
            x = uc * c - vc * s
            y = uc * s + vc * c
            if x - h >= -TOL and x + h <= S + TOL and y - h >= -TOL and y + h <= S + TOL:
                out[m, 0] = x; out[m, 1] = y; m += 1
    return out[:m]


@njit(cache=True)
def axis_cells(S, oy, cuts):
    """Axis rows (vertical gap of frac(S) before row oy); row i holds cuts[i] cells aligned to the left wall and the rest
    aligned to the right wall (a gap of frac(S) at the cut)."""
    out = np.empty((200000, 2))
    m = 0
    k = int(math.floor(S + TOL))
    d = S - k
    # oy is the vertical gap row: rows i < oy sit at y = i, rows i >= oy at y = i + d
    i = 0
    while True:
        y0 = i if i < oy else i + d
        if y0 + 1 > S + TOL:
            break
        cut = cuts[i % cuts.shape[0]]
        for b in range(k):
            x0 = b if b < cut else b + d
            out[m, 0] = x0 + 0.5; out[m, 1] = y0 + 0.5; m += 1
        i += 1
    return out[:m]


@njit(cache=True)
def conflicts(T, A, t, S):
    """Edges (i in T, j in A) whose interiors overlap by more than TOL (SAT)."""
    c, s = math.cos(t), math.sin(t)
    r = 0.5 * (1.0 + abs(c) + abs(s))
    # bucket A by integer row of the centre
    nA = A.shape[0]
    nb = int(S) + 3
    cnt = np.zeros(nb + 1, dtype=np.int64)
    for j in range(nA):
        cnt[int(A[j, 1]) + 1] += 1
    for b in range(nb):
        cnt[b + 1] += cnt[b]
    order = np.empty(nA, dtype=np.int64)
    pos = cnt.copy()
    for j in range(nA):
        bb = int(A[j, 1])
        order[pos[bb]] = j; pos[bb] += 1
    ei = np.empty(16 * T.shape[0] + 16, dtype=np.int64)
    ej = np.empty(16 * T.shape[0] + 16, dtype=np.int64)
    m = 0
    for i in range(T.shape[0]):
        x = T[i, 0]; y = T[i, 1]
        b0 = max(0, int(y - 1.5)); b1 = min(nb - 1, int(y + 1.5))
        for bb in range(b0, b1 + 1):
            for p in range(cnt[bb], cnt[bb + 1]):
                j = order[p]
                dx = A[j, 0] - x; dy = A[j, 1] - y
                if abs(dx) >= r - TOL or abs(dy) >= r - TOL:
                    continue
                # tilted square's own axes
                if abs(c * dx + s * dy) >= r - TOL or abs(-s * dx + c * dy) >= r - TOL:
                    continue
                ei[m] = i; ej[m] = j; m += 1
    return ei[:m], ej[:m]


def mis(T, A, t, S, want_set=False):
    ei, ej = conflicts(T, A, t, S)
    nT, nA = T.shape[0], A.shape[0]
    if ei.size == 0:
        if want_set:
            return nT + nA, np.ones(nT, bool), np.ones(nA, bool)
        return nT + nA
    G = csr_matrix((np.ones(ei.size, dtype=np.int8), (ei, ej)), shape=(nT, nA))
    match = maximum_bipartite_matching(G, perm_type='column')  # match[i] = j or -1
    nm = int((match >= 0).sum())
    total = nT + nA - nm
    if not want_set:
        return total
    # Konig: Z = reachable from unmatched T vertices by alternating paths
    matchA = -np.ones(nA, dtype=np.int64)
    for i, j in enumerate(match):
        if j >= 0:
            matchA[j] = i
    visT = np.zeros(nT, bool); visA = np.zeros(nA, bool)
    stack = [i for i in range(nT) if match[i] < 0]
    for i in stack:
        visT[i] = True
    indptr, indices = G.indptr, G.indices
    while stack:
        i = stack.pop()
        for j in indices[indptr[i]:indptr[i + 1]]:
            if not visA[j]:
                visA[j] = True
                i2 = matchA[j]
                if i2 >= 0 and not visT[i2]:
                    visT[i2] = True; stack.append(i2)
    keepT = visT
    keepA = ~visA
    assert keepT.sum() + keepA.sum() == total
    return total, keepT, keepA


class Design:
    def __init__(self, S, t, u0, shifts, oy, cuts):
        self.S, self.t, self.u0, self.oy = S, t, u0, oy
        self.shifts = np.asarray(shifts, float); self.cuts = np.asarray(cuts, np.int64)

    def cells(self):
        return tilted_cells(self.S, self.t, self.u0, self.shifts), axis_cells(self.S, self.oy, self.cuts)

    def count(self):
        T, A = self.cells()
        return mis(T, A, self.t, self.S)

    def poses(self):
        T, A = self.cells()
        tot, kT, kA = mis(T, A, self.t, self.S, True)
        X = np.zeros((tot, 3))
        nt = int(kT.sum())
        X[:nt, :2] = T[kT]; X[:nt, 2] = self.t
        X[nt:, :2] = A[kA]
        return X


def column_align(S, t, u0, q_index_count, mode):
    """Shifts per column for alignment modes: 0 floor, 1 ceiling, 2 left wall, 3 right wall."""
    c, s = math.cos(t), math.sin(t)
    h = 0.5 * (c + s)
    umax = S * (c + s)
    q0 = int(math.floor(-u0)) - 1
    sh = np.zeros(q_index_count)
    for idx in range(q_index_count):
        q = q0 + idx
        uc = u0 + q + 0.5
        md = mode[idx]
        if md == 0:
            v = (h - uc * s) / c
        elif md == 1:
            v = (S - h - uc * s) / c
        elif md == 2:
            v = (uc * c - h) / s
        else:
            v = (uc * c - S + h) / s
        sh[idx] = (v - 0.5) % 1.0
    return sh


def n_columns(S, t, u0):
    c, s = math.cos(t), math.sin(t)
    q0 = int(math.floor(-u0)) - 1
    q1 = int(math.ceil(S * (c + s) - u0)) + 1
    return q1 - q0 + 1


def search(S, t, u0, oy, iters=300, rng=None, init=None):
    """Local search over discrete column alignments (floor/ceiling/left/right) and row cuts."""
    rng = rng or np.random.default_rng(0)
    k = int(math.floor(S + 1e-12))
    nq = n_columns(S, t, u0)
    nr = int(S) + 2
    if init is None:
        mode = np.zeros(nq, dtype=np.int64)
        cuts = np.full(nr, k // 2, dtype=np.int64)
    else:
        mode, cuts = init[0].copy(), init[1].copy()

    def make(mode, cuts):
        return Design(S, t, u0, column_align(S, t, u0, nq, mode), oy, cuts)

    cur = make(mode, cuts).count()
    best = (cur, mode.copy(), cuts.copy())
    for it in range(iters):
        m2, c2 = mode.copy(), cuts.copy()
        if rng.random() < 0.5:
            i = rng.integers(nq); m2[i] = rng.integers(4)
            if rng.random() < 0.3:
                j = min(nq - 1, i + 1); m2[j] = m2[i]
        else:
            i = rng.integers(nr)
            c2[i] = min(k, max(0, c2[i] + rng.choice([-3, -2, -1, 1, 2, 3]))) if rng.random() < 0.7 else rng.integers(k + 1)
        v = make(m2, c2).count()
        if v >= cur:
            mode, cuts, cur = m2, c2, v
            if v > best[0]:
                best = (v, mode.copy(), cuts.copy())
    return best[0], make(best[1], best[2]), (best[1], best[2])
