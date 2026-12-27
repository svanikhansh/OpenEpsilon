"""Family step DOWN: cut full-length bands out of a larger own packing (inverse of border growth).

What it does
  For a target n it scans OUR packings of sizes m > n (own_dir/n{m:04d}.csv). In each source it looks for
  straight full-length cuts: a horizontal strip y in (c, c + 1) (or vertical x in (c, c + 1)). Every square
  whose projection meets the open strip is removed, the part above (right of) the strip is shifted down
  (left) by the exact gap s >= ~1 between the two remaining parts, so the result is overlap-free by
  construction (projections are disjoint) and the box shrinks by s in that direction. For a clean upright
  row (centres at c + 0.5) the strip removes exactly that row. Cuts are chained by a small beam search
  (up to `max_h` horizontal and `max_v` vertical cuts, Pareto front of (removed count, shift) per step),
  which covers the plain L-border removal (top row + right column), interior row + column cuts, and
  one-directional cuts when the source box is not square. If the surviving count exceeds n, surplus squares
  are deleted (highest LP contact load, or random, by seed). Each candidate is then compacted with
  pack.compact.compact_rot. The pre-compaction side is exact, so a candidate whose cut side already beats
  own L(n) is a guaranteed gain even before compaction.

Credit (ideas only, no code copied): GeiserX "family" avenue (remove the upright L border, 814 -> 757) and
  lucifer19 (row and column cut, 457 -> 414), read as data in public/; see private/research/public_methods.md
  item 11 / item 5. Implementation is ours; it uses only our own packings.

Expected use: n in ~100..1000 where own(m) for some m ~ n + 2 sqrt(n) is relatively more efficient than
  own(n) (e.g. source has a good tilted core and upright borders). Grid sources give nothing new.
Cost per call: cold scan ~0.5 s (n=500, 1 step) to ~10 s (n=800, 2 steps), capped at 0.4*seconds and
  cached per process across calls (a full 100..1000 sweep with warm cache: ~3 min); plus compact_rot on at
  most 2 picks. compact_rot's polish can overrun its time limit (seen: 28 s for a 1 s limit at n=679), so
  give seconds >= 30 for n > 600. Use seconds ~= 0 for a pure scan (exact cut results only, no compaction).
"""
import os, sys, math, json, time
import numpy as np

_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from pack.compact import half_ext, side, compact_rot  # noqa: E402

TOL = 1e-6          # a square must enter the open strip by more than TOL to be removed
_CACHE = {}         # (own_dir, m, L string) -> list of states


def _load(own_dir, m):
    p = f'{own_dir}/n{m:04d}.csv'
    if not os.path.exists(p):
        return None, None
    import pandas as pd
    X = pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float)
    try:
        Ls = json.load(open(f'{own_dir}/n{m:04d}.json'))['L']
    except Exception:
        Ls = repr(side(X))
    return X, Ls


def own_L(own_dir, n):
    p = f'{own_dir}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def _normalize(X):
    X = X.copy()
    hx = half_ext(X[:, 2], 0.0); hy = half_ext(X[:, 2], math.pi / 2)
    X[:, 0] -= (X[:, 0] - hx).min(); X[:, 1] -= (X[:, 1] - hy).min()
    return X


def _extent(X):
    hx = half_ext(X[:, 2], 0.0); hy = half_ext(X[:, 2], math.pi / 2)
    return (X[:, 0] + hx).max(), (X[:, 1] + hy).max()


def _cuts(X, axis, front=4):
    """All width-1 strip cuts along `axis` (1 = horizontal strip, shifts y). Returns Pareto front
    [(removed_count, shift, c)] minimising count and maximising shift."""
    h = half_ext(X[:, 2], 0.0 if axis == 0 else math.pi / 2)
    lo = X[:, axis] - h; hi = X[:, axis] + h
    H = hi.max()
    cs = np.unique(np.round(np.concatenate([[0.0, H - 1.0], hi[hi <= H - 1.0 + 1e-9]]), 9))
    cs = cs[(cs >= -1e-9) & (cs <= H - 1.0 + 1e-9)]
    if len(cs) == 0:
        return []
    R = (lo[None, :] < cs[:, None] + 1.0 - TOL) & (hi[None, :] > cs[:, None] + TOL)      # (C, m)
    A = (~R) & (lo[None, :] >= cs[:, None] + 1.0 - TOL)
    B = (~R) & ~A
    minA = np.where(A, lo[None, :], H).min(1)
    maxB = np.where(B, hi[None, :], 0.0).max(1)
    s = minA - maxB
    k = R.sum(1)
    order = np.lexsort((-s, k))
    out, best_s = [], -1.0
    for t in order:
        if s[t] > best_s + 1e-9 and s[t] > 0.5:
            out.append((int(k[t]), float(s[t]), float(cs[t])))
            best_s = s[t]
    out.sort(key=lambda r: (-r[1] / max(r[0], 1)))  # best shift per removed square first
    return out[:front]


def _apply(X, axis, c):
    h = half_ext(X[:, 2], 0.0 if axis == 0 else math.pi / 2)
    lo = X[:, axis] - h; hi = X[:, axis] + h
    R = (lo < c + 1.0 - TOL) & (hi > c + TOL)
    A = (~R) & (lo >= c + 1.0 - TOL)
    B = (~R) & ~A
    s = (lo[A].min() if A.any() else hi.max()) - (hi[B].max() if B.any() else 0.0)
    Y = X[~R].copy()
    Y[A[~R], axis] -= s
    return _normalize(Y)


def _states(X, max_h=2, max_v=2, beam=4):
    """Beam over cut sequences (all horizontal cuts, then vertical). Each state: (m', W, H, X', tag)."""
    X = _normalize(X)
    W, H = _extent(X)
    states = [(len(X), W, H, X, '')]
    frontier = [(X, '')]
    for kh in range(max_h + 1):
        if kh > 0:
            nxt = []
            for Y, tag in frontier:
                for k, s, c in _cuts(Y, 1, beam):
                    nxt.append((_apply(Y, 1, c), tag + f'H{c:.3f}'))
            frontier = _prune(nxt, beam, 1)
            if not frontier:
                break
        vf = frontier
        for kv in range(1, max_v + 1):
            nxt = []
            for Y, tag in vf:
                for k, s, c in _cuts(Y, 0, beam):
                    nxt.append((_apply(Y, 0, c), tag + f'V{c:.3f}'))
            vf = _prune(nxt, beam, 0)
            for Y, tag in vf:
                w, hh = _extent(Y)
                states.append((len(Y), w, hh, Y, tag))
        if kh > 0:
            for Y, tag in frontier:
                w, hh = _extent(Y)
                states.append((len(Y), w, hh, Y, tag))
    return states[1:]


def _prune(lst, beam, axis):
    """keep a Pareto set over (count high, extent along the cut axis low), at most `beam`"""
    sc = [(len(Y), _extent(Y)[axis], Y, tag) for Y, tag in lst]
    sc.sort(key=lambda t: (t[1], -t[0]))
    out, best_m = [], -1
    for m, S, Y, tag in sc:
        if m > best_m:
            out.append((Y, tag)); best_m = m
    # spread: keep most-squares and best-side ends plus middle
    if len(out) > beam:
        idx = np.unique(np.linspace(0, len(out) - 1, beam).round().astype(int))
        out = [out[i] for i in idx]
    return out


def source_states(own_dir, m, max_h=2, max_v=2, beam=4):
    X, Ls = _load(own_dir, m)
    if X is None:
        return []
    key = (own_dir, m, Ls, max_h, max_v, beam)
    if key not in _CACHE:
        _CACHE[key] = _states(X, max_h, max_v, beam)
    return _CACHE[key]


def candidates_for(n, own_dir, max_extra=8, steps=2, beam=4, deadline=math.inf):
    """All (cut side, m_src, tag, X with >= n squares) for target n, sorted by cut side."""
    Ln = own_L(own_dir, n)
    sq = math.sqrt(n)
    hi = min(1000, n + int(steps * (2 * sq + 4)) + 2 * steps + max_extra + 8)
    out = []
    for m in range(n + 1, hi + 1):
        if time.time() > deadline:
            break
        Lm = own_L(own_dir, m)
        if Lm - (steps + 0.6) >= Ln:      # a step can shift at most ~1 + small, per direction
            continue
        for cnt, W, H, Y, tag in source_states(own_dir, m, steps, steps, beam):
            if n <= cnt <= n + max_extra:
                out.append((max(W, H), m, tag, cnt - n, Y))
    out.sort(key=lambda t: (t[0], t[3]))
    return out, Ln


def _delete(Y, d, rng, mode):
    if d <= 0:
        return Y
    if mode == 'load':
        try:
            from pack.tighten import contact_loads
            w = contact_loads(Y)
        except Exception:
            w = None
        if w is not None:
            return np.delete(Y, np.argsort(-w)[:d], axis=0)
    if mode == 'corner':
        hx = half_ext(Y[:, 2], 0.0); hy = half_ext(Y[:, 2], math.pi / 2)
        W, H = (Y[:, 0] + hx).max(), (Y[:, 1] + hy).max()
        far = np.maximum(Y[:, 0] + hx - W, Y[:, 1] + hy - H)   # squares on the outer faces first
        return np.delete(Y, np.argsort(-far + 1e-3 * rng.random(len(Y)))[:d], axis=0)
    return np.delete(Y, rng.choice(len(Y), d, replace=False), axis=0)


def run(n: int, seconds: float, seed: int, own_dir: str):
    """Return [(n, X)] candidates (not finalized) built by stepping down from own packings m > n."""
    import warnings; warnings.filterwarnings('ignore')
    t0 = time.time(); dl = t0 + seconds
    rng = np.random.default_rng(seed)
    cands, Ln = candidates_for(n, own_dir, deadline=t0 + 0.4 * seconds)
    if not cands:
        return []
    # keep the few best distinct sources whose cut side is close to (or under) own L(n)
    pick, seen = [], set()
    for S, m, tag, d, Y in cands:
        if S > Ln + 0.6 or (m, d) in seen:
            continue
        seen.add((m, d)); pick.append((S, m, tag, d, Y))
        if len(pick) >= 4:
            break
    res = []
    modes = ['load', 'corner', 'random']
    for j, (S, m, tag, d, Y) in enumerate(pick):
        left = dl - time.time()
        if left <= 0.5:
            break
        mode = modes[(seed + j) % 3]
        if mode == 'load' and left / max(1, len(pick) - j) < 0.02 * len(Y):   # LP loads cost ~0.01 s/square
            mode = 'corner'
        Z = _delete(Y, d, rng, mode)
        left = dl - time.time()
        if S < Ln - 1e-9 or j <= 1:
            res.append((n, Z.copy()))     # exact cut result (already better before compaction if S < Ln)
        # compact_rot's polish phase can overrun its limit by many seconds at n ~ 700: compact at most
        # 2 picks and only with a real budget; the exact cut results above are always returned.
        tl = 0.5 * left / max(1, min(2, len(pick)) - j) - 1.0
        if j >= 2 or tl < 2.0 + 0.01 * len(Y):
            continue
        try:
            Zc, _ = compact_rot(Z, iters=400, time_limit=tl)
            res.append((n, Zc))
        except Exception:
            pass
    return res
