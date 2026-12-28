"""gpu_seeded: layer-surgery and delete-one starts, compacted in large batches on CUDA (Kaggle T4 x2).

Why. On the CPU (seeded_run.py) each size gets ~3 layer-surgery children compacted by one LP each, and the
delete-one search spends most of its time screening. Here the CPU only *makes* starts (cheap geometry), and a
GPU compacts R ~ 128 replicas of them at once with our batched soft-to-rigid dynamics (mech/gpu_soft.Sim):
re-soften (tau 0 -> tau_max at fixed side), harden under pressure with decaying noise, then a batched rigid
shrink-the-box loop. The best few replicas are polished on the CPU in float64 (relax, repair, compact_rot,
SLP tighten) and finalised with the 2e-12 margin. Every replica of a start gets its own noise level and
pressure, so one start is explored 128 / len(starts) ways instead of once.

Pieces (all ours; idea credits in mech/layer_surgery.py, mech/delete_hop.py, mech/gpu_soft.py):
  make_starts(n, sources, src_n1, seconds, seed)   CPU: trimmed layer-surgery children + delete-one children
  gpu_relax(B, starts, R, rng, deadline)           GPU: one batched wave, returns poses, sides, energies
  improve(n, starts, seconds, seed, B)             GPU wave(s) + CPU polish of the best; (X, L) or (None, inf)
"""
import math, time
import numpy as np

from mech import layer_surgery as ls
from mech import gpu_soft as gs


def _key(X):
    return round(float(ls.side(X)), 6)


def make_starts(n, sources, src_n1, seconds, seed, k=24, drops=10):
    """sources {m: X} with m > n (layer surgery), src_n1 the n+1 packing (delete-one). Returns up to k starts
    of exactly n squares, best side first, distinct sides; tags in a parallel list."""
    import warnings; warnings.filterwarnings('ignore')
    rng = np.random.default_rng(seed)
    t0 = time.time(); deadline = t0 + seconds
    pool = []
    for m, X in sorted(sources.items()):
        if time.time() > deadline:
            break
        for Y in ls.states(X, deadline=deadline):
            if len(Y) >= n:
                for _ in range(2 if len(Y) > n else 1):          # trims are random: two variants
                    Z = ls.trim(Y, n, rng)
                    pool.append((ls.side(Z), f'layer:{m}', Z))
    if src_n1 is not None and len(src_n1) == n + 1:
        t = np.mod(src_n1[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
        tilted = np.where(np.abs(t) > 1e-3)[0]
        cand = list(rng.permutation(tilted)[:drops // 2]) + list(rng.permutation(n + 1)[:drops - drops // 2])
        for i in dict.fromkeys(int(c) for c in cand):
            Z = np.delete(src_n1, i, axis=0)
            pool.append((ls.side(Z), f'drop:{i}', Z))
    pool.sort(key=lambda z: z[0])
    out, tags, seen = [], [], set()
    for L, tag, Z in pool:
        kk = (_key(Z), tag.split(':')[0])
        if kk in seen and tag.startswith('layer'):
            continue
        seen.add(kk); out.append(Z); tags.append(tag)
        if len(out) >= k:
            break
    return out, tags


def gpu_relax(B, starts, R, rng, deadline, tau_max=0.22, Bs=None):
    """One batched warm wave over replicas of `starts` (round robin). Returns X (R, n, 3), S (R,), E (R,), owner (R,)."""
    n = len(starts[0]); R = max(R, len(starts))
    P = np.empty((R, n, 3)); L0 = np.empty(R); owner = np.arange(R) % len(starts)
    for r in range(R):
        X = gs._centred(np.array(starts[owner[r]], dtype=float))
        X[:, 2] = gs._wrap(X[:, 2])
        P[r] = X; L0[r] = gs._side_np(X)
    jit = (np.arange(R) >= len(starts)).astype(float)[:, None]   # first copy of every start unjittered
    P[:, :, :2] += rng.normal(0, 1e-3, (R, n, 2)) * jit[:, :, None]
    P[:, :, 2] += rng.normal(0, 1e-3, (R, n)) * jit
    ns = np.array([0.0, 0.04, 0.15, 0.4])[np.arange(R) % 4]
    mu = 0.08 * np.exp(rng.uniform(-0.5, 0.5, R))
    sim = gs.Sim(B, n, R, P, L0, mu, ns)
    if Bs is None:                                               # schedule length from a timing probe
        t = time.time()
        for _ in range(10):
            sim.step(0.0, 0.0, 0.0, dynamic_L=False)
        if B.kind == 'torch' and B.dev.type == 'cuda':
            B.t.cuda.synchronize(B.dev)
        dt = (time.time() - t) / 10
        Bs = float(min(1.0, max(0.03, 0.8 * (deadline - time.time()) / dt / (7500 + 24 * 120))))
    nA, nM, nS = int(1000 * Bs), int(5000 * Bs), int(1500 * Bs)
    sched = [(tau_max * u, 0.0, 0.032 * u, False) for u in np.arange(nA) / max(nA, 1)]
    sched += [(tau_max * (1 - u), 1.0, 0.032 * (1 - u), True) for u in np.arange(nM) / max(nM, 1)]
    sched += [(0.0, 10.0 ** (-4 * u), 0.0, True) for u in np.arange(nS) / max(nS, 1)]
    for k, (tau, press, noise, dyn) in enumerate(sched):
        sim.step(tau, press, noise, dynamic_L=dyn)
        if (k & 255) == 0 and time.time() > deadline:
            break
    sim.shrink(max(4, int(24 * min(1.0, Bs) + 0.5)), 120, deadline=deadline + 0.1 * max(1.0, deadline - time.time()))
    X = sim.poses()
    S = B.tonp(gs.box_sides(B, sim.P, R, n)[0])
    E = B.tonp(gs.energy(B, sim.P, sim.L + 0.0, sim.I, sim.J, 0.0, R, n)[0])
    return X, S, E, owner, Bs


def polish(X, time_limit):
    """float32 GPU poses -> float64: repair the tiny overlaps, then compact_rot (time-limited), then finalise."""
    from pack.relax import repair
    from pack.compact import compact_rot
    from pack.tighten import finalize
    Y = gs._centred(np.ascontiguousarray(X, dtype=float)); Y[:, 2] = gs._wrap(Y[:, 2])
    Y, _ = repair(Y)
    Z, _ = compact_rot(Y, iters=300, time_limit=time_limit)
    return finalize(Z)


def cpu_baseline(starts, n, seconds):
    """the CPU line's own step (seeded_run): compact the best starts with compact_rot; best (X, L) or (None, inf)"""
    from pack.compact import compact_rot
    from pack.tighten import finalize
    best = (None, math.inf)
    t0 = time.time(); k = min(2, len(starts))
    for i in range(k):
        tl = max(2.0, (seconds - (time.time() - t0)) / (k - i))
        try:
            Zf, L = finalize(compact_rot(np.array(starts[i], float), iters=300, time_limit=tl)[0])
        except Exception:
            continue
        if len(Zf) == n and L < best[1]:
            best = (Zf, L)
    return best


def improve(n, starts, seconds, seed, B, R=None, top_k=3, tau_max=0.08, log=None):
    """GPU wave(s) for ~65% of the time, then CPU polish of the top_k distinct replicas.
    Returns (X, L, info) with X finalised (2e-12 margin), or (None, inf, info)."""
    t0 = time.time(); rng = np.random.default_rng(seed)
    R = R or gs.default_R(B, n)
    gpu_end = t0 + 0.65 * seconds
    pool, waves = [], 0
    while waves == 0 or time.time() < gpu_end - 10:
        X, S, E, owner, Bs = gpu_relax(B, starts, R, rng, gpu_end, tau_max=tau_max * (1 + waves))
        waves += 1
        score = S + 10.0 * np.sqrt(np.maximum(E, 0.0))
        for r in np.argsort(score)[:4 * top_k]:
            pool.append((float(score[r]), X[r]))
        if Bs < 1.0:
            break
    pool.sort(key=lambda z: z[0])
    chosen, seen = [], set()
    for sc, X in pool:
        if round(sc, 6) not in seen:
            seen.add(round(sc, 6)); chosen.append(X)
        if len(chosen) >= top_k:
            break
    best = (None, math.inf)
    for i, X in enumerate(chosen):
        tl = max(2.0, (seconds - (time.time() - t0)) / (len(chosen) - i))
        try:
            Zf, Lz = polish(X, tl)
        except Exception:
            continue
        if len(Zf) == n and Lz < best[1]:
            best = (Zf, Lz)
    info = {'waves': waves, 'R': R, 'starts': len(starts), 'secs': round(time.time() - t0, 1),
            'soft_best': round(pool[0][0], 6) if pool else None}
    if log:
        log(f'n={n} gpu {info} L={best[1]:.6f}')
    return best[0], best[1], info
