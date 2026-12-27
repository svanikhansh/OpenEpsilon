"""Own-only search pipeline (no public packings anywhere). Base = private/own (our code's packings).
Mechanisms researched from public work (research/public_methods.md), all re-implemented here:
  A  guillotine layouts (pack/guillo) + rotating LP compaction (pack/compact)
  B1 deletion: own(n+1) minus a loaded square, compacted            (idea: goodpjw2008 / R. Wade)
  B2 border growth: own(n) + upright L border -> n + floor(L) + floor(L+1) at side L+1, compacted
                                                                     (idea: alessandrodaldossi notes)
Every result passes verify (official metric, both CSV modes) inside store.save_if_better.
usage: python3 own_pipeline.py EXP stage [--ns a-b] [--secs T]"""
import sys, os, time, json, math, argparse, glob
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def own_L(n):
    p = f'{paths.OWN}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def own_X(n):
    return pd.read_csv(f'{paths.OWN}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)


def finish(n, X, method, exp, secs):
    """compact, finalize (margin), verify + store if better"""
    import warnings; warnings.filterwarnings('ignore')
    from pack.compact import compact_rot
    from pack.tighten import finalize
    import store
    if secs > 0:
        X, _ = compact_rot(X, iters=400, time_limit=secs)
    Xf, Lf = finalize(X)
    if Lf >= own_L(n) - 1e-12:
        return n, Lf, False, 'not better'
    r = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2], {'method': method, 'exp': exp})
    return n, Lf, r['saved'], r['reason'][:60]


def stage_a(args):
    if time.time() > float(os.environ.get('OWN_DEADLINE', 'inf')):
        return args[0], math.inf, False, 'deadline'
    n, exp, secs = args
    from pack.guillo import count, build
    L0 = own_L(n); best = None
    lo_k = max(1, int(math.floor(math.sqrt(n))) - 1)
    for k in range(lo_k, int(math.floor(L0)) + 1):
        hi = min(k + 0.999, L0)
        if hi <= k or count(hi) < n:
            continue
        lo = k + 1e-6
        if count(lo) >= n:
            hi = lo
        while hi - lo > 1e-8:
            m = 0.5 * (lo + hi)
            if count(m) >= n: hi = m
            else: lo = m
        if best is None or hi < best:
            best = hi
    if best is None or best >= L0 - 1e-9:
        return n, L0, False, 'no better guillotine'
    X, c = build(best + 2e-8)
    if len(X) > n:
        X = X[:n]
    return finish(n, X, 'guillotine + compact_rot', exp, secs)


def stage_b1(args):
    if time.time() > float(os.environ.get('OWN_DEADLINE', 'inf')):
        return args[0], math.inf, False, 'deadline'
    n, exp, secs, cands = args
    from pack.tighten import contact_loads
    X1 = own_X(n + 1)
    w = contact_loads(X1)
    order = np.argsort(-w)[:cands] if w is not None else np.arange(cands)
    best = None
    from pack.compact import compact_rot
    for i in order:
        Z, L = compact_rot(np.delete(X1, i, axis=0), iters=300, time_limit=secs)
        if best is None or L < best[0]:
            best = (L, Z)
    if best[0] >= own_L(n) - 1e-12:
        return n, best[0], False, 'not better'
    return finish(n, best[1], 'deletion from own n+1 + compact_rot', exp, 0)


def stage_b2(args):
    if time.time() > float(os.environ.get('OWN_DEADLINE', 'inf')):
        return args[0], math.inf, False, 'deadline'
    n, exp, secs = args
    X = own_X(n)
    from pack.compact import side, half_ext
    L = side(X); h = half_ext(X[:, 2], 0.0)
    X = X.copy(); X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
    S = L + 1.0
    top = [(i + 0.5, S - 0.5, 0.0) for i in range(int(math.floor(S + 1e-9)))]
    right = [(S - 0.5, j + 0.5, 0.0) for j in range(int(math.floor(L + 1e-9)))]
    Y = np.vstack([X, top, right])
    m = len(Y)
    if m > 1000 or S >= own_L(m) + 0.002:
        return m, S, False, 'border start not competitive'
    return finish(m, Y, f'border growth from own {n} + compact_rot', exp, secs)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exp'); ap.add_argument('stage', choices=['A', 'B'])
    ap.add_argument('--ns', default='1-1000'); ap.add_argument('--secs', type=float, default=60)
    ap.add_argument('--cands', type=int, default=4); ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--hours', type=float, default=1e6)
    a = ap.parse_args()
    import explog
    lo, hi = map(int, a.ns.split('-'))
    ns = list(range(lo, hi + 1))
    sc = lambda: sum(own_L(n) / math.sqrt(n) - 1 for n in range(1, 1001))
    t0 = time.time(); s0 = sc()
    print(f'own total before: {s0:.5f}', flush=True)
    os.environ['OWN_DEADLINE'] = str(time.time() + 3600 * a.hours)
    with Pool(a.procs) as pool:
        if a.stage == 'A':
            jobs = [(n, a.exp, a.secs) for n in sorted(ns, key=lambda n: -n)]
            res = pool.imap_unordered(stage_a, jobs)
            wins = 0
            for n, L, saved, why in res:
                if saved:
                    wins += 1; print(f'  A n={n}: {L:.6f} saved', flush=True)
        else:
            wins = 0
            for rd in range(a.rounds):
                jobs = []
                for n in ns:
                    m = n + int(math.floor(own_L(n) + 1e-9)) + int(math.floor(own_L(n) + 1 + 1e-9))
                    if m <= 1000 and own_L(n) + 1 < own_L(m) + 0.002:
                        jobs.append(('b2', (n, a.exp, a.secs)))
                    if n < 1000 and own_L(n + 1) < own_L(n) + 0.01:
                        jobs.append(('b1', (n, a.exp, a.secs / 2, a.cands)))
                print(f' round {rd}: {len(jobs)} jobs', flush=True)
                fn = {'b1': stage_b1, 'b2': stage_b2}
                rw = 0
                for r in [pool.apply_async(fn[k], (arg,)) for k, arg in jobs]:
                    n, L, saved, why = r.get()
                    if saved:
                        rw += 1; print(f'  B n={n}: {L:.6f} saved ({why})', flush=True)
                wins += rw
                if rw == 0:
                    break
    s1 = sc()
    explog.log(a.exp, f'own pipeline stage {a.stage} improves our own packings', f'own_pipeline {a.stage} secs={a.secs}', 0, 0,
               time.time() - t0, None, True, f'own total {s0:.5f} -> {s1:.5f} ({wins} sizes improved)')
    print(f'own total after: {s1:.5f} ({s0 - s1:.5f} gained, {wins} sizes, {time.time()-t0:.0f}s)', flush=True)
