"""Full attack loop for a set of gap sizes (local or on Kaggle).
For each n (largest record gap first): seeds = bank(n) and the best few 'n+1 minus one square'
compactions; each seed gets our cluster hopper for its time share; any verified improvement is
written to private/attack (attack_store.save). Time-boxed; checkpoint = files in private/attack.
usage: python3 attack_run.py EXP --minutes-per-n M --jump-cands C [--slice i/k] [--top K] [n ...]"""
import sys, os, time, json, math, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def bank(n):
    return pd.read_csv(f'{paths.BANK}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)


def best_L(n):
    L = json.load(open(f'{paths.BANK}/state.json'))[str(n)]['L']
    jp = f'{paths.ATTACK}/n{n:04d}.json'
    return min(L, json.load(open(jp))['L']) if os.path.exists(jp) else L


def current(n):
    p = f'{paths.ATTACK}/n{n:04d}.csv'
    return pd.read_csv(p)[['x', 'y', 'angle']].values.astype(float) if os.path.exists(p) else bank(n)


def jump(a):
    n, i = a
    from pack.tighten import tighten, scale_to_margin
    X = bank(n + 1)
    Y = scale_to_margin(np.delete(X, i, axis=0), 0.0)
    return tighten(Y, max_iter=200)


def hop(a):
    n, X, seconds, seed = a
    from pack.tighten import tighten
    from pack.hopper import Hopper   # own code only (no public search tools)
    X, _ = tighten(X, max_iter=100)
    H = Hopper(X, seed=seed)
    H.run(seconds)
    return H.X, H.L, dict(H.stats, engine='own')

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exp'); ap.add_argument('ns', nargs='*', type=int)
    ap.add_argument('--minutes-per-n', type=float, default=10); ap.add_argument('--jump-cands', type=int, default=20)
    ap.add_argument('--slice', default='0/1'); ap.add_argument('--top', type=int, default=279)
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--hours', type=float, default=1e9)
    a = ap.parse_args()
    import attack_store, explog
    from pack.tighten import contact_loads
    gap = pd.read_csv(f'{paths.RESEARCH}/gap_to_records.csv').set_index('n')
    ns = a.ns or list(gap[gap.score_gap > 1e-11].sort_values('score_gap', ascending=False).index[:a.top])
    si, sk = map(int, a.slice.split('/')); ns = ns[si::sk]
    t_end = time.time() + 3600 * a.hours
    with Pool(a.procs) as pool:
        for n in ns:
            if time.time() > t_end:
                break
            t0 = time.time(); L0 = best_L(n)
            seeds = [current(n)]
            if n < 1000 and a.jump_cands > 0:
                X1 = bank(n + 1); w = contact_loads(X1)
                cands = list(dict.fromkeys(list(np.argsort(-w)[:a.jump_cands // 2]) +
                                           list(np.random.default_rng(n).choice(n + 1, a.jump_cands - a.jump_cands // 2, replace=False))))
                res = sorted(pool.map(jump, [(n, int(i)) for i in cands]), key=lambda r: r[1])
                seeds += [Z for Z, L in res[:max(1, a.procs - 1)]]
            secs = 60 * a.minutes_per_n
            out = pool.map(hop, [(n, seeds[k % len(seeds)], secs, 1000 * n + k) for k in range(a.procs)])
            X, L, stt = min(out, key=lambda r: r[1])
            saved = attack_store.save(n, X, {'method': 'jump+own hopper', 'exp': a.exp}) if L < L0 - 1e-10 else {'saved': False, 'L': None}
            wins = sum(o[2]['wins'] for o in out); trials = sum(o[2]['trials'] for o in out)
            explog.log(a.exp, 'jump seeds + own force-guided hopper improve gap sizes', 'attack_run', n, 0,
                       time.time() - t0, saved['L'], saved['saved'], f'best {L - L0:+.3e} vs start; record {gap.loc[n, "record"] - L0:+.3e}; '
                       f'{wins} hopper wins / {trials} trials')
            print(f'n={n}: {L - L0:+.3e} (record {gap.loc[n, "record"] - L0:+.3e}) hopper wins {wins}/{trials}',
                  'SAVED' if saved['saved'] else '', flush=True)
