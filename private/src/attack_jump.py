"""Attack: n+1 minus one square, then global SLP compaction (+ optional hopper), for gap sizes.
Seeds come from the bank (public packings); the search and compaction are ours.
usage: python3 private/src/attack_jump.py EXP TOP_K CANDIDATES [n ...]"""
import sys, os, time, json, math
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def bank(n):
    return pd.read_csv(f'{paths.BANK}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)


def bank_L(n):
    return json.load(open(f'{paths.BANK}/state.json'))[str(n)]['L']


def job(a):
    n, k, drop = a
    from pack.tighten import tighten, scale_to_margin
    t = time.time()
    X = bank(n + k)
    keep = np.setdiff1d(np.arange(len(X)), drop)
    Y = scale_to_margin(X[keep], 0.0)
    Z, L = tighten(Y, max_iter=200)
    return n, k, tuple(int(v) for v in np.atleast_1d(drop)), L, Z, time.time() - t


if __name__ == '__main__':
    from pack.tighten import contact_loads
    import attack_store, explog
    exp, K, C = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    gap = pd.read_csv(f'{paths.RESEARCH}/gap_to_records.csv').set_index('n')
    ns = [int(v) for v in sys.argv[4:]] or list(gap[gap.score_gap > 1e-11].sort_values('score_gap', ascending=False).index[:K])
    jobs = []
    for n in ns:
        if n + 1 > 1000:
            continue
        X = bank(n + 1)
        w = contact_loads(X)
        # candidates: most loaded squares (critical chains) plus random others for diversity
        order = list(np.argsort(-w)[:C // 2]) + list(np.random.default_rng(n).choice(len(X), C - C // 2, replace=False))
        jobs += [(n, 1, int(i)) for i in dict.fromkeys(order)]
    print(len(ns), 'sizes,', len(jobs), 'jobs', flush=True)
    best = {}
    t0 = time.time()
    with Pool(10) as pool:
        for n, k, drop, L, Z, dt in pool.imap_unordered(job, jobs, chunksize=1):
            if n not in best or L < best[n][0]:
                best[n] = (L, Z, drop)
    for n in ns:
        if n not in best:
            continue
        L, Z, drop = best[n]
        L0 = bank_L(n); rec = gap.loc[n, 'record']
        res = attack_store.save(n, Z, {'method': 'jump n+1 minus 1 + SLP', 'exp': exp, 'drop': drop}) if L < L0 - 1e-10 else None
        explog.log(exp, 'n+1 minus one square + SLP compaction beats the public packing on gap sizes',
                   'bank(n+1) minus loaded/random square, SLP tighten', n, 0, time.time() - t0,
                   None if res is None else res['L'], bool(res and res['saved']),
                   f'best {L:.9f} vs public {L0:.9f} (record {rec:.9f})')
        print(f'n={n}: best {L - L0:+.3e} vs public, record at {rec - L0:+.3e}', 'SAVED' if res and res['saved'] else '', flush=True)
    print(f'{time.time()-t0:.0f}s')
