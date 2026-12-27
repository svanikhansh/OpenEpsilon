"""Own diagonal-band attack: exact-count band layouts (pack/bandseed: tilted lattice band + two upright
corner grids, bipartite MIS) at a side just above the minimum, surplus dropped, compacted with our rotating
LP compactor. Lead: forum note that large-n records use a corner-to-corner band (no code used).
usage: python3 attack_diag.py EXP --seeds K --secs T [--over d] n [n ...]"""
import sys, os, time, json, math, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def search_job(a):
    S, seed, iters = a
    from pack.bandseed import search
    return search(S, iters, np.random.default_rng(seed))


def compact_job(a):
    n, S, params, secs, seed = a
    import warnings; warnings.filterwarnings('ignore')
    from pack.bandseed import count
    from pack.compact import compact_rot, true_min_slack
    tot, X = count(S, *params, want=True)
    if tot < n:
        return n, params, None, None, None
    if tot > n:   # drop surplus: random upright squares nearest the band boundary
        rng = np.random.default_rng(seed)
        up = np.where(np.abs(X[:, 2]) < 1e-12)[0]
        q = (X[up, 0] - X[up, 1]) / math.sqrt(2) - params[4] * 0  # distance proxy to the diagonal
        cand = up[np.argsort(np.abs(q))[:max(3 * (tot - n), tot - n)]]
        X = np.delete(X, rng.choice(cand, tot - n, replace=False), axis=0)
    Z, L = compact_rot(X, iters=500, time_limit=secs)
    return n, params, L, Z, true_min_slack(Z)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exp'); ap.add_argument('ns', nargs='+', type=int)
    ap.add_argument('--seeds', type=int, default=20); ap.add_argument('--secs', type=float, default=150)
    ap.add_argument('--over', type=float, default=0.004); ap.add_argument('--iters', type=int, default=4000)
    a = ap.parse_args()
    import attack_store, explog
    st = json.load(open(f'{paths.BANK}/state.json'))
    gap = pd.read_csv(f'{paths.RESEARCH}/gap_to_records.csv').set_index('n')
    with Pool(10) as pool:
        for n in a.ns:
            t0 = time.time(); L0 = st[str(n)]['L']
            lo, hi = L0 - 0.05, L0 + 0.25
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                if max(r[0] for r in pool.map(search_job, [(mid, s, a.iters) for s in range(10)])) >= n: hi = mid
                else: lo = mid
            S = hi + a.over
            found = [r for r in pool.map(search_job, [(S, 100 + s, a.iters) for s in range(3 * a.seeds)]) if r[0] >= n]
            # distinct parameter sets, fewest surplus first
            found = sorted(found, key=lambda r: r[0])[:a.seeds]
            print(f'n={n}: min band side {hi - L0:+.4f} vs bank; {len(found)} layouts at S={S:.4f}', flush=True)
            best = None
            for _, params, L, Z, ms in pool.imap_unordered(compact_job, [(n, S, r[1], a.secs, k) for k, r in enumerate(found)]):
                if L is None: continue
                print(f'   tilt {params[0]:.3f} width {params[3]:.2f}: {L - L0:+.4e} vs bank (overlap {max(0, -ms):.0e})', flush=True)
                if ms > -5e-9 and (best is None or L < best[0]): best = (L, Z, params)
            L, Z, params = best
            res = attack_store.save(n, Z, {'method': 'diagonal band (bandseed) + compact_rot', 'exp': a.exp, 'params': list(map(float, params))}) if L < L0 - 1e-10 else {'saved': False, 'L': None}
            explog.log(a.exp, 'own diagonal band layouts + own compactor beat the bank on large n', 'attack_diag', n, 0, time.time() - t0,
                       res['L'], res['saved'], f'min band side {hi - L0:+.4f}; best compacted {L - L0:+.4e}; record {gap.loc[n, "record"] - L0:+.4e}')
            print(f'n={n}: best {L - L0:+.4e} vs bank (record {gap.loc[n, "record"] - L0:+.4e})', 'SAVED' if res['saved'] else '', flush=True)
