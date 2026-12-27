"""Own L-band attack: enumerate tilted-strip L designs (pack/strip, generalised Kearney-Shiu) whose count
reaches n at side S slightly above the minimum, drop the surplus squares, compact with our rotating LP
compactor (pack/compact.compact_rot), verify, save wins to private/attack.
usage: python3 attack_band.py EXP [--top K] [--designs D] [--slack s] [--secs T] [n ...]"""
import sys, os, time, json, math, argparse
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def designs(S, n):
    """all (kind, m1, m2, count) with count >= n at side S"""
    from pack.strip import strip_count
    k = int(math.floor(S + 1e-12)); d = S - k
    tmp = np.zeros(6); out = []
    A = {m1: strip_count(S, m1 + d, tmp) for m1 in range(1, k)}
    for m1 in range(1, k):
        tot = k * (k - m1) + A[m1]
        if tot >= n: out.append((1, m1, 0, tot))
        for m2 in range(1, k):
            tot = (k - m2) * (k - m1) + A[m1] + strip_count(float(k - m1), m2 + d, tmp)
            if tot >= n: out.append((2, m1, m2, tot))
    return sorted(out, key=lambda t: -t[3])


def build(S, kind, m1, m2, slack=1e-9):
    from pack.strip import strip_count, strip_squares
    k = int(math.floor(S + 1e-12)); d = S - k
    H1 = m1 + d + slack
    des1 = np.zeros(6); strip_count(S, H1, des1)
    sq = list(strip_squares(S, H1, des1))
    if kind == 1:
        sq += [(i + 0.5, H1 + r + 0.5, 0.0) for r in range(k - m1) for i in range(k)]
    else:
        H2 = m2 + d + slack; W2 = float(k - m1)
        des2 = np.zeros(6); strip_count(W2, H2, des2)
        sq += [(S - y, H1 + x, a + math.pi / 2) for (x, y, a) in strip_squares(W2, H2, des2)]
        sq += [(i + 0.5, H1 + r + 0.5, 0.0) for r in range(k - m1) for i in range(k - m2)]
    return np.array(sq, float)


def job(a):
    n, S, des, drop_seed, secs = a
    import warnings; warnings.filterwarnings('ignore')
    from pack.compact import compact_rot, true_min_slack
    X = build(S, *des[:3])
    if len(X) > n:   # drop surplus squares: random grid squares near the strip boundary (they free shear room)
        rng = np.random.default_rng(drop_seed)
        up = np.where(np.abs(X[:, 2]) < 1e-9)[0]
        pick = rng.choice(up if len(up) >= len(X) - n else np.arange(len(X)), len(X) - n, replace=False)
        X = np.delete(X, pick, axis=0)
    t = time.time()
    Z, L = compact_rot(X, iters=400, time_limit=secs)
    return n, des, drop_seed, L, Z, true_min_slack(Z), time.time() - t


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('exp'); ap.add_argument('ns', nargs='*', type=int)
    ap.add_argument('--top', type=int, default=10); ap.add_argument('--designs', type=int, default=10)
    ap.add_argument('--drops', type=int, default=1); ap.add_argument('--slack', type=float, default=0.02)
    ap.add_argument('--secs', type=float, default=120)
    a = ap.parse_args()
    import attack_store, explog
    st = json.load(open(f'{paths.BANK}/state.json'))
    gap = pd.read_csv(f'{paths.RESEARCH}/gap_to_records.csv').set_index('n')
    ns = a.ns or list(gap[gap.score_gap > 1e-11].sort_values('score_gap', ascending=False).index[:a.top])
    jobs = []
    for n in ns:
        # smallest S (bisection) where some design reaches n, then + slack for compaction room
        k = int(math.floor(st[str(n)]['L']))
        lo, hi = k + 1e-6, k + 0.999
        if not designs(hi, n):
            k += 1; lo, hi = k + 1e-6, k + 0.999
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if designs(mid, n): hi = mid
            else: lo = mid
        S = hi + a.slack
        D = designs(S, n)[:a.designs]
        print(f'n={n}: bank {st[str(n)]["L"]:.5f}  min design side {hi:.5f} ({hi - st[str(n)]["L"]:+.4f}), {len(D)} designs at S={S:.4f}', flush=True)
        jobs += [(n, S, des, s, a.secs) for des in D for s in range(a.drops)]
    best = {}
    t0 = time.time()
    with Pool(10) as pool:
        for n, des, ds, L, Z, ms, dt in pool.imap_unordered(job, jobs):
            L0 = st[str(n)]['L']
            print(f'  n={n} design {des} drop{ds}: {L - L0:+.4e} vs bank  (overlap {max(0, -ms):.0e}, {dt:.0f}s)', flush=True)
            if ms > -5e-9 and (n not in best or L < best[n][0]):
                best[n] = (L, Z, des)
    for n, (L, Z, des) in best.items():
        L0 = st[str(n)]['L']
        res = attack_store.save(n, Z, {'method': f'L-band design {des} + compact_rot', 'exp': a.exp}) if L < L0 - 1e-10 else {'saved': False, 'L': None}
        explog.log(a.exp, 'own L-band strip designs + own rotating compactor beat the bank', 'attack_band', n, 0, time.time() - t0,
                   res['L'], res['saved'], f'best {L - L0:+.4e} vs bank with {des}; record {gap.loc[n, "record"] - L0:+.4e}')
        print(f'n={n}: best {L - L0:+.4e} vs bank (record {gap.loc[n, "record"] - L0:+.4e})', 'SAVED' if res['saved'] else '', flush=True)
