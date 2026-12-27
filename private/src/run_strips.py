"""Strip enumerator across all sizes: analytic min delta -> build -> margin -> verify -> store.
usage: python3 src/run_strips.py EXP_ID [--tighten SECONDS] [n ...]"""
import sys, os, time, math
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TIGHT = int(os.environ.get('STRIP_TIGHT', '0'))


def work(n):
    from pack.strip import min_delta, build_square
    from pack.tighten import tighten, finalize
    import verify, store, explog
    t0 = time.time()
    k = math.isqrt(n); r = n - k * k
    if r == 0:
        return n, None, 'square'
    res = min_delta(k, r, tol=1e-10)
    if res is None:
        return n, None, 'no strip below k+1'
    d = res[0]
    X, cnt = build_square(k, d, slack=1e-9)
    if len(X) < n:
        return n, None, f'built {len(X)} < n'
    X = X[:n]
    if TIGHT:
        X, _ = tighten(X, max_iter=TIGHT)
    Xf, Lf = finalize(X)
    v = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
    sv = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2],
                              {'method': 'strip' + ('+SLP' if TIGHT else ''), 'seed': 0, 'exp': sys.argv[1],
                               'design': res[1].tolist()}) if v.ok else {'saved': False}
    explog.log(sys.argv[1], 'strip enumerator for every size (submission build)',
               'analytic tilted-column strip / L design, built, 2e-12 margin' + (', SLP' if TIGHT else ''),
               n, 0, time.time() - t0, v.L_text if v.ok else None, v.ok, '', saved=sv['saved'])
    return n, v.L if v.ok else None, 'saved' if sv['saved'] else ('not better' if v.ok else 'VERIFY FAIL')


if __name__ == '__main__':
    args = sys.argv[2:]
    if args and args[0] == '--tighten':
        os.environ['STRIP_TIGHT'] = args[1]; TIGHT = int(args[1]); args = args[2:]
    ns = [int(a) for a in args] or list(range(2, 1001))
    ns.sort(key=lambda n: -n)  # big first for load balance
    import collections
    st = collections.Counter()
    t0 = time.time()
    with Pool(10) as pool:
        for i, (n, L, s) in enumerate(pool.imap_unordered(work, ns)):
            st[s.split(' ')[0]] += 1
            if s.startswith('VERIFY') or s.startswith('built'):
                print('!!', n, s, flush=True)
            if i % 100 == 0:
                print(i, dict(st), f'{time.time()-t0:.0f}s', flush=True)
    print('done', dict(st), f'{time.time()-t0:.0f}s')
