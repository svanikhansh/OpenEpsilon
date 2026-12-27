"""Tighten our stored packings with the SLP (src/pack/tighten.py), verify, store if better.
usage: python3 src/run_tighten.py EXP_ID MAX_ITER [n ...]   (default: all non-grid, non-square n)"""
import sys, os, time, math, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def work(a):
    n, it, exp = a
    import store, verify, explog
    from pack.tighten import tighten, finalize
    t0 = time.time()
    xs, ys, an = store.load(n)
    X = np.c_[np.array(xs, float), np.array(ys, float), np.array(an, float)]
    L0 = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
    Xt, Lt = tighten(X, max_iter=it)
    Xf, Lf = finalize(Xt)
    if Lf >= L0 - 1e-12:
        return n, L0, L0, 'no gain'
    v = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
    if not v.ok:
        return n, L0, None, 'VERIFY FAIL'
    sv = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2], {'method': 'tightened', 'seed': 0, 'exp': exp})
    explog.log(exp, 'SLP tightening of our own stored packings', f'SLP max_iter={it}, 2e-12 margin', n, 0,
               time.time() - t0, v.L_text, True, f'L {L0:.9f} -> {v.L:.9f}', saved=sv['saved'])
    return n, L0, v.L, 'saved' if sv['saved'] else 'not better'


if __name__ == '__main__':
    exp, it = sys.argv[1], int(sys.argv[2])
    ns = [int(a) for a in sys.argv[3:]]
    if not ns:
        ns = [n for n in range(2, 1001) if math.isqrt(n) ** 2 != n and
              json.load(open(f'{paths.OWN}/n{n:04d}.json'))['method'] != 'grid']
    ns.sort()
    t0 = time.time(); gain = 0.0; done = 0
    with Pool(10) as pool:
        for n, L0, L1, s in pool.imap_unordered(work, [(n, it, exp) for n in ns]):
            done += 1
            if L1 is not None and s == 'saved':
                gain += (L0 - L1) / math.sqrt(n)
            if s.startswith('VERIFY'):
                print('!!', n, s, flush=True)
            if done % 50 == 0:
                print(done, '/', len(ns), f'score gain so far {gain:.4f}', f'{time.time()-t0:.0f}s', flush=True)
    print('done', len(ns), f'score gain {gain:.4f}', f'{time.time()-t0:.0f}s')
