"""Idea 10 / acceptance test: random multi-start compress + tighten for given n.

usage: python3 src/run_multistart.py EXP_ID SECONDS_PER_N n1 n2 ...
One process per n (pool of 10). Seeds: base seed = n*1000 + start index.
"""
import sys, os, time, math, json
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def run_n(args):
    exp_id, n, seconds = args
    from pack.relax import compress
    from pack.tighten import tighten, finalize
    import verify, store, explog
    t0 = time.time(); best = (math.inf, None, None); tries = 0
    while time.time() - t0 < seconds:
        seed = n * 1000 + tries; tries += 1
        rng = np.random.default_rng(seed)
        side = math.ceil(math.sqrt(n)) + 0.3
        X = np.c_[rng.uniform(0, side, n), rng.uniform(0, side, n), rng.uniform(-math.pi / 4, math.pi / 4, n)]
        Xc, Lc = compress(X, L0=side + 0.5)
        if Xc is None or Lc > best[0] + 0.02:
            continue
        Xt, Lt = tighten(Xc)
        if Lt < best[0]:
            best = (Lt, Xt, seed)
    Lt, Xt, seed = best
    Xf, Lf = finalize(Xt)
    r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
    saved = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2], {'method': 'multistart-compress-tighten', 'seed': seed, 'exp': exp_id}) if r.ok else None
    rec = explog.log(exp_id, 'random multi-start of our solver reaches classical records (acceptance test)',
                     'multistart: random poses -> L-BFGS compress -> SLP tighten -> 2e-12 margin', n, seed,
                     time.time() - t0, r.L_text if r.ok else None, r.ok, '', tries=tries,
                     saved=bool(saved and saved['saved']))
    return n, tries, r.L, rec['gap_to_best_known']


if __name__ == '__main__':
    exp_id, secs = sys.argv[1], float(sys.argv[2])
    ns = [int(v) for v in sys.argv[3:]]
    with Pool(min(10, len(ns))) as pool:
        for n, tries, L, gap in pool.imap_unordered(run_n, [(exp_id, n, secs) for n in ns]):
            print(f'n={n:4d} tries={tries:5d} L={L} gap={gap:+.3e}', flush=True)
