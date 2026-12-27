"""Run shape-continuation batches: soft runs -> legalize -> tighten best few -> verify -> store."""
import sys, os, time, math, json, itertools
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def soft_task(a):
    n, seed, B, mu, nu, path, noise_scale = a
    from pack import soft
    from pack.relax import repair
    soft.NOISE = noise_scale
    P, L = soft.run_cfg(n, seed, B, mu, nu, path, noise_scale)
    X, Lr = repair(P)
    return (n, seed, B, mu, nu, path, noise_scale), Lr, X


def tighten_task(a):
    key, X = a
    from pack.tighten import tighten
    Xt, Lt = tighten(X)
    return key, Lt, Xt


def campaign(exp_id, ns, runs, cfgs, top=3, hypothesis='', pool_size=10, quiet=False):
    """For each n: `runs` soft runs per config; tighten the `top` best legalized results;
    finalize with the 2e-12 margin, verify officially, store if better, log."""
    import collections
    from pack.tighten import finalize
    import verify, store, explog
    t0 = time.time()
    off = int(os.environ.get('SOFT_SEED_OFFSET', '0'))   # new seeds on each machine/run
    pool_size = int(os.environ.get('SOFT_POOL', pool_size))
    tasks = [(n, off + 7919 * n + 104729 * ci + s, B, mu, nu, path, nsc)
             for n in ns for ci, (B, mu, nu, path, nsc) in enumerate(cfgs) for s in range(runs)]
    cand = collections.defaultdict(list)
    with Pool(pool_size) as pool:
        for key, L, X in pool.imap_unordered(soft_task, tasks, chunksize=4):
            cand[key[0]].append((L, key, X))
        jobs = []
        for n in ns:
            cand[n].sort(key=lambda r: r[0])
            # keep distinct sides only
            seen, pick = [], []
            for L, key, X in cand[n]:
                if all(abs(L - s) > 1e-6 for s in seen):
                    seen.append(L); pick.append((key, X))
                if len(pick) >= top:
                    break
            jobs += pick
        tight = collections.defaultdict(list)
        for key, Lt, Xt in pool.imap_unordered(tighten_task, jobs):
            tight[key[0]].append((Lt, key, Xt))
    out = {}
    for n in ns:
        Lt, key, Xt = min(tight[n], key=lambda r: r[0])
        Xf, Lf = finalize(Xt)
        r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        meta = {'method': 'soft-harden+SLP', 'seed': key[1], 'exp': exp_id,
                'cfg': dict(B=key[2], mu=key[3], nu=key[4], path=key[5], noise=key[6])}
        sv = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2], dict(meta)) if r.ok else {'saved': False}
        rec = explog.log(exp_id, hypothesis, 'shape continuation (harden) -> repair -> SLP tighten -> margin',
                         n, key[1], time.time() - t0, r.L_text if r.ok else None, r.ok,
                         runs=runs * len(cfgs), cfg=meta['cfg'], saved=sv['saved'])
        out[n] = rec
        if not quiet:
            print(f"n={n:4d} L={r.L!r} gap={rec['gap_to_best_known']:+.3e} verified={r.ok} saved={sv['saved']}", flush=True)
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('exp'); ap.add_argument('--runs', type=int, default=64)
    ap.add_argument('--B', type=float, nargs='+', default=[1.0])
    ap.add_argument('--noise', type=float, nargs='+', default=[0.15])
    ap.add_argument('--top', type=int, default=3)
    ap.add_argument('--hyp', default='')
    ap.add_argument('ns', type=int, nargs='+')
    a = ap.parse_args()
    cfgs = [(B, 0.16, 8.0, 0, nz) for B in a.B for nz in a.noise]
    campaign(a.exp, a.ns, a.runs, cfgs, a.top, a.hyp)
