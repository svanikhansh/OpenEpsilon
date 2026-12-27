"""Test / benchmark for mech/hopper_fast (writes only to the scratch dir given by --out).
  python3 mech/tests_hopper_fast.py consistency 300 600
  python3 mech/tests_hopper_fast.py rate 300 600 --secs 60
  python3 mech/tests_hopper_fast.py run 300 --secs 180
"""
import sys, os, time, json, argparse, warnings
import numpy as np, pandas as pd
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from mech import hopper_fast as hf
from pack.compact import side, compact_rot
from pack.tighten import finalize


def own(n):
    X = pd.read_csv(f'{paths.OWN}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)
    return X, float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])


def jammed(n, out):
    p = f'{out}/pre_{n}.npy'
    if os.path.exists(p):
        return np.load(p)
    X, _ = own(n)
    Z, _ = compact_rot(X, iters=200, time_limit=30)
    Z = finalize(Z)[0]
    np.save(p, Z)
    return Z


def consistency(ns, out):
    for n in ns:
        M = hf.Model(jammed(n, out))
        rng = np.random.default_rng(1)
        worst = 0.0
        for _ in range(20):
            c0 = M.X[rng.integers(n), :2]
            S = np.where(np.hypot(*(M.X[:, :2] - c0).T) < 4.0)[0]
            v, _ = M.bound(M.X.copy(), S)
            worst = max(worst, M.v0 - v)
        print(f'n={n} v0={M.v0:.3e}  max(v0 - LR(old pose)) over 20 windows = {worst:.2e} (must be >= 0, ~0)')


def rate(ns, secs, out):
    from pack.hopper import Hopper
    for n in ns:
        X = jammed(n, out)
        H = hf.FastHopper(X, seed=0, compact_secs=20)
        t = time.time(); H.run(secs); dt = time.time() - t
        s = H.stats
        print(f'n={n} FAST  {s["trials"]} trials in {dt:.0f}s = {s["trials"]/dt:.1f}/s; relaxed {s["relaxed"]}, '
              f'local pass {s["local_pass"]}, global pass {s["global_pass"]}, compactions {s["compactions"]}, '
              f'wins {s["wins"]}; time relax {s["t_relax"]:.1f} local {s["t_local"]:.1f} global {s["t_global"]:.1f} '
              f'compact {s["t_compact"]:.1f} reset {s["t_reset"]:.1f}; L {side(X):.9f} -> {H.L:.9f}', flush=True)
        O = Hopper(X, seed=0)
        t = time.time(); O.run(secs); dt = time.time() - t
        print(f'n={n} OLD   {O.stats["trials"]} trials in {dt:.0f}s = {O.stats["trials"]/dt:.2f}/s; fit {O.stats["fit"]} '
              f'wins {O.stats["wins"]}; L {side(X):.9f} -> {O.L:.9f}', flush=True)


def run_check(ns, secs, out, seed=0):
    from verify import verify_packing
    for n in ns:
        _, Lown = own(n)
        t = time.time(); cands = hf.run(n, secs, seed, paths.OWN); dt = time.time() - t
        info = getattr(hf.run, 'last', {})
        line = f'n={n} own {Lown:.12f} start(fin) {info.get("L_start", 0):.12f} precompact {info.get("L_precompact", 0):.12f} ' \
               f'end {info.get("L_end", 0):.12f} secs {dt:.0f} stats {info.get("stats")}'
        for m, X in cands:
            Xf, Lf = finalize(X)
            v = verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            np.save(f'{out}/cand_{m}_s{seed}.npy', Xf)
            line += f'\n   cand m={m} L_final {Lf:.12f} gain {Lown - Lf:.3e} verify ok={v.ok} L={float(v.L):.12f}'
        if not cands:
            line += '\n   no candidate'
        print(line, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode'); ap.add_argument('ns', nargs='+', type=int)
    ap.add_argument('--secs', type=float, default=60); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default='/private/tmp/claude-501/s/911471947173/scratchpad/mech_hopper_fast')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {'consistency': lambda: consistency(a.ns, a.out), 'rate': lambda: rate(a.ns, a.secs, a.out),
     'run': lambda: run_check(a.ns, a.secs, a.out, a.seed)}[a.mode]()
