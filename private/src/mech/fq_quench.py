"""fq_quench: run Evan Daniel's fq engine (vendored, MIT; private/vendor/evand_fq) on a packing.

fq is a PHR augmented-Lagrangian quench with a free separating line per pair (L-BFGS), then an SLP polish and an
exact SAT repair; `--hops K` adds its own basin hopping (kick k squares by sigma, re-quench, keep the best).
This wrapper only converts formats and calls the binary; our finalize + store do the margin and the verification.

  run(n, seconds, seed, own_dir)      mechanism interface: seed from our own packing (results count as ours)
  quench(X, seconds, seed, extra)     X = (n, 3) centres and angles (rad); returns X or None

CLI (public seeds, results to private/attack, compared with the bank):
  python3 private/src/mech/fq_quench.py --src bank --ns 300-1000 --secs 60 --procs 10
"""
import os, sys, json, math, subprocess, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import paths  # noqa: E402

FQ = os.path.join(paths.PRIVATE, 'vendor', 'evand_fq', 'target', 'release', 'fq')


def _half(t):
    return 0.5 * (np.abs(np.cos(t)) + np.abs(np.sin(t)))


def quench(X, seconds=60, seed=1, extra=()):
    """X: (n, 3) array of x, y, angle (rad). Returns the quenched X (same layout) or None."""
    X = np.asarray(X, float)
    n = len(X)
    h = _half(X[:, 2])
    x0, y0 = (X[:, 0] - h).min(), (X[:, 1] - h).min()
    s = max((X[:, 0] + h).max() - x0, (X[:, 1] + h).max() - y0)
    with tempfile.TemporaryDirectory(prefix='fq_') as d:
        a, b = os.path.join(d, 'in.txt'), os.path.join(d, 'out.txt')
        with open(a, 'w') as f:
            f.write(f'{n} {s:.17g}\n')
            for (x, y, t) in X:
                f.write(f'{x - x0:.17g} {y - y0:.17g} {math.degrees(t):.15g}\n')
        cmd = [FQ, 'quench', '--in', a, '--out', b, '--seed', str(seed), '--deadline', str(seconds), *map(str, extra)]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=seconds * 3 + 60)
        except subprocess.TimeoutExpired:
            return None
        if r.returncode or not os.path.exists(b):
            return None
        rows = open(b).read().split('\n')
        m, _ = rows[0].split()
        Y = np.array([[float(v) for v in ln.split()[:3]] for ln in rows[1:1 + int(m)]])
    Y[:, 2] = np.radians(Y[:, 2])
    return Y


def side(X):
    h = _half(X[:, 2])
    return max((X[:, 0] + h).max() - (X[:, 0] - h).min(), (X[:, 1] + h).max() - (X[:, 1] - h).min())


# Settings tried per call (seed picks one): a plain re-quench, a loosen-and-recompress, and fq's own basin hopping.
PLANS = [
    ('--loosen', '1.0', '--flip-top', '64', '--pit', '600'),
    ('--loosen', '1.02'),
    ('--loosen', '1.0', '--hops', '40', '--hop-k', '3', '--hop-sigma', '0.02'),
    ('--loosen', '1.0', '--hops', '40', '--hop-k', '6', '--hop-sigma', '0.04'),
]


def load_csv(path):
    import pandas as pd
    df = pd.read_csv(path, dtype=str)
    return np.c_[df.x.astype(float), df.y.astype(float), df.angle.astype(float)]


def run(n, seconds, seed, own_dir):
    X = load_csv(f'{own_dir}/n{n:04d}.csv')
    Y = quench(X, seconds, seed, PLANS[seed % len(PLANS)])
    return [(n, Y)] if Y is not None else []


# ---------------------------------------------------------------- public-seeded runs (private/attack)
def _bank_L(n):
    return float(json.load(open(f'{paths.PROJECT}/submissions/bank/state.json'))[str(n)]['L'])


def _job(a):
    n, secs, seed, src = a
    from pack.tighten import finalize
    import store
    seedfile = f'{paths.ATTACK}/fq/n{n:04d}.csv'
    if not os.path.exists(seedfile):
        seedfile = f'{paths.PROJECT}/submissions/bank/n{n:04d}.csv' if src == 'bank' else f'{paths.OWN}/n{n:04d}.csv'
    X = load_csv(seedfile)
    plan = PLANS[seed % len(PLANS)]
    Y = quench(X, secs, seed, plan)
    if Y is None:
        return n, None, 'fq failed'
    try:
        Yf, Lf = finalize(Y)
    except Exception as e:
        return n, None, f'finalize {e!r}'[:80]
    ref = min(_bank_L(n), side(X))
    if Lf >= ref - 1e-12:
        return n, None, f'no gain ({Lf - ref:+.2e})'
    r = store.save_if_better(n, Yf[:, 0], Yf[:, 1], Yf[:, 2],
                             {'method': 'fq_quench (Evan Daniel, vendored)', 'seed_from': src, 'plan': ' '.join(plan)},
                             own_dir=f'{paths.ATTACK}/fq')
    return n, (r['L'] if r['saved'] else None), 'saved' if r['saved'] else 'store refused'


if __name__ == '__main__':
    import argparse
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', choices=['bank', 'own'], default='bank')
    ap.add_argument('--ns', required=True); ap.add_argument('--secs', type=float, default=60)
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    ns = []
    for part in a.ns.split(','):
        lo, _, hi = part.partition('-'); ns += list(range(int(lo), int(hi or lo) + 1))
    os.makedirs(f'{paths.ATTACK}/fq', exist_ok=True)
    with Pool(a.procs) as pool:
        for n, L, msg in pool.imap_unordered(_job, [(n, a.secs, a.seed + k, a.src) for k, n in enumerate(ns)]):
            print(f'n={n} {msg}' + (f' L={L}' if L else ''), flush=True)
