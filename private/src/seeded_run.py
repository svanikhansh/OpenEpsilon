"""seeded_run: our layer_surgery and delete_hop on our own packings plus a fixed 25 % pool of public packings.

Two tracked lines (user, 2026-12-28: "take some public packings, not all"):
  own/            our code on our own packings only (unchanged rules).
  attack/seeded/  our code on own + POOL starting points. A pool packing is never output as it is: for target n
                  the sources are other sizes (n+1 for delete_hop, n+1 .. n+2 sqrt(n)+8 for layer_surgery), and a
                  result is kept only if it beats both our own L(n) and the seeded line's L(n).
POOL = a fixed random 25 % of the sizes 2..1000 (numpy seed 2026), the public packing from submissions/bank where
the bank holds a public one, written to attack/pool_sizes.json. A result below the bank's L(n) is a new record.

usage: python3 private/src/seeded_run.py --ns 300-1000 --secs 300 --procs 10 [--order gap]
"""
import os, sys, json, math, time, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402

SEEDED = os.path.join(paths.ATTACK, 'seeded')
BANK = os.path.join(paths.PROJECT, 'submissions', 'bank')


def pool():
    f = os.path.join(paths.ATTACK, 'pool_sizes.json')
    if not os.path.exists(f):
        rng = np.random.default_rng(2026)
        ns = sorted(int(v) for v in rng.choice(np.arange(2, 1001), 250, replace=False))
        os.makedirs(paths.ATTACK, exist_ok=True)
        json.dump({'rule': 'fixed random 25% of sizes 2..1000, numpy seed 2026', 'sizes': ns}, open(f, 'w'))
    return set(json.load(open(f))['sizes'])


def L_of(d, n):
    p = f'{d}/n{n:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def source(m, P, bank_state):
    """best starting packing of size m available to the seeded line: own, seeded, or the pool's public one"""
    from mech.layer_surgery import load
    best = (L_of(paths.OWN, m), f'{paths.OWN}/n{m:04d}.csv')
    ls = L_of(SEEDED, m)
    if ls < best[0]:
        best = (ls, f'{SEEDED}/n{m:04d}.csv')
    if m in P and bank_state[str(m)]['source'] != 'own' and bank_state[str(m)]['L'] < best[0]:
        best = (bank_state[str(m)]['L'], f'{BANK}/n{m:04d}.csv')
    lp = L_of(os.path.join(paths.ATTACK, 'pool'), m)          # newer public packings, pool sizes only, verified
    if m in P and lp < best[0]:
        best = (lp, os.path.join(paths.ATTACK, 'pool', f'n{m:04d}.csv'))
    return load(best[1])


def tilted(X):
    t = np.mod(np.asarray(X)[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4
    return int((np.abs(t) > 1e-3).sum())


def job(a):
    n, secs, seed = a
    import warnings; warnings.filterwarnings('ignore')
    from mech import layer_surgery, delete_hop
    from pack.tighten import finalize
    import store
    P = pool()
    bs = json.load(open(f'{BANK}/state.json'))
    ref = min(L_of(paths.OWN, n), L_of(SEEDED, n))
    out = []
    hi = min(1000, n + int(2 * math.sqrt(n)) + 8)
    # layer surgery needs tilted rows: a plain grid source can only give a whole-number side
    srcs = {m: source(m, P, bs) for m in range(n + 1, hi + 1)}
    srcs = {m: X for m, X in srcs.items() if tilted(X) >= 4}
    share = 0.55 if srcs else 0.0
    if srcs:
        try:
            X, L = layer_surgery.improve(n, srcs, share * secs, seed)
            if X is not None:
                out.append(('layer_surgery', X, L))
        except Exception as e:
            out.append(('layer_surgery', None, repr(e)[:80]))
    if n < 1000:
        try:
            X, L, _ = delete_hop.improve(source(n + 1, P, bs), (1 - share) * secs, seed)
            if X is not None:
                out.append(('delete_hop', X, L))
        except Exception as e:
            out.append(('delete_hop', None, repr(e)[:80]))
    msgs = []
    for mech, X, L in out:
        if X is None:
            msgs.append(f'{mech} error {L}'); continue
        try:
            Xf, Lf = finalize(X)
        except Exception:
            continue
        if Lf < ref - 1e-12:
            r = store.save_if_better(n, Xf[:, 0], Xf[:, 1], Xf[:, 2],
                                     {'method': mech, 'line': 'seeded (own + 25% public pool)', 'seed': seed},
                                     own_dir=SEEDED)
            if r['saved']:
                ref = Lf
                msgs.append(f'{mech} SAVED {Lf:.6f} (bank {bs[str(n)]["L"]:.6f}{", NEW RECORD" if Lf < bs[str(n)]["L"] - 1e-12 else ""})')
                continue
        msgs.append(f'{mech} {Lf:.6f}')
    return n, msgs


if __name__ == '__main__':
    from multiprocessing import Pool
    ap = argparse.ArgumentParser()
    ap.add_argument('--ns', required=True); ap.add_argument('--secs', type=float, default=300)
    ap.add_argument('--procs', type=int, default=10); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--order', default='gap')
    a = ap.parse_args()
    ns = []
    for part in a.ns.split(','):
        lo, _, hi = part.partition('-'); ns += list(range(int(lo), int(hi or lo) + 1))
    pool(); os.makedirs(SEEDED, exist_ok=True)
    bs = json.load(open(f'{BANK}/state.json'))
    if a.order == 'gap':   # largest weighted gap between our best and the bank first
        ns.sort(key=lambda n: -(min(L_of(paths.OWN, n), L_of(SEEDED, n)) - bs[str(n)]['L']) / math.sqrt(n))
    with Pool(a.procs) as p:
        for n, msgs in p.imap_unordered(job, [(n, a.secs, a.seed + k) for k, n in enumerate(ns)]):
            print(f'n={n}: ' + '; '.join(msgs), flush=True)
