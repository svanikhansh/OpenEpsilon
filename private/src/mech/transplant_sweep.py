"""Sweep driver for mech/transplant: exact region-transplant scan (tol = 0) over a range of sizes, in parallel.
A plan whose raw side is already below own L(n) is a guaranteed gain; it is compacted briefly and every
candidate goes through mech.integrate.accept (finalize + official verify in both read modes + save if better).
usage: python3 private/src/mech/transplant_sweep.py A-B [--minutes 8] [--procs 4] [--compact 15] [--omax 16]
State (next n) is kept in private/cloud/state_transplant_sweep.json so consecutive calls continue."""
import os, sys, json, time, argparse
_SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _SRC)
import paths

STATE = os.path.join(os.path.dirname(_SRC), 'cloud', 'state_transplant_sweep.json')


def job(a):
    n, csec, omax = a
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import warnings; warnings.filterwarnings('ignore')
    from mech import transplant as T, integrate
    from pack.compact import compact_rot, side
    t0 = time.time()
    try:
        pl, env = T.cross_plans(n, paths.OWN, tol=0.0, nout=2, cut_step=0.25, omax=omax)
        if not pl:
            return n, [], time.time() - t0
        X = T.cross_build(pl[0], env, n)
        cands = [(n, X)]
        if csec > 0:
            Y, _ = compact_rot(X, iters=300, time_limit=csec)
            cands.append((n, Y))
        saved = integrate.accept(cands, 'transplant', 'CL-transplant-sweep')
        return n, [(m, L[:14]) for m, L in saved], time.time() - t0
    except Exception as e:
        return n, [f'error {e!r}'[:120]], time.time() - t0


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('ns'); ap.add_argument('--minutes', type=float, default=8); ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--compact', type=float, default=15)
    ap.add_argument('--omax', type=int, default=0, help='max vertical offset of the right piece, in 0.05 bins')
    a = ap.parse_args()
    lo, hi = map(int, a.ns.split('-'))
    st = json.load(open(STATE)) if os.path.exists(STATE) else {}
    key = f'{a.ns}:o{a.omax}'; nxt = st.get(key, lo)
    from multiprocessing import Pool
    t0 = time.time(); done = []; gains = []
    with Pool(a.procs) as pool:
        it = pool.imap_unordered(job, [(n, a.compact, a.omax) for n in range(nxt, hi + 1)])
        for n, saved, dt in it:
            done.append(n)
            if saved: gains.append((n, saved)); print(n, saved, f'{dt:.0f}s', flush=True)
            if time.time() - t0 > a.minutes * 60:
                pool.terminate(); break
    done.sort()
    # continue after the largest n below which everything is done
    k = nxt
    s = set(done)
    while k in s: k += 1
    st[key] = k; tmp = STATE + '.tmp'; json.dump(st, open(tmp, 'w')); os.replace(tmp, STATE)
    print(f'sweep {a.ns}: done {len(done)} sizes up to {k - 1}, saved {len(gains)} sizes in {time.time() - t0:.0f}s')
