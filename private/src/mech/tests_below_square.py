"""Test driver for mech/below_square: run(), then finalize + official verify on each candidate.
usage: python3 private/src/mech/tests_below_square.py 89,109 SECONDS [store]"""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths, verify
from pack.tighten import finalize
from mech.below_square import run

if __name__ == '__main__':
    ns = [int(a) for a in sys.argv[1].split(',')]
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 30
    store = len(sys.argv) > 3 and sys.argv[3] == 'store'
    for n in ns:
        t = time.time()
        c = run(n, secs, 0, paths.OWN)
        dt = time.time() - t
        for m, X in c:
            own = float(json.load(open(f'{paths.OWN}/n{m:04d}.json'))['L'])
            Xf, Lf = finalize(X)
            r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            line = f'{n} -> m={m} own {own:.6f} cand {Lf:.6f} gain {own - Lf:+.6f} verify {r.ok} {dt:.1f}s'
            if store and r.ok and Lf < own - 1e-12:
                from mech import integrate
                line += f' saved {integrate.accept([(m, X)], "below_square", "M002")}'
            print(line, flush=True)
        if not c:
            print(n, 'no candidate', f'{dt:.1f}s', flush=True)
