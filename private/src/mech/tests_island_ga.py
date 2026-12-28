"""Smoke test for mech.island_ga: python3 private/src/mech/tests_island_ga.py [secs] [n ...]
Runs the GA, finalizes and verifies the best candidate per n, compares with our side and the best published."""
import csv, json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import verify
from mech import island_ga
from pack.compact import side
from pack.tighten import finalize

if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    ns = [int(a) for a in sys.argv[2:]] or [50, 70]
    best = {int(r['n']): float(r['L']) for r in csv.DictReader(open(paths.BEST_KNOWN))}
    for n in ns:
        Lown = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        t = time.time()
        c, st = island_ga.run(n, secs, n, paths.OWN, log=lambda s: print(s, flush=True), return_stats=True)
        dt = time.time() - t
        assert c and len(c[0][1]) == n
        for m, X in c:
            Xf, Lf = finalize(X)
            r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            Lo = float(json.load(open(f'{paths.OWN}/n{m:04d}.json'))['L'])
            print(f'RESULT n={m} own={Lo:.9f} best_pub={best[m]:.9f} cand={Lf:.9f} verified={r.ok} '
                  f'gain={Lo - Lf:+.2e} {dt:.1f}s {st}', flush=True)
