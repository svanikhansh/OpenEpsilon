"""Smoke test for mech.tilted_lattice: design, polish, finalize, verify against our own and the best published side.
usage: python3 private/src/mech/tests_tilted_lattice.py [secs] [n ...]"""
import csv, json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import paths
import verify
from mech import tilted_lattice as tl
from pack.compact import side, true_min_slack
from pack.tighten import finalize


def quick():
    """design count is exact: the MIS poses are pairwise disjoint up to the design tolerance"""
    rng = np.random.default_rng(0)
    c, p = tl.search(12.6, 300, rng, starts=30)
    X = tl.unjam(tl.poses(12.6, p))
    assert len(X) == c and c >= 144
    assert true_min_slack(X) >= 0


if __name__ == '__main__':
    quick(); print('quick ok')
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    ns = [int(a) for a in sys.argv[2:]] or [420, 499]
    best = {int(r['n']): float(r['L']) for r in csv.DictReader(open(paths.BEST_KNOWN))}
    for n in ns:
        Lown = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        t = time.time(); c = tl.run(n, secs, 0, paths.OWN); dt = time.time() - t
        if not c:
            print(n, f'own {Lown:.6f}', 'no candidate'); continue
        X = min((X for m, X in c if m == n), key=side)
        Xf, Lf = finalize(X)
        r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'{n} own {Lown:.6f} best {best[n]:.6f} cand {Lf:.6f} verified {r.ok} '
              f'dscore {(Lf - Lown) / math.sqrt(n):+.3e} {dt:.1f}s', flush=True)
