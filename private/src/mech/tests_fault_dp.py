"""Smoke test for mech.fault_dp: compose, finalize, verify a few sizes against our own sides.
usage: python3 private/src/mech/tests_fault_dp.py [secs] [n ...]"""
import json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import verify
from mech import fault_dp as fd
from pack.compact import side
from pack.tighten import finalize

if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 10.0
    ns = [int(a) for a in sys.argv[2:]] or [27, 104, 149, 451, 740]
    own = paths.OWN
    fd.get_table(own)
    for n in ns:
        Lown = float(json.load(open(f'{own}/n{n:04d}.json'))['L'])
        t = time.time(); c = fd.run(n, secs, 0, own); dt = time.time() - t
        if not c:
            print(n, f'own {Lown:.9f}', 'no candidate'); continue
        X = min((X for m, X in c), key=side)
        Xf, Lf = finalize(X)
        r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'{n} own {Lown:.9f} cand {Lf:.9f} verified {r.ok} dscore {(Lf - Lown) / math.sqrt(n):+.3e} {dt:.1f}s')
