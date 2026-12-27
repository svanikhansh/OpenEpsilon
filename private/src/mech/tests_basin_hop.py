"""Smoke/benchmark test for mech.basin_hop: python3 private/src/mech/tests_basin_hop.py SECONDS n1 n2 ...
Writes nothing outside the scratch dir; finalize + verify the best candidate per n."""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import paths, verify
from mech.basin_hop import run
from pack.compact import side
from pack.tighten import finalize

if __name__ == '__main__':
    secs = float(sys.argv[1]); ns = [int(a) for a in sys.argv[2:]]
    scratch = os.environ.get('BH_SCRATCH')
    for n in ns:
        t = time.time()
        cands, stats = run(n, secs, seed=n, own_dir=paths.OWN, log=lambda s: print(s, flush=True), return_stats=True)
        dt = time.time() - t
        ownL = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        m, X = cands[0]
        Xf, Lf = finalize(X)
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        ok = getattr(r, 'ok', None); Lv = getattr(r, 'L', None)
        for s in stats:
            print(f'   chain {s[0]}: start {s[1]:.9f} -> {s[2]:.9f} {s[3]}')
        print(f'RESULT n={m} own={ownL:.9f} best={side(X):.9f} final={Lf:.9f} gain={ownL - Lf:+.2e} '
              f'verified={ok} L_metric={Lv} time={dt:.1f}s', flush=True)
        if scratch:
            np.save(f'{scratch}/n{m:04d}_best.npy', Xf)
