"""Test driver for mech/family_step: run(n) on given sizes, finalize + official verify of the best candidate.
usage: python3 tests_family_step.py SECONDS n1 n2 ...   (writes nothing outside the scratch dir given by $FS_OUT)"""
import sys, os, time, math, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import family_step as fs
from pack.tighten import finalize
from pack.compact import side
import verify

if __name__ == '__main__':
    own = os.environ.get('OWN_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'own'))
    out = os.environ.get('FS_OUT')
    secs = float(sys.argv[1])
    for n in map(int, sys.argv[2:]):
        t0 = time.time()
        c = fs.run(n, secs, 0, own)
        dt = time.time() - t0
        Lo = fs.own_L(own, n)
        if not c:
            print(f'{n} own {Lo:.6f} no candidates  {dt:.1f}s', flush=True); continue
        m, X = min(c, key=lambda t: side(t[1]))
        Xf, Lf = finalize(X)
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'{n} own {Lo:.6f} cand {side(X):.6f} fin {Lf:.6f} verified {r.ok} L {float(r.L):.6f} '
              f'gain {Lo - Lf:+.6f}  ncand {len(c)}  {dt:.1f}s', flush=True)
        if out and r.ok and Lf < Lo:
            np.save(f'{out}/n{n:04d}.npy', Xf)
