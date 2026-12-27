"""Test driver for mech/corner_insert: run(), then finalize + official verify on each candidate.
usage: python3 private/src/mech/tests_corner_insert.py 147,229 SECONDS"""
import sys, os, json, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths, verify
from pack.tighten import finalize
from pack.compact import true_min_slack
from mech.corner_insert import run

if __name__ == '__main__':
    ns = [int(a) for a in sys.argv[1].split(',')]
    secs = float(sys.argv[2]) if len(sys.argv) > 2 else 60
    for n in ns:
        t = time.time()
        c = run(n, secs, 0, paths.OWN)
        dt = time.time() - t
        own = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        if not c:
            print(n, f'own {own:.6f}', 'no candidate', f'{dt:.1f}s', flush=True); continue
        best = None
        for m, X in c:
            Xf, Lf = finalize(X)
            if best is None or Lf < best[0]: best = (Lf, Xf, m)
        Lf, Xf, m = best
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(m, f'own {own:.9f}', f'cand {Lf:.9f}', f'gain {own - Lf:+.6f}', 'verify', r.ok, f'{float(r.L):.9f}' if r.ok else r,
              f'ncand {len(c)}', f'{dt:.1f}s', flush=True)
