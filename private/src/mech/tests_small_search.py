"""Tests for mech.small_search.
  python3 -m pytest -q private/src/mech/tests_small_search.py        (fast unit checks, no files written)
  python3 private/src/mech/tests_small_search.py SECONDS n1 n2 ...    (benchmark: run + finalize + official verify)
"""
import sys, os, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech.small_search import count, run
from pack.compact import side
from pack.geom import min_sep


def test_count_classic_diamond():
    # Goebel-type 45 deg diamond: 65 squares fit at side 5 + 5/sqrt2 (+ slack), centred lattice
    S = 5 + 5 / math.sqrt(2) + 2e-3
    v, X = count(S, math.pi / 4, 0.5, 0.5, 0.0, want=True)
    assert v >= 65 and len(X) == v
    assert min_sep(X)[0] >= 0.0
    assert side(X) <= S + 1e-9


def test_count_grid():
    # no tilted cell fits usefully: an integer side gives the k x k grid
    v = count(7.0, 0.3, 0.1, 0.2, 0.0)
    assert v == 49


if __name__ == '__main__':
    import paths, verify
    from pack.tighten import finalize
    secs = float(sys.argv[1]); ns = [int(a) for a in sys.argv[2:]]
    for n in ns:
        t = time.time()
        cands = run(n, secs, seed=n, own_dir=paths.OWN, log=lambda s: print(s, flush=True))
        dt = time.time() - t
        ownL = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        if not cands:
            print(f'RESULT n={n} own={ownL:.9f} no candidate below own time={dt:.1f}s'); continue
        m, X = min(cands, key=lambda c: side(c[1]))
        Xf, Lf = finalize(X)
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'RESULT n={m} own={ownL:.9f} final={Lf:.9f} gain={ownL - Lf:+.2e} verified={getattr(r, "ok", r)} '
              f'time={dt:.1f}s', flush=True)
