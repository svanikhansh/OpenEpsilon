"""Quick test for mech.near_square: gadget feasibility, then compose + finalize + verify a few sizes.
usage: python3 private/src/mech/tests_near_square.py [secs] [n ...]"""
import json, math, os, sys, time, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import verify
from mech import near_square as ns
from pack.compact import side
from pack.geom import min_sep
from pack.tighten import finalize


def test_gadget():
    # 5 squares in a 2 x 2 window: the classical slack 1/sqrt 2 (up to the count's clearance and py grid)
    f = ns.min_f(2, 2, 1, 1, math.pi / 4, 1, E=10, Ny=200, iters=40)
    assert f is not None and abs(f - 1 / math.sqrt(2)) < 5e-3, f
    X = ns.build(4, 6, 0.64, 3, 3, math.pi / 4)
    assert len(X) >= 25 and min_sep(X)[0] > -1e-12, (len(X), min_sep(X))
    assert side(X) <= 6.64 + 1e-9
    # chamfered block: 4 x 4 at 45 deg with one corner cell cut, 27 squares in a 5 x 5 window at f ~ 0.828
    X = ns.build_c(5, 5, 0.8285, 4, 3, math.pi / 4, (1, 0, 0, 0))
    assert len(X) >= 27 and min_sep(X)[0] > -1e-12 and side(X) <= 5.8285 + 1e-9, (len(X), min_sep(X))


if __name__ == '__main__':
    test_gadget(); print('gadget ok')
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
    ns_ = [int(a) for a in sys.argv[2:]] or [88, 131, 155, 180]
    own = paths.OWN
    for n in ns_:
        Lown = float(json.load(open(f'{own}/n{n:04d}.json'))['L'])
        t = time.time(); c = ns.run(n, secs, 0, own); dt = time.time() - t
        if not c:
            print(n, f'own {Lown:.9f}', 'no candidate'); continue
        X = min((X for m, X in c), key=side)
        Xf, Lf = finalize(X)
        r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'{n} own {Lown:.9f} cand {Lf:.9f} verified {r.ok} dscore {(Lf - Lown) / math.sqrt(n):+.3e} {dt:.1f}s')
