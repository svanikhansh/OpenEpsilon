"""Smoke test for mech.compose_dp: compositions are pair-feasible, fit in S, and match the DP count;
the pinwheel option is exercised too; optional verify of run() candidates.
usage: python3 private/src/mech/tests_compose_dp.py [n ...]"""
import math, os, sys, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
import verify
from mech import compose_dp as cd
from pack.compact import side
from pack.geom import min_sep
from pack.tighten import finalize

if __name__ == '__main__':
    T = cd.get_donors(paths.OWN)
    for S in [6.71, 9.5355, 12.83, 17.62, 23.41]:
        X, c, p = cd.build(T, S)
        sep = min_sep(X)[0]
        assert len(X) == c, (S, len(X), c)
        assert sep >= -1e-12, (S, sep)
        assert side(X) <= S + 1e-9, (S, side(X))
        print(f'S={S} count={c} side={side(X):.9f} min_sep={sep:.2e} pieces={len(p)} pin={p[-1][0] == "pinwheel"}')
    # force the pinwheel and check feasibility of its geometry
    k = 9; d = 0.6; S = k + d
    cap, arg = cd._cap(T['xmax'], T['ymax'], T['off'], k, d, cd.EPS)
    F, C = cd._dp(S, cap)
    print('guillotine', F[k, 1, k, 1], 'pinwheel', cd._pin(F, k)[0])
    ns = [int(a) for a in sys.argv[1:]]
    for n in ns:
        c = cd.run(n, 5.0, 0, paths.OWN)
        for m, X in c:
            Xf, Lf = finalize(X)
            r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            print(n, m, f'own {T["L"][m]:.9f} cand {Lf:.9f} verified {r.ok}')
