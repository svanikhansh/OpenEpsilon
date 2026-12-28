"""Quick test / benchmark for mech.symmetric_search.
   python3 private/src/mech/tests_symmetric_search.py            -> unit checks (symmetry kept, legal output)
   python3 private/src/mech/tests_symmetric_search.py SECS n1 n2  -> benchmark vs our side and the record
Writes nothing to private/own."""
import sys, os, json, csv, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import paths
from mech import symmetric_search as S


def check_symmetry():
    rng = np.random.default_rng(1)
    for g, n in (('c2', 13), ('d', 14), ('m', 15), ('c4', 13), ('dd', 21), ('mm', 22)):
        st = S.cold_start(n, g, S._nfix_choices(n, g, rng), rng)
        assert st is not None, g
        P0, L0, (src, op, fix, tfix) = st
        P, L = S.sym_run(P0, L0, src, op, fix, tfix, 1.0, 300, 900, 200, 0.16, 0.01, 3, 0.04, 0.85)
        for i in range(n):
            if src[i] != i:
                x, y, t = S._apply(op[i], *P[src[i]])
                assert abs(x - P[i, 0]) < 1e-12 and abs(y - P[i, 1]) < 1e-12 and abs(t - P[i, 2]) < 1e-12, (g, i)
        for o in S.GROUPS[g]:                  # the pose set is closed under every group element
            I = np.array([S._apply(o, *p) for p in P])
            d = np.hypot(I[:, None, 0] - P[None, :, 0], I[:, None, 1] - P[None, :, 1]).min(1).max()
            assert d < 1e-9, (g, o, d)
        X, Lr = S._legal(P)
        from pack.geom import min_sep
        assert min_sep(X)[0] >= 0, g
        assert Lr < 2 * math.sqrt(n) + 2, (g, Lr)
        print(f'ok {g} n={n} soft L {L:.4f} legal {Lr:.4f}')
    X = S._own(paths.OWN, 30)
    for g in ('c2', 'd', 'm'):
        s = S.symmetrise(X, g)
        if s is not None:
            Y, src, op, fix, tfix = s
            S._project(Y, src, op, fix, tfix)
            print(f'ok symmetrise {g}: {int((src == np.arange(30)).sum())} representatives')


if __name__ == '__main__':
    if len(sys.argv) < 3:
        check_symmetry(); sys.exit(0)
    from pack.tighten import finalize
    import verify
    secs = float(sys.argv[1]); ns = [int(a) for a in sys.argv[2:]]
    best = {int(r['n']): float(r['L']) for r in csv.DictReader(open(paths.BEST_KNOWN))}
    for n in ns:
        t = time.time()
        out, st = S.run(n, secs, seed=n, own_dir=paths.OWN, log=lambda s: print(s, flush=True), return_stats=True)
        ownL = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        if not out:
            print(f'RESULT n={n} no candidate {st}'); continue
        m, X = out[0]
        Xf, Lf = finalize(X)
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
        print(f'RESULT n={n} own={ownL:.6f} rec={best[n]:.6f} cand={Lf:.6f} gain={ownL - Lf:+.4f} '
              f'verified={r.ok} runs={st["runs"]} (cold {st["cold"]}, warm {st["warm"]}) {time.time() - t:.0f}s', flush=True)
