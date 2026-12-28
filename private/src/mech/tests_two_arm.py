"""Test driver for mech/two_arm: run(n) on given sizes; finalize + official verify of the best candidate.
usage: python3 tests_two_arm.py SECONDS [--store] n1 n2 ...
With --store, verified gains go through mech.integrate.accept (finalize, verify both modes, save if better)."""
import sys, os, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from mech import two_arm as ta
from pack.tighten import finalize
from pack.compact import side
import verify

if __name__ == '__main__':
    own = os.environ.get('OWN_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'own'))
    args = sys.argv[1:]
    secs = float(args.pop(0))
    store = '--store' in args
    args = [a for a in args if a != '--store']
    print('n | own L before | design S | best cand L (finalized) | verified | stored | secs', flush=True)
    for n in map(int, args):
        t0 = time.time()
        Lo = ta.own_L(own, n)
        try:
            c = ta.run(n, secs, n, own)
        except Exception as e:
            print(f'{n} | {Lo:.6f} | error {e!r}'[:200], flush=True); continue
        dt = time.time() - t0
        if not c:
            print(f'{n} | {Lo:.6f} | infeasible | - | - | - | {dt:.1f}', flush=True); continue
        m, X = min(c, key=lambda t: side(t[1]))
        Xf, Lf = finalize(X)
        ok, saved = '-', '-'
        if Lf < Lo - 1e-12:
            r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            ok = r.ok
            if store and r.ok:
                from mech import integrate
                s = integrate.accept([(m, X)], 'two_arm (own two-arm KS-slab + staircase MIS + compact_rot)', 'M002', own)
                saved = bool(s)
        print(f'{n} | {Lo:.6f} | {ta.run.last.get("S_design", float("nan")):.6f} | {Lf:.6f} | {ok} | {saved} | '
              f'{dt:.1f}  gain {Lo - Lf:+.5f}', flush=True)
