"""Test driver for mech.block_scan (own code). Usage: python3 tests_block_scan.py OUT.jsonl seconds n1 n2 ..."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths
from mech import block_scan
from pack.compact import side
from pack.tighten import finalize
import verify


def main():
    out, secs, ns = sys.argv[1], float(sys.argv[2]), [int(x) for x in sys.argv[3:]]
    for n in ns:
        own = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
        t = time.time()
        c = block_scan.run(n, secs, 0, paths.OWN)
        dt = time.time() - t
        best = None
        for m, X in c:
            if m != n:
                continue
            L = side(X)
            if best is None or L < best[0]:
                best = (L, X)
        rec = {'n': n, 'own': own, 'cands': len(c), 'runtime': round(dt, 1)}
        if best is not None:
            Xf, Lf = finalize(best[1])
            r = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
            rec.update(best=best[0], final=Lf, ok=bool(r.ok), vL=r.L, gain=own - (r.L if r.ok else math.inf))
        print(json.dumps(rec), flush=True)
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()
