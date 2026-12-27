"""Build submission.csv from own/ (grid fallback for missing n) and verify it.

Usage: python3 src/assemble.py [--out submission.csv] [--own own] [--cores 10] [--no-verify]

The assembled file is verified with the official metric under both read
modes (verify.verify_submission); the total printed is the worst mode per n.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import store  # noqa: E402
import verify  # noqa: E402

ROOT = store.ROOT


def grid_packing(n: int):
    """Trivial grid: k = ceil(sqrt n) columns, squares at (i+0.5, j+0.5), angle 0."""
    k = math.isqrt(n)
    if k * k < n:
        k += 1
    xs, ys, angs = [], [], []
    for idx in range(n):
        j, i = divmod(idx, k)
        xs.append(repr(i + 0.5))
        ys.append(repr(j + 0.5))
        angs.append('0')
    return xs, ys, angs


def assemble(out_path: str, own_dir: str = store.OWN_DIR, max_n: int = verify.MAX_N):
    sources = {}
    rid = 0
    tmp = out_path + '.tmp'
    with open(tmp, 'w') as f:
        f.write('id,n,square_id,x,y,angle\n')
        for n in range(1, max_n + 1):
            p = None
            try:
                p = store.load(n, own_dir)
            except Exception as e:  # unreadable file -> grid, but say so
                print(f'warning: own n={n} unreadable ({e}); using grid')
            sources[n] = 'own' if p is not None else 'grid'
            xs, ys, angs = p if p is not None else grid_packing(n)
            for i in range(n):
                f.write(f'{rid},{n},{i},{xs[i]},{ys[i]},{angs[i]}\n')
                rid += 1
    os.replace(tmp, out_path)
    return sources


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, 'submissions', 'own_submission.csv'))
    ap.add_argument('--own', default=store.OWN_DIR)
    ap.add_argument('--cores', type=int, default=verify.DEFAULT_CORES)
    ap.add_argument('--no-verify', action='store_true')
    args = ap.parse_args(argv)
    sources = assemble(args.out, args.own)
    n_own = sum(1 for v in sources.values() if v == 'own')
    print(f'wrote {args.out}: {n_own} n from own/, {len(sources) - n_own} grid fallback')
    if args.no_verify:
        return 0
    r = verify.verify_submission(args.out, cores=args.cores)
    if r.error:
        print(f'SUBMISSION REJECTED: {r.error}')
        return 2
    for m, t in r.totals_by_mode.items():
        print(f'total[{m}] = {t!r}')
    print(f'total = {r.total!r}   failures = {len(r.failures)}   ({r.seconds:.1f}s)')
    for n, m, reason in r.failures[:20]:
        print(f'  n={n} mode={m}: {reason}')
    return 0 if not r.failures else 1


if __name__ == '__main__':
    sys.exit(main())
