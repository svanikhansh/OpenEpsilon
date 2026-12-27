"""Grid baseline: store grid packings for all n, assemble, verify, cross-check.

1. For every n, save the ceil(sqrt n) grid into own/ via store.save_if_better
   (method='grid'); a better existing packing is never replaced.
2. Assemble submission.csv from own/ and verify it (verify.verify_submission,
   both read modes, 10 cores).
3. Cross-check with the literal Kaggle entry point official_metric.score()
   on the grid-only file (run in a scratch cwd because score() writes
   submission_details.csv into the cwd), and on external/data/sample_submission.csv.
4. Compare with the closed form sum_n ceil(sqrt n)/sqrt n - 1.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
from multiprocessing import Pool

import pandas as pd

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import assemble  # noqa: E402
import official_metric as om  # noqa: E402
import store  # noqa: E402
import verify  # noqa: E402

ROOT = store.ROOT


def _save(n):
    xs, ys, angs = assemble.grid_packing(n)
    r = store.save_if_better(n, xs, ys, angs, {'method': 'grid', 'seed': None})
    return n, r['saved'], r['reason']


def official_score_file(path: str, cores: int) -> float:
    """Kaggle entry point on a file read with dtype=str (scratch cwd)."""
    om.KAGGLE_CORES = cores
    sub = pd.read_csv(path, dtype=str)
    sol = pd.DataFrame({'id': range(verify.MAX_N), 'n': range(1, verify.MAX_N + 1)})
    old = os.getcwd()
    with tempfile.TemporaryDirectory() as d:
        os.chdir(d)
        try:
            return om.score(sol, sub, 'id')
        finally:
            os.chdir(old)


def main():
    cores = verify.DEFAULT_CORES
    closed = math.fsum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1 for n in range(1, verify.MAX_N + 1))
    with Pool(cores) as pool:
        res = pool.map(_save, range(1, verify.MAX_N + 1), chunksize=4)
    print(f'grid saved for {sum(r[1] for r in res)} n; kept existing for {sum(not r[1] for r in res)} n')
    for n, saved, why in res:
        if not saved and not why.startswith('not strictly better'):
            print(f'  n={n}: {why}')

    out = os.path.join(ROOT, 'submissions', 'own_submission.csv')
    assemble.assemble(out)
    r = verify.verify_submission(out, cores=cores)
    print(f'assembled own/ submission: total={r.total!r} by mode={r.totals_by_mode} failures={len(r.failures)}')

    with tempfile.TemporaryDirectory() as d:
        grid_only = os.path.join(d, 'grid.csv')
        assemble.assemble(grid_only, own_dir=os.path.join(d, 'empty_own'))
        rg = verify.verify_submission(grid_only, cores=cores)
        og = official_score_file(grid_only, cores)
    sample = os.path.join(ROOT, 'public', 'competition', 'data', 'sample_submission.csv')
    rs = verify.verify_submission(sample, cores=cores)
    os_ = official_score_file(sample, cores)
    print(f'closed form sum ceil(sqrt n)/sqrt n - 1 = {closed!r}')
    print(f'grid-only file:   verify total={rg.total!r} failures={len(rg.failures)}  official score()={og!r}')
    print(f'sample_submission: verify total={rs.total!r} failures={len(rs.failures)}  official score()={os_!r}')
    print(f'|grid - closed| = {abs(rg.total - closed):.3e}; |sample - closed| = {abs(rs.total - closed):.3e}')


if __name__ == '__main__':
    main()
