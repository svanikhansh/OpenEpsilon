"""Verification layer around Kaggle's official metric (src/official_metric.py).

The official metric is the only authority.  Everything in this module either
calls it (``verify_packing``, ``verify_submission``) or is explicitly marked as
a NON-AUTHORITATIVE float pre-check for use inside optimizers
(``precheck_*``, ``max_penetration``).  official_metric.py is never edited;
the only runtime change is ``official_metric.KAGGLE_CORES`` (pool size).

Submission format
-----------------
CSV with columns ``id,n,square_id,x,y,angle``: one row per square, n = 1..1000,
square_id = 0..n-1, (x, y) = square centre, angle in radians.  500500 rows.
``id`` is the row-id column Kaggle drops before scoring.

How Kaggle's ``score()`` consumes it (and why we check two read modes)
---------------------------------------------------------------------
Kaggle loads the CSV into a DataFrame, and ``score()`` re-serialises it with
``submission.to_csv(index=False)`` before parsing the text.  We do not know
whether the loader keeps strings or parses floats, so every check here is run
under BOTH read modes and passes only if both are ``ok``:

* ``str``   : ``pd.read_csv(..., dtype=str)`` -> the literals reach the metric
              verbatim (high-precision decimals survive).
* ``float`` : ``pd.read_csv(...)`` default dtypes -> every coordinate becomes a
              float64 and ``to_csv`` writes its shortest round-trip repr, i.e.
              anything beyond ~17 significant digits is lost.

Rejection modes (read from official_metric.py)
----------------------------------------------
Whole submission fails (exception, no score at all):
  * ``id`` (row-id) column missing -> KeyError in ``drop``.
  * any of n, square_id, x, y, angle missing -> "Missing columns".
  * any row whose n is not an int literal (``int('1.0')`` fails, so an n
    column that becomes float because of a NaN kills the file) -> "invalid n".
  * any row with n outside [1, 1000] -> "out of range".
Per-puzzle penalty (puzzle scored as the grid, ceil(sqrt n)/sqrt n - 1):
  * n missing from the submission.
  * row count for n != n.
  * square_id not an int literal, or the set of ids != {0..n-1}.
  * x, y or angle not matching ``^[+-]?(\\d+\\.?\\d*|\\.\\d+)([eE][+-]?\\d+)?$``
    after strip (no 'nan', 'inf', no expressions), or longer than 100 chars
    (length is tested BEFORE stripping, so padding counts), or overflowing a
    double ('1e400').
  * |x| > 1e4 or |y| > 1e4, |angle| > 100 (radians).
  * float SAT: pair candidates come from an AABB sweep (pad 1e-7); for each
    pair the min projection overlap over the 4 edge normals is computed in
    float64.  overlap < -1e-8 on some axis -> separated; min overlap > 1e-8
    -> REJECT "overlap (float check)"; otherwise "undecided".
  * undecided pairs are re-checked with mpmath interval SAT on the literal
    strings at 50, 100, 200, 500 digits.  An axis is accepted only if the
    certified overlap interval is entirely <= 0.  Certified overlap > 0 ->
    REJECT; still undecided at 500 dps -> REJECT "undecidable".
  * TOUCHING RULE: an overlap that is certified <= 0 passes, so exact contact
    is legal when the arithmetic is exact (e.g. axis-aligned squares with
    decimal centres such as 0.5 / 1.5, angle 0).  A tilted contact cannot be
    exact (cos/sin of a decimal angle are irrational): rounding the geometry
    to finite literals leaves a tiny true overlap or a tiny true gap, which
    the 100+ digit intervals then resolve.  Measured: an "exact" tilted
    contact written to 50 digits is a coin flip (~50% "Squares overlap
    (certified)"), never "undecidable".  Tilted contacts need a positive gap.
  * measured L (60-digit mp, translation-invariant) < sqrt(n) - 1e-7 -> REJECT.
  * any exception in the worker -> penalty.
  Per-puzzle score = max(0, L/sqrt(n) - 1).  Rows for n not in the solution
  are ignored (but still must have n in 1..1000).

Safety margin finding (measured by src/margin_study.py, raw numbers in
research/margin_study.json; 150 two-square contacts per cell, centres
uniform in [2, 30]^2, random angles; corner-to-edge, parallel edge-to-edge
and corner-to-corner; gap = separation along the contact normal):
  * gap 0 (exact tilted contact): ~45-65% pass, the rest "Squares overlap
    (certified)" -- pure luck of the last-digit rounding.  Never rely on it.
  * 50-digit literals, ``str`` read: every gap >= 1e-30 passed (all 3 kinds).
  * 50-digit literals, ``float`` read (correctly rounded, pandas >= 2
    default): pass rate 1e-16: ~50-60%, 1e-15: 85%, 3e-15: 99%,
    1e-14 and above: 100%.
  * same plus a random +-1 ulp parser error (old pandas 'legacy' parser):
    3e-15: 80-90%, 1e-14 and above: 100%.
  * geometry computed in float64 and written as repr (f64): same profile,
    3e-15: 99%, >= 1e-14: 100%.
  * n=5 (four corner squares + 45-degree centre square, side 2+1/sqrt(2)+g):
    50-digit literals pass the str read for g >= 1e-30 but FAIL the float
    read until g >= 3e-16; all encodings pass for g >= 3e-16.
  Mechanism: float64 moves coordinates <= 32 by <= ulp(32)/2 = 3.6e-15 and
  angles by <= 4.4e-16, so a contact can lose ~5e-15.
  RULE: the minimum safe gap after a float64 round-trip is ~1e-14; use a
  clearance of >= 1e-12 between every pair (100x headroom; costs
  ~1e-12/sqrt(n) of score per n, negligible), write coordinates with ``fmt``
  (float64 repr by default, so str and float read modes see identical text),
  and always run ``verify_packing`` before saving.

CLI: ``python3 src/verify.py <submission.csv> [--cores 10] [--modes str,float]``
"""

from __future__ import annotations

import argparse
import io
import math
import os
import sys
import time
from dataclasses import dataclass, field
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import official_metric as om  # noqa: E402  (Kaggle's metric, unmodified)

READ_MODES = ('str', 'float')
DEFAULT_CORES = os.cpu_count() or 10
MAX_N = om.MAX_N
SUBMISSION_COLUMNS = ['id', 'n', 'square_id', 'x', 'y', 'angle']


# ---------------------------------------------------------------------------
# formatting
# ---------------------------------------------------------------------------


def fmt(x, digits: int | None = None) -> str:
    """Format one coordinate/angle as a decimal literal accepted by the metric.

    digits=None (default): shortest round-trip repr of float64(x).  This is a
        fixed point of read_csv -> to_csv, so the str and float read modes see
        byte-identical text.  Use this unless you hold higher precision.
    digits=k: exactly k digits after the decimal point, computed from the
        exact value of x (float, int, str, Decimal, Fraction or mpmath.mpf).
        Only the str read mode keeps these digits; the float mode rounds them
        to float64, so a k>17 literal still needs the float64 safety margin.
    A str input is validated and returned unchanged when digits is None.
    """
    if digits is None:
        if isinstance(x, str):
            return om._check_decimal(x)
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f'non-finite value {x!r}')
        s = repr(v)
        if 'inf' in s or 'nan' in s:
            raise ValueError(f'non-finite value {x!r}')
        return s
    if isinstance(x, str):
        q = Fraction(Decimal(om._check_decimal(x)))
    elif isinstance(x, Fraction):
        q = x
    elif isinstance(x, (int, np.integer)):
        q = Fraction(int(x))
    elif isinstance(x, Decimal):
        q = Fraction(x)
    elif hasattr(x, 'man') and hasattr(x, 'exp'):  # mpmath.mpf (exact binary)
        q = Fraction(int(x.man)) * Fraction(2) ** int(x.exp)
    else:
        v = float(x)
        if not math.isfinite(v):
            raise ValueError(f'non-finite value {x!r}')
        q = Fraction(v)
    scale = 10**digits
    units = round(q * scale)
    sign = '-' if units < 0 else ''
    whole, frac = divmod(abs(units), scale)
    s = f'{sign}{whole}.{frac:0{digits}d}' if digits > 0 else f'{sign}{whole}'
    if len(s) > om._MAX_LITERAL_CHARS:
        raise ValueError(f'literal longer than {om._MAX_LITERAL_CHARS} chars')
    return s


def packing_to_csv_text(n: int, xs, ys, angles, digits: int | None = None, id_start: int = 0) -> str:
    """CSV text (with header) for one puzzle in the submission format."""
    if not (len(xs) == len(ys) == len(angles) == n):
        raise ValueError(f'n={n} but got {len(xs)}/{len(ys)}/{len(angles)} values')
    lines = [','.join(SUBMISSION_COLUMNS)]
    for i in range(n):
        lines.append(f'{id_start + i},{n},{i},{fmt(xs[i], digits)},{fmt(ys[i], digits)},{fmt(angles[i], digits)}')
    return '\n'.join(lines) + '\n'


# ---------------------------------------------------------------------------
# Kaggle pipeline simulation
# ---------------------------------------------------------------------------


def kaggle_text(csv_text: str, mode: str) -> str:
    """Reproduce what score() feeds to the parser: read_csv -> drop id -> to_csv.

    mode='str' keeps every literal; mode='float' uses pandas default dtypes.
    """
    if mode == 'str':
        df = pd.read_csv(io.StringIO(csv_text), dtype=str)
    elif mode == 'float':
        df = pd.read_csv(io.StringIO(csv_text))
    else:
        raise ValueError(mode)
    if 'id' in df.columns:
        df = df.drop(columns=['id'])
    return df.to_csv(index=False)


def _puzzles_from_text(csv_text: str, mode: str) -> dict[int, list[dict]]:
    return om._parse_submission_csv(kaggle_text(csv_text, mode))


def _rows_key(rows: list[dict]) -> tuple:
    return tuple((r['square_id'], r['x'], r['y'], r['angle']) for r in rows)


@dataclass
class PackingResult:
    ok: bool
    L: float | None  # max over modes (None if any mode failed)
    L_text: str | None  # 50-decimal text of the worst-mode L
    reasons: dict = field(default_factory=dict)  # mode -> reason
    L_by_mode: dict = field(default_factory=dict)  # mode -> L text or None
    score: float | None = None


def verify_packing(n: int, xs, ys, angles, digits: int | None = None, modes=READ_MODES) -> PackingResult:
    """Authoritative check of one packing via official_metric.evaluate_single_puzzle.

    The packing is written as CSV text, pushed through each read mode exactly
    as Kaggle's score() would, and evaluated by the official metric.  Passes
    only if every mode returns 'ok'.  L is the max over modes.
    """
    text = packing_to_csv_text(n, xs, ys, angles, digits)
    return verify_csv_text(n, text, modes)


def verify_csv_text(n: int, text: str, modes=READ_MODES) -> PackingResult:
    reasons, Ls = {}, {}
    cache: dict[tuple, tuple] = {}
    for mode in modes:
        try:
            puzzles = _puzzles_from_text(text, mode)
        except Exception as e:  # whole-file error
            reasons[mode] = f'submission error: {e}'
            Ls[mode] = None
            continue
        rows = puzzles.get(n, [])
        key = _rows_key(rows)
        if key not in cache:
            try:
                cache[key] = om.evaluate_single_puzzle(n, rows)
            except Exception as e:  # mirror _evaluate_puzzle_worker
                cache[key] = (n, om.infeasible_score(n), None, f'worker error: {e}')
        _, _, L_text, reason = cache[key]
        reasons[mode] = reason
        Ls[mode] = L_text
    ok = all(reasons[m] == 'ok' for m in modes)
    if not ok:
        return PackingResult(False, None, None, reasons, Ls, None)
    worst = max((Decimal(Ls[m]), Ls[m]) for m in modes)[1]
    L = float(worst)
    return PackingResult(True, L, worst, reasons, Ls, max(0.0, om.score_puzzle(n, L)))


# ---------------------------------------------------------------------------
# whole submission
# ---------------------------------------------------------------------------


@dataclass
class SubmissionResult:
    total: float  # worst case over modes, per n
    totals_by_mode: dict
    per_n: dict  # n -> dict(score, L, reason_by_mode)
    failures: list  # (n, mode, reason)
    error: str | None = None
    seconds: float = 0.0


def verify_submission(path: str, cores: int = DEFAULT_CORES, modes=READ_MODES, ns=None) -> SubmissionResult:
    """Score a full submission file with the official metric under each read mode.

    Uses official_metric._evaluate_puzzles_parallel (KAGGLE_CORES patched to
    ``cores`` at runtime).  Puzzles whose text is identical between modes are
    evaluated once.  Per n the worst (largest) score over modes is kept.
    """
    t0 = time.time()
    om.KAGGLE_CORES = cores  # runtime monkeypatch, official_metric.py untouched
    puzzle_ns = set(ns) if ns is not None else set(range(1, MAX_N + 1))
    with open(path) as f:
        raw = f.read()
    per_mode: dict[str, dict[int, tuple]] = {}
    prev_puzzles = None
    prev_results = None
    for mode in modes:
        try:
            puzzles = _puzzles_from_text(raw, mode)
        except Exception as e:
            return SubmissionResult(float('nan'), {}, {}, [], f'{mode}: {type(e).__name__}: {e}', time.time() - t0)
        if prev_puzzles is None:
            todo = puzzle_ns
        else:  # only re-evaluate puzzles whose text changed
            todo = {n for n in puzzle_ns if _rows_key(puzzles.get(n, [])) != _rows_key(prev_puzzles.get(n, []))}
        sub = {n: r for n, r in puzzles.items() if n in todo}
        _, results = om._evaluate_puzzles_parallel(sub, todo) if todo else (0.0, [])
        res = {r[0]: r for r in results}
        if prev_results is not None:
            for n in puzzle_ns - todo:
                res[n] = prev_results[n]
        per_mode[mode] = res
        prev_puzzles, prev_results = puzzles, res
    per_n, failures = {}, []
    totals = {m: math.fsum(per_mode[m][n][1] for n in puzzle_ns) for m in modes}
    for n in sorted(puzzle_ns):
        scores = {m: per_mode[m][n][1] for m in modes}
        reasons = {m: per_mode[m][n][3] for m in modes}
        Ls = {m: per_mode[m][n][2] for m in modes}
        worst_mode = max(modes, key=lambda m: scores[m])
        per_n[n] = {'score': scores[worst_mode], 'L': Ls[worst_mode], 'reasons': reasons}
        for m in modes:
            if reasons[m] != 'ok':
                failures.append((n, m, reasons[m]))
    total = math.fsum(per_n[n]['score'] for n in puzzle_ns)
    return SubmissionResult(total, totals, per_n, failures, None, time.time() - t0)


# ---------------------------------------------------------------------------
# NON-AUTHORITATIVE fast float pre-check (numba) for optimizers
# ---------------------------------------------------------------------------
# These use plain float64 and a tolerance.  They are for rejecting obviously
# bad candidates quickly inside search loops.  A packing is valid only if
# verify_packing / verify_submission says so.

try:
    from numba import njit
except ImportError:  # pragma: no cover
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


@njit(cache=True)
def _corners(cx, cy, a):
    c = math.cos(a)
    s = math.sin(a)
    h = 0.5
    dx1 = h * c - h * s
    dy1 = h * s + h * c
    dx2 = -h * c - h * s
    dy2 = -h * s + h * c
    px = np.empty(4)
    py = np.empty(4)
    px[0] = cx + dx1; py[0] = cy + dy1
    px[1] = cx + dx2; py[1] = cy + dy2
    px[2] = cx - dx1; py[2] = cy - dy1
    px[3] = cx - dx2; py[3] = cy - dy2
    return px, py


@njit(cache=True)
def pair_penetration(x1, y1, a1, x2, y2, a2):
    """SAT penetration depth of two unit squares (float64, NON-AUTHORITATIVE).

    Returns min over the 4 edge normals of the projected overlap.  > 0 means
    overlapping by that much; < 0 means separated by at least -value along
    some edge normal; 0 is touching.
    """
    p1x, p1y = _corners(x1, y1, a1)
    p2x, p2y = _corners(x2, y2, a2)
    best = 1e300
    for k in range(4):
        if k == 0:
            ax = math.cos(a1); ay = math.sin(a1)
        elif k == 1:
            ax = -math.sin(a1); ay = math.cos(a1)
        elif k == 2:
            ax = math.cos(a2); ay = math.sin(a2)
        else:
            ax = -math.sin(a2); ay = math.cos(a2)
        mn1 = 1e300; mx1 = -1e300; mn2 = 1e300; mx2 = -1e300
        for q in range(4):
            v1 = ax * p1x[q] + ay * p1y[q]
            v2 = ax * p2x[q] + ay * p2y[q]
            if v1 < mn1: mn1 = v1
            if v1 > mx1: mx1 = v1
            if v2 < mn2: mn2 = v2
            if v2 > mx2: mx2 = v2
        ov = min(mx1, mx2) - max(mn1, mn2)
        if ov < best:
            best = ov
    return best


@njit(cache=True)
def max_penetration(xs, ys, angs):
    """Worst pair penetration over all pairs (NON-AUTHORITATIVE).

    Returns (pen, i, j).  Pairs whose centres are farther than sqrt(2)+0.01
    cannot interact and are reported as pen=-1 at most.
    """
    n = xs.shape[0]
    worst = -1.0
    wi = -1
    wj = -1
    lim = (math.sqrt(2.0) + 0.01) ** 2
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx * dx + dy * dy > lim:
                continue
            p = pair_penetration(xs[i], ys[i], angs[i], xs[j], ys[j], angs[j])
            if p > worst:
                worst = p
                wi = i
                wj = j
    return worst, wi, wj


@njit(cache=True)
def side_length(xs, ys, angs):
    """Float64 bounding side max(max_x-min_x, max_y-min_y) (NON-AUTHORITATIVE)."""
    mnx = 1e300; mxx = -1e300; mny = 1e300; mxy = -1e300
    for i in range(xs.shape[0]):
        px, py = _corners(xs[i], ys[i], angs[i])
        for q in range(4):
            if px[q] < mnx: mnx = px[q]
            if px[q] > mxx: mxx = px[q]
            if py[q] < mny: mny = py[q]
            if py[q] > mxy: mxy = py[q]
    return max(mxx - mnx, mxy - mny)


def precheck(xs, ys, angs, clearance: float = 1e-12) -> bool:
    """NON-AUTHORITATIVE: True if every pair is separated by >= clearance (float64)."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    angs = np.asarray(angs, dtype=np.float64)
    if xs.shape[0] < 2:
        return True
    pen, _, _ = max_penetration(xs, ys, angs)
    return pen <= -clearance


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv=None):
    ap = argparse.ArgumentParser(description='Verify a submission with the official metric (str + float read modes).')
    ap.add_argument('submission')
    ap.add_argument('--cores', type=int, default=DEFAULT_CORES)
    ap.add_argument('--modes', default=','.join(READ_MODES))
    args = ap.parse_args(argv)
    modes = tuple(m for m in args.modes.split(',') if m)
    r = verify_submission(args.submission, cores=args.cores, modes=modes)
    if r.error:
        print(f'SUBMISSION REJECTED: {r.error}')
        return 2
    for m in modes:
        print(f'total[{m}] = {r.totals_by_mode[m]!r}')
    print(f'total (worst mode per n) = {r.total!r}')
    print(f'failures: {len(r.failures)}')
    for n, m, reason in r.failures[:50]:
        print(f'  n={n} mode={m}: {reason}')
    print(f'seconds: {r.seconds:.1f}')
    return 0 if not r.failures else 1


if __name__ == '__main__':
    sys.exit(main())
