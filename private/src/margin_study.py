"""Empirical safety-margin study for the CSV round-trip (results -> verify.py docstring).

Question: a tilted packing is built with exact contacts and then every
contact is opened by a gap g.  How large must g be so the official metric
still accepts it after (a) str read and (b) float64 read + to_csv?

Configurations (two-square puzzles, centres uniformly in [0, 32]^2 so the
float64 rounding of coordinates is as large as it can be for n <= 1000):
  corner_edge : random angles a, b; B's extreme corner touches A's face.
  edge_edge   : b = a (parallel tilted faces in contact, sliding offset).
  corner_corner: corner of B touches corner of A along A's face normal.
Encodings of the same geometry:
  s50_str    : 50-digit literals, str read mode.
  s50_float  : 50-digit literals, float read mode (correctly rounded).
  s50_float1u: like s50_float plus a random +-1 ulp parser error (models the
               pandas 'legacy' parser), the pessimistic case.
  f64        : geometry computed in float64 arithmetic and written with repr
               (what a float64 optimizer produces); str and float modes are
               identical for these strings.
Plus the n=5 packing (4 corner squares + 45-degree centre square) with the
container side opened by g.

Run: python3 src/margin_study.py  -> research/margin_study.json
"""

import json
import math
import os
import sys
from multiprocessing import Pool

import mpmath
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official_metric as om  # noqa: E402
import verify  # noqa: E402

GAPS = [0.0, 1e-30, 1e-17, 1e-16, 3e-16, 1e-15, 3e-15, 1e-14, 3e-14, 1e-13, 1e-12, 1e-10]
TRIALS = 150
DPS = 60


def _unit(theta):
    return mpmath.cos(theta), mpmath.sin(theta)


def _corners_mp(cx, cy, a):
    return om.compute_corners_mp(cx, cy, a)


def build_pair(kind, rng, gap):
    """Return (xs, ys, angles) as mpf for a two-square contact opened by gap."""
    mpmath.mp.dps = DPS
    cxA = mpmath.mpf(float(rng.uniform(2, 30)))
    cyA = mpmath.mpf(float(rng.uniform(2, 30)))
    a = mpmath.mpf(float(rng.uniform(0, 2 * math.pi)))
    if kind == 'edge_edge':
        b = a
    else:
        b = mpmath.mpf(float(rng.uniform(0, 2 * math.pi)))
    ux, uy = _unit(a)  # A's face normal
    vx, vy = -uy, ux  # tangent
    half = mpmath.mpf(1) / 2
    # B placed at origin first, then translated
    cB = _corners_mp(mpmath.mpf(0), mpmath.mpf(0), b)
    projB = [ux * x + uy * y for x, y in cB]
    minB = min(projB)
    if kind == 'corner_corner':
        t = half + mpmath.mpf(0)  # touch at A's corner (tangent coordinate 0.5)
        # B's extreme corner along -u at tangent coordinate t relative to A's centre
        k = projB.index(minB)
        tB = vx * cB[k][0] + vy * cB[k][1]
        tshift = t - tB
    elif kind == 'edge_edge':
        tshift = mpmath.mpf(float(rng.uniform(-0.9, 0.9)))
    else:
        k = projB.index(minB)
        tB = vx * cB[k][0] + vy * cB[k][1]
        tshift = mpmath.mpf(float(rng.uniform(-0.45, 0.45))) - tB
    nshift = half + gap - minB  # A's max projection (relative) is +1/2
    cxB = cxA + ux * nshift + vx * tshift
    cyB = cyA + uy * nshift + vy * tshift
    return [cxA, cxB], [cyA, cyB], [a, b]


def build_n5(gap):
    mpmath.mp.dps = DPS
    s = 2 + 1 / mpmath.sqrt(2) + gap
    h = mpmath.mpf(1) / 2
    xs = [h, s - h, h, s - h, s / 2]
    ys = [h, h, s - h, s - h, s / 2]
    angs = [mpmath.mpf(0)] * 4 + [mpmath.pi / 4]
    return xs, ys, angs


def _s50(v):
    return verify.fmt(v, 50)


def encode(xs, ys, angs, enc, rng):
    if enc == 's50_str' or enc == 's50_float':
        return [_s50(v) for v in xs], [_s50(v) for v in ys], [_s50(v) for v in angs], ('str',) if enc == 's50_str' else ('float',)
    if enc == 's50_float1u':
        def pert(v):
            f = float(_s50(v))
            k = int(rng.integers(-1, 2))
            return repr(float(np.nextafter(f, math.inf if k > 0 else -math.inf)) if k else f)
        return [pert(v) for v in xs], [pert(v) for v in ys], [pert(v) for v in angs], ('str',)
    raise ValueError(enc)


def build_pair_f64(kind, rng, gap):
    """Same geometry but every step in float64 (an optimizer's view)."""
    cxA, cyA = rng.uniform(2, 30), rng.uniform(2, 30)
    a = rng.uniform(0, 2 * math.pi)
    b = a if kind == 'edge_edge' else rng.uniform(0, 2 * math.pi)
    ux, uy = math.cos(a), math.sin(a)
    vx, vy = -uy, ux
    cB = om.compute_corners_float(0.0, 0.0, b)
    projB = [ux * x + uy * y for x, y in cB]
    minB = min(projB)
    k = projB.index(minB)
    tB = vx * cB[k][0] + vy * cB[k][1]
    if kind == 'corner_corner':
        tshift = 0.5 - tB
    elif kind == 'edge_edge':
        tshift = rng.uniform(-0.9, 0.9)
    else:
        tshift = rng.uniform(-0.45, 0.45) - tB
    nshift = 0.5 + gap - minB
    return ([cxA, cxA + ux * nshift + vx * tshift], [cyA, cyA + uy * nshift + vy * tshift], [a, b])


def run_cell(args):
    kind, enc, gap, seed = args
    rng = np.random.default_rng(seed)
    passed = 0
    reasons = {}
    for _ in range(TRIALS):
        if enc == 'f64':
            xs, ys, angs = build_pair_f64(kind, rng, gap)
            r = verify.verify_packing(2, xs, ys, angs)
        else:
            xs, ys, angs = build_pair(kind, rng, mpmath.mpf(gap))
            sx, sy, sa, modes = encode(xs, ys, angs, enc, rng)
            r = verify.verify_packing(2, sx, sy, sa, modes=modes)
        if r.ok:
            passed += 1
        else:
            why = [v for v in r.reasons.values() if v != 'ok'][0]
            why = why.split(':')[1].strip() if why.startswith('infeasible') else why
            reasons[why] = reasons.get(why, 0) + 1
    return {'kind': kind, 'enc': enc, 'gap': gap, 'pass': passed, 'trials': TRIALS, 'fail_reasons': reasons}


def run_n5(gap):
    out = {}
    xs, ys, angs = build_n5(mpmath.mpf(gap))
    for enc, digits in (('s50', 50), ('f64repr', None)):
        r = verify.verify_packing(5, xs, ys, angs, digits=digits)
        out[enc] = {'ok': r.ok, 'reasons': r.reasons, 'L': r.L_text}
    return {'gap': gap, **out}


def main():
    cells = []
    seed = 1000
    for kind in ('corner_edge', 'edge_edge', 'corner_corner'):
        for enc in ('s50_str', 's50_float', 's50_float1u', 'f64'):
            for g in GAPS:
                seed += 1
                cells.append((kind, enc, g, seed))
    with Pool(os.cpu_count()) as pool:
        res = pool.map(run_cell, cells, chunksize=1)
        n5 = pool.map(run_n5, GAPS + [-1e-6])
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'research', 'margin_study.json')
    with open(out_path, 'w') as f:
        json.dump({'pairs': res, 'n5': n5, 'trials': TRIALS}, f, indent=1)
    # compact table
    for kind in ('corner_edge', 'edge_edge', 'corner_corner'):
        print(f'\n{kind}: pass counts out of {TRIALS} per gap')
        print('enc'.ljust(12) + ''.join(f'{g:>8.0e}' for g in GAPS))
        for enc in ('s50_str', 's50_float', 's50_float1u', 'f64'):
            row = [c for c in res if c['kind'] == kind and c['enc'] == enc]
            print(enc.ljust(12) + ''.join(f"{c['pass']:>8d}" for c in row))
    print('\nn=5 (45-degree centre square), container opened by gap:')
    for r in n5:
        print(f"  gap={r['gap']:>8.0e}  s50: {r['s50']['ok']!s:5} {r['s50']['reasons']}  f64repr: {r['f64repr']['ok']!s:5} {r['f64repr']['reasons']}")


if __name__ == '__main__':
    main()
