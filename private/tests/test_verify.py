"""Tests for src/verify.py and src/store.py (authority: src/official_metric.py)."""

import json
import math
import os
import sys

import mpmath
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
import paths

import assemble  # noqa: E402
import store  # noqa: E402
import verify  # noqa: E402

S5 = 2 + 1 / math.sqrt(2)  # optimal side for n=5


def n5_packing(gap, digits=None):
    """4 axis-aligned squares in the corners of a square of side 2+1/sqrt(2)+gap,
    one 45-degree square in the middle.  gap>0 opens every contact by gap/sqrt(2);
    gap<0 makes the tilted square overlap the corner squares by |gap|/sqrt(2)."""
    mpmath.mp.dps = 60
    s = 2 + 1 / mpmath.sqrt(2) + mpmath.mpf(gap)
    h = mpmath.mpf(1) / 2
    xs = [h, s - h, h, s - h, s / 2]
    ys = [h, h, s - h, s - h, s / 2]
    angs = [mpmath.mpf(0)] * 4 + [mpmath.pi / 4]
    f = (lambda v: verify.fmt(v, digits))
    return [f(v) for v in xs], [f(v) for v in ys], [f(v) for v in angs]


# --------------------------------------------------------------- basic geometry

def test_clear_overlap_fails():
    r = verify.verify_packing(2, [0.5, 0.9], [0.5, 0.6], [0.0, 0.3])
    assert not r.ok
    assert all('overlap' in v for v in r.reasons.values())


def test_identical_squares_fail():
    r = verify.verify_packing(2, [0.5, 0.5], [0.5, 0.5], [0.0, 0.0])
    assert not r.ok


def test_axis_aligned_touching_passes():
    r = verify.verify_packing(2, ['0.5', '1.5'], ['0.5', '0.5'], ['0', '0'])
    assert r.ok, r.reasons
    assert r.L == 2.0


@pytest.mark.parametrize('digits', [None, 30])
def test_tilted_n5_with_margin_passes_after_float_roundtrip(digits):
    xs, ys, angs = n5_packing(1e-12, digits)
    r = verify.verify_packing(5, xs, ys, angs)
    assert r.ok, r.reasons
    assert r.reasons == {'str': 'ok', 'float': 'ok'}
    assert abs(r.L - (S5 + 1e-12)) < 1e-13
    assert 0.2106 < r.score < 0.2107


def test_tilted_n5_overlap_1e6_fails():
    xs, ys, angs = n5_packing(-math.sqrt(2) * 1e-6)  # ~1e-6 penetration
    r = verify.verify_packing(5, xs, ys, angs)
    assert not r.ok
    assert all('overlap' in v for v in r.reasons.values())


def test_float_roundtrip_can_break_a_tight_high_precision_packing():
    """Documented finding: 50-digit literals with a 1e-16 gap pass the str read
    but the float64 read destroys the gap.  verify_packing must reject it."""
    xs, ys, angs = n5_packing(1e-16, 50)
    r = verify.verify_packing(5, xs, ys, angs)
    assert r.reasons['str'] == 'ok'
    assert r.reasons['float'] != 'ok'
    assert not r.ok


# --------------------------------------------------------------- literal / format rules

def test_101_char_literal_rejected_100_accepted():
    lit100 = '0.5' + '0' * 97
    lit101 = '0.5' + '0' * 98
    assert len(lit100) == 100 and len(lit101) == 101
    r_ok = verify.verify_packing(2, [lit100, '1.5'], ['0.5', '0.5'], ['0', '0'], modes=('str',))
    assert r_ok.ok, r_ok.reasons
    with pytest.raises(ValueError):
        verify.fmt(lit101)  # fmt refuses to emit it
    text = 'id,n,square_id,x,y,angle\n0,2,0,' + lit101 + ',0.5,0\n1,2,1,1.5,0.5,0\n'
    r = verify.verify_csv_text(2, text, modes=('str',))
    assert not r.ok and 'not a decimal number' in r.reasons['str']


@pytest.mark.parametrize('bad', ['nan', 'inf', '1/2', 'sqrt(2)', '0x1p-1', '1e400'])
def test_non_decimal_literals_rejected(bad):
    text = f'id,n,square_id,x,y,angle\n0,1,0,{bad},0.5,0\n'
    r = verify.verify_csv_text(1, text, modes=('str',))
    assert not r.ok


def test_wrong_square_id_set_rejected():
    text = 'id,n,square_id,x,y,angle\n0,2,0,0.5,0.5,0\n1,2,2,1.5,0.5,0\n'
    r = verify.verify_csv_text(2, text)
    assert not r.ok
    assert all('square_ids should be' in v for v in r.reasons.values())


def test_wrong_row_count_rejected():
    text = 'id,n,square_id,x,y,angle\n0,2,0,0.5,0.5,0\n'
    r = verify.verify_csv_text(2, text)
    assert not r.ok and all('expected 2 rows' in v for v in r.reasons.values())


def test_coordinate_and_angle_bounds_rejected():
    r = verify.verify_packing(1, ['10000.5'], ['0.5'], ['0'])
    assert not r.ok and 'out of bounds' in r.reasons['str']
    r = verify.verify_packing(1, ['0.5'], ['0.5'], ['100.5'])
    assert not r.ok and 'angle out of bounds' in r.reasons['str']


def test_n_out_of_range_is_whole_submission_error():
    text = 'id,n,square_id,x,y,angle\n0,1001,0,0.5,0.5,0\n'
    r = verify.verify_csv_text(1001, text, modes=('str',))
    assert not r.ok and r.reasons['str'].startswith('submission error')


def test_fmt_default_is_float_roundtrip_fixed_point():
    rng = np.random.default_rng(0)
    vals = list(rng.uniform(-35, 35, 500)) + [0.0, 1e-5, 1 / 3, math.pi / 4]
    lines = ['id,n,square_id,x,y,angle'] + [f'{i},1,0,{verify.fmt(v)},0.5,0.1' for i, v in enumerate(vals)]
    text = '\n'.join(lines) + '\n'
    assert verify.kaggle_text(text, 'str').splitlines()[1:] == verify.kaggle_text(text, 'float').splitlines()[1:]


# --------------------------------------------------------------- numba pre-check (non-authoritative)

def test_numba_precheck_consistent():
    xs, ys, angs = n5_packing(1e-9)
    f = lambda a: np.array([float(v) for v in a])
    assert verify.precheck(f(xs), f(ys), f(angs), clearance=1e-12)
    xs, ys, angs = n5_packing(-1e-6)
    assert not verify.precheck(f(xs), f(ys), f(angs), clearance=0.0)
    assert abs(verify.side_length(f(xs), f(ys), f(angs)) - (S5 - 1e-6)) < 1e-12


# --------------------------------------------------------------- store

def test_store_save_if_better(tmp_path):
    d = str(tmp_path / 'own')
    # invalid packing refused, nothing written
    r = store.save_if_better(2, [0.5, 0.9], [0.5, 0.6], [0.0, 0.0], {'method': 't'}, own_dir=d)
    assert not r['saved'] and 'invalid' in r['reason']
    assert not os.path.exists(os.path.join(d, 'n0002.csv'))
    # first valid packing saved
    r = store.save_if_better(5, *assemble.grid_packing(5), {'method': 'grid', 'seed': 0}, own_dir=d)
    assert r['saved'], r
    meta = json.load(open(os.path.join(d, 'n0005.json')))
    assert meta['method'] == 'grid' and meta['L'].startswith('3.000')
    # better packing replaces it
    r = store.save_if_better(5, *n5_packing(1e-12), {'method': 'n5', 'seed': 1}, own_dir=d)
    assert r['saved'], r
    good_csv = open(os.path.join(d, 'n0005.csv')).read()
    # worse (grid) refused; equal refused (strictly better required)
    r = store.save_if_better(5, *assemble.grid_packing(5), {'method': 'grid'}, own_dir=d)
    assert not r['saved'] and 'not strictly better' in r['reason']
    r = store.save_if_better(5, *n5_packing(1e-12), {'method': 'same'}, own_dir=d)
    assert not r['saved']
    # invalid refused even though its L is smaller
    r = store.save_if_better(5, *n5_packing(-1e-6), {'method': 'bad'}, own_dir=d)
    assert not r['saved'] and 'invalid' in r['reason']
    assert open(os.path.join(d, 'n0005.csv')).read() == good_csv
    assert json.load(open(os.path.join(d, 'n0005.json')))['method'] == 'n5'
    assert not [f for f in os.listdir(d) if f.startswith('.tmp_')]


def test_store_replaces_corrupted_existing(tmp_path):
    d = str(tmp_path / 'own')
    os.makedirs(d)
    with open(os.path.join(d, 'n0002.csv'), 'w') as f:  # overlapping "stored" packing
        f.write('n,square_id,x,y,angle\n2,0,0.5,0.5,0\n2,1,0.6,0.5,0\n')
    r = store.save_if_better(2, ['0.5', '1.5'], ['0.5', '0.5'], ['0', '0'], {'method': 'grid'}, own_dir=d)
    assert r['saved'] and 'failed re-verification' in r['reason']


# --------------------------------------------------------------- whole-file path

def test_verify_submission_on_sample_subset():
    sample = paths.SAMPLE
    if not os.path.exists(sample):
        pytest.skip('competition sample not present (cloud clone has no public/)')
    r = verify.verify_submission(sample, cores=2, ns=range(1, 21))
    expect = math.fsum(math.ceil(math.sqrt(n)) / math.sqrt(n) - 1 for n in range(1, 21))
    assert r.error is None and not r.failures
    assert abs(r.total - expect) < 1e-12
