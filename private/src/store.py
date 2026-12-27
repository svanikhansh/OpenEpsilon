"""own/ store: best VERIFIED packing per n, never overwritten by a worse one.

Layout:
  own/n{n:04d}.csv   columns n,square_id,x,y,angle (decimal literals)
  own/n{n:04d}.json  {"n", "L", "score", "method", "seed", "timestamp", ...}

save_if_better(n, xs, ys, angles, meta) writes only if
  1. the new packing passes verify.verify_packing (official metric, str AND
     float read modes), and
  2. its L is strictly smaller than the existing file's L, where the existing
     file is RE-VERIFIED first (an existing file that no longer verifies is
     treated as absent and reported in the return value).
Writes are atomic (temp file + os.replace) and serialised per n with an
exclusive flock, so parallel optimizers cannot interleave.
"""

from __future__ import annotations

import fcntl
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from decimal import Decimal

_SRC = os.path.dirname(os.path.abspath(__file__))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

import verify  # noqa: E402

import paths
ROOT = paths.PROJECT
OWN_DIR = paths.OWN


def _paths(n: int, own_dir: str):
    base = os.path.join(own_dir, f'n{n:04d}')
    lock_dir = os.path.join(own_dir, '.locks')
    os.makedirs(lock_dir, exist_ok=True)
    return base + '.csv', base + '.json', os.path.join(lock_dir, f'n{n:04d}.lock')


@contextmanager
def _locked(path: str):
    with open(path, 'a') as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _atomic_write(path: str, text: str):
    d = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(dir=d, prefix='.tmp_', suffix=os.path.basename(path))
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def load(n: int, own_dir: str = OWN_DIR):
    """Return (xs, ys, angles) as literal strings, or None if no file."""
    csv_path, _, _ = _paths(n, own_dir)
    if not os.path.exists(csv_path):
        return None
    xs, ys, angs = [None] * n, [None] * n, [None] * n
    with open(csv_path) as f:
        header = f.readline().strip().split(',')
        if header != ['n', 'square_id', 'x', 'y', 'angle']:
            raise ValueError(f'{csv_path}: bad header {header}')
        for line in f:
            if not line.strip():
                continue
            nn, sid, x, y, a = line.strip().split(',')
            if int(nn) != n:
                raise ValueError(f'{csv_path}: row for n={nn}')
            sid = int(sid)
            xs[sid], ys[sid], angs[sid] = x, y, a
    if any(v is None for v in xs):
        raise ValueError(f'{csv_path}: missing square ids')
    return xs, ys, angs


def verify_existing(n: int, own_dir: str = OWN_DIR):
    """Re-verify own/ file for n. Returns PackingResult or None if absent/unreadable."""
    try:
        p = load(n, own_dir)
    except Exception:
        return verify.PackingResult(False, None, None, {'load': 'unreadable'}, {})
    if p is None:
        return None
    return verify.verify_packing(n, *p)


def save_if_better(n: int, xs, ys, angles, meta: dict | None = None, digits: int | None = None,
                   own_dir: str = OWN_DIR) -> dict:
    """Verify and store a packing if strictly better than the stored one.

    xs/ys/angles may be floats (formatted with verify.fmt(., digits)) or
    decimal literal strings (kept verbatim).  Returns a dict with keys
    saved (bool), reason (str), L (new L text or None), old_L (text or None).
    """
    meta = dict(meta or {})
    os.makedirs(own_dir, exist_ok=True)
    sx = [verify.fmt(v, digits) for v in xs]
    sy = [verify.fmt(v, digits) for v in ys]
    sa = [verify.fmt(v, digits) for v in angles]
    new = verify.verify_packing(n, sx, sy, sa)
    if not new.ok:
        return {'saved': False, 'reason': f'new packing invalid: {new.reasons}', 'L': None, 'old_L': None}
    csv_path, json_path, lock_path = _paths(n, own_dir)
    with _locked(lock_path):
        old = verify_existing(n, own_dir)
        old_L = old.L_text if (old is not None and old.ok) else None
        note = ''
        if old is not None and not old.ok:
            note = f' (existing file failed re-verification: {old.reasons})'
        if old_L is not None and Decimal(new.L_text) >= Decimal(old_L):
            return {'saved': False, 'reason': f'not strictly better: new {new.L_text} >= old {old_L}',
                    'L': new.L_text, 'old_L': old_L}
        lines = ['n,square_id,x,y,angle'] + [f'{n},{i},{sx[i]},{sy[i]},{sa[i]}' for i in range(n)]
        record = {
            'n': n,
            'L': new.L_text,
            'score': new.score,
            'method': meta.pop('method', 'unknown'),
            'seed': meta.pop('seed', None),
            'timestamp': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
            'previous_L': old_L,
            **meta,
        }
        _atomic_write(csv_path, '\n'.join(lines) + '\n')
        _atomic_write(json_path, json.dumps(record, indent=1) + '\n')
    return {'saved': True, 'reason': 'saved' + note, 'L': new.L_text, 'old_L': old_L}
