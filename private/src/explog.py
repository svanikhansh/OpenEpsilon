"""Append-only experiment log: research/experiments.jsonl (fields required by the brief)."""
import json, os, time, fcntl
from decimal import Decimal

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
ROOT = paths.PROJECT
LOG = os.path.join(paths.RESEARCH, 'experiments.jsonl')
_BK = None


def best_known(n):
    global _BK
    if _BK is None:
        import csv
        with open(paths.BEST_KNOWN) as f:
            _BK = {int(r['n']): r['L'] for r in csv.DictReader(f)}
    return _BK[n]


def log(exp_id, hypothesis, method, n, seed, runtime, L, verified, lesson='', **extra):
    gap = None if L is None else float(Decimal(str(L)) - Decimal(best_known(n)))
    rec = dict(id=exp_id, time=time.strftime('%Y-%m-%dT%H:%M:%S'), hypothesis=hypothesis, method=method, n=n,
               seed=seed, runtime=round(runtime, 2), L=None if L is None else str(L), gap_to_best_known=gap,
               verified=verified, lesson=lesson, **extra)
    with open(LOG, 'a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps(rec) + '\n')
    return rec
