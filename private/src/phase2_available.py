"""Phase 2: estimates of score available per group, and small-vs-large-n tests."""
import math
import numpy as np
import pandas as pd

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
R = paths.PROJECT + '/'
b = pd.read_csv(R + 'private/research/phase2_per_n.csv').set_index('n')
D = {(int(a), int(c)): d for a, c, d in zip(b.k, b.r, b.delta)}

# (1) designed cells: how much do they beat their inheritance?  (delta units)
des = b[(b.r > 0) & ~b.inherited & ~b.at_grid & b.gain_vs_inherit.notna()]
g = des.gain_vs_inherit
print('designed cells with a (k-1, r) parent:', len(des), ' gain over inheritance (delta):',
      'median %.4f  q25 %.4f  q75 %.4f' % (g.median(), g.quantile(.25), g.quantile(.75)))
for lo, hi in [(3, 10), (11, 20), (21, 31)]:
    gg = des[(des.k >= lo) & (des.k <= hi)].gain_vs_inherit
    print(f'  k {lo}-{hi}: n={len(gg)} median gain {gg.median():.4f}')
# apply the median gain of the same k-range to inherited cells
inh = b[b.inherited]
est = 0.0
for nn, row in inh.iterrows():
    kr = des[(des.k >= row.k - 4) & (des.k <= row.k + 4)].gain_vs_inherit
    est += kr.median() / math.sqrt(nn)
print('(1) inherited sizes:', len(inh), ' est. available if they gained like designed neighbours: %.4f' % est)

# (2) grid frontier: extrapolate delta past the last tilted size in each gap
tot2, rows = 0.0, []
for k in range(2, 31):
    s = b[(b.k == k) & (b.r > 0)].sort_values('r')
    if not s.at_grid.any(): continue
    rstar = int(s[s.at_grid].r.min())
    d1, d2 = D[(k, rstar - 1)], D.get((k, rstar - 2), None)
    slope = d1 - d2 if d2 is not None else 0.1
    pred = d1 + slope
    gain = max(0.0, 1 - pred) / math.sqrt(k * k + rstar)
    rows.append((k, rstar, round(d1, 4), round(pred, 4), gain))
    tot2 += gain
print('(2) pushing the grid frontier by one size per k (linear extrapolation): %.4f' % tot2,
      ' sizes affected:', sum(1 for r in rows if r[4] > 0))

# (3) residual looseness of designed cells vs a smooth model delta ~ f(k, p)
#     fit per position bin p = r/(2k+1): delta = a + b/k^c is too fussy; use the
#     lower envelope across k: for fixed r, delta should not increase with k (add-L);
#     for fixed p, compare to the median of neighbouring k at the same p.
t = b[(b.r > 0) & ~b.at_grid].copy()
t['p'] = t.r / (2 * t.k + 1)
resid = []
for nn, row in t.iterrows():
    nb = t[(t.k != row.k) & ((t.k - row.k).abs() <= 3) & ((t.p - row.p).abs() < 0.03)]
    if len(nb) >= 3:
        resid.append((nn, row.delta - nb.delta.median()))
rs = pd.DataFrame(resid, columns=['n', 'resid']).set_index('n')
pos = rs[rs.resid > 0.005]
print('(3) designed/inherited sizes with delta > neighbour median by 0.005+:', len(pos),
      ' available if brought to the median: %.4f' % sum(r / math.sqrt(n) for n, r in pos.resid.items()))
print('    worst 15:', [(int(n), round(r, 4)) for n, r in pos.resid.sort_values(ascending=False).head(15).items()])

# small vs large n: Friedman 2009 table (DS7, Table 1) against best_known
friedman = {5: 2.7072, 10: 3.7072, 11: 3.8771, 17: 4.6756, 18: 4.8229, 19: 4.8857, 26: 5.6214, 27: 5.7072,
            28: 5.8285, 29: 5.9344, 37: 6.5987, 38: 6.7072, 39: 6.8189, 40: 6.8285, 41: 6.9473, 50: 7.5987,
            51: 7.7044, 52: 7.7072, 53: 7.8231, 54: 7.8488, 55: 7.9871, 65: 8.5356, 66: 8.6569, 67: 8.7072,
            68: 8.8229, 69: 8.8287, 70: 8.9121, 71: 8.9633, 82: 9.5356, 83: 9.6569, 84: 9.7072, 85: 9.7427,
            86: 9.8229, 87: 9.8520, 88: 9.9018, 89: 9.9498}
fr_grid = {n for n in range(1, 101) if n not in friedman}
better, same, worse = [], [], []
for nn, L in friedman.items():
    bk = b.L[nn]
    (better if bk < L - 2e-4 else worse if bk > L + 1e-4 else same).append((nn, round(L - bk, 4)))
print('n<=100 tilted entries in Friedman 2009 (4-digit, rounded up):', len(friedman))
print('  best_known better by >2e-4:', better)
print('  same within rounding:', len(same), ' worse:', worse)
newtilt = [nn for nn in fr_grid if not b.at_grid[nn] and b.r[nn] != 0]
print('  sizes Friedman lists at the grid but best_known tilts:', newtilt)

# ---- breakdown of estimates (1) and (3) by group and band (union, max per n)
avail = {}
for nn, row in inh.iterrows():
    kr = des[(des.k >= row.k - 4) & (des.k <= row.k + 4)].gain_vs_inherit
    avail[nn] = max(avail.get(nn, 0), kr.median() / math.sqrt(nn))
for nn, r in pos.resid.items():
    avail[nn] = max(avail.get(nn, 0), r / math.sqrt(nn))
for k_, rstar, d1, pred, gain in rows:
    if gain > 0: avail[k_ * k_ + rstar] = max(avail.get(k_ * k_ + rstar, 0), gain)
b['avail'] = pd.Series(avail)
b['avail'] = b.avail.fillna(0)
print('\nunion estimate total %.4f over %d sizes' % (b.avail.sum(), (b.avail > 0).sum()))
print(b.groupby('group').agg(sizes=('avail', lambda s: int((s > 0).sum())), avail=('avail', 'sum')).round(4))
print(b.groupby('band').agg(sizes=('avail', lambda s: int((s > 0).sum())), avail=('avail', 'sum'),
      score=('score', 'sum')).round(4))
b[['k', 'r', 'L', 'delta', 'score', 'group', 'band', 'inherited', 'at_grid', 'avail']].to_csv(R + 'private/research/phase2_per_n.csv')
print('top 25 sizes by estimated available:', [(int(n), round(v, 5)) for n, v in b.avail.sort_values(ascending=False).head(25).items()])
