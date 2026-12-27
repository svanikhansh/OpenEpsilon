"""Phase 2: structure of best_known.csv (plots, loose n, groups, inherited packings).

Notation: k = floor(sqrt n), r = n - k^2 (offset above the perfect square, 0..2k),
delta = L - k. The add-an-L rule (Friedman DS7; Kearney-Shiu 2002) gives
delta(k, r) <= delta(k-1, r): a packing of (k-1)^2 + r in side k-1+delta plus an
L of 2k-1 squares packs k^2 + r in side k+delta. Equality to 1e-9 means the
public packing for (k, r) is no better than the inherited one ("inherited").
"""
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
R = paths.PROJECT + '/'
b = pd.read_csv(R + 'public/best_known.csv')
b['L'] = b.L.astype(float)
n = b.n.values
k = np.floor(np.sqrt(n) + 1e-12).astype(int)
b['k'], b['r'] = k, n - k * k
b['delta'] = b.L - b.k
b['score'] = b.L / np.sqrt(n) - 1
b['grid_L'] = np.ceil(np.sqrt(n) - 1e-12)
b['at_grid'] = (b.L - b.grid_L).abs() < 1e-9
b['excess'] = b.L - np.sqrt(n)
b['waste'] = b.L ** 2 - n
D = {(int(a), int(c)): d for a, c, d in zip(b.k, b.r, b.delta)}

# inherited: delta(k,r) == delta(k-1,r) (only meaningful when (k-1, r) exists, r <= 2k-2)
inh = []
for a, c, d in zip(b.k, b.r, b.delta):
    p = D.get((a - 1, c))
    inh.append(p is not None and c > 0 and abs(d - p) < 1e-9 and d < 1 - 1e-9)
b['inherited'] = inh
# strictly improved over inheritance
imp = []
for a, c, d in zip(b.k, b.r, b.delta):
    p = D.get((a - 1, c))
    imp.append(None if p is None or c == 0 else p - d)
b['gain_vs_inherit'] = imp

def group(row):
    if row.r == 0: return 'A perfect square'
    if (row.k + 1) ** 2 - row.n <= 3: return 'B just below square (k^2-1..-3)'
    if row.at_grid: return 'E grid (rest of upper gap)'
    if row.r <= 3: return 'C just above square (k^2+1..3)'
    return 'D tilted mid-gap'
b['group'] = b.apply(group, axis=1)
b['band'] = pd.cut(b.n, [0, 100, 300, 600, 1000], labels=['1-100', '101-300', '301-600', '601-1000'])
b.to_csv(R + 'private/research/phase2_per_n.csv', index=False)

# ---- plots
fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
ax[0].plot(n, np.ceil(np.sqrt(n) - 1e-12) / np.sqrt(n) - 1, color='#cccccc', lw=1, label='grid')
ax[0].plot(n, b.score, color='#257de0', lw=0.8, label='best_known')
ax[0].scatter(n[b.inherited], b.score[b.inherited], s=6, color='#f47230', zorder=3, label='inherited (= smaller size + L)')
ax[0].set_ylim(0, 0.25); ax[0].set_ylabel('score = L/sqrt(n) - 1'); ax[0].legend(frameon=False)
ax[0].set_title('Per-n score of best_known (total %.6f)' % b.score.sum(), loc='left')
ax[1].plot(n, np.ceil(np.sqrt(n) - 1e-12) - np.sqrt(n), color='#cccccc', lw=1, label='grid')
ax[1].plot(n, b.excess, color='#257de0', lw=0.8, label='best_known')
ax[1].set_ylabel('L - sqrt(n)'); ax[1].set_xlabel('n'); ax[1].legend(frameon=False)
plt.tight_layout(); plt.savefig(R + 'private/research/figs/score_and_excess.png', dpi=110); plt.close()

# delta heatmap over (k, r/(2k+1))
fig, ax = plt.subplots(figsize=(12, 5))
for a in range(2, 32):
    s = b[(b.k == a) & (b.r > 0)]
    pos = s.r / (2 * a + 1)
    c = np.where(s.at_grid, '#dddddd', np.where(s.inherited, '#f47230', '#257de0'))
    ax.scatter(pos, s.delta, s=6, c=c)
ax.set_xlabel('position in gap r/(2k+1)'); ax.set_ylabel('delta = L - k')
ax.set_title('delta vs position, all k (blue designed, orange inherited, grey grid)', loc='left')
plt.tight_layout(); plt.savefig(R + 'private/research/figs/delta_vs_position.png', dpi=110); plt.close()

# ---- tables
pd.set_option('display.width', 160)
print('TOTAL', b.score.sum())
print(b.groupby('group').agg(sizes=('n', 'size'), score=('score', 'sum'), inherited=('inherited', 'sum')).round(4))
print(b.groupby('band', observed=True).agg(sizes=('n', 'size'), score=('score', 'sum'), mean=('score', 'mean'),
      grid=('at_grid', 'sum'), inherited=('inherited', 'sum')).round(4))
t = b[b.r > 0]
print('inherited sizes:', int(b.inherited.sum()), 'score in them:', round(b.score[b.inherited].sum(), 4))
print('by k: designed/inherited/grid among r>0 (r<=2k-2)')
for a in range(3, 32):
    s = t[(t.k == a) & (t.r <= 2 * a - 2)]
    print(a, int((~s.inherited & ~s.at_grid).sum()), int(s.inherited.sum()), int(s.at_grid.sum()))
