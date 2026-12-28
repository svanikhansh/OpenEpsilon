"""Regenerate private/site/assets/data.js from our own packings (and best_known.csv as a reference).
Run: python3 -I private/site_build.py   (-I because it reads public/best_known.csv as data)"""
import json, math, csv, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OWN = os.path.join(ROOT, 'private', 'own')
VIEW = [5, 10, 11, 17, 18, 19, 26, 27, 37, 41, 52, 53, 66, 85, 101, 128, 145, 148, 170]
own = [float(json.load(open(f'{OWN}/n{n:04d}.json'))['L']) for n in range(1, 1001)]
pub = {int(r['n']): float(r['L']) for r in csv.DictReader(open(os.path.join(ROOT, 'public', 'best_known.csv')))}
H = np.zeros((20, 46)); tilt = []; P = {}
for n in range(1, 1001):
    X = pd.read_csv(f'{OWN}/n{n:04d}.csv')[['x', 'y', 'angle']].values.astype(float)
    f = np.abs(np.mod(X[:, 2] + math.pi / 4, math.pi / 2) - math.pi / 4) * 180 / math.pi
    up = f < 1e-4; tilt.append(int((~up).sum()))
    H[(n - 1) // 50, 0] += up.sum(); np.add.at(H[(n - 1) // 50], np.clip(np.ceil(f[~up]).astype(int), 1, 45), 1)
    if n in VIEW:
        h = 0.5 * (np.abs(np.cos(X[:, 2])) + np.abs(np.sin(X[:, 2])))
        X[:, 0] -= (X[:, 0] - h).min(); X[:, 1] -= (X[:, 1] - h).min()
        P[n] = [[round(a, 4), round(b, 4), round(c, 4)] for a, b, c in X]
H = H / H.sum(1, keepdims=True)
D = {'own': [round(x, 6) for x in own], 'pub': [round(pub[n], 6) for n in range(1, 1001)], 'tilt': tilt,
     'ang': [[round(v, 5) for v in r] for r in H]}
js = 'window.OE_DATA = ' + json.dumps({'P': P, 'D': D}, separators=(',', ':')) + ';\n'
open(os.path.join(ROOT, 'private', 'site', 'assets', 'data.js'), 'w').write(js)
print('data.js', len(js), 'own total', round(sum(L / math.sqrt(n + 1) - 1 for n, L in enumerate(own)), 5))
