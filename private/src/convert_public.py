"""Convert public packing records (rational .cert, x/y/theta .txt, .npz) into submission-format CSVs
under public/converted/. Floats + finalize() (2e-12 clearance; exact contacts in records are unsafe
after rounding). Never executes or unpickles anything from the sources."""
import sys, os, glob, re, math
from fractions import Fraction as F
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
ROOT = paths.PROJECT
OUT = os.path.join(ROOT, 'public', 'converted')


def parse_cert(p):
    rows = [l.split() for l in open(p).read().splitlines() if l.strip() and not l.lstrip().startswith('#')]
    if not rows or len(rows[0]) != 2:
        return None
    n = int(rows[0][0])
    if not 1 <= n <= 1000 or len(rows) != n + 1 or any(len(r) != 3 for r in rows[1:]):
        return None
    X = np.zeros((n, 3))
    for i, (x, y, t) in enumerate(rows[1:]):
        X[i] = float(F(x)), float(F(y)), 2 * math.atan(float(F(t)))
    return n, X


def parse_txt(p):
    txt = open(p).read()
    m = re.search(r'#\s*n\s*=\s*(\d+)', txt)
    if not m or 'theta(rad)' not in txt:
        return None
    n = int(m.group(1))
    rows = [l.split() for l in txt.splitlines() if l.strip() and not l.startswith('#')]
    if not 1 <= n <= 1000 or len(rows) != n:
        return None
    return n, np.array([[float(v) for v in r[:3]] for r in rows])


def parse_npz(p):
    z = np.load(p, allow_pickle=False)
    if 'xy' not in z.files or 'th' not in z.files:
        return None
    X = np.c_[z['xy'], z['th']]
    n = len(X)
    return (n, X) if 1 <= n <= 1000 else None


def conv(p):
    try:
        r = parse_cert(p) if p.endswith('.cert') else parse_txt(p) if p.endswith('.txt') else parse_npz(p)
    except Exception:
        return p, None
    if r is None:
        return p, None
    n, X = r
    from pack.tighten import finalize
    try:
        Xf, Lf = finalize(X)
    except Exception:
        return p, None
    return p, (n, Xf, Lf)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    G = os.path.join(ROOT, 'public', sys.argv[1] if len(sys.argv) > 1 else 'github')
    files = [f for f in glob.glob(G + '/**/*.cert', recursive=True)]
    files += [f for f in glob.glob(G + '/**/n*.txt', recursive=True)]
    files += glob.glob(G + '/**/*.npz', recursive=True)
    files = [f for f in files if '/.git/' not in f]
    print('files', len(files), flush=True)
    best = {}  # (src, n) -> list
    buckets = {}
    with Pool(10) as pool:
        for p, r in pool.imap_unordered(conv, files, chunksize=8):
            if r is None:
                continue
            n, X, L = r
            src = os.path.relpath(p, G).split('/')[0]
            buckets.setdefault(src, {}).setdefault(n, []).append((L, X))
    from verify import fmt
    nfiles = 0
    for src, d in buckets.items():
        depth = max(len(v) for v in d.values())
        for b in range(min(depth, 8)):
            lines = ['id,n,square_id,x,y,angle']; i = 0
            for n in sorted(d):
                v = sorted(d[n], key=lambda t: t[0])
                if b >= len(v):
                    continue
                X = v[b][1]
                for s in range(n):
                    lines.append(f'{i},{n},{s},{fmt(X[s,0])},{fmt(X[s,1])},{fmt(X[s,2])}'); i += 1
            open(os.path.join(OUT, f'{os.path.basename(G)}_{src}_{b}.csv'), 'w').write('\n'.join(lines) + '\n'); nfiles += 1
        print(src, 'sizes', len(d), 'max variants', depth, flush=True)
    print('wrote', nfiles, 'csv files')
