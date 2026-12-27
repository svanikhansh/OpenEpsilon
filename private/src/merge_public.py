"""Competitive merge (user's full-competitive mode, 2026-12-27): best verified packing per n over
own/, reference/ outputs and every CSV under public/. Each candidate is checked with the
official metric in both read modes (verify.verify_packing on the literal strings).
Writes merged/n{n:04d}.csv (literal rows) + merged/state.json, and merged/submission.csv.
usage: python3 src/merge_public.py [extra csv or dir ...]"""
import sys, os, glob, json, math, time, hashlib
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
ROOT = paths.PROJECT
MD = paths.BANK
NEED = ['n', 'x', 'y', 'angle']


def float_L(df):
    x = df.x.astype(float).values; y = df.y.astype(float).values; a = df.angle.astype(float).values
    h = 0.5 * (np.abs(np.cos(a)) + np.abs(np.sin(a)))
    g = pd.DataFrame({'n': df.n.values, 'x0': x - h, 'x1': x + h, 'y0': y - h, 'y1': y + h}).groupby('n')
    r = g.agg(x0=('x0', 'min'), x1=('x1', 'max'), y0=('y0', 'min'), y1=('y1', 'max'), c=('x0', 'size'))
    r['L'] = np.maximum(r.x1 - r.x0, r.y1 - r.y0)
    return r


def read(path):
    try:
        df = pd.read_csv(path, dtype=str)
    except Exception:
        return None
    if not all(c in df.columns for c in NEED):
        return None
    df = df.dropna(subset=NEED)
    try:
        df['n'] = df.n.astype(float).astype(int)
        df.x.astype(float); df.y.astype(float); df.angle.astype(float)
    except Exception:
        return None
    return df


def check(job):
    n, rows, src = job
    import verify
    xs, ys, an = zip(*rows)
    try:
        v = verify.verify_packing(n, list(xs), list(ys), list(an))
    except Exception as e:
        return n, None, src, rows, str(e)[:80]
    return n, (v.L if v.ok else None), src, rows, ('ok' if v.ok else str(v.reasons)[:120])


def main(extra):
    os.makedirs(MD, exist_ok=True)
    st_path = os.path.join(MD, 'state.json')
    state = json.load(open(st_path)) if os.path.exists(st_path) else {}
    best = {n: state[str(n)]['L'] for n in range(1, 1001) if str(n) in state}
    import store
    if not state:  # seed with own/ (already verified)
        for n in range(1, 1001):
            xs, ys, an = store.load(n)
            L = float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])
            save(n, list(zip(xs, ys, an)), L, 'own', state)
            best[n] = L
    files = sorted(glob.glob(f'{paths.PUBLIC}/**/*.csv', recursive=True) +
                   glob.glob(f'{paths.ATTACK}/**/*.csv', recursive=True))
    for e in extra:
        files += sorted(glob.glob(e + '/**/*.csv', recursive=True)) if os.path.isdir(e) else [e]
    seen_hash = set(state.get('_files', []))
    cand = {}  # n -> list of (L, path)
    t0 = time.time()
    for p in files:
        if os.path.getsize(p) < 2000:
            continue
        hsh = hashlib.sha1(open(p, 'rb').read()).hexdigest()
        if hsh in seen_hash:
            continue
        seen_hash.add(hsh)
        df = read(p)
        if df is None:
            continue
        r = float_L(df)
        for n, row in r.iterrows():
            if 1 <= n <= 1000 and row.c == n and row.L < best.get(n, 1e9) - 1e-12:
                cand.setdefault(n, []).append((row.L, p))
    print(f'scanned {len(files)} files, {len(cand)} sizes with candidates, {time.time()-t0:.0f}s', flush=True)
    # verify best-first, up to 6 candidates per n
    for n in cand:
        cand[n].sort()
    rnd = 0; gain = 0.0
    with Pool(10) as pool:
        pending = {n: cand[n][:6] for n in cand}
        while pending:
            rnd += 1
            jobs = []
            byfile = {}
            for n, lst in pending.items():
                if lst:
                    byfile.setdefault(lst[0][1], []).append(n)
            for p, ns in byfile.items():
                df = read(p)
                for n in ns:
                    g = df[df.n == n]
                    if 'square_id' in g.columns:
                        g = g.sort_values('square_id', key=lambda s: s.astype(int))
                    jobs.append((n, list(zip(g.x, g.y, g.angle)), os.path.relpath(p, ROOT)))
            nxt = {}
            for n, L, src, rows, msg in pool.imap_unordered(check, jobs, chunksize=1):
                if L is not None and L < best.get(n, 1e9) - 1e-13:
                    gain += (best[n] - L) / math.sqrt(n)
                    best[n] = L; save(n, rows, L, src, state)
                else:
                    rest = pending[n][1:]
                    rest = [c for c in rest if c[0] < best[n] - 1e-12]
                    if rest:
                        nxt[n] = rest
            pending = nxt
            print(f'round {rnd}: score gain so far {gain:.6f}', flush=True)
    state['_files'] = sorted(seen_hash)
    tmp = st_path + '.tmp'; json.dump(state, open(tmp, 'w')); os.replace(tmp, st_path)
    total = sum(max(0.0, best[n] / math.sqrt(n) - 1) for n in range(1, 1001))
    print(f'merged total (per-n verified) {total:.10f}')
    write_submission(state)


def save(n, rows, L, src, state):
    p = os.path.join(MD, f'n{n:04d}.csv'); tmp = p + '.tmp'
    with open(tmp, 'w') as f:
        f.write('x,y,angle\n')
        for x, y, a in rows:
            f.write(f'{x},{y},{a}\n')
    os.replace(tmp, p)
    state[str(n)] = {'L': L, 'source': src}


def write_submission(state):
    lines = ['id,n,square_id,x,y,angle']
    i = 0
    for n in range(1, 1001):
        rows = open(os.path.join(MD, f'n{n:04d}.csv')).read().splitlines()[1:]
        assert len(rows) == n
        for sid, r in enumerate(rows):
            lines.append(f'{i},{n},{sid},{r}'); i += 1
    p = os.path.join(MD, 'submission.csv'); tmp = p + '.tmp'
    open(tmp, 'w').write('\n'.join(lines) + '\n'); os.replace(tmp, p)
    print('wrote', p, i, 'rows')


if __name__ == '__main__':
    main(sys.argv[1:])
