"""Cheap closure over OUR packings: (a) n squares fit wherever n+1 do (drop squares);
(b) add-an-L: a packing of m in side s plus a column and a row gives m + 2 floor(s) + 1
in side s + 1 (+ 1e-11 gap; tilted exact contacts are unsafe). Own code."""
import sys, os, math, time, json, glob
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths
GAP = 1e-11


def load_all():
    import store
    P, L = {}, {}
    for n in range(1, 1001):
        xs, ys, a = store.load(n)
        X = np.c_[np.array(xs, float), np.array(ys, float), np.array(a, float)]
        P[n] = X
        L[n] = json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L']
        L[n] = float(L[n])
    return P, L


def plan(L):
    best = dict(L); prov = {n: ('own',) for n in L}
    for _ in range(50):
        ch = False
        for m in range(1, 1001):
            s = best[m]; n_max = m + 2 * int(math.floor(s + 1e-12)) + 1
            for n in range(m + 1, min(1000, n_max) + 1):
                v = s + 1 + 3 * GAP
                if v < best[n] - 1e-13:
                    best[n] = v; prov[n] = ('addL', m); ch = True
        for n in range(999, 0, -1):
            if best[n + 1] < best[n] - 1e-13:
                best[n] = best[n + 1]; prov[n] = ('drop', n + 1); ch = True
        if not ch:
            break
    return best, prov


def build(n, P, prov, memo):
    if n in memo:
        return memo[n]
    p = prov[n]
    if p[0] == 'own':
        X = P[n]
    elif p[0] == 'drop':
        X = build(p[1], P, prov, memo)[:n]
    else:
        m = p[1]
        Y = build(m, P, prov, memo).copy()
        from pack.geom import box
        h = 0.5 * (np.abs(np.cos(Y[:, 2])) + np.abs(np.sin(Y[:, 2])))
        Y[:, 0] -= (Y[:, 0] - h).min(); Y[:, 1] -= (Y[:, 1] - h).min()
        s = max((Y[:, 0] + h).max(), (Y[:, 1] + h).max())
        f = int(math.floor(s + 1e-12))
        add = [(s + GAP + 0.5, j + 0.5, 0.0) for j in range(f + 1)]          # right column, height s+1
        add += [(i + 0.5, s + GAP + 0.5, 0.0) for i in range(f)]             # top row, width s
        X = np.vstack([Y, np.array(add)])[:n]
    memo[n] = X
    return X


def check(args):
    n, X, src = args
    import verify, store
    v = verify.verify_packing(n, X[:, 0], X[:, 1], X[:, 2])
    if not v.ok:
        return n, None, 'FAIL ' + str(getattr(v, 'reason', ''))[:80]
    sv = store.save_if_better(n, X[:, 0], X[:, 1], X[:, 2], {'method': 'fill-' + src[0], 'seed': 0,
                                                            'exp': 'E007', 'from': src[1] if len(src) > 1 else None})
    return n, v.L, 'saved' if sv['saved'] else 'not better'


if __name__ == '__main__':
    import explog
    t0 = time.time()
    P, L = load_all()
    best, prov = plan(L)
    todo = [n for n in range(1, 1001) if prov[n][0] != 'own']
    print('planned improvements', len(todo), 'predicted gain', sum((L[n] - best[n]) / math.sqrt(n) for n in todo))
    memo = {}
    jobs = [(n, build(n, P, prov, memo), prov[n]) for n in todo]
    with Pool(10) as pool:
        st = {}
        for n, Lv, s in pool.imap_unordered(check, jobs):
            st[s.split(' ')[0]] = st.get(s.split(' ')[0], 0) + 1
            if s.startswith('FAIL'): print(n, s)
            explog.log('E007', 'closure (drop squares / add-an-L) over our own packings fills weak sizes',
                       'fill-' + prov[n][0], n, 0, time.time() - t0, repr(Lv) if Lv else None, Lv is not None, s)
    print(st, f'{time.time()-t0:.0f}s')
