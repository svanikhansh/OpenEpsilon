"""Integrator for mechanism candidates (own code): finalize (safety margin) -> official verify -> store if better.
Every mechanism module exposes run(n, seconds, seed, own_dir) -> [(m, X)]."""
import os, sys, json, math, time, importlib
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import paths


def own_L(m, own_dir=None):
    p = f'{own_dir or paths.OWN}/n{m:04d}.json'
    return float(json.load(open(p))['L']) if os.path.exists(p) else math.inf


def accept(cands, method, exp, own_dir=None):
    """returns list of (m, L_text) saved"""
    from pack.tighten import finalize
    import store
    saved = []
    for m, X in cands:
        if X is None or len(X) != m or not 1 <= m <= 1000:
            continue
        try:
            Xf, Lf = finalize(X)
        except Exception:
            continue
        if Lf >= own_L(m, own_dir) - 1e-12:
            continue
        r = store.save_if_better(m, Xf[:, 0], Xf[:, 1], Xf[:, 2], {'method': method, 'exp': exp},
                                 own_dir=own_dir or paths.OWN)
        if r['saved']:
            saved.append((m, r['L']))
    return saved


def sweep(mech, ns, seconds, exp, seed0=0, own_dir=None, deadline=None, log=print):
    mod = importlib.import_module(f'mech.{mech}')
    total = []
    for k, n in enumerate(ns):
        if deadline and time.time() > deadline:
            break
        try:
            c = mod.run(n, seconds, seed0 + k, own_dir or paths.OWN)
        except Exception as e:
            log(f'{mech} n={n}: error {e!r}'[:200]); continue
        s = accept(c, mech, exp, own_dir)
        total += s
        if s: log(f'{mech} n={n}: saved {s}')
    return total
