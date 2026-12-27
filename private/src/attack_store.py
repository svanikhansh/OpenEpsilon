"""private/attack/: our improvements on public starting packings. A packing is written only if it
passes the official metric in both read modes and beats both the bank and any earlier attack file."""
import os, sys, json, time, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths


def save(n, X, meta):
    import verify
    from pack.tighten import finalize
    Xf, _ = finalize(X)
    v = verify.verify_packing(n, Xf[:, 0], Xf[:, 1], Xf[:, 2])
    if not v.ok:
        return {'saved': False, 'L': None, 'why': str(v.reasons)[:100]}
    st = json.load(open(f'{paths.BANK}/state.json'))
    jp = f'{paths.ATTACK}/n{n:04d}.json'
    prev = json.load(open(jp))['L'] if os.path.exists(jp) else math.inf
    if not (v.L < st[str(n)]['L'] - 1e-13 and v.L < prev - 1e-13):
        return {'saved': False, 'L': v.L_text}
    os.makedirs(paths.ATTACK, exist_ok=True)
    csv = f'{paths.ATTACK}/n{n:04d}.csv'
    lines = ['id,n,square_id,x,y,angle'] + [f'{i},{n},{i},{verify.fmt(Xf[i,0])},{verify.fmt(Xf[i,1])},{verify.fmt(Xf[i,2])}' for i in range(n)]
    for p, txt in ((csv, '\n'.join(lines) + '\n'), (jp, json.dumps(dict(n=n, L=v.L, L_text=v.L_text, time=time.strftime('%Y-%m-%dT%H:%M:%S'), **meta)))):
        open(p + '.tmp', 'w').write(txt); os.replace(p + '.tmp', p)
    return {'saved': True, 'L': v.L_text}
