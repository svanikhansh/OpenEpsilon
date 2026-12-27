# gpu_soft on Kaggle (T4 x2): ready-to-paste cells

Accelerator: **GPU T4 x2**. Internet: **off**. Kaggle images ship torch with CUDA, numba, scipy (HiGHS), pandas.
Inputs: one private dataset (the kit) that contains our `src/` tree (with `src/mech/gpu_soft.py`,
`src/pack/*`, `src/verify.py`, `src/official_metric.py`) and an `own/` folder (`n0010.csv` + `n0010.json`, ...).
Only our own packings go in `own/` (they are the warm starts). Outputs go to `/kaggle/working/gpu_soft/`.

## Cell 1: locate the kit, import

```python
import os, sys, glob, json, time, shutil
SRC = os.path.dirname(os.path.dirname(glob.glob('/kaggle/input/**/mech/gpu_soft.py', recursive=True)[0]))
OWN = os.path.dirname(glob.glob('/kaggle/input/**/own/n0010.json', recursive=True)[0])
W = '/kaggle/working/src'                       # numba writes caches next to modules: copy to a writable dir
shutil.copytree(SRC, W, dirs_exist_ok=True)
sys.path.insert(0, W)
import numpy as np, torch
from mech import gpu_soft as gs
from pack.tighten import finalize
import verify
print('cuda devices:', torch.cuda.device_count(), [torch.cuda.get_device_name(d) for d in range(torch.cuda.device_count())])
OUT = '/kaggle/working/gpu_soft'; os.makedirs(OUT, exist_ok=True)
```

## Cell 2: warm-up (numba JIT + CUDA init, ~1 min), short check on n = 10

```python
t = time.time()
c = gs.run(10, 30, 1, OWN, modes=['cold'], verbose=True)
print('n=10 best', min(gs._side_np(X) for _, X in c), 'own', gs.own_side(OWN, 10), f'{time.time()-t:.0f}s')
```

## Cell 3: the search loop (time budget, list of n)

```python
NS = [27, 28, 29, 37, 38, 39, 40, 41, 50, 51, 52, 53, 54, 55, 65, 66, 67, 68, 69, 70, 71,
      82, 83, 85, 86, 87, 88, 102, 104, 107, 123, 125, 126, 129, 130, 146, 148, 149, 153]  # own behind best_known
TOTAL_H = 11.0                                   # Kaggle session limit is 12 h; keep 1 h for writing/verifying
per_n = TOTAL_H * 3600 / len(NS)
log = open(f'{OUT}/log.jsonl', 'a')
t_all = time.time()
for k, n in enumerate(NS):
    if time.time() - t_all > TOTAL_H * 3600: break
    t = time.time()
    try:
        cands = gs.run(n, per_n, 1000 + n, OWN, verbose=False)
    except Exception as e:
        print(n, 'failed', e); continue
    L_own = gs.own_side(OWN, n); best = None
    for m, X in cands:
        Xf, Lf = finalize(X)
        if Lf >= gs.own_side(OWN, m) - 1e-12 and best is not None:
            continue
        r = verify.verify_packing(m, Xf[:, 0], Xf[:, 1], Xf[:, 2])   # official metric, both read modes
        if r.ok and (best is None or r.L < best[1]):
            best = (m, r.L, Xf)
    rec = dict(n=n, own=L_own, best=None if best is None else best[1], runtime=round(time.time() - t, 1))
    if best is not None and best[1] < L_own - 1e-9:
        m, L, Xf = best
        with open(f'{OUT}/n{m:04d}.csv', 'w') as f:
            f.write('n,square_id,x,y,angle\n')
            for i, (x, y, a) in enumerate(Xf):
                f.write(f'{m},{i},{verify.fmt(x)},{verify.fmt(y)},{verify.fmt(a)}\n')
        rec['improved'] = True
    log.write(json.dumps(rec) + '\n'); log.flush()
    print(k, rec, flush=True)
```

## Cell 4: summary

```python
rows = [json.loads(l) for l in open(f'{OUT}/log.jsonl')]
imp = [r for r in rows if r.get('improved')]
print(len(rows), 'sizes run;', len(imp), 'improved')
for r in imp: print(r['n'], r['own'], '->', r['best'], 'score gain', (r['own'] - r['best']) / r['n'] ** 0.5)
```

Notes
- `gs.run` splits replicas over both T4s (one thread per device) and uses float32 on GPU; the CPU polish
  (relax -> repair -> compact_rot -> tighten) is float64 and single-process, so it does not compete with
  anything else in the session.
- Default replica count per device: `min(2048, 2e6 / (8 n))` rounded to a power of two (n = 100 -> 2048,
  n = 200 -> 1024). Pass `R=` to override; pass `modes=['warm']` / `['cold']` / `['drop']` to restrict.
- Improved files in `/kaggle/working/gpu_soft/` are candidates only: back home, run them through
  `verify.py` and `store.save_if_better` before they enter `private/own`.
