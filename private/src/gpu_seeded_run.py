"""Seeded line on a GPU machine (Kaggle T4 x2): CPU producers make starts, one GPU worker per device compacts them.

  producer k of K : for its share of the sizes (in gap order): layer-surgery + delete-one starts (mech/gpu_seeded),
                    the CPU line's own compaction of the best two (saved if better), then the starts go to
                    QDIR/n####.npz for the GPUs. Waits while more than --backlog files are unclaimed.
  gpu d           : claims the next start file (atomic rename), runs mech/gpu_seeded.improve on device d,
                    saves if better. Exits when the producers are done and the queue is empty, or at --hours.
Saves go to private/attack/seeded through store.save_if_better (verified in both CSV read modes, flock),
only when better than min(own, seeded). One log line per size to stdout.

usage: python3 gpu_seeded_run.py producer --id 0 --of 2 --sizes FILE --hours 10.5
       CUDA_VISIBLE_DEVICES=0 python3 gpu_seeded_run.py gpu --sizes FILE --hours 10.5
"""
import os, sys, json, math, time, glob, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paths  # noqa: E402
import seeded_run as sr  # noqa: E402

QDIR = os.path.join(paths.ATTACK, 'gpu_queue')
DONE = os.path.join(QDIR, 'producers_done')


def save(n, X, L, mech, seed, bs):
    import store
    ref = min(sr.L_of(paths.OWN, n), sr.L_of(sr.SEEDED, n))
    if X is None or not (L < ref - 1e-12):
        return f'{mech} {L:.6f}'
    r = store.save_if_better(n, X[:, 0], X[:, 1], X[:, 2],
                             {'method': mech, 'line': 'seeded (own + 25% public pool), GPU notebook', 'seed': seed},
                             own_dir=sr.SEEDED)
    if not r['saved']:
        return f'{mech} {L:.6f} (not saved)'
    rec = ', NEW RECORD' if L < bs[str(n)]['L'] - 1e-12 else ''
    return f'{mech} SAVED {L:.6f} (was {ref:.6f}, bank {bs[str(n)]["L"]:.6f}{rec})'


def producer(a, sizes, end):
    from mech import gpu_seeded as g
    P = sr.pool(); bs = json.load(open(f'{sr.BANK}/state.json'))
    mine = sizes[a.id::a.of]
    for k, n in enumerate(mine):
        if time.time() > end - 600:
            break
        while len(glob.glob(f'{QDIR}/n*.npz')) > a.backlog and time.time() < end - 600:
            time.sleep(5)
        t0 = time.time(); seed = 1000 * a.id + k
        hi = min(1000, n + int(2 * math.sqrt(n)) + 8)
        srcs = {}
        for m in range(n + 1, hi + 1):
            X = sr.source(m, P, bs)
            if sr.tilted(X) >= 4:
                srcs[m] = X
        S, tags = g.make_starts(n, srcs, sr.source(n + 1, P, bs) if n < 1000 else None, a.start_secs, seed)
        extra, ntag = [], ''
        if a.kicks:                     # idea 1: soft-mode kicks of the current best packing of n itself
            try:
                from mech import soft_modes
                K, _ = soft_modes.kicks(sr.source(n, P, bs), k=8, amps=(0.01, 0.03, 0.06))
                extra += K; ntag += f' {len(K)} kicks'
            except Exception as e:
                ntag += f' kicks error {repr(e)[:60]}'
        if a.curved_secs > 0:           # idea 2: bent-arm designs just above the current side
            try:
                from mech import curved_arm
                Lb = min(sr.L_of(paths.OWN, n), sr.L_of(sr.SEEDED, n))
                C = [X for X in curved_arm.designs_near(n, Lb + 0.02, a.curved_secs, seed, k=4) if len(X) == n]
                extra += C; ntag += f' {len(C)} curved'
            except Exception as e:
                ntag += f' curved error {repr(e)[:60]}'
        if not S and not extra:
            print(f'n={n}: no starts', flush=True); continue
        X, L = g.cpu_baseline(S, n, a.cpu_secs) if S else (None, math.inf)
        msg = save(n, X, L, 'cpu_baseline', seed, bs) + ntag
        S = extra + S
        tmp = f'{QDIR}/.n{n:04d}.tmp.npz'
        np.savez(tmp, S=np.stack(S), seed=seed)
        os.replace(tmp, f'{QDIR}/n{n:04d}.npz')
        print(f'n={n}: {len(S)} starts ({sum(t.startswith("layer") for t in tags)} layer); {msg} [{time.time()-t0:.0f}s]', flush=True)
    open(f'{DONE}.{a.id}', 'w').write('done')


def gpu(a, sizes, end):
    from mech import gpu_seeded as g, gpu_soft as gs
    B = gs.make_backends(int(time.time()) % 100003)[0]
    dev = os.environ.get('CUDA_VISIBLE_DEVICES', '?')
    print(f'gpu worker on device {dev}: backend {B.kind} {getattr(B, "dev", "")}', flush=True)
    bs = json.load(open(f'{sr.BANK}/state.json'))
    order = {n: i for i, n in enumerate(sizes)}
    while time.time() < end - a.gpu_secs:
        files = sorted(glob.glob(f'{QDIR}/n*.npz'), key=lambda f: order.get(int(os.path.basename(f)[1:5]), 9999))
        if not files:
            if len(glob.glob(f'{DONE}.*')) >= a.of:
                break
            time.sleep(3); continue
        f = files[0]; mine = f + f'.dev{dev}'
        try:
            os.rename(f, mine)
        except OSError:
            continue                          # another worker claimed it
        n = int(os.path.basename(f)[1:5])
        z = np.load(mine); S = list(z['S']); seed = int(z['seed'])
        t0 = time.time()
        try:
            X, L, info = g.improve(n, S, a.gpu_secs, seed, B, tau_max=a.tau)
            msg = save(n, X, L, 'gpu_seeded', seed, bs) + f' {info}'
        except Exception as e:
            msg = f'gpu error {repr(e)[:120]}'
        os.remove(mine)
        print(f'n={n}: {msg} [{time.time()-t0:.0f}s]', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('role', choices=['producer', 'gpu'])
    ap.add_argument('--sizes', required=True); ap.add_argument('--hours', type=float, default=10.5)
    ap.add_argument('--id', type=int, default=0); ap.add_argument('--of', type=int, default=2)
    ap.add_argument('--start-secs', type=float, default=30); ap.add_argument('--cpu-secs', type=float, default=40)
    ap.add_argument('--gpu-secs', type=float, default=100); ap.add_argument('--backlog', type=int, default=6)
    ap.add_argument('--kicks', action='store_true', help='add soft-mode kicks of the current packing (mech/soft_modes)')
    ap.add_argument('--curved-secs', type=float, default=0, help='seconds for bent-arm designs (mech/curved_arm)')
    ap.add_argument('--tau', type=float, default=0.08, help='GPU re-softening strength')
    a = ap.parse_args()
    import warnings; warnings.filterwarnings('ignore')
    os.makedirs(QDIR, exist_ok=True); os.makedirs(sr.SEEDED, exist_ok=True)
    sizes = json.load(open(a.sizes))['sizes']
    end = time.time() + a.hours * 3600
    (producer if a.role == 'producer' else gpu)(a, sizes, end)
