"""Closure loop over our own packings (own code only): every saved size opens new transfers, so repeat
fault-line DP, family step, size transfer (border growth + deletion), block scan and corner insert
until a whole round gains less than MIN_GAIN of score. Every save goes through finalize + official verify.
usage: python3 private/src/closure_loop.py EXP --procs P [--hours H] [--min-gain G]"""
import os, sys, json, time, math, shutil, argparse, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from multiprocessing import Pool
import paths

SNAP = '/private/tmp/claude-501/s/911471947173/scratchpad/own_snap_loop'


def total():
    return sum(float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L']) / math.sqrt(n) - 1 for n in range(1, 1001))


def job(a):
    import warnings, importlib; warnings.filterwarnings('ignore')
    from mech import integrate
    mech, ns, secs, src, exp = a
    mod = importlib.import_module(f'mech.{mech}'); out = []
    for n in ns:
        try:
            out += integrate.accept(mod.run(n, secs, 0, src), mech, exp)
        except Exception as e:
            print(f'{mech} n={n}: {e!r}'[:150], flush=True)
    return out


def sweep(pool, mech, ns, secs, src, exp, procs):
    chunks = [ns[i::procs * 3] for i in range(procs * 3)]
    saved = sum(pool.map(job, [(mech, c, secs, src, exp) for c in chunks if c]), [])
    return saved


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('exp'); ap.add_argument('--procs', type=int, default=8)
    ap.add_argument('--hours', type=float, default=24); ap.add_argument('--min-gain', type=float, default=0.002)
    a = ap.parse_args()
    import explog
    end = time.time() + 3600 * a.hours; t0 = time.time(); start = total(); r = 0
    print(f'start {start:.5f}', flush=True)
    while time.time() < end:
        r += 1; before = total(); log = []
        shutil.rmtree(SNAP, ignore_errors=True); shutil.copytree(paths.OWN, SNAP, ignore=shutil.ignore_patterns('*.lock', '*.tmp'))
        with Pool(a.procs) as pool:
            for mech, ns, secs, src in [('fault_dp', list(range(2, 1001)), 6.0, SNAP),
                                        ('family_step', list(range(20, 1001)), 12.0, paths.OWN),
                                        ('block_scan', [k * k + d for k in range(4, 32) for d in range(1, 9) if k * k + d <= 1000], 20.0, paths.OWN),
                                        ('corner_insert', list(range(30, 1001)), 20.0, paths.OWN)]:
                tb = total(); s = sweep(pool, mech, ns, secs, src, a.exp, a.procs)
                log.append(f'{mech}: {len(s)} sizes, {tb - total():.4f}'); print(f'round {r} {log[-1]} (total {total():.5f})', flush=True)
                if time.time() > end: break
        if time.time() < end:   # size transfer: border growth + deletion (own pipeline stage B, one round)
            tb = total()
            subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'own_pipeline.py'), f'{a.exp}-B{r}', 'B',
                            '--ns', '1-999', '--secs', '20', '--cands', '2', '--rounds', '1', '--procs', str(a.procs),
                            '--hours', str(max(0.05, min(2.0, (end - time.time()) / 3600)))], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            log.append(f'transfer: {tb - total():.4f}'); print(f'round {r} {log[-1]} (total {total():.5f})', flush=True)
        gain = before - total()
        explog.log(f'{a.exp}-R{r}', 'closure round over own packings', 'fault_dp, family_step, block_scan, corner_insert, transfer', 0, 0,
                   time.time() - t0, None, True, f'round gain {gain:.4f}; ' + '; '.join(log))
        print(f'round {r} done: gain {gain:.5f}, total {total():.5f}', flush=True)
        if gain < a.min_gain:
            break
    print(f'closure loop: {start:.5f} -> {total():.5f} in {(time.time() - t0) / 3600:.2f} h', flush=True)
