"""Overnight cloud search over our own packings, in short chunks that each finish before a tool timeout.

Each call runs the stochastic mechanisms (fast hopper, basin hopping) on the sizes with the largest
weighted gap to the best published side, for about --minutes, saves verified gains into private/own
through integrate.accept (finalize + official verify in both read modes + save only if better),
and appends one line to private/cloud/log.jsonl. A state file carries the target pointer and the
seed counter, so consecutive chunks (and consecutive cloud runs) continue instead of repeating.

usage: python3 private/cloud/overnight.py [--minutes 9] [--procs 4]
       python3 private/cloud/overnight.py --sync-main   # adopt better packings from origin/main
"""
import os, sys, json, math, time, argparse, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), 'src')
sys.path.insert(0, SRC)
import paths

STATE = os.path.join(HERE, 'state.json')
LOG = os.path.join(HERE, 'log.jsonl')
EXPLOG = os.path.join(HERE, 'experiments_cloud.jsonl')
TOP = 240                      # target pool: the sizes with the largest weighted gap


def own_L(n):
    return float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])


def total():
    return sum(own_L(n) / math.sqrt(n) - 1 for n in range(1, 1001))


def targets():
    import csv
    best = {int(r['n']): float(r['L']) for r in csv.DictReader(open(paths.BEST_KNOWN))}
    gap = [((own_L(n) - best[n]) / math.sqrt(n), n) for n in range(2, 1001)]
    return [n for g, n in sorted(gap, reverse=True) if g > 1e-6][:TOP]


def plan(n, k):
    """mechanism and seconds for target n on its k-th visit"""
    if n <= 250 and k % 2 == 1:
        return 'basin_hop', 90.0
    return 'hopper_fast', 120.0 if n >= 200 else 75.0


def job(a):
    mech, n, secs, seed, exp = a
    os.environ.setdefault('NUMBA_NUM_THREADS', '1')
    import warnings, importlib; warnings.filterwarnings('ignore')
    import explog; explog.LOG = EXPLOG
    from mech import integrate
    t0 = time.time()
    try:
        cands = importlib.import_module(f'mech.{mech}').run(n, secs, seed, paths.OWN)
        saved = integrate.accept(cands, mech, exp)
    except Exception as e:
        return dict(mech=mech, n=n, seed=seed, error=repr(e)[:160], secs=round(time.time() - t0, 1))
    return dict(mech=mech, n=n, seed=seed, saved=[(m, L[:14]) for m, L in saved], secs=round(time.time() - t0, 1))


def sync_main():
    """take origin/main's packing for any size where it is better (both are our verified own outputs)"""
    subprocess.run(['git', 'fetch', '-q', 'origin', 'main'], check=True)
    took = []
    for n in range(1, 1001):
        rel = f'private/own/n{n:04d}'
        r = subprocess.run(['git', 'show', f'origin/main:{rel}.json'], capture_output=True, text=True)
        if r.returncode:
            continue
        if float(json.loads(r.stdout)['L']) < own_L(n) - 1e-12:
            subprocess.run(['git', 'checkout', 'origin/main', '--', f'{rel}.json', f'{rel}.csv'], check=True)
            took.append(n)
    print(f'sync-main: took {len(took)} sizes from origin/main; own total {total():.5f}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--minutes', type=float, default=9.0); ap.add_argument('--procs', type=int, default=os.cpu_count() or 4)
    ap.add_argument('--sync-main', action='store_true')
    a = ap.parse_args()
    if a.sync_main:
        sync_main(); sys.exit(0)
    from multiprocessing import Pool
    st = json.load(open(STATE)) if os.path.exists(STATE) else dict(ptr=0, seed=1000, chunks=0, visits={})
    T = targets(); before = total(); t0 = time.time()
    budget = a.minutes * 60 - 45                        # leave time to log and commit
    jobs = []
    while True:
        n = T[st['ptr'] % len(T)]; k = st['visits'].get(str(n), 0)
        mech, secs = plan(n, k)
        # a round of procs jobs runs in parallel; stop when the next round would overrun the budget
        if (len(jobs) // a.procs + 1) * 125 > budget and jobs:
            break
        jobs.append((mech, n, secs, st['seed'], f'CL{st["chunks"] + 1:04d}'))
        st['ptr'] += 1; st['seed'] += 1; st['visits'][str(n)] = k + 1
        if len(jobs) >= 4 * a.procs:
            break
    with Pool(a.procs) as pool:
        res = pool.map(job, jobs, chunksize=1)
    st['chunks'] += 1
    after = total()
    rec = dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'), chunk=st['chunks'], procs=a.procs,
               runtime=round(time.time() - t0, 1), before=round(before, 6), after=round(after, 6),
               gain=round(before - after, 6), jobs=res)
    with open(LOG, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    tmp = STATE + '.tmp'; json.dump(st, open(tmp, 'w')); os.replace(tmp, STATE)
    won = [(r['n'], r['mech']) for r in res if r.get('saved')]
    errs = [r for r in res if r.get('error')]
    print(f'chunk {st["chunks"]}: {len(res)} jobs in {rec["runtime"]} s, gain {rec["gain"]:.6f}, '
          f'own total {after:.5f}; improved {won or "none"}; errors {len(errs)}')
    for r in errs[:3]:
        print('  error', r['mech'], r['n'], r['error'])
