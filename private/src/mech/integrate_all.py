"""Store the verified results of the mechanism fan-out (all our own code) into private/own.
phase 0: winners the agents already finalized (.npy in the scratch dirs)
phase 1: fault-line DP over every n, run on a frozen snapshot of own/ so its gadget table is built once
phase 2: family step, block scan and corner insert on the sizes their tests flagged
Every candidate goes through integrate.accept: finalize (margin) -> store.save_if_better (official verify, both modes)."""
import os, sys, json, glob, time, shutil, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from multiprocessing import Pool
import paths

SCR = '/private/tmp/claude-501/s/911471947173/scratchpad'
SNAP = os.path.join(SCR, 'own_snap')


def total():
    return sum(float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L']) / math.sqrt(n) - 1 for n in range(1, 1001))


def fault_job(ns):
    import warnings; warnings.filterwarnings('ignore')
    from mech import fault_dp, integrate
    saved = []
    for n in ns:
        try:
            c = fault_dp.run(n, 6.0, 0, SNAP)
        except Exception as e:
            print(f'fault_dp n={n} error {e!r}'[:160], flush=True); continue
        saved += integrate.accept(c, 'fault_dp (own gadgets, Deotte composition idea)', 'M001')
    return saved


def mech_job(a):
    import warnings; warnings.filterwarnings('ignore')
    import importlib
    from mech import integrate
    mech, n, secs = a
    try:
        c = importlib.import_module(f'mech.{mech}').run(n, secs, 0, paths.OWN)
    except Exception as e:
        return [], f'{mech} n={n} error {e!r}'[:160]
    return integrate.accept(c, mech, 'M001'), None


if __name__ == '__main__':
    import explog
    from mech import integrate
    t0 = time.time(); T0 = total(); print(f'own total before {T0:.5f}', flush=True)
    # phase 0
    c0 = []
    for f in sorted(glob.glob(f'{SCR}/mech_gpu_soft/n*_best.npy') + glob.glob(f'{SCR}/mech_basin_hop/out/n*_best.npy') + glob.glob(f'{SCR}/mech_hopper_fast/cand_*_s0.npy')):
        X = np.load(f)                                   # plain float arrays written by our agents
        c0.append((len(X), X, f.split('/')[-2]))
    s0 = []
    for m, X, src in c0:
        s0 += integrate.accept([(m, X)], src, 'M001')
    print(f'phase 0: {len(s0)} saved {s0}', flush=True)
    # phase 1
    shutil.rmtree(SNAP, ignore_errors=True); shutil.copytree(paths.OWN, SNAP, ignore=shutil.ignore_patterns('*.lock', '*.tmp'))
    ns = list(range(2, 1001)); chunks = [ns[i::2] for i in range(2)]
    with Pool(2) as pool:
        s1 = sum(pool.map(fault_job, chunks), [])
    print(f'phase 1 fault_dp: {len(s1)} saved, total now {total():.5f}', flush=True)
    # phase 2
    fam = [r[0] for r in json.load(open(f'{SCR}/mech_family_step/prescan_100_1000.json')) if r[-1] < -1e-6]
    blk = [k * k + d for k in range(10, 23) for d in (1, 2, 3, 4)]
    cor = [124, 147, 172, 199, 229, 260, 293]
    jobs = [('family_step', n, 25) for n in fam] + [('block_scan', n, 25) for n in blk] + [('corner_insert', n, 40) for n in cor]
    s2 = []
    with Pool(2) as pool:
        for sv, err in pool.imap_unordered(mech_job, jobs):
            s2 += sv
            if err: print(err, flush=True)
    T1 = total()
    print(f'phase 2: {len(s2)} saved. own total {T0:.5f} -> {T1:.5f} in {time.time() - t0:.0f} s', flush=True)
    explog.log('M001', 'store verified results of the 7-mechanism fan-out (own code) into own/', 'integrate_all: agent winners, fault_dp all n on snapshot, family_step/block_scan/corner_insert on flagged n',
               0, 0, time.time() - t0, None, True, f'saved {len(s0)}+{len(s1)}+{len(s2)} sizes; own total {T0:.5f} -> {T1:.5f}')
