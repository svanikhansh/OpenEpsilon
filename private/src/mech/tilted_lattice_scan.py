"""Diagnostic driver: run mech.tilted_lattice on a list of sizes (4 procs), log candidate side vs ours, save wins via integrate.accept.
usage: python3 private/src/mech/tilted_lattice_scan.py SECS n1,n2,... SEED"""
import os, sys, json, math, time
os.environ.setdefault('NUMBA_NUM_THREADS','1')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import warnings; warnings.filterwarnings('ignore')
def job(a):
    n,secs,seed=a
    import paths
    from mech import tilted_lattice as tl, integrate
    from pack.compact import side
    t=time.time(); c=tl.run(n,secs,seed,paths.OWN)
    best=min((side(X) for m,X in c if m==n), default=math.inf)
    own=tl.own_side(n,paths.OWN)
    saved=integrate.accept(c,'tilted_lattice','CL-tilted_lattice-scan')
    return dict(n=n,own=own,cand=best,d=best-own,saved=[(m,L[:14]) for m,L in saved],secs=round(time.time()-t,1))
if __name__=='__main__':
    from multiprocessing import Pool
    secs=float(sys.argv[1]); ns=[int(x) for x in sys.argv[2].split(',')]; seed=int(sys.argv[3])
    with Pool(4) as p:
        for r in p.imap_unordered(job,[(n,secs,seed+i) for i,n in enumerate(ns)]):
            print(json.dumps(r),flush=True)
            open(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'cloud', 'tilted_lattice_scan.jsonl'),'a').write(json.dumps(r)+'\n')
