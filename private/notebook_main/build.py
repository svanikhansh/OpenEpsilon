"""Build THE OpenEpsilon notebook (one line, one notebook; MODE CHANGE 3, 2026-12-28).

Start: the merged bank (best verified packing per size from every public source and our own work).
Search (Kaggle GPU T4 x2, ~10.5 h), per target size, largest headroom first:
  * 2 CPU producers: delete-one starts from the bank's n+1 packing and layer-surgery starts from the bank's larger
    packings (mech/gpu_seeded.make_starts), CPU compaction of the best two (compact_rot), saved if better than the bank;
  * 1 GPU worker per T4: 128-256 replicas of the starts through our batched soft-to-rigid dynamics, CPU polish,
    saved if better than the bank (mech/gpu_seeded.improve).
Targets: the 277 sizes where the public per-size record table (nevska, 2026-12-25) shows a better packing than
any public file exists, by score gap; then every other non-grid size.
Every save is verified with the official metric in both CSV read modes (store.save_if_better). The last cell writes
/kaggle/working/submission.csv = bank + this run's improvements.

Kit layout (private dataset <user>/openepsilon-main-kit), so paths.py works unchanged:
  private/src/       our code (vendored licensed code excluded: fq needs a Rust build)
  private/own/       THE BANK: n####.csv (n,square_id,x,y,angle) + n####.json ({"n","L"})
  private/attack/    pool_sizes.json (empty: no pool any more)
  submissions/bank/  state.json
  sizes.json         target order
usage: python3 private/notebook_main/build.py [--user svanikkolli] [--hours 10.5]
"""
import os, sys, json, math, shutil, argparse, csv

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(ROOT, 'private', 'notebook_main')
sys.path.insert(0, os.path.join(ROOT, 'private', 'src'))
import paths  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--user', default='svanikkolli'); ap.add_argument('--hours', type=float, default=10.5)
a = ap.parse_args()

bs = json.load(open(os.path.join(paths.BANK, 'state.json')))
bank = {int(k): float(v['L']) for k, v in bs.items() if k.isdigit()}
total = sum(L / math.sqrt(n) - 1 for n, L in bank.items())

# targets: headroom from the per-size record table, then the other non-grid sizes
rec = {}
t = os.path.join(paths.PUBLIC, 'datasets', 'nevska__squares-in-squares-per-puzzle-records-history', 'puzzle_evolution_summary.csv')
for r in csv.DictReader(open(t)):
    if r['v108_L_full']:
        rec[int(r['n'])] = float(r['v108_L_full'])
head = sorted((n for n in rec if n < 1000 and bank[n] > rec[n] + 1e-9), key=lambda n: -(bank[n] - rec[n]) / math.sqrt(n))
grid = lambda n: abs(bank[n] - round(bank[n])) < 1e-9
rest = [n for n in range(5, 1000) if n not in head and not grid(n)]
ns = head + rest
headroom = sum((bank[n] - rec[n]) / math.sqrt(n) for n in head)

kit = os.path.join(NB, 'kit'); shutil.rmtree(kit, ignore_errors=True)
ign = shutil.ignore_patterns('__pycache__', '*.pyc', '*.lock', '*.tmp', 'tests_*', 'third_party', 'phase2_*')
shutil.copytree(os.path.join(ROOT, 'private', 'src'), os.path.join(kit, 'private', 'src'), ignore=ign)
own = os.path.join(kit, 'private', 'own'); os.makedirs(own)
for n in range(1, 1001):
    rows = list(csv.reader(open(os.path.join(paths.BANK, f'n{n:04d}.csv'))))
    with open(os.path.join(own, f'n{n:04d}.csv'), 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['n', 'square_id', 'x', 'y', 'angle'])
        for i, r in enumerate(rows[1:]):
            w.writerow([n, i] + r)
    json.dump({'n': n, 'L': repr(bank[n]), 'source': bs[str(n)].get('source', '')}, open(os.path.join(own, f'n{n:04d}.json'), 'w'))
os.makedirs(os.path.join(kit, 'private', 'attack'))
json.dump({'rule': 'retired (MODE CHANGE 3): no pool', 'sizes': []}, open(os.path.join(kit, 'private', 'attack', 'pool_sizes.json'), 'w'))
bk = os.path.join(kit, 'submissions', 'bank'); os.makedirs(bk)
json.dump({str(n): {'L': bank[n], 'source': 'bank'} for n in bank}, open(os.path.join(bk, 'state.json'), 'w'))
json.dump({'sizes': ns, 'headroom_sizes': len(head)}, open(os.path.join(kit, 'sizes.json'), 'w'))
open(os.path.join(kit, 'MAIN_KIT'), 'w').write('OpenEpsilon main kit (private): merged bank + our code.\n')
json.dump({'title': 'openepsilon-main-kit', 'id': f'{a.user}/openepsilon-main-kit', 'licenses': [{'name': 'other'}]},
          open(os.path.join(kit, 'dataset-metadata.json'), 'w'), indent=1)

md = lambda s: {'cell_type': 'markdown', 'metadata': {}, 'source': s}
code = lambda s: {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
cells = [
 md(f"# OpenEpsilon: best public packings + our mechanisms (T4 x2)\n\n"
    f"Starts from the merged bank, **{total:.7f}** (best verified packing per size over every public source and our own runs). "
    f"Works through {len(head)} sizes where a better packing is known to exist (record table gap {headroom:.4f}), then {len(rest)} other non-grid sizes. "
    "Starts per size: **soft-mode kicks** of the bank packing (8 lowest-stiffness collective modes of its contact network, 3 amplitudes, both signs; mech/soft_modes.py), **bent-arm designs** (two-arm layouts whose column angle varies along the arm; mech/curved_arm.py), and delete-one / layer-surgery children. CPU workers make the starts and compact the feasible ones; each T4 re-jams 128-256 replicas of every size's starts at once with our soft-to-rigid dynamics. Only packings shorter than the bank's, verified with the official metric in both CSV "
    "read modes, are kept. The last cell writes `submission.csv`."),
 code("import os, sys, glob, shutil, subprocess, time, json, csv, math\nT0 = time.time()\n"
      "KIT = os.path.dirname(glob.glob('/kaggle/input/**/MAIN_KIT', recursive=True)[0])\n"
      "W = '/kaggle/working/proj'\nshutil.copytree(KIT, W, dirs_exist_ok=True)\n"
      "SRC = os.path.join(W, 'private/src'); SIZES = os.path.join(W, 'sizes.json')\n"
      "import torch\nNG = torch.cuda.device_count(); print('cuda devices', NG, [torch.cuda.get_device_name(i) for i in range(NG)])\n"
      "assert NG >= 1, 'no GPU: set the accelerator to GPU T4 x2'\nprint('cpus', os.cpu_count(), 'sizes', len(json.load(open(SIZES))['sizes']))"),
 code(f"HOURS = {a.hours}\nlogs = {{}}; procs = []\n"
      "def start(name, args, env):\n"
      "    f = open(f'/kaggle/working/{name}.log', 'w'); logs[name] = f.name\n"
      "    procs.append(subprocess.Popen([sys.executable, '-u', os.path.join(SRC, 'gpu_seeded_run.py')] + args + ['--sizes', SIZES, '--hours', str(HOURS)],\n"
      "                                  stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **env}))\n"
      "for k in range(2):\n    start(f'producer{k}', ['producer', '--id', str(k), '--of', '2', '--kicks', '--curved-secs', '15'], {'CUDA_VISIBLE_DEVICES': ''})\n"
      "for d in range(NG):\n    start(f'gpu{d}', ['gpu', '--of', '2', '--tau', '0.04'], {'CUDA_VISIBLE_DEVICES': str(d)})\n"
      "while any(p.poll() is None for p in procs):\n"
      "    time.sleep(600)\n"
      "    lines = [l for n in logs for l in open(logs[n]) if l.startswith('n=')]\n"
      "    print(f'{(time.time()-T0)/3600:.2f} h: {len(lines)} lines, {sum(\"SAVED\" in l for l in lines)} improvements', flush=True)\n"
      "print('exit codes', [p.returncode for p in procs])"),
 code("# submission.csv = bank + this run's improvements (each already verified in both read modes)\n"
      "OWN = os.path.join(W, 'private/own'); NEW = os.path.join(W, 'private/attack/seeded')\n"
      "out = '/kaggle/working/improved'; os.makedirs(out, exist_ok=True)\n"
      "rows = []; tot = 0.0; better = []\n"
      "for n in range(1, 1001):\n"
      "    src = os.path.join(OWN, f'n{n:04d}')\n"
      "    Lb = float(json.load(open(src + '.json'))['L'])\n"
      "    if os.path.exists(os.path.join(NEW, f'n{n:04d}.json')):\n"
      "        Ln = float(json.load(open(os.path.join(NEW, f'n{n:04d}.json')))['L'])\n"
      "        if Ln < Lb:\n"
      "            src = os.path.join(NEW, f'n{n:04d}'); better.append((n, Lb, Ln)); Lb = Ln\n"
      "            for e in ('.csv', '.json'): shutil.copy(src + e, out)\n"
      "    tot += Lb / math.sqrt(n) - 1\n"
      "    r = list(csv.DictReader(open(src + '.csv')))\n"
      "    r.sort(key=lambda d: int(d['square_id']))\n"
      "    rows += [(n, i, d['x'], d['y'], d['angle']) for i, d in enumerate(r)]\n"
      "with open('/kaggle/working/submission.csv', 'w', newline='') as f:\n"
      "    w = csv.writer(f); w.writerow(['id', 'n', 'square_id', 'x', 'y', 'angle'])\n"
      "    for i, r in enumerate(rows): w.writerow([i, *r])\n"
      "print(f'total {tot:.10f}; improved {len(better)} sizes:', better)\n"
      "for n in sorted(logs): print(n, open(logs[n]).read()[-1200:])\n"
      "shutil.rmtree(W, ignore_errors=True)"),
]
nb = {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
      'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
d = os.path.join(NB, 'kernel'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
json.dump(nb, open(os.path.join(d, 'openepsilon.ipynb'), 'w'), indent=1)
json.dump({'id': f'{a.user}/openepsilon', 'title': 'openepsilon', 'code_file': 'openepsilon.ipynb',
           'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
           'machine_shape': 'NvidiaTeslaT4', 'enable_internet': False,
           'dataset_sources': [f'{a.user}/openepsilon-main-kit'], 'competition_sources': [], 'kernel_sources': []},
          open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(kit) for f in fs)
print(f'bank total {total:.10f}; targets {len(ns)} ({len(head)} headroom, gap {headroom:.5f}; {len(rest)} other); kit {size/1e6:.1f} MB')
