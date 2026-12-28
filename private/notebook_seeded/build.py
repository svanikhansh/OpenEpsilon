"""Build the seeded-line GPU notebook (T4 x2) and its private dataset kit.

Kit (private dataset <user>/openepsilon-seeded-kit), laid out like the project so paths.py works unchanged:
  private/src/          our code (no public-data scripts, no tests)
  private/own/          our own packings (our code only)
  private/attack/       seeded/ (our results from own + pool starts), pool/ (newer public packings, pool sizes
                        only), pool_sizes.json (the fixed 25% of sizes)
  submissions/bank/     state.json (sides only) + the bank packings of POOL sizes only (not the whole bank)
  sizes.json            the sizes still to run, largest gap first
Notebook <user>/openepsilon-seeded-gpu (private): 2 CPU producers + 1 GPU worker per T4 (gpu_seeded_run.py),
then copies this run's improvements to /kaggle/working/seeded_out/.

usage: python3 private/notebook_seeded/build.py [--test] [--user svanikkolli] [--done LOG]
"""
import os, sys, json, math, shutil, argparse, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(ROOT, 'private', 'notebook_seeded')
sys.path.insert(0, os.path.join(ROOT, 'private', 'src'))
import paths  # noqa: E402
import seeded_run as sr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--user', default='svanikkolli'); ap.add_argument('--test', action='store_true')
ap.add_argument('--done', default='/private/tmp/claude-501/s/911471947173/scratchpad/seeded_full.log')
ap.add_argument('--hours', type=float, default=10.6)
a = ap.parse_args()

done = set()
if os.path.exists(a.done):
    done = {int(m) for m in re.findall(r'^n=(\d+):', open(a.done).read(), re.M)}
bs = json.load(open(os.path.join(paths.BANK, 'state.json')))
P = sr.pool()
ns = [n for n in range(300, 1000) if n not in done]          # 1000 has no larger source
ns.sort(key=lambda n: -(min(sr.L_of(paths.OWN, n), sr.L_of(sr.SEEDED, n)) - bs[str(n)]['L']) / math.sqrt(n))
if a.test:
    ns = ns[:8]

kit = os.path.join(NB, 'kit'); shutil.rmtree(kit, ignore_errors=True)
ign = shutil.ignore_patterns('__pycache__', '*.pyc', '*.lock', '*.tmp', 'merge_public.py', 'convert_public.py',
                             'tests_*', 'third_party', 'phase2_*')
shutil.copytree(os.path.join(ROOT, 'private', 'src'), os.path.join(kit, 'private', 'src'), ignore=ign)
shutil.copytree(paths.OWN, os.path.join(kit, 'private', 'own'), ignore=ign)
for d in ('seeded', 'pool'):
    if os.path.isdir(os.path.join(paths.ATTACK, d)):
        shutil.copytree(os.path.join(paths.ATTACK, d), os.path.join(kit, 'private', 'attack', d), ignore=ign)
shutil.copy(os.path.join(paths.ATTACK, 'pool_sizes.json'), os.path.join(kit, 'private', 'attack'))
bk = os.path.join(kit, 'submissions', 'bank'); os.makedirs(bk)
state = {k: v for k, v in bs.items() if k.isdigit()}
json.dump(state, open(os.path.join(bk, 'state.json'), 'w'))
nb_pool = 0
for m in sorted(P):
    if bs[str(m)]['source'] != 'own' and os.path.exists(os.path.join(paths.BANK, f'n{m:04d}.csv')):
        shutil.copy(os.path.join(paths.BANK, f'n{m:04d}.csv'), bk); nb_pool += 1
json.dump({'sizes': ns, 'rule': 'sizes 300..999 not yet run by the CPU line, largest weighted gap first'},
          open(os.path.join(kit, 'sizes.json'), 'w'))
open(os.path.join(kit, 'SEEDED_KIT'), 'w').write(
    'OpenEpsilon seeded kit (private). Our code, our packings, and public packings for a fixed 25% of sizes only.\n')
json.dump({'title': 'openepsilon-seeded-kit', 'id': f'{a.user}/openepsilon-seeded-kit',
           'licenses': [{'name': 'other'}]}, open(os.path.join(kit, 'dataset-metadata.json'), 'w'), indent=1)

hours = 0.45 if a.test else a.hours
md = lambda s: {'cell_type': 'markdown', 'metadata': {}, 'source': s}
code = lambda s: {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
cells = [
 md(f"# OpenEpsilon seeded line on T4 x2{' (test run)' if a.test else ''}\n\n"
    f"{len(ns)} sizes. Two CPU workers make layer-surgery and delete-one starts and run the CPU compaction; "
    "each T4 compacts ~128-256 replicas of every size's starts at once (mech/gpu_seeded.py), and the best are "
    "polished on the CPU and verified with the official metric in both CSV read modes before saving."),
 code("import os, sys, glob, shutil, subprocess, time, json\nT0 = time.time()\n"
      "KIT = os.path.dirname(glob.glob('/kaggle/input/**/SEEDED_KIT', recursive=True)[0])\n"
      "W = '/kaggle/working/proj'\nshutil.copytree(KIT, W, dirs_exist_ok=True)\n"
      "SRC = os.path.join(W, 'private/src'); SIZES = os.path.join(W, 'sizes.json')\n"
      "import torch\nNG = torch.cuda.device_count(); print('cuda devices', NG, [torch.cuda.get_device_name(i) for i in range(NG)])\n"
      "assert NG >= 1, 'no GPU: set the accelerator to GPU T4 x2'\nprint('cpus', os.cpu_count(), 'sizes', len(json.load(open(SIZES))['sizes']))"),
 code(f"HOURS = {hours}\nlogs = {{}}\nprocs = []\n"
      "def start(name, args, env=None):\n"
      "    f = open(f'/kaggle/working/{name}.log', 'w'); logs[name] = f.name\n"
      "    procs.append(subprocess.Popen([sys.executable, '-u', os.path.join(SRC, 'gpu_seeded_run.py')] + args + ['--sizes', SIZES, '--hours', str(HOURS)],\n"
      "                                  stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})}))\n"
      "for k in range(2):\n    start(f'producer{k}', ['producer', '--id', str(k), '--of', '2'], {'CUDA_VISIBLE_DEVICES': ''})\n"
      "for d in range(NG):\n    start(f'gpu{d}', ['gpu', '--of', '2'], {'CUDA_VISIBLE_DEVICES': str(d)})\n"
      "while any(p.poll() is None for p in procs):\n"
      "    time.sleep(60 if HOURS < 1 else 600)\n"
      "    lines = [l for n in logs for l in open(logs[n]) if l.startswith('n=')]\n"
      "    print(f'{(time.time()-T0)/3600:.2f} h: {len(lines)} lines, {sum(\"SAVED\" in l for l in lines)} saved, '\n"
      "          f'{sum(\"NEW RECORD\" in l for l in lines)} records', flush=True)\n"
      "print('exit codes', [p.returncode for p in procs])"),
 code("out = '/kaggle/working/seeded_out'; os.makedirs(out, exist_ok=True)\n"
      "new = [f for f in glob.glob(os.path.join(W, 'private/attack/seeded/n*')) if os.path.getmtime(f) > T0]\n"
      "for f in new: shutil.copy(f, out)\n"
      "for n in sorted(logs):\n    print(n, open(logs[n]).read()[-1500:])\n"
      "print('improved sizes this run:', sorted({os.path.basename(f)[1:5] for f in new}))\nshutil.rmtree(W, ignore_errors=True)"),
]
nb = {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
      'language_info': {'name': 'python'}, 'accelerator': 'nvidiaTeslaT4'}, 'nbformat': 4, 'nbformat_minor': 5}
d = os.path.join(NB, 'kernel'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
json.dump(nb, open(os.path.join(d, 'openepsilon-seeded-gpu.ipynb'), 'w'), indent=1)
json.dump({'id': f'{a.user}/openepsilon-seeded-gpu', 'title': 'openepsilon-seeded-gpu', 'code_file': 'openepsilon-seeded-gpu.ipynb',
           'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
           'machine_shape': 'NvidiaTeslaT4', 'enable_internet': False,
           'dataset_sources': [f'{a.user}/openepsilon-seeded-kit'], 'competition_sources': [], 'kernel_sources': []},
          open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
nfiles = sum(len(f) for _, _, f in os.walk(kit))
size = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(kit) for f in fs)
print(f'kit: {nfiles} files, {size/1e6:.1f} MB, bank packings of pool sizes {nb_pool}; sizes {len(ns)} (done skipped {len(done)}); '
      f'hours {hours}; test {a.test}')
