"""Build the OWN-ONLY Kaggle notebook (.ipynb, GPU T4 x2) + kit. No public data of any kind.
dataset <user>/openepsilon-own-kit (private), notebook <user>/openepsilon-own (private, push with --accelerator NvidiaTeslaT4)."""
import os, sys, shutil, json
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(ROOT, 'private', 'notebook_own')
USER = sys.argv[1] if len(sys.argv) > 1 else 'svanikkolli'
MECHS = [m for m in sys.argv[2].split(',')] if len(sys.argv) > 2 else []
kit = os.path.join(NB, 'kit'); shutil.rmtree(kit, ignore_errors=True); os.makedirs(kit)
shutil.copytree(os.path.join(ROOT, 'private', 'src'), os.path.join(kit, 'src'),
                ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'phase2_*', 'merge_public.py', 'convert_public.py',
                                              'attack_*.py', 'third_party', 'tests_*'))
shutil.copytree(os.path.join(ROOT, 'private', 'own'), os.path.join(kit, 'own'), ignore=shutil.ignore_patterns('*.lock', '*.tmp'))
open(os.path.join(kit, 'OWN_KIT'), 'w').write('OpenEpsilon own-only kit: our code and packings produced by our code only.\n')
json.dump({'title': 'openepsilon-own-kit', 'id': f'{USER}/openepsilon-own-kit', 'licenses': [{'name': 'CC-BY-4.0'}]},
          open(os.path.join(kit, 'dataset-metadata.json'), 'w'), indent=1)

md = lambda s: {'cell_type': 'markdown', 'metadata': {}, 'source': s}
code = lambda s: {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [], 'source': s}
cells = [
 md("# OpenEpsilon — own-only search (GPU T4 x2)\n\nNo public packings: the attached kit holds only our code and the packings our code produced. "
    "Mechanisms researched from public work are re-implemented in `mech/` with credits. CPU stages run in the background while the GPU stage uses both T4s."),
 code("import os, sys, glob, shutil, subprocess, time, multiprocessing as mp\nT0 = time.time(); BUDGET = 10.6 * 3600\n"
      "KIT = os.path.dirname(glob.glob('/kaggle/input/**/OWN_KIT', recursive=True)[0])\nW = '/kaggle/working/proj'\n"
      "for d in ('private/research', 'submissions'): os.makedirs(os.path.join(W, d), exist_ok=True)\n"
      "shutil.copytree(os.path.join(KIT, 'src'), os.path.join(W, 'private/src'), dirs_exist_ok=True)\n"
      "shutil.copytree(os.path.join(KIT, 'own'), os.path.join(W, 'private/own'), dirs_exist_ok=True)\n"
      "SRC = os.path.join(W, 'private/src'); OWN = os.path.join(W, 'private/own'); sys.path.insert(0, SRC)\n"
      "NCPU = mp.cpu_count(); print('cpus', NCPU)\nimport torch; print('cuda devices', torch.cuda.device_count())"),
 md("## CPU stage (background): transfer between sizes (deletion, border growth) + other mechanisms"),
 code("cpu_log = open('/kaggle/working/cpu_stage.log', 'w')\n"
      "cpu = subprocess.Popen([sys.executable, os.path.join(SRC, 'own_pipeline.py'), 'K-own-B', 'B', '--ns', '1-999', '--secs', '60',\n"
      "                        '--cands', '4', '--rounds', '4', '--procs', str(max(1, NCPU - 1)), '--hours', '6'], stdout=cpu_log, stderr=subprocess.STDOUT)\n"
      "print('cpu stage pid', cpu.pid)"),
 md("## GPU stage: batched soft-to-rigid multistart on both T4s (mech/gpu_soft.py)"),
 code("from mech import integrate\nGPU_NS = list(range(10, 201))\n"
      "deadline = T0 + 9.0 * 3600\n"
      "saved = integrate.sweep('gpu_soft', GPU_NS, seconds=120, exp='K-own-GPU', seed0=int(T0) % 100003, own_dir=OWN, deadline=deadline)\n"
      "print('gpu stage saved', len(saved))"),
 md("## Remaining mechanisms (CPU, after the transfer stage)"),
 code("cpu.wait(timeout=max(1, T0 + 7.5 * 3600 - time.time())) if cpu.poll() is None else None\n"
      f"MECHS = {MECHS!r}\n"
      "for mech in MECHS:\n    if time.time() > T0 + 10.0 * 3600: break\n"
      "    integrate.sweep(mech, list(range(30, 1000, 7)), seconds=60, exp='K-own-' + mech, own_dir=OWN, deadline=T0 + 10.0 * 3600)"),
 md("## Assemble and verify the own-only submission"),
 code("if cpu.poll() is None: cpu.terminate()\n"
      "subprocess.run([sys.executable, os.path.join(SRC, 'assemble.py'), '--out', '/kaggle/working/submission.csv', '--own', OWN, '--cores', str(NCPU)], check=False)\n"
      "shutil.copytree(OWN, '/kaggle/working/own', dirs_exist_ok=True)\nprint('elapsed h', (time.time() - T0) / 3600)"),
]
nb = {'cells': cells, 'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
      'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
d = os.path.join(NB, 'kernel'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
json.dump(nb, open(os.path.join(d, 'openepsilon-own.ipynb'), 'w'), indent=1)
json.dump({'id': f'{USER}/openepsilon-own', 'title': 'openepsilon-own', 'code_file': 'openepsilon-own.ipynb',
           'language': 'python', 'kernel_type': 'notebook', 'is_private': True, 'enable_gpu': True,
           'enable_internet': False, 'dataset_sources': [f'{USER}/openepsilon-own-kit'],
           'competition_sources': [], 'kernel_sources': []}, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
print('kit files', sum(len(f) for _, _, f in os.walk(kit)), 'notebook cells', len(cells), 'mechs', MECHS)
