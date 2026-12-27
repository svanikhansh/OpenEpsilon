# OpenEpsilon private attack runner (slice __SLICE__). Reads the private kit, attacks the record-gap
# sizes for ~11.3 h on all cores, writes verified improvements to /kaggle/working/attack/.
import os, sys, glob, shutil, subprocess, multiprocessing as mp
KIT = os.path.dirname(glob.glob('/kaggle/input/**/gap_to_records.csv', recursive=True)[0])
W = '/kaggle/working/proj'
for d in ('private/research', 'private/attack', 'submissions', 'public'):
    os.makedirs(os.path.join(W, d), exist_ok=True)
shutil.copytree(os.path.join(KIT, 'src'), os.path.join(W, 'private/src'), dirs_exist_ok=True)
shutil.copytree(os.path.join(KIT, 'bank'), os.path.join(W, 'submissions/bank'), dirs_exist_ok=True)
shutil.copy(os.path.join(KIT, 'gap_to_records.csv'), os.path.join(W, 'private/research'))
shutil.copy(os.path.join(KIT, 'best_known.csv'), os.path.join(W, 'public'))
try:
    import highspy  # noqa
except ImportError:  # scipy's bundled HiGHS is used instead; nothing to install
    pass
if False:
    tag = f'cp{sys.version_info.major}{sys.version_info.minor}'
    wh = glob.glob(f'/kaggle/input/**/highspy-*{tag}*.whl', recursive=True)
    if wh:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-index', wh[0]], check=False)
cmd = [sys.executable, os.path.join(W, 'private/src/attack_run.py'), 'K-__SLICE__'.replace('/', 'of'),
       '--slice', '__SLICE__', '--hours', '11.3', '--procs', str(mp.cpu_count()), '--minutes-per-n', '6', '--jump-cands', '12']
print(' '.join(cmd), flush=True)
subprocess.run(cmd, check=False)
os.makedirs('/kaggle/working/attack', exist_ok=True)
for f in glob.glob(os.path.join(W, 'private/attack/*')):
    shutil.copy(f, '/kaggle/working/attack/')
shutil.copy(os.path.join(W, 'private/research/experiments.jsonl'), '/kaggle/working/') if os.path.exists(os.path.join(W, 'private/research/experiments.jsonl')) else None
shutil.rmtree(W, ignore_errors=True)
print('done:', sorted(os.listdir('/kaggle/working/attack')))
