"""Assemble the private Kaggle kit (dataset) and the slice kernels under private/notebook/.
dataset: <user>/openepsilon-attack-kit (private). kernels: <user>/openepsilon-attack-<i> (private)."""
import os, sys, shutil, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
NB = os.path.join(ROOT, 'private', 'notebook')
USER = sys.argv[1] if len(sys.argv) > 1 else 'svanikkolli'
SLICES = int(sys.argv[2]) if len(sys.argv) > 2 else 4
kit = os.path.join(NB, 'kit'); shutil.rmtree(kit, ignore_errors=True); os.makedirs(kit)
src = os.path.join(ROOT, 'private', 'src')
shutil.copytree(src, os.path.join(kit, 'src'), ignore=shutil.ignore_patterns('__pycache__', '*.pyc', 'phase2_*', 'margin_study.py', 'third_party', 'attack_transplant.py'))
shutil.copytree(os.path.join(ROOT, 'submissions', 'bank'), os.path.join(kit, 'bank'), ignore=shutil.ignore_patterns('submission.csv', '*.tmp'))
shutil.copy(os.path.join(ROOT, 'private', 'research', 'gap_to_records.csv'), kit)
shutil.copy(os.path.join(ROOT, 'public', 'best_known.csv'), kit)
json.dump({'title': 'openepsilon-attack-kit', 'id': f'{USER}/openepsilon-attack-kit', 'licenses': [{'name': 'CC-BY-4.0'}]},
          open(os.path.join(kit, 'dataset-metadata.json'), 'w'), indent=1)
open(os.path.join(kit, 'NOTICE.md'), 'w').write('Private kit. Bank = best verified public packing per n (sources in bank/state.json). '
                                               'All code: OpenEpsilon (own).\n')
runner = open(os.path.join(NB, 'runner.py')).read()
for i in range(SLICES):
    d = os.path.join(NB, f'kernel_{i}'); shutil.rmtree(d, ignore_errors=True); os.makedirs(d)
    open(os.path.join(d, 'runner.py'), 'w').write(runner.replace('__SLICE__', f'{i}/{SLICES}'))
    json.dump({'id': f'{USER}/openepsilon-attack-{i}', 'title': f'openepsilon-attack-{i}', 'code_file': 'runner.py',
               'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': False,
               'enable_internet': False, 'dataset_sources': [f'{USER}/openepsilon-attack-kit'],
               'competition_sources': [], 'kernel_sources': []}, open(os.path.join(d, 'kernel-metadata.json'), 'w'), indent=1)
print('kit files', sum(len(f) for _, _, f in os.walk(kit)), 'kernels', SLICES)
