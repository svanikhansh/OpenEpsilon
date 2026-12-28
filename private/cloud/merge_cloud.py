"""Morning merge, run locally: bring the overnight cloud gains into our own packings.

Fetches every cloud branch (claude/overnight and claude/mech-*). For every size where a branch's side
is smaller than ours, the
branch's CSV literals go through store.save_if_better, which re-verifies them here with the official
metric in both read modes; nothing is trusted from the cloud. Also appends the cloud experiment log.
usage: python3 private/cloud/merge_cloud.py
"""
import os, sys, io, json, math, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'src'))
import pandas as pd
import paths, store

BR = None


def show(rel):
    r = subprocess.run(['git', 'show', f'{BR}:{rel}'], capture_output=True, text=True, cwd=paths.PROJECT)
    return None if r.returncode else r.stdout


def own_L(n):
    return float(json.load(open(f'{paths.OWN}/n{n:04d}.json'))['L'])


if __name__ == '__main__':
    subprocess.run(['git', 'fetch', '-q', 'origin', '+refs/heads/claude/*:refs/remotes/origin/claude/*'], check=True, cwd=paths.PROJECT)
    branches = subprocess.run(['git', 'for-each-ref', '--format=%(refname:short)', 'refs/remotes/origin/claude/'],
                              capture_output=True, text=True, cwd=paths.PROJECT).stdout.split()
    branches.sort(key=lambda b: (not b.endswith('/w2-closure'), b))   # closure first: it already holds most gains
    print('cloud branches:', branches)
    before = sum(own_L(n) / math.sqrt(n) - 1 for n in range(1, 1001)); took = []
    for BR in branches:
     for n in range(1, 1001):
         j = show(f'private/own/n{n:04d}.json')
         if j is None or float(json.loads(j)['L']) >= own_L(n) - 1e-12:
             continue
         df = pd.read_csv(io.StringIO(show(f'private/own/n{n:04d}.csv')), dtype=str)
         meta = {k: v for k, v in json.loads(j).items() if k in ('method', 'exp')}
         meta['via'] = f'cloud branch {BR}, re-verified locally'
         r = store.save_if_better(n, list(df['x']), list(df['y']), list(df['angle']), meta)
         print(n, r['reason'][:70])
         if r['saved']:
             took.append(n)
    for BR in branches:
     log = show('private/cloud/experiments_cloud.jsonl')
     if log:
        done = os.path.join(HERE, '.merged_' + BR.replace('/', '_'))
        k = int(open(done).read()) if os.path.exists(done) else 0
        lines = log.splitlines()[k:]
        with open(os.path.join(paths.RESEARCH, 'experiments.jsonl'), 'a') as f:
            f.writelines(l + '\n' for l in lines)
        open(done, 'w').write(str(k + len(lines)))
    after = sum(own_L(n) / math.sqrt(n) - 1 for n in range(1, 1001))
    print(f'merged {len(took)} sizes from the cloud: own total {before:.5f} -> {after:.5f}')
