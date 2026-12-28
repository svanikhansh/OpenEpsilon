"""Group open sizes by the fractional part f of the best published side (closure chains: L-border n -> n+2k+1
and deletion keep f). Ranks root designs by the total score gap of their chain. Statistics only.
Usage: python3 -I f_chains.py <record_stats.csv> <out_csv>"""
import csv, math, sys, collections
rows = [r for r in csv.DictReader(open(sys.argv[1])) if float(r['gap_score']) > 1e-9]
g = collections.defaultdict(list)
for r in rows:
    L = float(r['best_L']); g[round(L - math.floor(L), 4)].append(r)
out = []
for f, rr in g.items():
    ns = sorted(int(r['n']) for r in rr)
    out.append(dict(f=f, sizes=len(ns), gap=round(sum(float(r['gap_score']) for r in rr), 5), root=ns[0],
                    ns=' '.join(map(str, ns)), k_root=math.floor(float(min(rr, key=lambda r: int(r['n']))['best_L'])),
                    d_root=ns[0] - math.floor(float(min(rr, key=lambda r: int(r['n']))['best_L']))**2))
out.sort(key=lambda o: -o['gap'])
w = csv.DictWriter(open(sys.argv[2], 'w'), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
tot = sum(o['gap'] for o in out); multi = [o for o in out if o['sizes'] > 1]
print(f'open sizes {len(rows)}, distinct f {len(out)}, chains with >1 size {len(multi)} holding {sum(o["gap"] for o in multi):.4f} of {tot:.4f}')
c = 0
for o in out[:25]:
    c += o['gap']; print(f"f={o['f']:.4f} sizes={o['sizes']:2d} gap={o['gap']:.4f} cum={c:.4f} ns={o['ns']}")
