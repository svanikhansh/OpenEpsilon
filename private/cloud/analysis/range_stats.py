"""Per-range statistics of record_stats.csv (public mirror; statistics only, no coordinates).
Usage: python3 -I range_stats.py <record_stats.csv> <out_csv>"""
import csv, sys, math, collections, re
rows = list(csv.DictReader(open(sys.argv[1])))
R = [(1,50),(51,100),(101,200),(201,400),(401,700),(701,1000)]
def frac(x): return x - math.floor(x)
out = []
for a,b in R:
    rr = [r for r in rows if a <= int(r['n']) <= b]
    gap = sum(float(r['gap_score']) for r in rr)
    pos = [r for r in rr if float(r['gap_score']) > 1e-9]
    grid_own = sum(1 for r in rr if abs(float(r['own_L']) - math.ceil(math.sqrt(int(r['n'])))) < 1e-9 and int(r['n'])>1 and abs(float(r['best_L'])-float(r['own_L']))>1e-9)
    tilt = sum(float(r['tilted_share']) for r in rr)/len(rr)
    fam = collections.Counter()
    for r in rr:
        for f in (r['angle_families'] or '').split(';'):
            f = f.strip()
            mm = re.match(r'([0-9.]+)deg x(\d+)', f)
            if mm: fam[f"{5*round(float(mm.group(1))/5)}"] += int(mm.group(2))
    tr = [r for r in rr if int(r['tilted']) > 0]
    m = lambda k: round(sum(float(r[k]) for r in tr)/max(1,len(tr)),2)
    edge, ad, dg = m('tilted_near_edge'), m('tilted_near_antidiag'), m('tilted_near_diag')
    top = sorted(rr, key=lambda r: -float(r['gap_score']))[:8]
    out.append(dict(range=f'{a}-{b}', sizes=len(rr), open=len(pos), gap=round(gap,4), own_grid_open=grid_own,
        mean_tilt_share=round(tilt,3), untilted_records=len(rr)-len(tr), own_score=round(sum(float(r['own_L'])/math.sqrt(int(r['n']))-1 for r in rr),4), best_score=round(sum(float(r['best_L'])/math.sqrt(int(r['n']))-1 for r in rr),4), near_edge=edge, near_antidiag=ad, near_diag=dg,
        top_angle_bins_5deg=' '.join(f'{k}({v})' for k,v in fam.most_common(4)),
        top_gaps=' '.join(f"{r['n']}:{float(r['gap_score']):.4f}" for r in top)))
w = csv.DictWriter(open(sys.argv[2],'w'), fieldnames=list(out[0])); w.writeheader(); w.writerows(out)
for o in out: print(o)
print('total gap', round(sum(o['gap'] for o in out),4))
