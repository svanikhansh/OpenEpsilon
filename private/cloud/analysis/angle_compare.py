"""Compare tilt statistics of OUR packings (private/own) with record_stats.csv (statistics only) on open sizes.
Usage: python3 -I angle_compare.py <record_stats.csv> <own_dir> <lo> <hi>"""
import csv, math, collections, statistics as st, sys
rs = {int(r['n']): r for r in csv.DictReader(open(sys.argv[1]))}
own, lo, hi = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
out = collections.defaultdict(list)
for n in range(lo, hi + 1):
    r = rs[n]
    if float(r['gap_score']) < 1e-9: continue
    ang = [abs(math.degrees(float(x['angle']))) % 90 for x in csv.DictReader(open(f'{own}/n{n:04d}.csv'))]
    t = [min(a, 90 - a) for a in ang if min(a, 90 - a) > 0.5]
    fam = collections.Counter(round(a * 2) / 2 for a in t)
    out['own_tilt_share'].append(len(t) / n); out['rec_tilt_share'].append(float(r['tilted_share']))
    out['own_families(>=5% of tilted, 0.5deg bins)'].append(sum(1 for v in fam.values() if v >= 0.05 * len(t)))
    out['rec_families(listed)'].append(len([f for f in r['angle_families'].split(';') if f.strip()]))
    out['own_top_angle'].append(fam.most_common(1)[0][0] if t else 0)
    out['rec_top_angle'].append(float(r['angle_families'].split('deg')[0]) if r['angle_families'] else 0)
print(f'open sizes {lo}-{hi}: {len(out["own_top_angle"])}')
for k, v in out.items(): print(f'  {k}: mean {st.mean(v):.3f} median {st.median(v):.3f}')
for k in ('own_top_angle', 'rec_top_angle'):
    print(' ', k, '5deg hist', collections.Counter(5 * round(a / 5) for a in out[k]).most_common(6))
