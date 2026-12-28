# Cloud wave 2: logic, our own mechanisms, brute force

Wave 1 (`QUEUE.md`, branches `claude/mech-*`) builds six public ideas. Wave 2 runs alongside it with
different jobs. Each session is told its task key in its prompt; it works on the branch
`claude/w2-<key>`. Read `CLAUDE.md` and `private/cloud/MECH_TASK.md` first: the setup, the rules (own
code only, no public packing coordinates, push only to your branch, nothing on Kaggle), the mechanism
interface and the chunk runner are the same. Work at most 3 hours.

The public mirror `OpenEpsilon-public` (cloned beside this repo) now has `record_stats.csv`: for every n,
the best published side, our side, the score gap, how many squares the record tilts, its top angle
families, and where its tilted squares sit (near the edges, the diagonal, the anti-diagonal). These are
statistics, not coordinates: use them to choose structures and targets.

---

## w2-pipeline (logic and analysis; no search)
Goal: explain how the public reaches about 22.04, size range by size range, and turn that into work for us.
- Read the notebooks, datasets' code and repos in the mirror behind the best published packings.
  For each size range (1-50, 51-100, 101-200, 201-400, 401-700, 701-1000) find which construction and which
  polish produce the records, with the parameters they use (angles, strip widths, band layouts, hopper
  settings, run times).
- Join that with `record_stats.csv` and with our own mechanisms (`private/src/mech`, `private/src/pack`).
  For each range, list what we lack, ranked by the gap it would close.
- Write `private/cloud/reports/public_pipeline.md`, plus `private/cloud/QUEUE2.md`: at most 8 new
  mechanism briefs in the format of `QUEUE.md`, each with an expected gain and target sizes.
- Commit and push as you go. No search runs; no code beyond small analysis scripts in `private/cloud/analysis/`.

## w2-family_opt (our own mechanism: parametric family optimizer, n 300-1000)
Idea (ours): records at large n are one or two angle families placed in bands. Describe a layout as a
small set of continuous parameters (band angle, band width, offset, number of rows, which corner
triangles stay upright), generate it with an exact count, and optimize those parameters directly
(Nelder-Mead or CMA-ES over the side found by bisection), instead of searching square by square.
Use `record_stats.csv` to pick the family per n (angle families and band positions). Finish each
layout with `pack.compact.compact_rot`. Module `private/src/mech/family_opt.py`; run it with
`overnight.py --mech family_opt --ns 300-1000`.

## w2-near_square (our own mechanism: sizes just below and above k², n 20-1000)
Idea (ours, building on classical results): many open sizes are k² - d or k² + d with small d. For
n = k² - d, search layouts at side k - epsilon: an upright (k-1) x (k-1) core with one tilted band
along an edge or the diagonal that absorbs the missing room. For n = k² + d, our diamond blocks
(`mech/block_scan.py`) and fault lines (`mech/fault_dp.py`) already work for d up to about 4: extend them
to larger d by allowing two blocks, or one block plus a fault line. Read both modules first. Module
`private/src/mech/near_square.py`; run it on the open k² +- d sizes with the largest gaps.

## w2-brute_small, w2-brute_mid, w2-brute_large (brute force)
No code changes. Run the existing stochastic searches with new seeds for the whole session, in
9-minute chunks, each chunk committed and pushed to your branch:
- brute_small: `python3 private/cloud/overnight.py --mech basin_hop --ns 20-250 --secs 90 --minutes 9`
- brute_mid:   `python3 private/cloud/overnight.py --mech hopper_fast --ns 201-600 --secs 150 --minutes 9`
- brute_large: `python3 private/cloud/overnight.py --mech hopper_fast --ns 601-1000 --secs 200 --minutes 9`
After every chunk:
```
git add private/own private/cloud && git commit -q -m "<key>: <chunk line>" || true
git push -q origin claude/w2-<key>
```
