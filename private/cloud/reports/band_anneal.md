# band_anneal: rigid diagonal-band seeds + rounded-square pressure anneal (cloud run 2026-12-28)

## What I studied
- Kaggle forum thread 755628 (in OpenEpsilon-public/discussions, read as data). pjmathematician's advice:
  for n > 300 use one thick corner-to-corner band; its width and offset are search variables for each n; build several
  rigid seeds and relax each one with an annealing optimiser; the multi-angle bands come out of the relaxation.
  Polishing the published layouts alone rarely moves them. Other posters (rj, Mais Oui) report that a rigid band plus
  exact upright fill needs about +0.1 to +0.25 of side, and that a quench stalls near the thin-strip level.
- Perturb-and-shrink: Gensane and Ryckelynck, Discrete Comput. Geom. 34 (2005),
  https://link.springer.com/article/10.1007/s00454-004-1129-z (the reference the thread cites).
- Our own code: pack/bandseed (exact bipartite-MIS band count), pack/soft (Nakajima-style rounded squares),
  pack/resoft, pack/compact.compact_rot, pack/tighten.
No public code or coordinates were used. Every seed comes from our own band generator.

## What I built (`private/src/mech/band_anneal.py`, test `tests_band_anneal.py`)
1. **Seed.** pack/bandseed.search at side S = our side + U(0.04, 0.12) (first version: +0.06 to +0.16). S then drops in
   steps of 0.02 while the band still holds n squares, so the seed is the tightest rigid band.
   Surplus squares are removed at random from the band. Angle windows: 6-45 deg, 38-45 deg and 15-25 deg.
2. **Anneal (new, numba).** The squares are rounded: a core square of side 1 - tau plus a disk of radius tau/2,
   with the pair term from pack/soft.pair_sd. A cell-grid neighbour list is rebuilt when a centre moves more
   than 0.15. The box side is a dynamic variable under constant inward pressure mu.
   Schedule: loosen at the seed side (tau 0 -> tau_max, noise ramps up), then shrink while hardening (tau -> 0,
   noise decays), then a rigid settle with the pressure decaying to 0. Each trial runs about 1.2e8/n steps (~1 min).
3. **Polish.** scale_to_margin repair; compact_rot (90 s) only when the repaired side is within 0.01 of ours.
   integrate.accept / overnight.py then finalizes, verifies officially in both read modes and saves.

How it differs from the public recipe: the seed count is exact (MIS), and the seed side is the smallest side that
still holds n. The relaxer is a pressure-driven rounded-square anneal; the posters used a rigid-square quench or
basin hopping. It finishes with our exact SLP compactor.
Tuning from 118 logged trials: tau <= 0.15 and a start within 0.03 of the seed side work best. Pressure and noise
level matter little.

## Results (16 chunks of 9 min, 108 jobs, 4 processes; own total 22.92663 -> 22.91962, gain 0.00701)
| n | our side before | band_anneal (saved) | best published | verified (both modes) | saved |
|---|---|---|---|---|---|
| 301 | 17.885056 | 17.882755 | 17.846667 | yes | yes |
| 302 | 17.915740 | 17.889499 | 17.870014 | yes | yes |
| 327 | 18.621320 | 18.609119 | 18.583287 | yes | yes |
| 336 | 18.874220 | 18.854508 | 18.823598 | yes | yes |
| 337 | 18.906121 | 18.882768 | 18.853729 | yes | yes |
| 364 | 19.621320 | 19.609119 | 19.571429 | yes | yes |
| 457 | 21.899495 | 21.892015 | 21.854274 | yes | yes |
| 501 | 22.907954 | 22.892056 | 22.854518 | yes | yes |
| 532 | 23.606427 | 23.591559 | 23.562385 | yes | yes |

Some sizes improved several times (302, 327, 364, 501). The table gives the side before the run and the final side.
None of the sizes reaches the best published side: the remaining gaps are 0.02-0.04.
Sizes that did not improve, with the best candidate's distance to our side: 560-900 lose by +0.02 to +0.08,
because our two-arm packings are already better there. Sizes just below a perfect square (338, 377-380, 461-462,
547-551) have a seed that collapses to a whole-number (grid) side.
Several sizes (306, 342, 367, 372, 420, 491) reproduce our side exactly. These are rigid classical strip
structures that the anneal returns to.

## Runtime
One trial (seed search 0.2-2 s plus the anneal) takes ~50-60 s at n 300-600. One run() call takes 240 or 440 s
(4-8 trials). compact_rot rarely adds anything after the anneal, because the output is already jammed.

## Limitations
- Most of the result is set by the seed type (the 45 deg band dominates because the count search maximises
  squares). Varying the anneal parameters across trials changes the result very little within one n.
- Low-angle bands (15-25 deg, the records' family) seldom hold n at a side near ours. The angle family the
  records use never seeds the best trials.
- Re-annealing the best result in cycles from its own side gave nothing (tested at n=499).

## Next two ideas
1. Seeds with a surplus: build the band at a side holding n+2 to n+5 squares, anneal under pressure, then
   delete the most loaded square(s) (contact_loads) and re-anneal. This lets the band take up the slack instead
   of jamming at the seed count.
2. A two-angle band seed: split the band into two parallel half-bands at angles t and t +/- 3-5 deg, with an
   MIS count over three families. Seed the anneal at the multi-angle structure the forum describes, rather than
   hoping the relaxation creates it.
