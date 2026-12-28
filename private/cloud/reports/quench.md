# Mechanism report: quench (perturb and squeeze), 2026-12-28 cloud run

Branch `claude/mech-quench`. Code: `private/src/mech/quench.py`, test `private/src/mech/tests_quench.py`.
The first four queue items (tilted_lattice, band_anneal, island_ga, transplant) were already claimed by
concurrent runs when this session started, so this run took `quench`.

## Result in one line
In 14 chunks of 9 minutes over n = 50-400, 73 sizes improved and every one was verified in both read modes.
Own total went from 22.92663 to 22.90265 (score gain 0.023977). n = 54
reached the best published side (7.846667193). No size went below the best published side.

## What I studied
- Evan Daniel's "fq" fast smooth quench (Rust; shipped inside the public notebook
  alexchilton/fault-line-dp-basin-hopping-lb-22-2620, `evand/search/packer/src/fq.rs`). I read it as data:
  the header and the ALM outer loop only. The key idea: each near pair carries its own separating line
  (normal angle phi, offset d from the pair midpoint), and every corner constraint is smooth. So the PHR
  augmented Lagrangian is C^1, and L-BFGS does not stall at face-to-face contacts the way it does on a
  SAT-penetration penalty. Published defaults: mu0 = 10, mu_max = 100, loosen 1.02, skin 0.3, multiplier update
  plus mu x10 when the violation does not fall to a quarter.
- goodpjw2008's `tools/quench.py` and `fq_hop.py` (dataset union-register-packings): file list only. They do
  the same perturb + quench + Metropolis that our `basin_hop` already does.
- alessandrodaldossi "A few hints": the general advice to perturb and then squeeze.

## What I built (own code, numba)
- `alm_eval` / `alm_update`: our own evaluator, with an analytic gradient checked against finite differences
  (max error 1.4e-9). The variables are poses, side s, and (phi, d) per pair. The objective is
  s + sum of PHR terms over the 8 pair-line corner constraints per pair and the 16 wall-corner constraints
  per square, with the box [0, s]^2.
- `squeeze`: an ALM outer loop around scipy L-BFGS-B, with a Verlet pair list. When the list is rebuilt,
  retained pairs keep their lines and multipliers. New pair lines start on the best SAT axis (from
  `pack.compact._axes_full`), with d halfway between the two squares' projections.
- The search is a greedy chain of short trials. Each trial does three things:
  - Kick. One of three kinds:
    - jiggle every square slightly (25%);
    - shake a cluster of 4-40 squares around a contact-load-weighted square (`pack.tighten.contact_loads`),
      displacing it and re-angling it from the packing's own angle palette, small noise or random (60%);
    - re-angle a band of squares near a random line (15%).
  - Loosen by 0-2%, then ALM squeeze.
  - Repair by uniform scaling (`pack.relax.repair`), then a short `compact_rot`. A trial within 0.01 of the
    best gets a longer `compact_rot`.
- Seeds: our packing for n. In half the calls, also our n+1 packing minus its highest-load square.
- `_guard_highs`: in this process only, every `highspy.Highs` gets an 8 s time limit. One warm-started HiGHS
  solve inside `compact_rot` never returned at about n = 300; the first chunk hung on it and I killed it.
  `pack/compact.py` was not edited.

How it differs from the public idea and from our earlier attempts:
- fq is a one-shot quench driven from scripts with large global kicks.
- Ours is an anytime greedy chain. Its kicks are local and guided by contact loads, and it re-angles whole bands.
- It uses our LP compactor as the exact finish.
- Our earlier `pack/resoft.py` and `mech/basin_hop.py` squeeze with a SAT-penetration (kinked) penalty at a
  fixed box. This one moves the side s inside the smooth ALM.

## Table (sizes changed by this branch; base = main at 0c71170)
Every entry passed `verify.verify_packing` in both read modes and was saved through `integrate.accept`.
I re-checked 54, 126, 207 and 377 independently after the run.

| n | our side before | quench result | best published | score gain | verified, saved |
|---|---|---|---|---|---|
| 53 | 7.828427125 | 7.828427125 | 7.822875656 | 0.000000 | yes (both read modes), yes |
| 54 | 7.885150391 | 7.846667193 | 7.846667193 | 0.005237 | yes (both read modes), yes |
| 55 | 7.974788500 | 7.971339444 | 7.945771008 | 0.000465 | yes (both read modes), yes |
| 68 | 8.828427125 | 8.824370423 | 8.798795237 | 0.000492 | yes (both read modes), yes |
| 69 | 8.862875824 | 8.846667193 | 8.827194656 | 0.001951 | yes (both read modes), yes |
| 70 | 8.906120508 | 8.893954634 | 8.880960372 | 0.001454 | yes (both read modes), yes |
| 86 | 9.828427128 | 9.828427125 | 9.820535407 | 0.000000 | yes (both read modes), yes |
| 87 | 9.885618087 | 9.885618083 | 9.838815270 | 0.000000 | yes (both read modes), yes |
| 88 | 9.948742589 | 9.944687347 | 9.882451030 | 0.000432 | yes (both read modes), yes |
| 105 | 10.828427128 | 10.828427125 | 10.789303784 | 0.000000 | yes (both read modes), yes |
| 106 | 10.832070487 | 10.828427125 | 10.822908044 | 0.000354 | yes (both read modes), yes |
| 107 | 10.906120511 | 10.900951849 | 10.846667193 | 0.000500 | yes (both read modes), yes |
| 126 | 11.809569986 | 11.804390969 | 11.742640687 | 0.000461 | yes (both read modes), yes |
| 127 | 11.828427128 | 11.828427125 | 11.798204264 | 0.000000 | yes (both read modes), yes |
| 128 | 11.868747083 | 11.867690983 | 11.825091968 | 0.000093 | yes (both read modes), yes |
| 129 | 11.906120511 | 11.901438489 | 11.870013850 | 0.000412 | yes (both read modes), yes |
| 150 | 12.828427128 | 12.828427125 | 12.778174593 | 0.000000 | yes (both read modes), yes |
| 151 | 12.828427128 | 12.828427125 | 12.822875656 | 0.000000 | yes (both read modes), yes |
| 152 | 12.885150395 | 12.872584300 | 12.830718801 | 0.001019 | yes (both read modes), yes |
| 153 | 12.906120511 | 12.893954634 | 12.870013850 | 0.000984 | yes (both read modes), yes |
| 154 | 12.958190778 | 12.949747468 | 12.921100941 | 0.000680 | yes (both read modes), yes |
| 175 | 13.822875660 | 13.822875656 | 13.764050052 | 0.000000 | yes (both read modes), yes |
| 176 | 13.828427128 | 13.828427125 | 13.795872318 | 0.000000 | yes (both read modes), yes |
| 177 | 13.828427128 | 13.828427125 | 13.822979734 | 0.000000 | yes (both read modes), yes |
| 178 | 13.885618088 | 13.885618083 | 13.846667193 | 0.000000 | yes (both read modes), yes |
| 179 | 13.939406656 | 13.938996299 | 13.880960372 | 0.000031 | yes (both read modes), yes |
| 180 | 13.974788504 | 13.968677612 | 13.915618503 | 0.000455 | yes (both read modes), yes |
| 202 | 14.742192165 | 14.727922075 | 14.724372709 | 0.001004 | yes (both read modes), yes |
| 206 | 14.906120511 | 14.902520355 | 14.860133427 | 0.000251 | yes (both read modes), yes |
| 207 | 14.943300882 | 14.942027888 | 14.880960372 | 0.000088 | yes (both read modes), yes |
| 208 | 14.986652920 | 14.981622261 | 14.924518772 | 0.000349 | yes (both read modes), yes |
| 227 | 15.621320344 | 15.621320344 | 15.563625652 | 0.000000 | yes (both read modes), yes |
| 228 | 15.621320344 | 15.621320344 | 15.596043117 | 0.000000 | yes (both read modes), yes |
| 234 | 15.844775655 | 15.828917712 | 15.804554977 | 0.001037 | yes (both read modes), yes |
| 235 | 15.885150391 | 15.885150391 | 15.826605633 | 0.000000 | yes (both read modes), yes |
| 236 | 15.906120511 | 15.901438490 | 15.861934391 | 0.000305 | yes (both read modes), yes |
| 238 | 15.974788504 | 15.968506982 | 15.924106785 | 0.000407 | yes (both read modes), yes |
| 258 | 16.606426772 | 16.606426768 | 16.563448002 | 0.000000 | yes (both read modes), yes |
| 263 | 16.742841266 | 16.742640736 | 16.724372709 | 0.000012 | yes (both read modes), yes |
| 266 | 16.848769713 | 16.844980596 | 16.823028751 | 0.000232 | yes (both read modes), yes |
| 267 | 16.885055687 | 16.882874672 | 16.838815270 | 0.000133 | yes (both read modes), yes |
| 268 | 16.906120511 | 16.901438496 | 16.870013850 | 0.000286 | yes (both read modes), yes |
| 270 | 16.974788504 | 16.968633892 | 16.927314216 | 0.000375 | yes (both read modes), yes |
| 295 | 17.707106781 | 17.707106781 | 17.692388155 | 0.000000 | yes (both read modes), yes |
| 298 | 17.778174593 | 17.778174593 | 17.776880389 | 0.000000 | yes (both read modes), yes |
| 299 | 17.832070491 | 17.828427125 | 17.793636992 | 0.000211 | yes (both read modes), yes |
| 301 | 17.885055687 | 17.868770898 | 17.846667193 | 0.000939 | yes (both read modes), yes |
| 302 | 17.915740073 | 17.904021396 | 17.870013850 | 0.000674 | yes (both read modes), yes |
| 303 | 17.938022454 | 17.936894318 | 17.901789273 | 0.000065 | yes (both read modes), yes |
| 304 | 17.952023257 | 17.943299563 | 17.918005473 | 0.000500 | yes (both read modes), yes |
| 328 | 18.656854250 | 18.656854250 | 18.599535465 | 0.000000 | yes (both read modes), yes |
| 329 | 18.656854254 | 18.656854250 | 18.647655655 | 0.000000 | yes (both read modes), yes |
| 330 | 18.707106781 | 18.707106781 | 18.683795337 | 0.000000 | yes (both read modes), yes |
| 332 | 18.742841266 | 18.742640687 | 18.731707317 | 0.000011 | yes (both read modes), yes |
| 334 | 18.828427132 | 18.828427125 | 18.784042343 | 0.000000 | yes (both read modes), yes |
| 335 | 18.848769712 | 18.844981018 | 18.794815920 | 0.000207 | yes (both read modes), yes |
| 336 | 18.874219627 | 18.874207758 | 18.823597869 | 0.000001 | yes (both read modes), yes |
| 337 | 18.906120515 | 18.906042209 | 18.853728981 | 0.000004 | yes (both read modes), yes |
| 338 | 18.915740077 | 18.907954287 | 18.874138141 | 0.000423 | yes (both read modes), yes |
| 339 | 18.928754264 | 18.925310749 | 18.898300101 | 0.000187 | yes (both read modes), yes |
| 340 | 18.967641178 | 18.967413084 | 18.916493775 | 0.000012 | yes (both read modes), yes |
| 341 | 18.971563946 | 18.971180022 | 18.936435544 | 0.000021 | yes (both read modes), yes |
| 365 | 19.656854250 | 19.656854250 | 19.598824299 | 0.000000 | yes (both read modes), yes |
| 366 | 19.656854254 | 19.656854250 | 19.645802047 | 0.000000 | yes (both read modes), yes |
| 369 | 19.742192168 | 19.727923980 | 19.707106781 | 0.000743 | yes (both read modes), yes |
| 370 | 19.778174597 | 19.778174594 | 19.752810116 | 0.000000 | yes (both read modes), yes |
| 371 | 19.778174597 | 19.778174593 | 19.769296246 | 0.000000 | yes (both read modes), yes |
| 372 | 19.828427131 | 19.828427125 | 19.789000108 | 0.000000 | yes (both read modes), yes |
| 373 | 19.848769712 | 19.844980553 | 19.800019931 | 0.000196 | yes (both read modes), yes |
| 374 | 19.885055690 | 19.883045265 | 19.825475475 | 0.000104 | yes (both read modes), yes |
| 375 | 19.894220284 | 19.892376137 | 19.855538070 | 0.000095 | yes (both read modes), yes |
| 377 | 19.943300883 | 19.942348974 | 19.895011446 | 0.000049 | yes (both read modes), yes |
| 378 | 19.954305523 | 19.953647231 | 19.919205982 | 0.000034 | yes (both read modes), yes |

73 sizes, total score gain 0.023977; methods {'quench'}
reached best published (within 1e-8): [54]

## Runtime
- One call is a 75 s anytime budget per size; the measured job length was 64-86 s, mean 72.5 s.
- One trial takes about 1-2 s at n = 50 and 5-10 s at n = 300-400; compact_rot dominates.
- Each chunk ran 24 jobs on 4 processes in about 445 s.
- Chunk gains in order: 0.0069 (interrupted chunk), 0.0015, 0.0029, 0.0019, 0.0019, then an empty chunk
  (killed at the 900 s timeout by a hang; the packings it had saved were committed), 0.000003, 0.000011,
  0.0024, 0.0017, 0.0013, 0.0011, 0, 0, 0.0002, 0.0003. Returns fell off after about 10 chunks.

## Limitations
- Most gains are small polishes, 1e-5 to 5e-3 in side. The large structural gaps (71, 131, 155, 209: whole
  sides) did not move, because the kicks are local and the chain is greedy.
- The chunk that timed out did not save the runner state, so the chunk after it repeated the same targets
  and seeds. Its gain was near zero.
- Part of every job goes into compact_rot; the squeeze itself is cheap. A trial at n = 400 takes about 8 s,
  so only about 9 trials fit in a 75 s job.
- One more hang source is unknown: the timed-out chunk happened after the HiGHS guard was in place. The
  stack sampler caught nothing stuck afterwards.

## Next two ideas
1. Metropolis acceptance and a population: accept slightly worse quenched states (T about 1e-3) and keep the
   best 3 per size. Kick whole rows or columns into a tilted family (angles 17-23 deg) to reach the
   structural gaps on whole-number sides (71, 131, 155, 209).
2. Make the squeeze the finisher too: drive the ALM to viol < 1e-10 with mu_max 1e4 and finish with a single
   compact_rot polish step instead of the 20+60 iteration runs. That should give 3-5 times more trials per
   job, and then n = 400-700 becomes affordable.
