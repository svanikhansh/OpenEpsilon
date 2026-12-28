# island_ga: island GA over soft packings (cloud run 2026-12-28 03:18-05:55 UTC)

## Result
- **43 sizes improved, own total 22.92663 -> 22.90507 after the last logged chunk (score gain 0.0216 over the 43 sizes,
  measured against origin/main).** All 43 packings were saved through `store.save_if_better` and re-checked
  afterwards with `verify.verify_packing` in both read modes: 43/43 pass.
- 2 of them now match the best published side to 1e-6 (e.g. 29, 54).
- Chunks: 15 (12 jobs each, 4 processes). Chunk 1 gained nothing because of a thread problem (see Limitations).
  Range 20-200 (the item's range): chunks 2-10, gain about 0.0174. Then 201-300 as an extension: chunks 11-15, gain about 0.0045.
  Chunks 7-10 on 20-200 gave about 1e-5 each: by then every 20-200 size with a gap had had 2-3 visits.

## What I studied
- Sergio Fernandez Rubio (GeiserX), `methods_soft.py` (docstring and move list),
  https://github.com/GeiserX/squares-in-squares (Apache-2.0 / CC BY 4.0). It keeps one population at a box
  DELTA below the best side, uses targeted mutations (jig, clu, twi, blk, row, ang, arm), relaxes the
  penetration^2 energy with L-BFGS, keeps the POP lowest energies with an energy-copy rule, and drops the box
  when the population becomes soft-free. It then legalises with a box ladder and an exact LP.
  GeiserX says it is a one-island CPU version of grennwolf's public GPU island GA notebook, which follows
  Jeroen Cottaar's Santa 2025 solution. I read only the description, not that notebook's code.
- The author's AGENTS.md asks anyone who reuses ideas from the repository to credit them. The module docstring does.

## What I built (`private/src/mech/island_ga.py`, own code, numba + our pack/*)
- 4 islands with **different box offsets** (delta 5e-4, 2e-3, 6e-3, 2e-2), so some work just below the legal
  side and some far below it. Each island holds 10 soft members, centred.
- **Line-cut crossover** (probability 0.25): take parent A's squares on one side of a random line and parent B's
  on the other side, then repair the count. Extra squares: drop the one that overlaps most. Missing squares: add
  the spare square that fits best. This operator is ours; GeiserX's version has no crossover.
- Mutations aimed 80% of the time at an overlapping square: jiggle, cluster shift, fading twist, copy a
  neighbour's angle, and a **hole hop** (ours: move the worst square to the emptiest of 64 random spots).
- Relaxation uses `pack.relax.relax` (L-BFGS on `pack.geom.energy_grad`). Legalisation: `repair`, then
  `compact_rot`. It runs when a member becomes soft-free (E < 1e-22, after which the box drops) and also when the
  island's best E falls below 1e-7 and has halved since the last try.
- Ring migration every 60 children per island. Restart after 400 children with no gain: from the best with a
  random shake, or from a seed, at a random offset (added late; an A/B test on 88 and 66 showed no difference).
- Seeds: our n, our n+1 minus its highest-load square, our n+2 minus two (`basin_hop._deletion_seed`), and one
  shaken copy. Output: the best n, plus n-1 (highest-load square removed, compacted).
- Test: `python3 private/src/mech/tests_island_ga.py SECS n ...` (finalize, verify, compare with ours and the best published).

## Runtime
About 45 children/s at n=50 and about 30/s at n=107 (one core). Each call runs for the whole `seconds` budget
(anytime search), plus up to about 4 s for the final compaction. At n near 300, calls overran the budget, so the
last two chunks hit the 590 s shell timeout. Packings saved before the timeout are kept (one at 269); the state
file was not advanced.

## Table (n, our side before, best candidate = saved side, best published, score gain, verified, saved)
| n | own before | island_ga | best published | gain/sqrt(n) | verified | saved |
|---|---|---|---|---|---|---|
| 29 | 5.939406653 | 5.933833463 | 5.933833463 | 1.03e-03 | yes | yes (island_ga) |
| 41 | 6.949747469 | 6.949747468 | 6.926693094 | 2.28e-11 | yes | yes (island_ga) |
| 54 | 7.885150391 | 7.846667193 | 7.846667193 | 5.24e-03 | yes | yes (island_ga) |
| 55 | 7.974788500 | 7.971339444 | 7.945771008 | 4.65e-04 | yes | yes (island_ga) |
| 68 | 8.828427125 | 8.824076830 | 8.798795237 | 5.28e-04 | yes | yes (island_ga) |
| 69 | 8.862875824 | 8.846667193 | 8.827194656 | 1.95e-03 | yes | yes (island_ga) |
| 70 | 8.906120508 | 8.893954634 | 8.880960372 | 1.45e-03 | yes | yes (island_ga) |
| 86 | 9.828427128 | 9.828427125 | 9.820535407 | 3.57e-10 | yes | yes (island_ga) |
| 87 | 9.885618087 | 9.885618083 | 9.838815270 | 4.22e-10 | yes | yes (island_ga) |
| 88 | 9.948742589 | 9.948742548 | 9.882451030 | 4.40e-09 | yes | yes (island_ga) |
| 105 | 10.828427128 | 10.828427125 | 10.789303784 | 3.30e-10 | yes | yes (island_ga) |
| 106 | 10.832070487 | 10.828427125 | 10.822908044 | 3.54e-04 | yes | yes (island_ga) |
| 107 | 10.906120511 | 10.893956678 | 10.846667193 | 1.18e-03 | yes | yes (island_ga) |
| 126 | 11.809569986 | 11.798980441 | 11.742640687 | 9.43e-04 | yes | yes (island_ga) |
| 127 | 11.828427128 | 11.828427125 | 11.798204264 | 2.90e-10 | yes | yes (island_ga) |
| 128 | 11.868747083 | 11.868430596 | 11.825091968 | 2.80e-05 | yes | yes (island_ga) |
| 129 | 11.906120511 | 11.893954634 | 11.870013850 | 1.07e-03 | yes | yes (island_ga) |
| 152 | 12.885150395 | 12.868430985 | 12.830718801 | 1.36e-03 | yes | yes (island_ga) |
| 153 | 12.906120511 | 12.893954634 | 12.870013850 | 9.84e-04 | yes | yes (island_ga) |
| 154 | 12.958190778 | 12.949747468 | 12.921100941 | 6.80e-04 | yes | yes (island_ga) |
| 176 | 13.828427128 | 13.828427125 | 13.795872318 | 2.48e-10 | yes | yes (island_ga) |
| 177 | 13.828427128 | 13.828427125 | 13.822979734 | 2.47e-10 | yes | yes (island_ga) |
| 178 | 13.885618088 | 13.885618083 | 13.846667193 | 3.67e-10 | yes | yes (island_ga) |
| 179 | 13.939406656 | 13.938996299 | 13.880960372 | 3.07e-05 | yes | yes (island_ga) |
| 180 | 13.974788504 | 13.974788500 | 13.915618503 | 2.96e-10 | yes | yes (island_ga) |
| 202 | 14.742192165 | 14.727922061 | 14.724372709 | 1.00e-03 | yes | yes (island_ga) |
| 206 | 14.906120511 | 14.893961642 | 14.860133427 | 8.47e-04 | yes | yes (island_ga) |
| 207 | 14.943300882 | 14.942348938 | 14.880960372 | 6.62e-05 | yes | yes (island_ga) |
| 208 | 14.986652920 | 14.985594719 | 14.924518772 | 7.34e-05 | yes | yes (island_ga) |
| 227 | 15.621320344 | 15.621320344 | 15.563625652 | 1.94e-12 | yes | yes (island_ga) |
| 228 | 15.621320344 | 15.621320344 | 15.596043117 | 1.93e-12 | yes | yes (island_ga) |
| 234 | 15.844775655 | 15.835850152 | 15.804554977 | 5.83e-04 | yes | yes (island_ga) |
| 235 | 15.885150391 | 15.885150391 | 15.826605633 | 1.20e-11 | yes | yes (island_ga) |
| 236 | 15.906120511 | 15.901516308 | 15.861934391 | 3.00e-04 | yes | yes (island_ga) |
| 238 | 15.974788504 | 15.969291258 | 15.924106785 | 3.56e-04 | yes | yes (island_ga) |
| 258 | 16.606426772 | 16.606426768 | 16.563448002 | 2.46e-10 | yes | yes (island_ga) |
| 261 | 16.707106781 | 16.707106781 | 16.671025213 | 2.02e-12 | yes | yes (island_ga) |
| 266 | 16.848769713 | 16.846518585 | 16.823028751 | 1.38e-04 | yes | yes (island_ga) |
| 267 | 16.885055687 | 16.884884683 | 16.838815270 | 1.05e-05 | yes | yes (island_ga) |
| 268 | 16.906120511 | 16.893958634 | 16.870013850 | 7.43e-04 | yes | yes (island_ga) |
| 269 | 16.949747472 | 16.949747468 | 16.889730074 | 1.98e-10 | yes | yes (island_ga) |
| 298 | 17.778174593 | 17.778174593 | 17.776880389 | 1.36e-12 | yes | yes (island_ga) |
| 299 | 17.832070491 | 17.828427125 | 17.793636992 | 2.11e-04 | yes | yes (island_ga) |

## Limitations
- **Thread oversubscription:** in a 4-process Pool without single-thread BLAS/OpenMP, each process made 0
  children in 60 s (the deletion-seed compaction stalled). Fix: run with
  `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. This probably also affects other mechanisms
  run through overnight.py, which only sets NUMBA_NUM_THREADS.
- The GA cannot change the structure of a layout. Sizes whose layout is a structured family far from the record
  (88, 71, 66, 50, 87, 83: gaps 0.03-0.07 in L) did not move.
- The O(n^2) energy and the compact_rot legaliser get slow above about 250.

## Next two ideas
1. Run 201-400 with the threads fix (it still gained about 0.001 per chunk at 201-300), with a per-call legalise
   time cap so calls stop overrunning near n=300.
2. Structure-changing seeds for the stuck sizes: build islands from our n+3..n+5 minus k, or from the
   tilted-core layouts of nearby sizes (the transplant item), so the GA starts in other basins.
