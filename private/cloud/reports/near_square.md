# w2-near_square: rectangle gadgets on the fault line (n = K^2 + d)

Branch `claude/w2-near_square`, session 2026-12-28 04:57-06:30 UTC (stopped early at the mechanism's fixed point), 4-core cloud VM.
Module `private/src/mech/near_square.py`, test `private/src/mech/tests_near_square.py`,
gadget table `private/src/mech/near_square_gadgets.json` (our own constructions only; no public coordinates).

## Result
- **94 sizes improved, score gain 0.06157: own total 22.90009 -> 22.83851 (origin/main -> this branch)**
- n = 126 now equals the best published side (11.742641) and n = 37 equals it too (6.598620); n = 180, 152, 227,
  171, 198 and many 200-1000 sizes moved a few 1e-2 in side.
- Every saved packing passed `integrate.accept` (finalize + official metric in both read modes) inside
  `overnight.py`; saved means verified.

## What I studied
- `record_stats.csv` (public mirror, statistics only): ranked all n = K^2 +- d (|d| <= 12, n >= 20) by score gap. The
  largest open gaps are sizes just above K^2 with d = 1..12 (88, 71, 66, 126, 107, 54, 87, 83, 175, 152, ...), and the
  K(K+1) - 1, K(K+1), K(K+1) + 1 sizes (71, 131/132, 155/156, 181/182, 209/210, 239/240, ...) where our side is still
  the integer K + 1. Records there use one 34-45 degree family (k^2 + small d) or 2-3 families around 21-29 degrees
  (the K(K+1) sizes).
- Our modules `mech/block_scan.py` (one tilted a x b block in a K x K row grid, exact row counting + level DP) and
  `mech/fault_dp.py` (fault-line chain of corner crops of our own square packings). Key observation: fault_dp can
  only use gadgets that happen to be corner crops of our *square* packings, so long / flat windows (w != h) and
  windows whose best filling is a single tilted block are missing from its table.
- No public notebook code was read for this task; the ideas credited in the module docstring are those already
  credited in block_scan / fault_dp (Gobel 1979, Kearney & Shiu 2002, Deotte's fault line, goodpjw2008's docstrings).

## What I built (how it differs)
1. **Rectangle gadgets** (`_best_count`, `build`, `_gadget_job`): for a w x h window and slack f, pack w*h + dm unit
   squares in [0, w+f] x [0, h+f] with h upright rows (monotone row levels in [0, f], rows split by the block) and
   one a x b block at angle theta. Same exact counting idea as block_scan, rewritten for a rectangle (width w+f, h rows)
   and with a full py range (no periodicity shortcut). Per (w, h): coarse scan over blocks and 30 angles, bisection of
   the smallest f per surplus dm, pattern search on theta. Windows up to 24 x 24 (w <= h; the 8 symmetries give the rest).
2. **Chamfered blocks** (`_best_count_c`, `build_c`): the block's lattice corners cut by staircases of depth 1-3
   (cells with i + j < c removed); rows are split by the hull (rectangle with 45-degree chamfers in lattice
   coordinates). This gives non-rectangular tilted regions (like the 23- or 37-square tilted regions of the records).
   Windows up to 14 x 14.
3. **Join with the fault line**: our gadgets enter fault_dp's (w, h, dm, tip class) -> min f table as synthetic donors
   (ids >= 100000), so fault_dp's chain DP, binary search over F, composition and tip classes are reused unchanged;
   a chain can mix own crops and several tilted-block gadgets ("two blocks, or one block plus a fault line").
   `run()` tries K = floor(own) and the two values below, composes the best two plans, compacts the best with
   `pack.compact.compact_rot`.
4. Closure: every saved size becomes a donor for the next chunk's crop table, so chunks were alternated with a
   re-screen (all n, DP only, ~40 s) that lists the sizes where the nominal chain side beats ours.

Attribution (honest): of the 94 improved sizes, 46 were already reachable by plain fault_dp on main's own table
(fault_dp had not been re-run after its donors improved: its nominal first-step gain was 0.033 of the 0.0616), 39 are
strictly better only with our gadgets, the rest came from the closure (new own donors) and compaction.

## Runtime per call
- Gadget table: rectangle windows <= 14: 134 s on 4 cores; 15-20: ~14 min on 2 cores; 21-24: ~25 min on 4 cores;
  chamfer windows <= 14: ~5 min on 4 cores. Cached on disk (`NEAR_SQUARE_CACHE`), committed as JSON.
- A `run()` call: fault_dp own-crop table once per process (~60 s, disk cache `FAULT_DP_CACHE`), augmented table
  ~5 s, DP < 1 s, then compact_rot for half the budget: 35-60 s per call at --secs 40.

## Chunks
- chunk 1: 44 jobs, 400.3 s, gain 0.040630, own total 22.85946
- chunk 2: 22 jobs, 478.6 s, gain 0.000885, own total 22.85857
- chunk 3: 44 jobs, 465.0 s, gain 0.015697, own total 22.84287
- chunk 4: 44 jobs, 444.5 s, gain 0.004361, own total 22.83851
- after chunk 4 three table extensions (chamfer windows 13-14 and 40 angles; rectangle windows <= 12 at 40 angles;
  rectangle windows 21-24) gave no nominal gain in the all-n re-screen, so no further chunks were run (fixed point).

## Table (every size improved on this branch, vs origin/main)
| n | K^2+d | our side before | near_square side | best published | score gain | verified, saved |
|---|---|---|---|---|---|---|
| 126 | 11^2+5 | 11.809569986 | 11.742640687 | 11.742641 | 0.005963 | yes |
| 37 | 6^2+1 | 6.621320344 | 6.598619609 | 6.598620 | 0.003732 | yes |
| 203 | 14^2+7 | 14.828427125 | 14.778174593 | 14.778175 | 0.003527 | yes |
| 227 | 15^2+2 | 15.621320344 | 15.578812731 | 15.563626 | 0.002821 | yes |
| 628 | 25^2+3 | 25.598619613 | 25.535533906 | 25.535534 | 0.002517 | yes |
| 180 | 13^2+11 | 13.974788504 | 13.949747468 | 13.915619 | 0.001866 | yes |
| 409 | 20^2+9 | 20.778174597 | 20.742640692 | 20.738057 | 0.001757 | yes |
| 171 | 13^2+2 | 13.621320344 | 13.598619609 | 13.571429 | 0.001736 | yes |
| 258 | 16^2+2 | 16.606426772 | 16.578812733 | 16.563448 | 0.001719 | yes |
| 152 | 12^2+8 | 12.885150395 | 12.863961031 | 12.830719 | 0.001719 | yes |
| 178 | 13^2+9 | 13.885618088 | 13.863961031 | 13.846667 | 0.001623 | yes |
| 198 | 14^2+2 | 14.621320344 | 14.598619609 | 14.571429 | 0.001613 | yes |
| 235 | 15^2+10 | 15.885150391 | 15.863961031 | 15.826606 | 0.001382 | yes |
| 532 | 23^2+3 | 23.606426775 | 23.578812734 | 23.562385 | 0.001197 | yes |
| 364 | 19^2+3 | 19.621320344 | 19.598619609 | 19.571429 | 0.001190 | yes |
| 335 | 18^2+11 | 18.848769712 | 18.828427125 | 18.794816 | 0.001111 | yes |
| 374 | 19^2+13 | 19.885055690 | 19.863961035 | 19.825475 | 0.001091 | yes |
| 234 | 15^2+9 | 15.844775655 | 15.828427125 | 15.804555 | 0.001069 | yes |
| 373 | 19^2+12 | 19.848769712 | 19.828427125 | 19.800020 | 0.001053 | yes |
| 271 | 16^2+15 | 17.000000000 | 16.985281374 | 16.945503 | 0.000894 | yes |
| 305 | 17^2+16 | 18.000000000 | 17.985281374 | 17.945756 | 0.000843 | yes |
| 579 | 24^2+3 | 24.598619613 | 24.578812734 | 24.562332 | 0.000823 | yes |
| 330 | 18^2+6 | 18.707106781 | 18.692388156 | 18.683795 | 0.000810 | yes |
| 543 | 23^2+14 | 23.832070491 | 23.813708499 | 23.787201 | 0.000788 | yes |
| 367 | 19^2+6 | 19.707106789 | 19.692388159 | 19.667547 | 0.000768 | yes |
| 368 | 19^2+7 | 19.707106781 | 19.692388156 | 19.692388 | 0.000767 | yes |
| 499 | 22^2+15 | 22.880592063 | 22.863961035 | 22.816446 | 0.000745 | yes |
| 406 | 20^2+6 | 20.707106789 | 20.692388159 | 20.656854 | 0.000730 | yes |
| 407 | 20^2+7 | 20.707106790 | 20.692388159 | 20.691457 | 0.000730 | yes |
| 904 | 30^2+4 | 30.600315992 | 30.578812734 | 30.550132 | 0.000715 | yes |
| 448 | 21^2+7 | 21.707106790 | 21.692388156 | 21.683795 | 0.000695 | yes |
| 154 | 12^2+10 | 12.958190778 | 12.949747468 | 12.921101 | 0.000680 | yes |
| 491 | 22^2+7 | 22.707106790 | 22.692388160 | 22.661648 | 0.000664 | yes |
| 497 | 22^2+13 | 22.828427135 | 22.813708499 | 22.780287 | 0.000660 | yes |
| 536 | 23^2+7 | 23.707106781 | 23.692388160 | 23.656525 | 0.000636 | yes |
| 537 | 23^2+8 | 23.707106781 | 23.692388160 | 23.684144 | 0.000635 | yes |
| 542 | 23^2+13 | 23.828427129 | 23.813708499 | 23.775216 | 0.000632 | yes |
| 496 | 22^2+12 | 22.827568877 | 22.813708499 | 22.764492 | 0.000622 | yes |
| 584 | 24^2+8 | 24.707106781 | 24.692388156 | 24.676636 | 0.000609 | yes |
| 590 | 24^2+14 | 24.828427135 | 24.813708500 | 24.778626 | 0.000606 | yes |
| 640 | 25^2+15 | 25.828046739 | 25.813708500 | 25.780783 | 0.000567 | yes |
| 336 | 18^2+12 | 18.874219627 | 18.863961032 | 18.823598 | 0.000560 | yes |
| 965 | 31^2+4 | 31.595447229 | 31.578812734 | 31.547506 | 0.000535 | yes |
| 267 | 16^2+11 | 16.885055687 | 16.877083591 | 16.838815 | 0.000488 | yes |
| 972 | 31^2+11 | 31.707106781 | 31.692388160 | 31.651401 | 0.000472 | yes |
| 691 | 26^2+15 | 26.824710095 | 26.813708503 | 26.774044 | 0.000419 | yes |
| 403 | 20^2+3 | 20.606601718 | 20.598619609 | 20.564936 | 0.000398 | yes |
| 444 | 21^2+3 | 21.606601718 | 21.598619611 | 21.564693 | 0.000379 | yes |
| 487 | 22^2+3 | 22.606426775 | 22.598619610 | 22.564657 | 0.000354 | yes |
| 680 | 26^2+4 | 26.606601719 | 26.598619615 | 26.565624 | 0.000306 | yes |
| 793 | 28^2+9 | 28.700860032 | 28.692388160 | 28.651422 | 0.000301 | yes |
| 733 | 27^2+4 | 27.606601718 | 27.598619610 | 27.565624 | 0.000295 | yes |
| 788 | 28^2+4 | 28.606601718 | 28.598619615 | 28.563162 | 0.000284 | yes |
| 910 | 30^2+10 | 30.700860032 | 30.692388160 | 30.648202 | 0.000281 | yes |
| 845 | 29^2+4 | 29.606426778 | 29.598619610 | 29.563087 | 0.000269 | yes |
| 299 | 17^2+10 | 17.832070491 | 17.828427130 | 17.793637 | 0.000211 | yes |
| 971 | 31^2+10 | 31.698278504 | 31.692388160 | 31.636789 | 0.000189 | yes |
| 992 | 31^2+31 | 31.957324057 | 31.951961127 | 31.909462 | 0.000170 | yes |
| 460 | 21^2+19 | 21.957670553 | 21.954292254 | 21.911602 | 0.000158 | yes |
| 994 | 31^2+33 | 31.967892528 | 31.962968080 | 31.928350 | 0.000156 | yes |
| 996 | 31^2+35 | 31.998925644 | 31.994240535 | 31.953323 | 0.000148 | yes |
| 990 | 31^2+29 | 31.936567219 | 31.932928732 | 31.889072 | 0.000116 | yes |
| 799 | 28^2+15 | 28.791761867 | 28.788624193 | 28.750307 | 0.000111 | yes |
| 461 | 21^2+20 | 21.975103528 | 21.972912079 | 21.927121 | 0.000102 | yes |
| 413 | 20^2+13 | 20.865726034 | 20.863961035 | 20.813407 | 0.000087 | yes |
| 995 | 31^2+34 | 31.989702352 | 31.986970237 | 31.941946 | 0.000087 | yes |
| 591 | 24^2+15 | 24.840703208 | 24.838819462 | 24.788701 | 0.000077 | yes |
| 745 | 27^2+16 | 27.824710095 | 27.822875657 | 27.776008 | 0.000067 | yes |
| 551 | 23^2+22 | 23.973909289 | 23.972912079 | 23.921013 | 0.000042 | yes |
| 650 | 25^2+25 | 25.973909289 | 25.972912081 | 25.926736 | 0.000039 | yes |
| 702 | 26^2+26 | 26.973909289 | 26.972912079 | 26.920342 | 0.000038 | yes |
| 743 | 27^2+14 | 27.789612318 | 27.788623800 | 27.748350 | 0.000036 | yes |
| 856 | 29^2+15 | 29.789612317 | 29.788623800 | 29.744187 | 0.000034 | yes |
| 978 | 31^2+17 | 31.789293366 | 31.788623800 | 31.743796 | 0.000021 | yes |
| 263 | 16^2+7 | 16.742841266 | 16.742640691 | 16.724373 | 0.000012 | yes |
| 332 | 18^2+8 | 18.742841266 | 18.742640691 | 18.731707 | 0.000011 | yes |
| 450 | 21^2+9 | 21.742841266 | 21.742640692 | 21.724373 | 0.000009 | yes |
| 378 | 19^2+17 | 19.954305523 | 19.954292254 | 19.919206 | 0.000001 | yes |
| 418 | 20^2+18 | 20.954305522 | 20.954292254 | 20.913961 | 0.000001 | yes |
| 504 | 22^2+20 | 22.954305522 | 22.954292254 | 22.909555 | 0.000001 | yes |
| 70 | 8^2+6 | 8.906120508 | 8.906119788 | 8.880960 | 0.000000 | yes |
| 107 | 10^2+7 | 10.906120511 | 10.906119787 | 10.846667 | 0.000000 | yes |
| 129 | 11^2+8 | 11.906120511 | 11.906119791 | 11.870014 | 0.000000 | yes |
| 153 | 12^2+9 | 12.906120511 | 12.906119791 | 12.870014 | 0.000000 | yes |
| 236 | 15^2+11 | 15.906120511 | 15.906119791 | 15.861934 | 0.000000 | yes |
| 268 | 16^2+12 | 16.906120511 | 16.906119791 | 16.870014 | 0.000000 | yes |
| 337 | 18^2+13 | 18.906120515 | 18.906119792 | 18.853729 | 0.000000 | yes |
| 206 | 14^2+10 | 14.906120511 | 14.906120054 | 14.860133 | 0.000000 | yes |
| 334 | 18^2+10 | 18.828427132 | 18.828427125 | 18.784042 | 0.000000 | yes |
| 372 | 19^2+11 | 19.828427131 | 19.828427125 | 19.789000 | 0.000000 | yes |
| 411 | 20^2+11 | 20.828427132 | 20.828427125 | 20.774171 | 0.000000 | yes |
| 412 | 20^2+12 | 20.828427132 | 20.828427125 | 20.793383 | 0.000000 | yes |
| 453 | 21^2+12 | 21.828427132 | 21.828427125 | 21.777982 | 0.000000 | yes |
| 681 | 26^2+5 | 26.606601726 | 26.606601721 | 26.590016 | 0.000000 | yes |

## Limitations
- The K(K+1) - 1 .. K(K+1) + 1 sizes (71, 131, 132, 155, 156, 181, 182, 209, 210, 239, 240, ...; 77 sizes with integer
  own side and a better published side) are untouched: there the whole surplus d ~ K must come from one window of
  side K at slack ~0.95, i.e. the fault chain does not decompose the problem, and one tilted block between upright
  rows does not reach it. The records use 2-3 angle families near 21-29 degrees.
- Sizes like 88 (9^2 + 7, record 9.8825, ours 9.9487) need a tilted region of ~23 squares at ~41 degrees in a 9 x 9
  window with f ~ 0.88; our best 9 x 9 gadget with dm = 7 needs f = 0.9498 (single chamfered block with upright rows).
- Gadget rows are upright and horizontal only, one block per gadget; the counting grid (py, row levels) misses
  tilted-edge / upright-corner contacts by up to ~3e-3 in f, which compaction only partly recovers.
- The mechanism is deterministic: re-running it on the same own table gives nothing; it only gains after the own
  table changes (closure) or the gadget table grows.

## Next two ideas
1. Two-block gadgets: two tilted blocks side by side in the same rows (each row split into three parts) or a block
   plus a tilted column band, searched by sampling around the best single-block poses; target the 9 x 9 .. 12 x 12
   windows behind 88, 107, 175, 179, 208.
2. A K(K+1) construction of our own for the "integer side" sizes: K upright rows of K+1 squared to side K + 1 - eps by
   a sheared tilted strip running across the box (all rows slide by the strip's slope), generated parametrically
   (strip angle, width, crossing point) and closed with compact_rot.

## How to run
```
python3 private/src/mech/tests_near_square.py 20 126 180            # gadget checks + 2 sizes
python3 private/cloud/overnight.py --mech near_square --ns <list> --secs 40 --minutes 9
```
Env: `NEAR_SQUARE_CACHE` (gadget window cache; the committed `near_square_gadgets.json` is always loaded),
`FAULT_DP_CACHE` (fault_dp own-crop table cache; its default path is a macOS path).
