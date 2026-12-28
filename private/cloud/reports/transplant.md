# Mechanism report: transplant (cloud run 2026-12-28, 03:18-06:00 UTC, 4 cores)

## Result
Own total **22.926628 -> 22.906245 (gain 0.020383)**. 164 sizes improved, all verified by the official metric
in both read modes and saved through `mech.integrate.accept`. 88 gains are real (>= 1e-6), 76 are micro-gains
(~1e-9, re-tightened ties). Two sizes now equal the best published side: 54 (7.846667) and 369 (19.707107).
No size beats the best published side.

## What I studied
- R. Wade, `transplant` / `change_length` in the Kaggle dataset rosswade/growing-packings-code-and-data
  (CC BY 4.0, read as data only). It finds a grid line that crosses only equal welded tilted bars and upright
  squares, then lengthens every bar and row by one unit (or shortens it), in both axes, then compacts.
- Forum 765254 (bar transplant: 0 wins on the public frontier), forum 759703 (cross-puzzle motif transplants),
  lucifer19's note that cut-and-paste ends one square short, and GeiserX's cut-and-join crossover (public_methods #17).

## What I built (`private/src/mech/transplant.py`, `transplant_sweep.py`)
1. **Slab insertion** (generalised Wade move, `candidates`/`plans`/`build`): copy an arbitrary slab
   (c - d, c] of an own packing m < n and shift everything above by d. Unlike Wade's move it needs no band
   detection, and the thinnest feasible d is found by an exact SAT scan plus bisection. **Lesson:** our packings
   are not periodic, so a feasible slab almost never exists below d = 1.6. With an overlap tolerance and local
   L-BFGS seam repair (`repair`), compaction lands back on the closure sides (own(m) + 1). No gains, so it is
   off by default (`run(..., slab=False)`).
2. **Region transplant / cross join** (`cross_plans`, `cross_build`, the productive part): take the part of
   dihedral_ka(own a) left of a cut x = ca, and the part of dihedral_kb(own b) right of x = cb (|ca - cb| <= 1).
   Shift the right piece by the smallest t that makes the seam feasible, computed from exact per-bin
   (0.05) x-envelopes of the clipped square polygons, so the joint is overlap-free by construction. Optionally
   offset it vertically inside the box (`omax`). Count = left(A) + right(B); the side before compaction is
   exact. Sources are every own size whose side is within 0.8 below own L(n): 4 x 8 orientations, numba
   envelope scan, about 2-60 s per n. Then compact_rot. This differs from Wade (who duplicates bars inside one
   packing) and from the GA crossover (which is random and within one n). Here the join is deterministic and
   exhaustive over sizes, orientations and cuts, with an exact seam.
3. `transplant_sweep.py`: a zero-tolerance exact scan over all n in parallel (raw plans below own L are
   guaranteed gains), plus 15 s of compaction. I ran one full sweep over 20-1000 and an offset sweep over 20-835.

## Top gains (weighted by 1/sqrt(n))
| n | our side before | best candidate (saved) | gain | best published | verified | saved |
|---|---|---|---|---|---|---|
| 54 | 7.885150 | 7.846667 | 0.038483 | 7.846667 | yes (both read modes) | yes |
| 369 | 19.742192 | 19.707107 | 0.035085 | 19.707107 | yes (both read modes) | yes |
| 753 | 27.934129 | 27.904581 | 0.029548 | 27.884569 | yes (both read modes) | yes |
| 590 | 24.828427 | 24.805327 | 0.023100 | 24.778626 | yes (both read modes) | yes |
| 698 | 26.917392 | 26.897648 | 0.019744 | 26.872278 | yes (both read modes) | yes |
| 458 | 21.923641 | 21.908205 | 0.015436 | 21.875348 | yes (both read modes) | yes |
| 154 | 12.958191 | 12.949747 | 0.008443 | 12.921101 | yes (both read modes) | yes |
| 916 | 30.796062 | 30.779786 | 0.016277 | 30.745134 | yes (both read modes) | yes |
| 641 | 25.840125 | 25.828047 | 0.012078 | 25.793895 | yes (both read modes) | yes |
| 920 | 30.849242 | 30.835525 | 0.013717 | 30.792516 | yes (both read modes) | yes |
| 302 | 17.915740 | 17.908241 | 0.007499 | 17.870014 | yes (both read modes) | yes |
| 592 | 24.863852 | 24.853736 | 0.010116 | 24.796760 | yes (both read modes) | yes |
| 338 | 18.915740 | 18.908205 | 0.007535 | 18.874138 | yes (both read modes) | yes |
| 755 | 27.957671 | 27.948265 | 0.009405 | 27.907306 | yes (both read modes) | yes |
| 596 | 24.916260 | 24.908205 | 0.008056 | 24.869683 | yes (both read modes) | yes |
| 238 | 15.974789 | 15.970291 | 0.004497 | 15.924107 | yes (both read modes) | yes |
| 643 | 25.875340 | 25.868018 | 0.007322 | 25.826268 | yes (both read modes) | yes |
| 270 | 16.974789 | 16.970291 | 0.004497 | 16.927314 | yes (both read modes) | yes |
| 648 | 25.946654 | 25.940040 | 0.006613 | 25.899637 | yes (both read modes) | yes |
| 860 | 29.846272 | 29.838820 | 0.007453 | 29.788369 | yes (both read modes) | yes |
| 991 | 31.940732 | 31.933243 | 0.007489 | 31.898514 | yes (both read modes) | yes |
| 299 | 17.832070 | 17.828427 | 0.003643 | 17.793637 | yes (both read modes) | yes |
| 992 | 31.957324 | 31.950824 | 0.006500 | 31.909462 | yes (both read modes) | yes |
| 873 | 30.000000 | 29.994017 | 0.005983 | 29.951748 | yes (both read modes) | yes |
| 548 | 23.916260 | 23.911636 | 0.004624 | 23.870793 | yes (both read modes) | yes |

The raw (pre-compaction) join was already below own on 641 (-0.0121), 802, 589, 410, 753, 698, 916, 920 and
991. Most other gains come from compact_rot on joins whose raw side was 0-0.03 above own: the join is a new
starting contact graph that the compactor can close.

## Runtime per call
- Exact scan `cross_plans`: n=300: 1 s, n=500: 2-6 s, n=700: 6-20 s, n=900+: 15-60 s (cut_step 0.25, window 1).
  Vertical offsets (omax=16) cost about 1.5x.
- `run(n, 45 s)` via overnight.py: about 45 s plus compaction overrun. **compact_rot can overrun its time limit by
  many minutes at large n.** The last chunk hung for 17 min on one job and I killed it; the two sizes already
  saved in it (873, 930) passed accept.
- Chunks: 23 overnight chunks (12 jobs each) and 7 sweep chunks.

## Limitations
- Only two pieces and one straight seam. Envelope bins (0.05) are conservative, so tilted interlocking is lost.
- Surplus squares are deleted at the far corner, not by contact load.
- The slab operator is not useful on our packings, as described above.
- Gains shrink as own packings converge (0.005 in chunk 1, then 0.0001-0.0006 per chunk later).

## Next two ideas
1. Three-piece and L-shaped joins (left of A + right of B + top strip of C), and a staircase seam (cut position
   varying per band), so pieces with different heights fit together. Delete surplus squares by contact load.
2. A hard wall-clock guard on compact_rot (a subprocess or iteration cap), then a repeated sweep: each round's
   gains are new sources for the next (cascades such as 641 -> 640 and 753 -> 752 were seen).
