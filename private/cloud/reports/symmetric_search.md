# Mechanism report: symmetric_search (cloud run 2026-12-28, 03:17-05:45 UTC, 4 cores)

**Result: own total 22.92663 -> 22.90495 (score gain 0.02168) over 10 sizes in 20-88, all verified by the
official check in both read modes and saved through `overnight.py` / `integrate.accept`.**
n = 50 and n = 54 now equal the best published side (7.571428571 = 53/7 and 7.846667). These are the
known records, found again by our own search: matches, **not new records**. No size beats the best published side.

## What I studied
- Our hardening search `pack/soft.py` (Nakajima 2026 shape continuation) and its experiments E002/E003: it reaches
  the records up to about 30 squares and ends 0.03-0.12 short at 50-90.
- GeiserX, *squares-in-squares* notes (github.com/GeiserX/squares-in-squares, `avenues/methods.md`, sections 3b-3c,
  read as text only): "mirror islands" in an island GA. Their seed is the half of the squares below the diagonal plus
  mirror images, relaxed in the symmetric subspace. They report the seed settles 0.004-0.03 above the legal side, the
  island never recovers (n = 452 control "red"), and a bookkeeping bug when the active set is not closed under the mirror.
- Background: symmetric records in E. Friedman's *Squares in Squares* catalogue and D. Ellsworth's catalogue (the
  motivation only, no layouts used).

## What I built (`private/src/mech/symmetric_search.py`)
- **Orbit model.** Each square has a representative and a group operation about the centre of the box. Groups:
  C2 (180-degree turn), diagonal mirror, axis mirror, C4 (when n = 0 or 1 mod 4), and for n >= 60 the two D2 groups
  (both diagonals, both axes). Squares fixed by the group are constrained: a C2/C4 centre square has a free angle, a
  square on a mirror line has angle 0 or 45 degrees.
- **Symmetric hardening (numba).** `pack.soft.energy` (rounded squares, tau 1 -> 0, box pressure) is evaluated on the
  full configuration. By equivariance only the representatives step, using their own gradients, projected for fixed
  squares. The images are then rebuilt exactly, so the packing is exactly symmetric at every step. This also avoids
  GeiserX's bookkeeping hole, because the energy is always recomputed in full.
- **Starts.**
  - Cold (60%): random representatives in a box of side sqrt(3.2 n), the E002 schedule; round 2 also samples a 2x
    slower quench.
  - Warm (40%): our own n, and our n+1 / n+2 minus the highest-load squares. Each is symmetrised by an optimal
    assignment between the squares and their images (not a half-cut), averaged into the subspace, re-rounded to
    tau0 = 0.05-0.3 and hardened again.
- **Finish.** `repair` -> `compact_rot` **without** the symmetry constraint on the 4 best distinct sides; the
  integrator then applies the 2e-12 finalize and the official verification.
- **Difference from the public idea.** Symmetry here drives a *global* search from random symmetric starts, which is
  where every win came from. GeiserX used it as a local GA seed cut from a held packing. This module also uses six
  groups instead of one mirror, an assignment-based symmetrisation, and an unconstrained LP finish.

## Results
| n | our side before | best candidate (saved) | best published | gap left | score gain | verified (both modes) | saved |
|---|---|---|---|---|---|---|---|
| 28 | 5.828427 | 5.828427125 | 5.824445 | +0.00398 | 0.000000 | yes | yes |
| 41 | 6.949747 | 6.945847083 | 6.926693 | +0.01915 | 0.000609 | yes | yes |
| 50 | 7.598620 | 7.571428571 | 7.571429 | +0.00000 | 0.003845 | yes | yes |
| 54 | 7.885150 | 7.846667193 | 7.846667 | +0.00000 | 0.005237 | yes | yes |
| 66 | 8.707107 | 8.707106781 | 8.656854 | +0.05025 | 0.000000 | yes | yes |
| 68 | 8.828427 | 8.803300859 | 8.798795 | +0.00451 | 0.003047 | yes | yes |
| 69 | 8.862876 | 8.849332506 | 8.827195 | +0.02214 | 0.001630 | yes | yes |
| 71 | 9.000000 | 8.981466775 | 8.944072 | +0.03740 | 0.002199 | yes | yes |
| 83 | 9.675530 | 9.667551753 | 9.634758 | +0.03279 | 0.000876 | yes | yes |
| 88 | 9.948743 | 9.909006722 | 9.882451 | +0.02656 | 0.004236 | yes | yes |

Gap left is our new side minus the best published side. n = 28 and n = 66 gained below 1e-6 (last-digit tightening).

Benchmarks (60-90 s per call, before the runs):

| n | our side | result | best published |
|---|---|---|---|
| 37 | 6.6213 | 6.6575 | 6.5986 |
| 41 | 6.9497 | 6.9458 | 6.9267 |
| 50 | 7.5986 | 7.5714 (C2 cold start) | 7.5714 |
| 54 | 7.8851 | 7.8467 (warm C2 start) | 7.8467 |
| 107 | 10.906 | 10.9497 | 10.8467 |
| 126 | 11.810 | 11.8597 | 11.7426 |

The v1 and v2 group sets were equal at 107 and 126.

## Runs and runtime
- 9 chunks of about 7 minutes on 4 processes.
  - Chunks 1-3: 20-150 at 90 s per size; they gained 0.0082, 0.0021 and 0.0077.
  - Chunks 4-7: 20-110 at 90 s with the D2 groups; they gained 0.0030, then about zero for three chunks.
  - Chunks 8-9: 20-110 at 150 s with the slower quenches; they gained 0.0006, then 0.
- One call uses its whole budget (it is an anytime search). One symmetric hardening run takes about 0.1 s at n = 40,
  0.25 s at n = 90 and 0.5 s at n = 130 (165-465 runs per 60-90 s call). The finish is 4 compact_rot calls of
  2-6 s each.

## Limitations
- No win above n = 88. At n > 100 the cold runs end 0.04-0.2 above our side, and symmetrised warm starts settle
  0.04-0.05 above it. This is the same failure GeiserX reports for mirror seeds. Above about 100 the full-n jamming
  dominates, not the number of free squares.
- The yield fell to zero after about 30 minutes: the same sizes revisited with new seeds produce the same jams.
- The energy loop is O(n^2) without a cell list.
- The log does not record which group produced each win. Benchmarks point to C2 cold starts (50, 41) and warm C2
  starts (54).

## Next two ideas
1. **Symmetric start + basin hopping.** Feed the best symmetric jams (not only the single best) into
   `mech.basin_hop` chains, where it is the symmetric version of the kick and the quench. Most of the remaining gaps at 66, 71, 83 and 88 are
   0.03-0.05, which needs a different layout family. Symmetric cold starts find such families, but the free polish
   only reaches the nearest jam.
2. **Symmetric sub-blocks for large n.** Run symmetric hardening only on a corner or diagonal region (8-40 squares)
   of our large-n packings, holding the rest fixed as walls. The symmetry argument works best at an effective 15-40
   free squares, so this is where it would transfer to n > 100.
