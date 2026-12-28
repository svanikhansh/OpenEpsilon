# tilted_lattice: cloud mechanism report (2026-12-28, 03:18-05:35 UTC, 4-core VM)

**Result: 2 small verified wins, n = 453 and n = 496. Total gain 1.68e-5** (own total 22.92663 at the start
on this clone). Both packings passed `integrate.accept` (finalize with a 2e-12 margin, then the official check
in both read modes) and were checked again with `verify.verify_packing` after saving.

## What I studied
- `private/cloud/QUEUE.md` item, `private/research/public_methods.md`, our `pack/bimis.py` (two-family
  bipartite MIS, never used in the pipeline), `pack/compact.compact_rot`, `pack/grow.py`, `pack/relax.py`.
- Public material (read as data only): R. Wade's `sq_research.py` docstrings ("multi-lattice re-fill of a
  window", "lattice_vectors: empirical neighbour displacements between squares of the same tilt"). Also
  the Bafna forum thread 760275 ("Jammed lattice geometry"). It has no construction details, only LP and
  dual commentary. I found no public notebook that builds packings from a whole-box tilted lattice.
- Literature: Kearney and Shiu (2002), tilted strips in a square.

## What I built (`private/src/mech/tilted_lattice.py`, `lattice_refill.py`, tests, scan driver)
1. **Design family at side S.** One lattice of squares at angle t, plus upright rows. Each row is split at its
   own cut, and one gap row holds frac(S). The exact count is a bipartite MIS (Konig), reusing pack/bimis.
   - v1 used a free lattice: offset u0, s0 and a continuous shear dl. It plateaued 4-7 squares below ours
     (at S = 22.85: 495 squares, ours 498; at S = 30.85: 914, ours 921).
   - Three variants failed to add squares: per-column wall alignment, a generalised upright family (per-row
     x-gap plus per-column y-gap), and growing phantom squares into the holes (`pack/grow`, sigma reached
     0.96 with overlap).
   - **What helped: snapping the lattice.** I set the shear to exactly -tan t, so the lattice rows are
     horizontal (the Kearney-Shiu floor-aligned strip). The lowest vertices of a row sit exactly (+2e-9) on
     an upright row level, either j or j + frac(S). An optional move solves t so that R tilted rows exactly
     fill the height to another level (R cos t + sin t = H). Random continuous search can never reach these
     1e-9 flush contacts, and that was where v1 lost its interface squares. With snapping: 497 squares at
     22.85. The MIS designs come out as a horizontal tilted slab, a KS strip with a step, with upright
     rows above and below.
2. **Side ladder and bisection.** For each n, the smallest S whose design holds n. Repeated rounds restart
   just above the best S found so far.
3. **Polish.** Trim to n, scale off the design tolerance, then `compact_rot`. Compaction recovers 0.03-0.04
   of side on these loose designs (494: 22.850 -> 22.811). That recovery is what turns a design that is
   2-3 squares short into a near-tie.
4. **Window refill** (`lattice_refill.py`, `run_refill`). Empty a disk of one of our packings and refill it
   from the integer translates of every nearby square along its own face directions, so each tilt family
   extends its own lattice. Exact MIS by MIP (scipy milp / HiGHS). The removed squares stay candidates, so
   the gain is never negative. It found +1 once (411 -> 412 squares at side 20.8284, but our 412 already has
   that side) and no useful gain in 28 targeted jobs (chunk 2). Kept as a tool; `run()` uses the design path.

**How it differs from the public idea.** No public lattice code was used. Wade's refill grows lattices
from empirical neighbour vectors inside a window. Ours is either a whole-box single-angle design with an
exact bipartite count, KS-flush snapping and a top-flush angle solve, or a window refill solved as an exact
MIP over every square's own translates.

## Results (best candidate per size; 160 runs over 116 sizes in 400-1000)
| n | our side before | best candidate | best published | verified | saved |
|---|---|---|---|---|---|
| 453 | 21.82842713 | **21.82820672** | 21.77798 | yes (both modes) | yes |
| 496 | 22.82756888 | **22.82742475** | 22.76449 | yes (both modes) | yes |
| 411 | 20.82843 | 20.83280 | 20.77417 | yes | no (+0.0044) |
| 918 | 30.83076 | 30.83743 | 30.76638 | yes | no (+0.0067) |
| 542 | 23.82843 | 23.83888 | 23.77522 | yes | no (+0.0105) |
| 797 | 28.78099 | 28.79210 | 28.72812 | yes | no (+0.0111) |
| 541 | 23.81181 | 23.82377 | 23.76154 | yes | no (+0.0120) |
| 590 | 24.82843 | 24.84165 | 24.77863 | yes | no (+0.0132) |
| 798 | 28.79681 | 28.81056 | 28.73624 | yes | no (+0.0138) |

- The median deficit over the 98 non-grid sizes screened is +0.038 of side.
- On sizes where our side is a whole number (420, 463, 507, ... of the form k(k+1) - j), the family only
  reproduces the grid. It cannot put k(k+1) squares below side k+1.
- Full per-run log: `private/cloud/tilted_lattice_scan.jsonl`; overnight.py chunks: `private/cloud/log.jsonl`.

**Runtime per call.** A count (lattice cells plus Hopcroft-Karp) takes 0.7 ms. A design search of 8000
iterations takes 5-20 s. `compact_rot` on 450-900 squares takes 20-200 s. Calls used 55, 110 or 240 s.
Seed variance is large: on 918 the result ranged from +0.007 to +0.043 between seeds. Several short
seeds beat one long run.

## Limitations
- There is one tilt family, and the upright family has a single gap row. The best designs are KS slabs, so
  the bulk-lattice idea in the queue turns into a strip design. The interface loss is about 0.27-0.30 area
  per unit length, against about 0.24 for the records.
- Both wins are tiny (1e-4 to 2e-4 of side) and come from compaction luck at the margin, not a structurally
  better layout.
- The window refill finds no room on our packings, which are already MIS-maximal designs. This matches
  the public lesson that holes are never large enough.

## Next two ideas
1. **Two slabs.** Allow two flush-snapped tilted slabs, one horizontal and one vertical, as in the records'
   edge bands. The vertical slab absorbs frac(S) in the upright rows that the single slab leaves as row holes
   (about 0.85 area per row; 11 area at n = 499). Across slabs this is no longer bipartite: use the MIP from
   `lattice_refill.mis` on candidates only near the interfaces.
2. **Use the polish budget across seeds.** Run many short design seeds per size and send only the 2-3 best
   designs to a longer `compact_rot` with the warm basis, plus a `hopper_fast`-style local hop on the
   compacted design. Near misses at 411, 918, 542 and 797 are within 0.004-0.011.
