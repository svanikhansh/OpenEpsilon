# Cloud mechanism queue, wave 2 (from the pipeline analysis)

Same procedure as `QUEUE.md` and `MECH_TASK.md`: a run claims an item by creating the branch
`claude/mech-<key>` (the first push wins), builds `private/src/mech/<key>.py` in our own code, then runs it
with `overnight.py`. Items are in priority order, by expected gain on our remaining gap.

The evidence behind each item is in `private/cloud/reports/public_pipeline.md`. In short: own total 22.90 against
best published 22.047. The gap is 0.854 over 507 open sizes, with ΔL about 0.04 at every range above 50.
Our packings are rigid compositions (about 24% tilted, 1.3 angle families); the records are relaxed bands (33% tilted, about 3 families).
Gain figures below are estimates scaled from public yields, not measurements.

Nothing here repeats wave 1 (tilted_lattice, band_anneal, island_ga, transplant, quench, symmetric_search) or
wave 2 (family_opt, near_square). Learn methods from the public sources as data only: never copy code, and never
use public coordinates.

---

## fq_alm (all open sizes, n 50-1000)
Expected gain 0.03-0.08. Target sizes: every open size whose own packing comes from compose_dp, fault_dp, family_step or two_arm.
Start with the largest gaps in `private/research/gap_to_records.csv`.

Idea: a smooth quench. Every near pair (i, j) carries its own separating line (unit normal phi_ij, offset d_ij) as extra
variables. The constraints say that all 4 corners of i lie on one side of the line and all 4 corners of j on the other
(8 smooth inequalities per pair), plus wall constraints. Minimise L under these with a PHR augmented Lagrangian and
L-BFGS inner solves. There is no max-over-axes kink, so squares can rotate through contacts and bands can fan their angles.
Wrap it in loosen (box ×1.0-1.02) + kick (σ 0.003-0.04, angle kick 20σ degrees) + re-quench, and accept on L.
Repeat rounds while a round gains more than 3e-9.

Credit: Evan Daniel's fq engine (github evand/square-packing, MIT), read as prose in the GeiserX and yaracao01 notes.
- Reported parameters: mu0 = 10, mu_max = 100, tol 1e-7, skin 0.3, 60 outer iterations.
- Public yield: 108 of 128 accepted improvements in Couzo's job log came from fq plus hopping. A plain re-quench of
  near-record packings above 324 improved 742 of 1241 (median 8.7e-4 in L; Evan Daniel claim C52).

How it differs from ours: `pack/resoft` and `pack/relax` use a max-over-axes SAT penalty, and `compact_rot` is a
first-order LP. Neither has per-pair line variables.

Build: numba energy and gradients. The neighbour list holds pairs within skin 0.3, rebuilt every outer iteration.
Use scipy L-BFGS or our own L-BFGS. Finish with `compact_rot` and `finalize`.

Success: improves our side on more than 30% of the open sizes it touches (C52 saw 60% on stronger packings).

## layer_surgery (n 300-1000)
Expected gain 0.02-0.05. Targets: chains of sizes differing by one band layer, e.g. n = m - (band length) for our own m.

Idea: remove or insert one layer of squares along a tilted band's row direction, not along an axis.
1. Find the band rows in our own packing m: connected squares with one angle, rows in contact.
2. Cut out one full row (removal) or duplicate one (insertion).
3. Slide the two parts together along the band normal by the row pitch (1 for a flush row, 1/cos t across an
   oblique cut), so the uprights on either side re-mesh.
4. Remove the uprights that now overlap, refill the uprights exactly by MIS (pack/bimis), and compact.

Credit: Joost de Winter (github JoostdeWinter/square-packing, READMEs n602 n653 n704_n759_n966, read as prose).
Reported results: 653 → 602 (−51 squares) and 553 (−100); 904 + 62 → 966. This gave 62% of that day's public gain.

How it differs from ours: `mech/family_step` cuts only axis-parallel full-length strips.

Success: beats our side on some n in 300-1000.

## deep_hop (n 400-1000)
Expected gain 0.01-0.03. Targets: open sizes 400-1000 whose own n+1 packing is a relaxed band (after fq_alm, when that has run).

Idea: our hopper_fast with three public-reported extensions.
1. Wide moves: half the trials move clusters of up to 18 squares with reach up to 3.9, and insert "room"
   U(0.03, 0.28) on one axis with p = 0.6. Angle moves: a palette of the 8 most common tilts 25%, N(0, 0.05) 20%,
   U(±0.78) 20%.
2. A delete-one screen: for each square of own n+1 near the band, delete it and LP-compact. Start the hopper only
   from the best 3 (screen at most 60 LPs per square).
3. Spread the budget over many sizes and seeds. Don't rank-and-cut: the public reports 7 wins from the 309
   lower-ranked candidates and 0 from the top 40.

Credit: R. Wade's hopper (rosswade dataset, CC BY 4.0) and goodpjw2008's wider-move and delete-one runs (NOTES,
read as prose). Public records it produced: 654, 545, 904, 992.

How it differs from ours: hopper_fast moves 1-9 squares, has no room insertion, and starts only from n itself.

Success: beats our side on some n.

## pinwheel (n 100-1000, mainly k² - 20 ± 10 and 130-160, 340-560, 700-1000)
Expected gain 0.01-0.03.

Idea: a parametric four-fold pinwheel.
- A central c × c tilted core at angle t1.
- Four arms, each a strip of a × b squares at angle t2, wrapped around the core with rotational symmetry
  (rotate by 90° about the centre).
- Uprights in four staircase corners, with an exact upright count by MIS.

Optimise (c, a, b, t1, t2, the arm offsets) by bisection on S per design, then `compact_rot` without symmetry, then fq_alm.
Grow by de Winter's cut-and-open step: cut along one horizontal and one vertical line through the core, open the
cut by about 1 + the boundary pitch, and copy the boundary layer.

Credit: Fonseca and Samanyu (n = 109: a 5×5 core at 28.66°, arms of 5 at 23.59°; forum 756468); de Winter
(132, 157, 211, 343, 421, 464, 509, 556, 707, 876, 937, 999, 1000; READMEs read as prose).

How it differs from ours: small_search has a diamond plus four corners or one band. None of our mechanisms has arms
around a tilted core.

Success: beats our side on some of 109-160, 421, 464, 509, 556 or 876-1000.

## root_chains (chain heads 50-130, then propagation)
Expected gain 0.01-0.04 through closure chains.

Targets, by chain head (`private/cloud/analysis/f_chains.csv`): 54 (chain 107, 178, 301), 50 (171, 198, 364), 70
(179, 207), 129 (153, 268, 302), 55 (305, 462), 66 (406), 87 (267), 123 (404, 630, 906), 259 (445, 488, 681, 734, 967).

Idea: spend long searches on the heads only (soft continuation, basin hopping, fq_alm, rational-angle exact
designs). Then let the closure loop (L-border n → n + 2⌊L⌋ + 1, deletion) carry each gain down its chain.
Rational angles to try: 3-4-5 (36.87°; n = 50 is 53/7), 20-21-29, 8-15-17 and 5-12-13 tilts with exact LP at
fixed angles. Use the Göbel and Friedman closed-form families as design generators: classical formulas, not copied layouts.

Credit: RATIONAL.md notes in evand/square-packing; GOBEL_COMPARISON.md in franciscouzo/square-packing (prose only).

How it differs from ours: our search budget is spread evenly over n, and our closure works only on what exists.

Success: one head beaten, plus its chain re-closed.

## diag_slice (n 200-700)
Expected gain 0.01-0.02.

Idea: composition along the anti-diagonal.
- Cut several of our own packings into diagonal slices (strips between two lines x + y = c1 and x + y = c2).
- Choose slices from different donors whose band parts match at the cut (same angle and pitch, within tolerance).
- Stack them corner to corner, fill the corners with upright staircases by exact MIS, repair and compact.
- Also try the diagonal mirror of a donor, followed by a short hop.

Credit: de Winter (268 from 302, 153 and 129; 299 from 372 and 335; 298 and 264 by mirror plus local search) and
jazivxt's donor slices (forum 756897), read as prose.

How it differs from ours: compose_dp uses guillotine axis crops; fault_dp uses a monotone lattice path with
rectangular gadgets; wave 1 transplant swaps regions between two packings.

Success: beats our side on some n.

## pit_flip (all n; cheap operator)
Expected gain about 0.005-0.01.

Idea: for each of the 20 most loaded squares (LP duals), freeze its neighbours and sweep its angle exhaustively over
[-45°, 45°) at a 0.25° step. At each angle, find the best position in its pocket by a tiny LP. Take any angle that
enlarges the pocket's slack, then re-compact globally. This crosses the 0° cusp, which gradient polish cannot cross,
toward a tilted grain. Most useful where our packings have near-0° tilts (49 open sizes above 400 have a top angle
under 2.5°).

Credit: the "deep pit flip" operator (forum 759703).

How it differs from ours: our hopper kicks angles at random and never sweeps them.

Success: any verified gain. Low cost, so run it after every other mechanism.

## ftmc (n 200-600; risky, keep at most about 20% of the effort)
Expected gain 0-0.01.

Idea: Monte Carlo on the tilted squares only. The uprights are recomputed after each move by an exact maximum
independent set (pack/bimis), so the state is a set of tilted squares and the count is exact. Allow a small
tilted-upright overlap tolerance (0.03) during the walk, then a penalty squeeze at the end. Use temperature 0.003.

Credit: Evan Daniel's FTMC and fillfast (evand/square-packing, MIT, prose only). GeiserX reports 0 of 18 on
public-level packings, but ours have far more room in the band.

How it differs from ours: our bimis and lband only count designs; nothing searches over the tilted set.

Success: beats our side on some n. Stop after 3 dry chunks.
