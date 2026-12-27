# Phase 3: ideas (2026-12-26)

Inputs: `research/reference_review.md` (what the 3 notebooks do and never do), `research/phase2.md`
(where best_known is loose), `research/literature.md` (leads). Every idea starts from OUR packings
(constructions or our own search), never from reference layouts.

What the references do, for the novelty column: **R-merge** = union of public outputs (nb1, nb2, nb3);
**R-kick** = kick + augmented-Lagrangian quench of public layouts (nb1, offline); **R-polish** =
contraction, fixed-angle translation LP, bank rotation, micro-angle, IPOPT continuation on incumbents (nb3).
None of them constructs, searches over structure, changes contacts on purpose, or transfers designs
across sizes itself.

## 0. Prerequisite (infrastructure, not an idea): our own local solver and exact tightener
- **Local solver (numba):** penalty = sum over near pairs (cell list) of squared SAT penetration, plus
  wall violations, plus mu*L. L-BFGS or FIRE over (x, y, theta, L). Our own code.
- **Exact tightener:** freeze the active set (touching pairs and walls with their SAT faces), solve
  "min L" on that set by Newton/LP in mpmath, then dilate to the 1e-12 clearance and certify with
  `verify.py`. The contraction scale and the sparse witness LP follow nb3 cell 10 (credited) and are used
  only as a final tightening step.
- **Acceptance test:** from random starts it must reach best_known for the classical small sizes
  (n = 5, 10, 11, 17, 18, 19, 26-29) within 1e-6, or we diagnose before going further.
- Hours: 3-4.

## Summary

| # | Idea | Family | Target n | Expected gain | Test hours | Kill condition (short) |
|---|---|---|---|---|---|---|
| 1 | Tilted-column strip enumerator | construction | k^2+1..r*, k >= 9; all large n | 0.005-0.04 (k^2+1..3); upside 0.1+ if it beats mid-gap | 1 + 3 build | can't match best_known for k^2+1, k = 20-31, within 0.01 |
| 2 | Rectangle-block library + guillotine DP | construction / DP | all tilted mid-gap | 0-0.02 direct; main value: starts for 5, 7 | 1 + 4 build | DP > best_known + 0.02 delta on k = 10-20 |
| 3 | Contact-graph flips with exact re-solve | contact graph | n 11-200, loose sizes | 0.001-0.01 | 1 + 3 | 0 wins in 30 sizes after recovering records |
| 4 | Shape continuation (disk to square) | homotopy | n 11-300; then region re-softening at large n | 0.002-0.02 | 1 + 3 | < half of non-grid n <= 30 reach best known |
| 5 | Design transfer across k (re-banding) | seed nearby n | inherited and residual sizes | 0.01-0.04 | 1 + 2 | 0 of 15 inherited sizes improve |
| 6 | Fixed-container inflation (grow squares) | event-driven / inflation | n 11-150 | 0.001-0.01 | 1 + 3 | worse than 4 on the same budget |
| 7 | Shrink-then-repair window LNS | cluster move | loose mid-gap sizes | 0.005-0.03 | 1 + 2 | 0 wins in 20 sizes x 1 h |
| 8 | Template recommender (learn what starts succeed) | learning | all | indirect (2x hit rate) | 1 + 2 | no better than random templates |
| 9 | Parallel tempering over contact structure | SA family | n 20-200 | 0.001-0.01 | 1 + 2 | 0 wins after 3 runs/size on 20 sizes |
| 10 | Multi-start of our solver from lattice/random seeds | restarts | n 11-60 | ~0 (validation) | 1 | n/a (calibration only) |
| 11 | Region MIP/CP repair on discretized poses | exact combinatorial (risky) | windows in loose sizes | 0-0.01 | 2 + 4 | no feasible improving window in 10 sizes |
| 12 | Angle-relay stacks (Bui/McClenagan instantiated) | asymptotic construction (risky) | n >= 600 | 0 or large | 2 + 4 | waste/L not below 0.9 at k = 25-31 |

Families: 10 of the 12 are neither simulated annealing nor random restarts. Only 9 (SA-type) and
10 (restarts) are.

---

## 1. Tilted-column strip enumerator (parametric family)
- **Mechanism.** Generalize Kearney–Shiu 2002 (sec 5-6). Square of side k + delta = axis-aligned block
  plus one or two strips (bottom, or bottom and right forming an L) of height m + delta. Each strip
  holds K columns of m + j squares tilted at theta, where (m+j)cos(theta) + j*sin(theta)-type height
  conditions fix theta. Stepped vertical columns fill the trapezoid ends, read off the slanted line row by
  row. For each k, enumerate the integers (m, j, K, end fillings, one or two strips, sharing the corner)
  and solve the scalar equations for the minimum delta that fits n squares. Then run our tightener on the
  constructed packing (it is ours, so polishing it is allowed).
- **Target n.** First k^2+1..3 for k = 9..31 (the inherited 0.5355 plateau); then every tilted
  mid-gap size, to test whether strips beat current designs at large n.
- **Expected gain.** k^2+1..3: 0.005-0.04 if we beat the plateau (Phase 2 estimate ~0.04 in that group).
  Kearney–Shiu reach delta_43 <= 0.4888 and delta_42 <= 0.506 with this idea; public delta_31 = 0.4992 is
  already close, so for k^2+1 at large k the gain may be small; the inherited k = 9..19 sizes are the real
  test. Upside if strips have sub-linear waste at our scale: 0.1+ (Phase 2: a 0.01 excess cut on large
  tilted sizes = 0.197).
- **Hours.** 3 to build (geometry, integer enumeration, exact equations), 1 to test on k = 9..31.
- **Novelty.** None of the 3 references constructs anything. The base construction is classical
  (Kearney–Shiu); our contribution would be the multi-strip/L generalization, the exhaustive integer
  enumeration, and tightening. Unsure whether private teams already do this; likely some do.
- **Kill.** If, after tightening, the best enumerated delta for k^2+1 at k = 20-31 is worse than
  best_known by more than 0.01, and no k = 9..19 inherited size improves, drop the family.

## 2. Rectangle-block library + guillotine DP
- **Mechanism.** Build a library of rectangles W x H (non-integer sides) with the most unit squares we
  can pack in each: axis-aligned grids, 45-degree blocks, the strips of idea 1, and small optimized
  packings from ideas 4 and 6. For a target side L, a DP over guillotine cuts of the L x L square
  maximizes the total count; bisect on L to get min L for each n. Glue seams are then tightened with our solver.
- **Target n.** All tilted mid-gap sizes (476 sizes, 11.2 of score).
- **Expected gain.** Probably 0-0.02 on its own (public designs are not guillotine in general). Its
  main value is a fast source of our own starting packings for every n, which ideas 5 and 7 need.
- **Hours.** 4 to build, 1 to test.
- **Novelty.** Not in the 3 references. A public notebook outside our allowed set is titled "Fault-line DP",
  so the idea is probably known; we have not read it and will not.
- **Kill.** If the DP plus tightening stays more than 0.02 in delta above best_known across k = 10-20
  mid-gap sizes, keep it only as a seed generator.

## 3. Contact-graph flips with exact re-solve
- **Mechanism.** A packing is (near) rigid: its contact graph (which corner touches which edge, which
  walls) plus the equations of those contacts determine positions, angles and L. Move in the space of
  graphs: break one contact and make a different one (flip), re-solve the equation system with Newton
  in mpmath, keep the result if feasible and L decreases. Rank candidate flips by the dual multipliers of
  the tightener (which contacts "push" hardest).
- **Target n.** n 11-200 and the 78 locally loose sizes, starting from our own packings.
- **Expected gain.** 0.001-0.01 total (one-off improvements on a few sizes).
- **Hours.** 3 to build, 1 to test.
- **Novelty.** R-polish keeps the active set and moves continuously; it never changes the contact
  structure on purpose. Discrete moves on the contact graph are absent from all 3.
- **Kill.** If, starting from slightly perturbed versions of our own record-matching packings for
  n <= 30, flips cannot recover the records, or produce 0 wins on 30 loose sizes, stop.

## 4. Shape continuation, disk to square (Nakajima 2026), plus region re-softening
- **Mechanism.** Pieces start as inscribed disks (Minkowski-rounded square with radius tau*rho) and are
  hardened (tau 1 -> 0) while a pressure term shrinks the container; momentum GD with decaying noise;
  then legalize and tighten. Our numba re-implementation with cell lists, multi-core batches. Extension
  (the author's open direction): soften only a window of a large packing and re-harden it, as a cluster
  move for large n.
- **Target n.** n 11-300 first (validation and small/mid wins), then re-softening windows for k >= 15.
- **Expected gain.** 0.002-0.02. The paper reached best known for n = 17, 19, 26, 29 where rigid search failed.
- **Hours.** 3 to build, 1 to test.
- **Novelty.** Not in the 3 references (they never search from scratch). Published method (2026); new
  here: scale (n up to hundreds), region re-softening, and coupling to an exact tightener.
- **Kill.** With 32 runs per size, fewer than half of the non-grid sizes n <= 30 reach best known; or
  no size in n = 50-200 gets within 0.01 of best_known.

## 5. Design transfer across k: re-banding (seed nearby n)
- **Mechanism.** For an inherited size (k, r), take OUR best design at a nearby (k', r') and change its
  integer structure to fit the new size: insert or delete a row of the axis block, add or remove a
  column of a tilted strip, change a band's length, then solve the tightener. Different from add-an-L,
  which keeps delta fixed; re-banding lets delta fall with k.
- **Target n.** The 45 inherited sizes (k^2+1 for k = 9..19 first) and the 78 residual sizes.
- **Expected gain.** 0.01-0.04 (Phase 2: inherited sizes at their neighbours' median gain = 0.072
  including small n; ~0.04 for n >= 64).
- **Hours.** 2 to build (needs a design representation from ideas 1-2), 1 to test.
- **Novelty.** Not implemented in any of the 3 references. But the related idea of removing a layer
  along tilted rows (653 -> 602 -> 553, de Winter) is public through nb3's notes, so layer transfer
  inside one family is not new. We would differ by transferring between different integer structures
  (strip counts, band lengths) under an explicit design parameterization. Partly novel at best.
- **Kill.** 0 of the first 15 inherited sizes improve after transfer plus tightening.

## 6. Fixed-container inflation (grow squares, not shrink the box)
- **Mechanism.** Container fixed at the target L; squares start small and grow at a common rate while
  random-velocity dynamics resolve collisions (Lubachevsky–Stillinger style, event-driven or
  time-stepped), in the spirit of Gensane–Ryckelynck's "maximal inflation" (2005; full text not
  accessible). Stop when jammed; scale back to unit squares; tighten.
- **Target n.** n 11-150.
- **Expected gain.** 0.001-0.01.
- **Hours.** 3 to build, 1 to test.
- **Novelty.** Not in the 3 references. Classical dynamic (Lubachevsky–Stillinger) applied to rotating
  squares; Gensane's version is published but its details are unknown to us.
- **Kill.** Strictly worse than idea 4 (fewer records reached at equal CPU time) on n <= 60.

## 7. Shrink-then-repair window LNS (cluster moves)
- **Mechanism.** Large-neighbourhood search: shrink L by a small step; pick a window (a band, a
  corner, or the region around the tightest contacts); delete its squares; re-insert them by greedy
  placement into the free space with a small local solve (or a fresh hardening run from idea 4 inside the
  window); accept if feasible. Windows are chosen from the tightener's dual multipliers.
- **Target n.** The 78 locally loose mid-gap sizes and k^2+1..3, from our packings.
- **Expected gain.** 0.005-0.03.
- **Hours.** 2 to build (after 0 and 4), 1 to test.
- **Novelty.** R-kick perturbs the whole layout and quenches; R-polish only moves continuously. Neither
  deletes and re-inserts a region. Not SA: acceptance is strict improvement with a structural destroy and
  repair step.
- **Kill.** 0 wins on 20 sizes x 1 h each.

## 8. Template recommender (learn which starts succeed)
- **Mechanism.** Every run logs (n, k, r, starting template, family parameters, success). Fit a
  simple model (nearest neighbours over (k, r/(2k+1)) plus template features) to rank templates per n,
  and spend runs in that order.
- **Target n.** All sizes, as a scheduler for ideas 1, 2, 4, 5 and 7.
- **Expected gain.** Indirect: more hits per CPU hour.
- **Hours.** 2 to build, 1 to test (needs 200+ logged runs first).
- **Novelty.** nb3 ranks sizes by gap and angle diversity, not starting structures by learned success.
- **Kill.** Hit rate not better than random template order on a held-out set of sizes.

## 9. Parallel tempering over contact structure (SA family)
- **Mechanism.** Replicas at different temperatures run the local solver with random contact flips
  (idea 3 moves) and swap states; the cold replica feeds the tightener.
- **Target n.** n 20-200.
- **Expected gain.** 0.001-0.01.
- **Hours.** 2 to build (after 3), 1 to test.
- **Novelty.** SA-type, so low novelty as a family; differs from R-kick in that the moves are discrete
  contact changes and the starts are ours.
- **Kill.** 0 wins after 3 runs per size on 20 sizes.

## 10. Multi-start of our solver (restarts)
- **Mechanism.** Random and lattice starts (grid with a few rotated squares) into the local solver.
- **Target n.** n 11-60.
- **Expected gain.** ~0: this is the calibration baseline that the other ideas must beat.
- **Hours.** 1.
- **Novelty.** None.
- **Kill.** n/a.

## 11. Region MIP/CP repair on discretized poses (risky, 20% budget)
- **Mechanism.** Fix all squares outside a window; discretize the window's poses (positions on a fine
  grid, angles from the set seen in the design plus 0 and 45 degrees); solve a set-packing MIP or CP-SAT
  model maximizing the number of squares that fit in the window (one more than now means L can shrink).
  NLP-polish the result.
- **Target n.** Windows in the 78 loose sizes and k^2+1..3.
- **Expected gain.** 0-0.01.
- **Hours.** 4 to build, 2 to test.
- **Novelty.** No exact combinatorial search in any reference.
- **Kill.** No feasible improving window in 10 sizes.

## 12. Angle-relay stacks for large n (risky, 20% budget)
- **Mechanism.** Instantiate the asymptotic waste constructions numerically: McClenagan's alternating
  stacks (angle phi -> psi -> phi with (1 - tan phi)cos(phi + theta) = 1 - sin(phi + theta)) and Bui's
  re-stacked vertical columns, placed in the leftover strip beside an axis block, then tighten.
- **Target n.** n >= 600 (k >= 25), where sub-linear waste could pay.
- **Expected gain.** Probably 0; if waste/L drops below current designs (0.91-0.93 at k = 25-31), very large.
- **Hours.** 4 to build, 2 to test.
- **Novelty.** Not in the references; the constructions are published as proofs but, as far as we know,
  never instantiated at moderate x.
- **Kill.** Best instantiated waste/L at k = 25-31 is not below 0.9.

---

## Proposed order (Phase 4)
1. **Prerequisite 0** (3-4 h), with the small-n acceptance test.
2. **Cheap tests, about 1 h each:**
   - **Idea 1 (strip enumerator):** analytic, directly attacks the k^2+1 plateau and the large-n
     question. If strips cannot even match best_known, the large-n bet changes shape early.
   - **Idea 4 (shape continuation):** our own search engine from scratch, validated on small n; feeds 5 and 7.
   - **Idea 5 (re-banding transfer)** on the inherited k^2+1 sizes, using idea 1's designs.
3. Then most of the time on whichever works; about 20% kept for ideas 11-12.
4. Rule: after 3 failures in one family, switch.
