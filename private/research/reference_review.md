# Reference review: the top 3 public notebooks (2026-12-26)

Notebooks: the 3 best public notebooks by public score (Kaggle `kernels list --sort-by scoreAscending`),
pulled with their outputs into `reference/nb1..nb3`. Each output was rescored here with the official
metric (`reference/nbK/output/scored.csv`). All 1000 sizes pass in all three.

| | Notebook | Kind | Total (official, ours) | Own contribution |
|---|---|---|---|---|
| nb1 | seddiktrk / "Squares in Squares: Best Packings" | merge + precomputed upgrades | 22.046478002308 | 2 sizes, -1.1e-6 total |
| nb2 | proamari / "Anatomy of the Best Packings" | merge + analysis | 22.046478975877 | none (analysis and negative results) |
| nb3 | alikarbala / "merge and polish from Kaggle and Githubs" | merge + local polish engine | 22.046479110871 | polish -2.1e-9 this run; merge of 11 external GitHub layouts -7.9e-4 |

**best_known.csv** (min L per n over the three) totals **22.046478002307573**. The three files differ
from it only by 1e-12-level rounding margins (nb1 holds 922 of the minima, nb2 78). **In effect they are
one public file.** The public leaderboard top is 22.0205: private teams are ~0.026 ahead of everything
public. That gap is the opportunity, and none of these notebooks explains it.

Grid baseline: 28.937669916550586. best_known saves 6.89 of it.

---

## nb1: seddiktrk, "Best Packings, Certified: Public Union + Quench Upgrades"

- **Core idea.** Start from a Kaggle dataset that is already a verified best-of union
  (prvsiyan/squares-verified-best-of-1105, initial 22.0655391986). Scan every attached CSV (103 files),
  take any size whose quick float side is smaller, certify the 3 best distinct candidates per size with the
  official worker, and keep the best certified one (cells 2-5). Then apply "upgrades" from a precomputed
  `upgrades.csv` dataset (cell 43-44), found offline by "kick + quench": random jolts and a slightly larger
  box, then an augmented-Lagrangian solve minimizing the side under non-overlap.
- **Why it works.** Scores are set by whichever public source has the best packing for each size; a
  certified per-size union is never worse than any input. 256 sizes came from other notebooks, -0.0191 total.
- **Where it gets stuck.** It can only be as good as its inputs. The upgrade search runs offline and its
  code is not in the notebook. In this run it improved 2 sizes (n = 852 by 9.7e-7, n = 759 by 1.2e-7);
  the log lists failures at 749, 937, 973, 984 that tie or lose against the public packing.
- **Sizes it handles badly.** Same as best_known (see the cross-notebook section): it holds the minimum
  on 922 sizes, so its weaknesses are the public file's weaknesses.
- **Never tries.** Any construction of its own; any structural change (adding or removing squares,
  changing which squares touch, choosing angles by design); any use of one size's packing for another.
- **Search strategy, not to be copied.** Merge public outputs; offline kick + quench (random
  perturbation, box enlargement, augmented-Lagrangian re-solve), accept if certified and strictly shorter
  after a float64 round trip.
- **Reusable building blocks.** Float64 round-trip re-certification of candidates (cell 44,
  `f64`), which we already do in `src/verify.py`.

## nb2: proamari, "Anatomy of the Best Packings"

- **Core idea.** Merge every attached submission-like CSV: per size, try candidates in order of
  float side and keep the first one that `metric.evaluate_single_puzzle` accepts (cell 3). The rest is
  analysis: tilt share and angle histogram, "add an L" lineage, sizes that share the fractional part of L.
- **Why it works.** Same union argument as nb1.
- **Where it gets stuck.** It never optimizes. Its section 6 documents what did NOT work for its author
  on this kind of file (valuable negative evidence for us):
  - peeling an L strip off every packing: 0 of 1000 sizes gained (tilted blocks touch the walls);
  - cutting one layer out of the tilted block to go from k^2+1 at side k+f to (k-1)^2+1 at side k-1+f:
    ~9,000 cuts per pair, always exactly one square short (842 -> 785 reached 784; 785 -> 730 reached 729);
  - inflating a smaller record design and refilling around it: 733/735 and 678/681 squares;
  - a force-guided hopper on the 96 sizes with the largest gap: 0 wins in 96 x 300 s;
  - compacting and re-certifying with tighter margins: ~1e-16 per size.
  It states that the public rows are jammed to ~1e-11, and the rest (~0.049 against the per-puzzle
  leaderboard, over ~350 sizes) "needs new designs for whole families, n = k^2 + 1 above all".
- **Sizes it handles badly.** It is worse than best_known on 187 sizes, all by rounding-level amounts.
- **Never tries.** Any search of its own. It did test (outside the notebook) L-peeling, layer cutting,
  inflate-and-refill and a hopper; see above.
- **Search strategy, not to be copied.** Merge only.
- **Reusable building blocks.** The fractional-part grouping (designs shared across sizes) and the
  L-lineage detector (cell 9), which are diagnostics, not search.

## nb3: alikarbala, "merge and polish from Kaggle and Githubs"

- **Core idea.** A daily campaign. (a) Merge: baseline file plus attached per-size layouts. On
  2026-12-26 it imported 11 certified layouts from Joost de Winter's GitHub repository, saving 7.94e-4,
  and 1 Kaggle layout (n = 801). (b) Polish: for up to 371 target sizes (ranked by gap to a reference
  snapshot and by angle diversity), run a chain of local solvers on the incumbent and accept certified
  strict decreases:
  1. *fast pass* (cell 10): uniform contraction of centres (the largest admissible scale from the
     SAT witness projections), then a sparse fixed-angle LP over translations and the box side, with a
     trust region (move 0.003), solved with HiGHS;
  2. *bank solver* (cell 12): find connected groups of similar-angle tilted squares ("banks"), turn a
     bank (or two, together or opposite) by a finite angle, then re-solve centres with the LP;
  3. *micro-angle* (cell 14): small bounded per-square rotations with backtracking plus fixed-angle repair;
  4. *exact NLP* (cell 16): CasADi + IPOPT, minimizing L plus a small displacement penalty, with exact
     sin/cos constraints on selected separating faces and walls inside a trust box, refreshing the face
     set after productive steps (continuation).
  An independent interval certifier (cell 18) and the official metric gate every result, in raw, default
  and round-trip CSV parsing (cell 24).
- **Why it works.** The LP and NLP steps are exact enough to squeeze out residual slack that float
  optimizers leave, and the official-metric gate makes every accepted gain real.
- **Where it gets stuck.** The polish cannot change topology. On jammed public packings it finds almost
  nothing: this run had 72 trials, 24 wins, total gain **2.1e-9** in 13.4 min (log tail). The November
  benchmark run gained 9.5e-6 over 62 sizes. Every substantial gain in its history came from imported
  layouts built elsewhere by structural moves (de Winter): removing a 51-square layer along the tilted
  rows took 653 = 26^2-23 to 602 = 25^2-23, and removing 49 more gave 553 = 24^2-23 (61.7% of the day's
  gain); 653 was assembled from parts of 816, 760 and 378; 413 and 547 use two tilted bands at about
  ±26.6 degrees and ±22.3 degrees fitted into an L; 966 inserted a 62-square layer into a 904 layout.
- **Sizes it handles badly.** Worse than best_known on 312 sizes, all by rounding-level amounts. Its
  targets are sizes with the largest gap to a reference snapshot, which it rarely closes.
- **Never tries.** Global or structural moves of its own: adding/removing squares or layers, changing
  the contact graph on purpose, constructing designs from parameters, transferring a design across sizes
  (it only imports such results), learning which structures work. Its starting points are always the
  incumbents.
- **Search strategy, not to be copied.** Incumbent-only local polish: contraction, fixed-angle
  translation LP, bank rotation + LP, per-angle micro-steps, IPOPT continuation on selected faces with a
  trust box; daily campaigns over the 371 highest-gap sizes with fixed seeds by date.
- **Reusable building blocks (credit nb3 if used).** Uniform contraction scale from SAT witness
  projections (cell 10, `admissible_scale`); sparse SAT-witness LP formulation (cell 10,
  `fixed_angle_lp`); the per-pair required separation r_ij = (1 + |cos dtheta| + |sin dtheta|)/2 along a
  face normal (cell 1 text); the export guard (isotropic dilation, cell 10 `guard_pose`); triple CSV-mode
  acceptance (cell 24).

---

## Cross-notebook findings

### What none of the three tries
1. **Constructing designs.** No notebook builds a packing from parameters (strip/band families,
   Kearney–Shiu tilted-column strips, Göbel 45-degree blocks, two-band L designs). All work starts
   from someone else's layout.
2. **Structural search of their own.** Layer insertion/removal, band re-tilting with a different
   number of rows, swapping blocks between sizes: these produced the only big gains (de Winter, imported
   by nb3), but none of the three implements them.
3. **Changing the contact graph deliberately.** All optimization is continuous from the incumbent.
4. **Search over integer structure.** Row counts, column lengths, band widths and numbers of tilted
   columns are never enumerated.
5. **Learning or ranking structures** by what succeeded at nearby n.
6. **Shape continuation / soft-to-rigid, inflation at fixed container, or homotopy in n.**

### Where best_known is likely loose (our per-n analysis of best_known.csv)
- **Per structure group:**

  | group | sizes | score | at grid |
  |---|---|---|---|
  | perfect k^2 | 31 | 0.000 | 31 |
  | k^2-1..-3 (just below a square) | 89 | 1.788 | 89 |
  | k^2+1..3 (just above a square) | 88 | 4.014 | 1 |
  | lower half of a gap | 406 | 10.320 | 5 |
  | upper half of a gap | 386 | 5.925 | 311 |

- **The grid frontier.** Above each k^2, tilted designs beat the grid for offsets r = 1..r*-1 and the
  grid (side k+1) takes over from r*. r*/gap grows from 0.43 (k = 3) to 0.62 (k = 30). 406 non-square
  sizes sit exactly at the grid, worth 6.99. Pushing r* up by one for each k turns a grid size into a
  tilted one.
- **k^2 + 1 plateau.** best_known has L = k + 0.53553 for **every k = 8..19**. 0.53553 is the
  Kearney–Shiu/Pell 45-degree construction for 65 = 8^2 + 1, carried upward by add-an-L, which keeps the
  excess constant. No dedicated design exists for k^2+1 at k = 9..19 in the public file. Similarly
  k^2+2 sits at 0.53553 for k = 17..24 and k^2+3 for k = 25..29. A small δ cut there is worth
  δ/sqrt(n) per size, about 0.001 per size for δ = 0.015.
- **No cheap inconsistencies.** 0 violations of monotonicity (L(n) <= L(n+1)) and 0 violations of
  add-an-L (L(n + 2 floor(L(n)) + 1) <= L(n) + 1). The public file is internally consistent.
- **Small n is not obviously where the room is.** Score per size falls with n (mean 0.063 for n <= 100,
  0.013 for n > 600), but each size group carries about the same total (6.30, 5.47, 5.24, 5.04 for
  1-100, 101-300, 301-600, 601-1000). Whether large n has more room is Phase 2's question.
  The literature (Friedman's table, many classical records) suggests small n is heavily worked.

### Building blocks we may reuse (with credit)
- Official metric (all), float64 round-trip re-certification (nb1, nb3).
- Contraction scale from SAT witness projections and the sparse fixed-angle LP (nb3), as a final
  tightening step only, never as the search.

### What counts as copying their strategy (rules for us)
- Not allowed: merging public outputs; polishing incumbents with contraction/LP/bank-rotation/IPOPT
  continuation and calling that a method; kick + quench of public layouts; re-running any of these with
  more compute or new seeds.
- Allowed: our own constructions and structural searches, starting from our own packings (own/), with
  the reusable blocks above for final tightening.
- Note: the layer-removal family idea (de Winter) is now public through nb3's merge notes. If we use
  layer transfer across sizes, it is not novel as an idea. Novelty would need a different mechanism
  (for example systematic enumeration of integer band structure, or transfer between families
  rather than within one).
