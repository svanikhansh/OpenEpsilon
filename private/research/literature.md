# Literature leads (web search, 2026-12-26)

Scope: research papers only, at the user's explicit request. kaggle.com and github.com
were excluded from every search. Most entries come from search snippets and abstracts,
not full texts. Claims marked (unverified) need the paper read before we rely on them.

Layout catalogues (Friedman's Packing Center, the "Square Packing Atlas" site,
kingbird.myphotos.cc, squaremath.org) turned up too. I did NOT open them. They hold
concrete best-known layouts, and the brief forbids reassembling public work, so their
use is the user's call (see the end of this file).

---

## A. Constructions that map to idea families

### A1. Göbel 45-degree strips (1979): mid-gap n
- Family 1: n = a^2 + a + 3 + floor((a-1)*sqrt2) unit squares fit in side a + 1 + 1/sqrt2,
  using a diagonal strip of 45-degree squares. Per Friedman, this is best known for all a except 3 and 6.
- Family 2: integers a, b with a-1 < b/sqrt2 < a+1 give 2a^2 + 2a + b^2 squares in side
  a + 1 + b/sqrt2 (a b x b block tilted 45 degrees in the centre). (unverified formula, from a secondary site)
- **Lead:** for k = ceil(sqrt n), the grid costs k. Göbel gives side about a+1.707 while holding about
  a^2 + 2.41a squares, so it beats the grid in roughly the lower part of each gap
  ((a+1)^2, (a+2)^2). That is a parametric family, idea "generalize one tilted structure".
  Our version must do more than evaluate the formula, for example a DP over strip widths
  and positions plus exact contact solving.
- Sources: [Friedman survey DS7](https://erich-friedman.github.io/papers/squares.pdf),
  [EJC DS7 page](https://www.combinatorics.org/ojs/index.php/eljc/article/view/DS7),
  [2000 survey version](https://www.combinatorics.org/files/Surveys/ds7/ds7v2-2000/ds7-2000.html)

### A2. "Add an L" extension (classical, in Friedman's survey)
- If n squares fit in side s, then n + 2*floor(s) + 1 fit in side s + 1 (wrap an L of unit squares).
  Friedman builds 82 from 65 and 50 from 37 this way.
- **Lead 1 (diagnostic, cheap):** check best_known for violations of
  L(n + 2*floor(L(n)) + 1) <= L(n) + 1 and of monotonicity L(n) <= L(n+1). Any violation marks a
  loose n. Applied to OUR OWN packings, it is a seed-nearby-n move.
- **Lead 2:** generalize to adding a strip of width w on two sides, for any w, not just 1.
  That ties into the rectangle-block DP idea.

### A3. Tilted stacks for large n (Erdős–Graham to Bui)
- Erdős–Graham 1975 waste O(x^(7/11)); Chung–Graham 2009 O(x^((3+sqrt2)/7) log x);
  Chung–Graham 2019 claimed O(x^(3/5)); Bui 2025 and McClenagan 2026 give complete
  O(x^0.6) constructions.
- Mechanism: fill most of the square axis-aligned against a corner. The leftover thin
  rectangle is packed with *stacks of nearly axis-aligned squares tilted by a small angle*.
  McClenagan alternates two procedures, so the inclination change of one is undone by the other.
- Bui 2026 ("only needs good squares"): asymptotically optimal waste needs only squares
  with tilt at most 1e-10. So for large n the gains are in *slightly tilted* columns, not 45-degree blocks.
- **Lead:** at x of about 30 the constants decide everything (x^0.6 ≈ 7.7 against sqrt(x) ≈ 5.5).
  A parametric "corner block + tilted-stack strip" family with exact LP/contact solving for
  n in 500..1000 is a direct test of whether these asymptotic ideas pay off at our scale.
  The large-n groups are where the brief suspects room is left.
- Sources: [Bui, O(x^0.6)](https://arxiv.org/abs/2508.04603),
  [McClenagan, Optimally packing a large square](https://arxiv.org/abs/2602.01484),
  [Bui, only needs good squares](https://arxiv.org/pdf/2504.09489),
  [Chung–Graham 2009](https://mathweb.ucsd.edu/~ronspubs/09_03_square_packing.pdf),
  [Chung–Graham efficient packings](https://mathweb.ucsd.edu/~ronspubs/pre_square_packing.pdf),
  [Note on Chung–Graham (DCG 2025)](https://link.springer.com/article/10.1007/s00454-025-00767-w),
  [A new result on packing unit squares into a large square](https://arxiv.org/abs/1603.02368)

### A4. Kearney–Shiu (2002): n = k^2 + 1
- s(k^2 + 1) <= k + 1/r once k >= n_r, with n_r <= 27r^3/2 + O(r^2) and n_2 <= 43.
- Our range only reaches k <= 31, so the theorem does not apply directly. The construction
  (compressing rows so one extra square fits, a 43 x 28 block of 1204 squares) is still a
  template for the k^2 + small n.
- Source: [Kearney & Shiu, EJC 9 R14](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v9i1r14)

## B. Search methods that differ from SA and random restarts

### B1. Shape continuation, "soft to rigid" (Nakajima, Oct 2026)
- Each piece starts as its inscribed disk and is *hardened* into a square while the container
  shrinks. Compared with rigid starts on the same schedule, hardening found Trump's and Schadt's
  square packings more often. Rigid starts got stuck at the trivial side 3 for n >= 12. The author
  calls it complementary, not better.
- **Lead:** a homotopy in shape space, possibly with a superellipse exponent p going from 2 to
  infinity. It is not SA or restarts. Need to check it is absent from the 3 references.
- Source: [arXiv 2610.14463](https://arxiv.org/abs/2610.14463)

### B2. Maximal inflation (Gensane & Ryckelynck, DCG 2005)
- s(n) is tied to the supremum of a "maximal inflation" function over admissible configurations;
  their program improved n = 11, 29, 37. (algorithm details unverified, no full text found)
- **Lead:** inflate the squares at a fixed container (Lubachevsky–Stillinger style) instead of
  shrinking the container.
- Source: [Springer](https://link.springer.com/article/10.1007/s00454-004-1129-z)

### B3. Phi-functions and separating lines: smooth NLP for rotated pieces
- Stoyan, Romanova and Pankratov write non-overlap of rotated objects as phi-function or
  quasi-phi-function constraints. Quasi-phi-functions add a separating line per pair as an
  auxiliary variable, which gives a smooth NLP. A related paper does the same for irregular
  strip packing with free rotations.
- **Lead:** the contact-graph idea. Solve the NLP "min L subject to a separating line for each
  near pair" with an interior-point or active-set solver. Then fix the active set, which is a
  contact graph, and solve the equality system with Newton at high precision. That turns
  float optima into exact contacts with a controlled margin, which is also what our
  CSV round-trip margin needs.
- Sources: [Quasi-phi-functions chapter](https://link.springer.com/chapter/10.1007/978-3-319-18899-7_13),
  [Irregular objects with continuous rotations](https://www.researchgate.net/publication/287390596_Cutting_and_packing_problems_for_irregular_objects_with_continuous_rotations_Mathematical_modelling_and_non-linear_optimization),
  [Separation lines, free rotations](https://arxiv.org/pdf/1707.07177),
  [Soft rotated rectangles (Mathematics 2025)](https://www.mdpi.com/2227-7390/13/3/493)

### B4. LLM program evolution: negative evidence
- AlphaEvolve's 2025 follow-up beat no record for unit squares in a *square* (only in a triangle,
  n = 11). LLM-evolution records exist for circles and hexagons.
- **Lead:** low prior for this family on our problem. Deprioritize.
- Sources: [Mathematical exploration and discovery at scale](https://arxiv.org/abs/2511.02864),
  [AlphaEvolve](https://arxiv.org/abs/2506.13131), [ImprovEvolve](https://arxiv.org/abs/2602.10233)

## C. Lower bounds: where gains are impossible (budget allocation)

- n = k^2: grid is optimal (score 0).
- n = k^2 - 1: s = k. Nagamochi 2005. Its Lemma 1 has a counterexample (Karakuş 2026), but
  Karakuş reproves s(k^2 - 1) = k independently.
- n = k^2 - 2: s = k claimed by Nagamochi. After the lemma gap it is supported by an
  unrefereed computer-checked atlas (unverified).
- n = k^2 - 3: s = k proven for k = 5, 6 (22, 33; Bentz 2016). Also s(13) = s(46) = ... see Bentz
  2010 (s(13) = 4, s(46) = 7), s(10) = 3 + 1/sqrt2 (Stromquist 2003), s(6) = s(7) = 3 (Kearney–Shiu).
- Roth–Vaughan 1978: waste >= c * sqrt(x * frac(x)) for non-integer x. So near-perfect-square n
  cannot be made arbitrarily efficient.
- **Lead:** for n in {k^2, k^2-1, (likely) k^2-2} best_known should equal k exactly. Spend zero
  compute there; any best_known below k signals an error. The k^2-3 .. k^2-r band is open
  for large k and is a candidate.
- Sources: [Nagamochi EJC 12 R37](https://www.combinatorics.org/ojs/index.php/eljc/article/view/v12i1r37),
  [Karakuş, counterexample to Nagamochi's lemma](https://arxiv.org/abs/2609.37410),
  [Bentz 22 and 33](https://arxiv.org/abs/1606.03746),
  [Bentz 13 and 46](https://www.researchgate.net/publication/220342575_Optimal_Packings_of_13_and_46_Unit_Squares_in_a_Square),
  [Roth–Vaughan (PSU record)](https://pure.psu.edu/en/publications/inefficiency-in-packing-squares-with-unit-squares/)

## D. Not useful here
- Online square-into-square packing (Fekete et al.): a different problem.
- Axis-parallel packings of 7 and 8 squares (arXiv 2610.22622, 2610.28504): a different variant (unverified).
- Covering a square by congruent squares (arXiv 2601.16535): covering, not packing.

---

## E. Full-text notes (read 2026-12-26)

Read in full: Kearney–Shiu, Soft-to-Rigid, Bui, McClenagan, Peralta et al. (separation
lines), the Friedman survey (HTML text). Read in part: the MDPI quasi-phi paper.
NOT accessible: Gensane–Ryckelynck 2005 (Springer 503; academia, semantic scholar and
researchgate 403) and Gensane's cubes paper (403). Leads B2 stay abstract-only.

### E1. Kearney–Shiu: the most implementable construction (EJC 9 R14, sections 4-6)
- **Strip construction (sec 5, fig 5).** Square of side n+δ = axis-aligned block of height
  n-m, plus a strip R of height m+δ. R = trapezium T + parallelogram P + trapezium T'.
  - T: vertical columns of heights m - j*t (j = 0..2t-2), which defines theta = atan(1/t).
  - P: K slanted columns, each of m+1 squares, at angle theta. Height condition:
    (m+1)cos(theta) + sin(theta) = m + δ. Each slanted column holds ONE more square than
    a vertical one, at a width cost of sec(theta) instead of 1.
  - Width condition: f = 4t + (K-1)sec(theta) + cos(theta) - (m+1)sin(theta) <= n + δ.
  - Closed form: m = 2t^2 - t, n = p(t-1), p(t) = 4t^3 + 4t^2 + 3t + 1,
    δ(t) = 1/sqrt(t^2+1) + t/(sqrt(t^2+1)(sqrt(t^2+1)+t)) + t/(sqrt(t^2+1)(sqrt(t^2+1)+t)^2) ≈ 3/(2t).
  - Waste O(n^(2/3)). The theorem gives δ_n < 3/(2n)^(1/3) + 3/(2n)^(2/3) for all n.
- **Sec 6 refinement (n = 43, δ = 1/2).** Columns of 16 squares in a strip of height 15.5:
  cos(theta) = y0/(16 + tan(theta)), theta ≈ 0.3205. The trapezia are packed row by row,
  reading off the slanted line x(y) (35 squares each). Total 43*28 + 36*16 + 2*35 = 1850 = 43^2 + 1.
  Optimizing further gives δ_43 <= 0.4888. Table 2 gives (n, m, K, T, T') for r = 2..7.
- **Sec 4 (45-degree, Pell).** A k x k block at 45 degrees inside four corridors of width
  δ = k/sqrt2 - t, with (2t+1)^2 + 1 = 2k^2. In our range: (t, k, n) = (3, 5, 8), i.e.
  n^2+1 = 65 at side 8.5355, which is Friedman's 65. Also s(n^2 + cn) < n + δ for infinitely many n
  when δ > 1/sqrt2 and c < 2δ - sqrt2.
- **What this gives us.** The theorem is stated for n^2 + 1, but the mechanism (a strip of
  slanted columns of length m+j over an axis-aligned block, with stepped trapezia at the ends)
  is a parametric family for ANY count in a gap. Free parameters: strip height m, extra per
  column j, K, how the trapezia are filled, and stacking several strips (top and right sides).
  Each instance reduces to a few scalar equations plus integer choices, so it can be
  enumerated exhaustively for every n <= 1000 at tiny cost. It is a direct test of the
  "large n has room" hypothesis.
  **Caveat:** this is a classical construction. Plain instances of it are probably in
  best_known already. Our novelty would have to lie in the generalization or the search over
  integer structure, and the reference reviews must be checked for "tilted column strip" methods.

### E2. Soft-to-Rigid (Nakajima 2026): corrections and specifics
- Correction: "rigid starts stuck at side 3 for n >= 12" is a cubes result. Squares were
  tested only for n = 2..30.
- Shape: P(gamma, tau) = gamma * [(1 - tau) P (+) tau * rho * D], a Minkowski-rounded square
  (spheropolygon, rho = 1/2). tau goes 1 -> 0 (disk to square). Support function
  h(u) = gamma[(1-tau) h_P(u) + tau rho].
- Energy: E = sum_pairs (2r - sd_ij)_+^2 + sum wall violations^2 + mu*L, where r = gamma tau rho
  and sd_ij is the signed core distance (SAT depth when overlapping).
- Optimizer: momentum GD with noise. v <- 0.85v - 0.04 grad E, L velocity
  vL <- 0.85 vL - 0.02(mu + dE/dL). Step caps 0.03*sqrt2*R and 0.03 rad. Noise
  0.015 nu (1-u) during compression, 0.004 nu (1-u) during the path, nu = 8.
- Schedule per run: compress 2500B steps at pressure 3mu, then the path 7500B, then settle
  1500B with mu decaying 10^(-4s); then legalise by scaling centres. Tightening: SLSQP on
  "poses + one separating line per near pair" (Peralta model). Exact rational certificate.
- Results (squares, 16 runs at 10x budget): harden ALONE reached the best known for
  n = 17, 19, 26, 29; harden 2/3 batches on Trump's 11 against 0/3 for rigid. n = 28 not
  reached by any method. About 0.5-1 s per run at n = 20-30 in single-core JS.
- Author's open directions: "re-softening existing packings as a move", larger n,
  predicting the best path. Re-softening is a natural cluster move for us
  (soften a region, re-harden).
- It mentions square records for n >= 88 from a "shrink-hopping search with exact
  certificates" (a GitHub repo, itsnaka/squish-certs). Not read.

### E3. Bui / McClenagan: not instantiable as written
- Both are purely asymptotic: no constants fixed, no numerical examples, key parameters
  (l, u, E0, rounding) left as O(1) choices. At x ≈ 30 the O(x^0.6) bound beats the trivial
  waste only if its hidden constant is below about 2.6 (x = 20) to 4.7 (x = 31.6).
- Usable mechanisms: rows tilted by theta re-stacked into vertical columns with stepped ends
  (Bui sec 3: row index i_j ≈ theta^2 j / (2 sigma1), step-down Gamma_j ≈ theta + theta^4/(4 sigma1));
  McClenagan's angle relay, where stack H at phi lowers the angle to psi = phi - theta and a
  second stack restores it: (1 - tan phi)cos(phi + theta) = 1 - sin(phi + theta),
  theta ≈ phi^2/2, stack length m ≈ 1/theta.
- **Verdict:** lower priority than E1. Worth trying only as a second-generation strip filler
  if E1-style strips show gains at large n.

### E4. Separation-line NLP (Peralta, Andretta, Oliveira 2017; MDPI 2025)
- Variables per piece (x, y, theta); per pair, a separating line with its own pose. Constraints:
  every vertex of i on one side, every vertex of j on the other: 8 smooth inequalities per
  pair of squares. Containment: 16 linear-in-vertex inequalities per square.
- Peralta writes the line as y = cx + d, which is SINGULAR for vertical lines, and our
  axis-aligned squares need vertical separators. Use the normal form
  cos(phi)x + sin(phi)y + gamma <= 0 (MDPI) instead.
- Scaling warning: Peralta constrains every pair with no neighbour lists, uses IPOPT with
  L-BFGS Hessian and bottom-left starts; 440 pieces reached the 1-hour limit. MDPI uses
  neighbour lists (centre distance <= 2(r_i + r_j + 2 eps)), IPOPT, 300 s for n <= 50, 3 starts,
  no escape moves.
- **Use for us:** local polish plus active-set extraction only, on windows or neighbour lists,
  never as a global search. Then solve the contact equations with high-precision Newton for
  certified margins.

## Source rules (user, 2026-12-26)
Web searches are allowed. Kaggle notebooks other than reference/nb1..nb3 must not be relied on.
We may read the layout catalogues (Friedman's Packing Center, the Atlas site) to recognize
classical constructions, as the honesty rule requires. We do not copy their layouts into
own/: results must come from our own code.
