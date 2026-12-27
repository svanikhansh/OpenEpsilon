# Phase 2: understanding the problem (2026-12-26)

Data: `best_known.csv` (total 22.046478002). Code: `src/phase2_analysis.py`,
`src/phase2_available.py`. Per-n table: `research/phase2_per_n.csv`. Figures: `research/figs/`.
Notation: k = floor(sqrt n), r = n - k^2 (0..2k), delta = L - k, excess = L - sqrt(n),
waste = L^2 - n.

## 1. Plots
- `figs/score_and_excess.png`: score and L - sqrt(n) against n, with the grid. The score is a sawtooth.
  Tilted designs cut the first part of every gap; the grid takes the rest. **The excess L - sqrt(n) of
  tilted sizes stays near 0.5 for every k.**
- `figs/delta_vs_position.png`: delta against the position r/(2k+1) for all k. Points line up on
  **plateaus shared by many k**: 0.5355 (the Pell/Kearney–Shiu design for 65), 0.7071 = 1/sqrt2
  (Göbel's single 45-degree strip), about 0.86 and about 0.95. One design per plateau, reused across sizes
  by adding L strips.

## 2. Loose n
Four diagnostics:
1. **Internal consistency: none.** 0 violations of monotonicity and 0 of add-an-L
   (L(n + 2 floor(L(n)) + 1) <= L(n) + 1). No free wins from the public file's own logic.
2. **Inherited packings: 45 sizes.** delta(k, r) = delta(k-1, r) exactly means the size is no better
   than the smaller size plus an L strip. 30 of the 45 are k^2+1..3, notably **k^2+1 for k = 9..19**
   (delta 0.53553), k^2+2 for k = 17..24 and k^2+3 for k = 25..29. Designed sizes beat their inheritance by a
   median 0.0146 in delta (0.036 at k <= 10, 0.019 at k = 11-20, 0.013 at k = 21-31). Some inherited
   sizes are provably optimal (n = 10 = 5 + L, Stromquist), so inheritance is a flag, not proof.
3. **Neighbour residuals: 78 sizes** whose delta exceeds the median of sizes at the same position in
   nearby gaps (|dk| <= 3) by more than 0.005. Worst (k >= 8): 103, 86, 736, 232, 266, 151, 110, 450, 90,
   258, 579, 175 (residuals 0.013-0.022).
4. **Grid frontier.** In each gap the grid takes over at r*, with r*/(2k+1) rising from 0.43 (k = 3)
   to 0.62 (k = 30). Linear extrapolation of the tilted curve suggests almost nothing past r* (<= 0.001 for
   n >= 64): the frontier looks genuinely tight, as Nagamochi's k^2-1, k^2-2 results suggest.

## 3. Groups and estimated available score

| group | sizes | score now | est. available (n >= 64) | basis |
|---|---|---|---|---|
| perfect squares k^2 | 31 | 0 | 0 | optimal |
| just below a square, k^2-1..-3 | 89 | 1.788 | 0 | grid; k^2-1, k^2-2 proven (or nearly) optimal |
| grid, rest of upper gap | 317 | 5.203 | ~0.001 | frontier extrapolation |
| just above a square, k^2+1..3 | 87 | 3.859 | ~0.042 | inherited sizes at neighbours' median gain |
| tilted mid-gap | 476 | 11.196 | ~0.049 | neighbour residuals |
| **total, n >= 64** | | | **~0.09** | |

Below n = 64 the estimators give ~0.05, but that rests on 4-6 sizes (18, 20, 37, 38) with too few
neighbours to judge. Treat it as unreliable. For scale: the public-to-leaderboard gap is 0.026.

**These estimates only see local inconsistency.** They cannot see looseness shared by a whole family,
and that is where section 4 points.

## 4. Hypothesis: "small n is heavily optimized, large n has more room"
Evidence for and against, without assuming it:

- **Small n is worked hard but still moving.** Of the 36 tilted entries for n <= 100 in Friedman's 2009
  table, **18 have been beaten since then** (by up to 0.041 in side: n = 55, 50, 70, 68, 41, 83), none got
  worse, and n = 90 went from the grid to a tilted design. So "heavily optimized" yes, "finished" no. The
  per-size score is high (mean 0.063) but much of it is provably or nearly optimal.
- **Local looseness is larger at small and mid n.** The neighbour-based estimate falls with n:
  0.059 (n 64-300), 0.022 (301-600), 0.011 (601-1000).
- **Large n has by far the largest leverage, and theory says the current designs are not efficient
  there.** For tilted sizes, waste/L is 1.01 at k = 5 and still 0.91 at k = 31: current designs waste
  about one unit of area per unit of side (linear waste). The median excess falls only as k^-0.09. The
  literature gives constructions with sub-linear waste (Erdős–Graham O(L^(7/11)), Kearney–Shiu O(L^(2/3)),
  Bui and McClenagan O(L^0.6)), under which the excess would fall roughly as k^-0.33. Their constants are
  unknown at L <= 32, and the Kearney–Shiu bound itself (delta < 0.95 at k = 31) is far worse than the public
  0.50. A uniform excess cut of only 0.01 on the 463 tilted sizes with k >= 15 would save **0.197**
  (0.02: 0.39). Minimum excess per k already falls faster (0.47 at k = 8 to 0.37 at k = 31), led by the k^2+1..3
  designs.

**Verdict:** partly true. Small n has been optimized for decades but still yields; it is the wrong place
for brute force and the right place for clever, one-off designs. Large n shows little local looseness,
yet it has the most to gain if a better *family* exists. No family with sub-linear waste is in
the public file. That is the largest single bet, and the riskiest.

## 5. What this implies for Phase 3
1. **k^2+1..3 families:** dedicated designs for k = 9..31, replacing the inherited 0.5355 plateau.
   Concrete, bounded, about 0.04 available.
2. **Families with sub-linear waste at large n:** strips of tilted columns or bands
   (Kearney–Shiu style) enumerated over their integer structure. High risk, very high leverage.
3. **Mid-gap residual sizes:** 78 locally loose sizes, about 0.05, attacked by structural moves
   (re-banding, layer insertion/removal from OUR packings), not polishing.
4. **Skip:** k^2-1..-3, perfect squares, the grid frontier.
