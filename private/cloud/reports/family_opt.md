# w2-family_opt: parametric family optimizer (own mechanism), n 300-1000

Session 2026-12-28 03:35-06:25 UTC, branch `claude/w2-family_opt`. Module `private/src/mech/family_opt.py`,
tests `private/src/mech/tests_family_opt.py` (4 tests, about 8 s).

## What I studied
- Our own building blocks: `pack/bimis.py` (exact bipartite MIS count, which I reuse), `pack/bandseed.py` (one 45-degree
  band with an unsheared lattice, random hill climbing), `pack/strip.py` / `pack/lband.py` (Kearney-Shiu strips),
  `pack/compact.py` (`compact_rot`), `mech/integrate.py`, `cloud/overnight.py`.
- `record_stats.csv` (statistics only): at large n the records tilt 30-45 % of the squares, in one or two angle
  families (for example 602, 652, 704 and 759 all use about 16 deg plus 18.5 deg), placed near an edge and near one
  diagonal. I used it for the starting angles and the band directions per n, and the record side as the lower end
  of the side search.
- No public code or coordinates were used. The only outside idea is the "thick diagonal band, width/offset per n"
  (forum thread 755628, already summarized in `private/research/public_methods.md` item 9), plus Kearney & Shiu (2002)
  and Hansen's CMA-ES tutorial for the optimizer.

## What I built
A layout is a short parameter vector, its count at side S is exact, and CMA-ES optimizes the parameters directly.
- **Tilted family**: one lattice at angle t with offsets (a, b). Columns are either sheared (s * i), or each one is
  aligned to the box (mode 1) or to the box and band 0 (mode 2): of a column's feasible interval, the leftover slack
  is split z : (1 - z), with z = z0 + z1 * i / K. Cells are kept where their centre lies in one of K = 1 or 2 bands.
  Each band has any direction phi (edge-parallel, diagonal, anti-diagonal or in between), a centre c and a width w.
- **Two-lattice variant (G = 2)**: two lattices with their own angles (seeded from the record's top two angle
  families), one per band, kept apart by a separator line (each lattice wholly on its own side).
- **Uprights**: the band centre lines cut the box into up to 2^K regions (sign vectors). A cell is kept only if it lies
  wholly inside one region, so uprights from different regions never overlap. Each region has either its own grid
  offset (umode 0), or rows (umode 1) or columns (umode 2) slid toward the band line by a fraction z_r.
- **Exact count**: tilted cells never overlap each other and uprights never overlap each other, so the best subset is
  an exact bipartite MIS (Konig, Hopcroft-Karp). That is `pack.bimis.mis` for one lattice and `mis_multi` for two.
  It takes 0.2-0.5 ms per evaluation at n = 600.
- **Optimizer**: an own CMA-ES (rank-1 + rank-mu, random tie-break on plateaus, 3 restarts around the best). The
  search starts at S = own L + 0.003 (compact_rot recovers about 0.003) and halves the distance to the record side
  after every success. The best two layouts are trimmed to n and finished with `compact_rot`.
- **Starting angles**: the record's top angle families, plus the Kearney-Shiu angles at side S
  (c cos t + sin t = S for c = ceil S and ceil S + 1).

How it differs from what we had: bandseed is one fixed 45-degree band, has no shear, no column alignment and no
per-region offsets, and uses random hill climbing. Here direction, shear, column alignment, the number of bands,
two lattices and the upright alignment are continuous parameters, optimized jointly over an exact count.

## Calibration (before the runs)
The maximum count C(S) the family reaches at side S, against our own side for that count
(4 cores, 6-12 s per point):

| shell | S | family C(S) | our own L for that count |
|---|---|---|---|
| k = 18 | 17.94 | 302 | 17.9157 |
| k = 20 | 19.94 | 376 | 19.8995 |
| k = 22 | 21.97 | 457 | 21.8995 |
| k = 24 | 23.97 | 548 | 23.9163 |
| k = 25 | 24.95 | 596 (4 x 100 s and 4 x 60 s runs: still 596) | 24.9163 |
| k = 30 | 29.97 | 865 | 29.8961 |
| k = 32 | 31.97 | 988 | 31.8961 |

- **The family is 0.03-0.08 behind our own sides across n 300-1000.** More budget does not help: all restarts
  converge to the same count. At k = 25 the optimum is a full-box Kearney-Shiu tilt (t about 7.3 deg) with the two lean
  triangles filled by uprights. The two-lattice variant reaches the same 596.
- `compact_rot` on a family layout recovers only about 0.0035 (n = 594 from S = 24.950: 24.9465 after 68 s).
- Lesson: lattice-plus-grid families with exact MIS saturate below our fault/compose DP packings. The record
  structures (two close angles that vary by 0.5-1 deg inside each family) look like relaxed layouts, not lattices.

## Runs (overnight.py --mech family_opt --ns 300-1000)
Eight chunks ran to completion between 04:07 and 05:00 UTC: 68 jobs on the 68 sizes with the largest weighted gap
in 300-1000, 120-240 s per job. All candidates were checked by integrate.accept (finalize, then the official check
in both read modes).

| n | our side before | best candidate (saved) | best published | verified | saved |
|---|---|---|---|---|---|
| 302 | 17.915740073 | 17.914213569 (= 16.5 + sqrt 2) | 17.870014 | yes (both modes) | yes, score -8.8e-5 |
| 372 | 19.828427131 | 19.828427125 (= 17 + 2 sqrt 2, margin only) | 19.789 | yes | yes, gain about 1e-9 |
| 66 other sizes | | none at S <= own + 0.003 | | | no |

Chunk lines: chunk 1 (12 jobs) and chunks 3-8 gain 0; chunk 2 gain 0.000088 (n = 302). Own total 22.90009 -> 22.90000.

**Runner problem (unresolved):** after chunk 8, the next 7 chunks (05:00-06:03) each hit the 590 s shell timeout
without printing. A killed chunk does not save `state_family_opt.json`, so every retry ran the same 8 jobs
(506, 342, 642, 552, 757, 702, 459, 703). Run by hand, one at a time, all 8 finish in 42-49 s at secs = 60, and
n = 342 finishes in 175 s at secs = 240, so I could not reproduce the hang. Suspects: a compact_rot overrun inside the
pool (seen before: 28 s for a 1 s limit), or a pool worker stuck at its seed. Fix before reuse: a hard per-job
wall-clock limit in `run` (skip compact_rot when less than 60 s is left), and save the state pointer before
the pool starts.

## Runtime per call
- One `run(n, secs)`: search 0.7 * secs, then `compact_rot` on at most 2 layouts. Most calls find no layout at
  S <= own + 0.003 and return nothing, so they finish at about 0.7 * secs.
- Count evaluation: 0.2-0.5 ms (n about 600). One CMA-ES run (1500-2000 evaluations, 3 restarts): about 1-3 s.

## Limitations
- The family has no relaxed or curved structure, so it saturates at about bandseed level plus 1-2 squares.
- Plateau objective: integer counts give CMA-ES no gradient. A smooth secondary term (for example the total
  conflict depth or the free area next to the band) would help it move between plateaus.
- The only wins come where a classical 45-degree construction beats our current packing (n = 302: 16.5 + sqrt 2).
  That is a classical construction found by our own code, not a new one.

## Next two ideas
1. **Family as a skeleton for relaxation**: generate the family layout at S about own + 0.05 with count >= n, then
   run our soft-penalty squeeze (pack/soft, resoft) or the hopper on it rather than compact_rot. The records look like
   relaxed lattices, so the family's value is as a structurally right start (the record angle families and band
   positions), not as a final layout.
2. **Smooth surrogate objective**: maximize count + lambda * (normalized slack of the conflict graph, for example
   the number of unmatched-but-near cells), and optimize the side directly with a differentiable soft count, to get
   past the plateaus that stop CMA-ES at the same count from every start.
