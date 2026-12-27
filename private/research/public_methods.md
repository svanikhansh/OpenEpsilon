# Public methods, researched 2026-12-27 (mechanisms only; we re-implement, never copy code or packings)

Sources read as data: public/notebook_code (6 notebooks), public/datasets/rosswade (design prose), the 67 forum
threads (discussion_leads.md). The own-only notebook (private/notebook_own) uses NO public packings.

| # | Mechanism | Public source (credit) | Our implementation | Status on our own base |
|---|---|---|---|---|
| 1 | Tilted-strip L designs (Kearney-Shiu 2002) + relaxation | literature; most public notebooks | pack/strip, pack/guillo (guillotine DP over cuts i + j*d) | stage A: 30 sizes, -0.0129 |
| 2 | Delete one square from n+1, LP-compact, then hop | goodpjw2008 hopper notebook; R. Wade | own_pipeline B1 (contact-load ranked deletions + pack/compact.compact_rot) | stage B running |
| 3 | Border growth: n in a box one unit larger + L border of floor(L)+floor(L+1) upright squares | alessandrodaldossi "A few hints" (730 -> 785) | own_pipeline B2 | stage B running |
| 4 | Contact-force-guided hopper (perturb a loaded cluster, re-pack locally, LP-predict, compact) | R. Wade, CC BY 4.0 | pack/hopper.py (own; slow at n~800) | not yet in the own pipeline |
| 5 | Row/column or bar+row cut (n -> n - row - column) and transplant | lucifer19 (457 -> 414), R. Wade transplant | not yet (own version needed) | to do |
| 6 | Perturb + squeeze ("quench", fq engine) | Evan Daniel (fq), alessandrodaldossi | pack/resoft.py (re-softening squeeze) | weak on public; untested on own |
| 7 | Certified contact polish (LP/SLP to the contact limit) | sigmaborov | pack/tighten + pack/compact | gains <= 1e-3 on own packings |
| 8 | Target selection by "light" (empty area S^2 - n) and expected gain | lucifer19, bbarclay6 | gap_to_records.csv | used for ordering |
| 9 | Thick diagonal band, width/offset per n, then annealing relaxation | forum 755628 | pack/bandseed (exact MIS count) | +0.01..0.10 above public at 585-797 |

Lessons the public authors report (lucifer19 "what did not work"): cut-and-paste of parts usually ends exactly
one square short; holes are never large enough for one more square; jammed boxes do not compress by shaking.
Matches our A013/A015 findings.

Own base: 23.8329 at the start of this phase (public 22.0465, gap 1.79 spread evenly over n: 1-99 0.16,
100-299 0.58, 300-599 0.53, 600-1000 0.52). Many own sizes are still plain grids (180, 250, 420...).

## Round 2 (2026-12-27): public tool docstrings (goodpjw2008 tools/, GeiserX avenues/) read as data
| # | Mechanism | Source (credit) | Reported yield (on public-level layouts) | Plan for our base |
|---|---|---|---|---|
| 10 | Closure: N at side S also gives N-1, N-2.. at S, and N + 2*floor(S) + 1 at S + 1 | goodpjw2008 collect.py / border_cascade.py (credits cosmorin) | many sizes | = B1/B2 (done) |
| 11 | Family step down: remove the upright L border (row + column) -> n - (2*floor(L) - 1) at L - 1; "814 -> 757" | GeiserX family avenue | 30 n, 1.3e-3 | B3: own implementation |
| 12 | Exact upright refill around fixed tilted squares (largest independent set of uprights) at a smaller side | Evan Daniel fillfast (MIT), GeiserX angle avenue | used in many lanes | B4: our bimis/lband MIS on own packings |
| 13 | Rotated a x b block (any angle, or 45 deg "diamond") inside an upright grid, rows split around it; DP over row offsets | goodpjw2008 block_scan / diamond_scan2 (k^2+1 family) | k^2 + small n | design family for guillo |
| 14 | Fault-line gadget DP: two upright continents offset by f along the anti-diagonal, gadget chain adds D squares | Deotte's composition (goodpjw2008 fault_dp2) | k^2 + D | later |
| 15 | Basin hopping with quench, seeds n, n+1 minus 1, n+2 minus 2 | Evan Daniel fq hop; goodpjw2008 fq_hop/bh | public polish | resoft + compact_rot chains |
| 16 | Small packing set into the corner of a larger layout, corner kept free | GeiserX forensics | 2 n | later |
| 17 | Island GA on soft (penalty) packings | GeiserX methods_soft (public island GA) | 5 n | pack/soft already similar |
Dry for them too: hole inflation (max pocket 0.72-0.96), gadget slots at k<=3, band re-seeding, shake-and-compress.
