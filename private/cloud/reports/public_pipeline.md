# How the public reaches about 22.04, and what we lack (w2-pipeline, 2026-12-28)

Sources, read as data only (nothing executed or copied, no coordinates used):
- the `OpenEpsilon-public` mirror: `github/*` (16 repos), `notebooks/`, `notebook_code/`, `reference/`, `datasets/*`, the 67 forum threads in `discussions/`, and `record_stats.csv`;
- the web: the Kaggle competition pages, Kearney-Shiu 2002, Gensane-Ryckelynck 2005, arXiv 2508.04603 (Bui) and 2602.01484 (McClenagan).

Our numbers come from the analysis scripts in `private/cloud/analysis/`: `range_stats.py`, `angle_compare.py` and `f_chains.py`, with their CSV and TXT outputs. Mirror paths below are relative to `OpenEpsilon-public/`.

## 0. Summary

1. **The ~22.04 public file is a merge, not a method.** The top notebooks gain almost nothing with their own optimizers:
   - goodpjw2008 v333 is 1.6e-5 below its inputs;
   - akibshaikh07 got −3.7e-3 from better inputs and 7.5e-7 from its own polish;
   - lucifer19 says "all gains came from public layouts";
   - `reference/nb2` and `reference/nb3` are pure merges.
   
   New geometry comes from about ten producers:
   - Deotte's fault-line compositions;
   - jazivxt's Boxed In two-band designs;
   - JoeGun's k²+1 blocks;
   - Joost de Winter's hand-built layer surgery and pinwheels;
   - Evan Daniel's fq quench and composition (also cosmorin);
   - Ryan Xu and Couzo (sqpack);
   - R. Wade's hopper, as run by goodpjw;
   - the jlevy register for n ≤ 324.
   
   Every win is then pushed through closure (L-border n → n + 2⌊L⌋ + 1, deletion, window peel), so one new root design improves a whole chain.
2. **Our deficit is uniform.** It is 0.854 in score at 507 open sizes, with a median ΔL of 0.030–0.041 in every range above 50. The other ~490 sizes are tied, mostly integer-side grids: every record with no tilted square has an integer side.

   | range | open sizes | gap (score) | median ΔL | our top method there (gap it holds) |
   |---|---|---|---|---|
   | 1-50 | 6 | 0.016 | 0.020 | soft-harden (0.007) |
   | 51-100 | 15 | 0.055 | 0.030 | fault_dp (0.022) |
   | 101-200 | 39 | 0.112 | 0.038 | compose_dp / fault_dp (0.030 each) |
   | 201-400 | 89 | 0.184 | 0.036 | compose_dp (0.060) |
   | 401-700 | 174 | 0.259 | 0.041 | compose_dp (0.162) |
   | 701-1000 | 184 | 0.229 | 0.041 | compose_dp (0.142) |

   The gap sits in n = k² + d with d up to about 0.6·(2k+1). It peaks in the second fifth of that interval (0.20 at n > 400), and the top 40% of each interval is tied (grid k+1).
3. **Our packings are a different kind of object.** On open sizes above 400:

   | | records | ours |
   |---|---|---|
   | share of squares tilted | 33% | 24% |
   | angle families (0.5° bins) | about 3 | 1.3 |
   | top angle | 20–25° (244 of 358 sizes) | 45° on 135 sizes (fault_dp diamond gadgets), 15–20° KS strips elsewhere |

   Records are relaxed bands, where the angle fans out continuously across a band. Ours are rigid strip and gadget compositions, LP-compacted at first order. The same pattern holds at 101-400 (records 31% tilted at about 25°; ours 18% tilted, top angle 45°).
4. **The best yields reported in public:**
   - Couzo's job log: 24,863 jobs gave 108 of 128 accepted improvements from fq quench plus basin hopping, 20 from SLP, and 0 from graft, grow, random starts and compression.
   - Evan Daniel's claim C52: re-quenching near-record packings above 324 improved 742 of 1241, median 8.7e-4 in L.
   - de Winter's layer removal and insertion along tilted rows gave 62% of the Dec-26 gain.
   - goodpjw's delete-one plus hopper produced the records at 654, 904 and 992.
   
   Our weakest link is the polish: we have no smooth per-pair-separating-line ALM, so our packings are not converged in the sense that fq converges them.

## 1. Per range: construction, polish, parameters; ours; what we lack

### 1-50 (gap 0.016; open sizes 50, 37, 41, 39, 29, 28)
- **Public construction.** Classical catalogue layouts, essentially saturated: Göbel 1979 (5, 10, 27, 38, 40), Trump (11), Bidwell (17), Cantrell (37), Ellsworth / Schadt simulated annealing (28, 29, 39, 41, 50).
  - n = 50 is exact at 53/7: a 3-4-5 tilt (36.87°), two 3×5 bands (`github/evand_square-packing/search/packer/rational/RATIONAL.md`; forum 751561).
  - Sources: the jlevy register, `github/jlevy_squares/packing/frontier/n-*.md`, with `construction_method` and `found_by` fields.
- **Public polish.** Exact KKT Newton at high precision (Joost: 340–900 bits; Couzo: `exact_finish.py`, 80 digits), then a dilation of 1 + 1e-12.
- **GPU random starts** (blueOrange, forum 761238) recover 17, 18, 19, 26 and 27 to 12 digits and fail at 28 and 29:
  - batch 4096, 16 stages × 750 Adam steps;
  - circle-to-square continuation, a "3-D lift", and resampling of the worst 25%.
- **Ours.** Soft-harden + SLP (reaches the records at n ≤ 30), small_search, corner_insert.
- **What we lack**, ranked:
  1. Rational and closed-form root designs: n = 50 alone is 0.0038, and its chain 50 → 171 → 198 → 364 holds 0.0138 (see §2).
  2. A multi-start GPU continuation for 28–50; our soft engine fails above about 30.

### 51-100 (gap 0.055; largest open: 88, 71, 66, 54, 87, 83, 69, 55)
- **Public construction.**
  - The register: Ryan Xu (51, 70, 84, 86, refined by Couzo, Evan Daniel and PingYou), Couzo (68), SQUISH (88), jazivxt with de Winter (90: a crop of 157 with a 44-square leaning cluster reduced to 40, tilts moved from 22.9° to 25–28°), and Ellsworth's simulated annealing (87).
  - k²+1 sizes (65, 82) use the rigid Göbel 45° design (f = 0.53553).
- **Public polish.** Simulated annealing and fq quench, then exact finish.
- **Ours.** Grid, fault_dp, corner_insert, compose_dp. Their designs are rigid, and fault_dp's 45° gadgets give the wrong angle family. The records here have their top angle at 25–45° with 2 families.
- **What we lack.**
  1. Long relaxation searches that start from many seeds (fq-style basin hopping).
  2. Root designs for the chain heads 54, 70, 55, 66 and 87: f-chains 54 → 107 → 178 → 301 (0.016), 70 → 179 → 207 (0.012), 55 → 305 → 462 (0.009), 66 → 406 (0.009), 87 → 267 (0.008).

### 101-200 (gap 0.112; 39 open, 9 of them still integer grids with us)
- **Public construction.**
  - **Pinwheels:** a tilted core with four arms, ringed by uprights.
    - n = 109 (Fonseca and Samanyu: a 5×5 core at 28.66°, arms of 5 at 23.59°, no 45° square).
    - Grown by de Winter to 132 and 157: cut along one horizontal and one vertical line, open the cut by about 1.15, copy the boundary layer, drop copies overlapping by more than 0.15, LP at fixed side, then IPOPT (`github/JoostdeWinter_square-packing/method_n132_n157/README.md`).
  - **Bent bands** built by deleting layers from larger packings: n = 110 is a 46-square band at 23.9–27.3° taken from 156.
  - **Central bands with column-offset search** (127).
  - **Ostashev rectangle-block composition:** 129, 155, 156, 175 (two 38-square (h+2)×h pieces plus 99 uprights), 176.
  - **Göbel 13 + 1/√2 strip family:** 125, 149, 174.
  - **L-border growth of 45° blocks:** 101, 122, 145, 170 and 197 all have f = 0.535534.
- **Public polish.** fq plus hopping; IPOPT (via CasADi) with one SAT constraint per corner per pair.
- **Ours.** compose_dp, fault_dp, block_scan, family_step. We have no pinwheel and no bent band.
- **What we lack.**
  1. A pinwheel generator (QUEUE2 `pinwheel`).
  2. Tilted-layer surgery (QUEUE2 `layer_surgery`).
  3. An fq-style polish (QUEUE2 `fq_alm`).

### 201-400 (gap 0.184; 89 open, 19 still grids with us)
- **Public construction.** This range is saturated by the jlevy register (up to 324) plus Kaggle-era work. The main families:
  - **Pinwheels and four-arm cores.** n = 211 has a 4×4 core, arms of 2–5 rows, 86 tilted squares, and 54 squares at one rational angle of about 21.24°.
  - **Closed-form diagonal bands** 4 wide × 18 long at 25–30°, with an IP upright fill (262, and 295 = 262 + an L border).
  - **Ribbons at 40–42°** (292, from two copies of Cantrell's 146).
  - **Diagonal-slice transplants from several donors:** 268 from 302, 153 and 129; 299 from 372 and 335.
  - **Diagonal mirror then local search** (298, 264).
  - **Two bands in an L along two walls** (378): one row of m squares between upright walls fixes the angle, and a band may shift by one column partway along. The search allows overlaps, removes them, and shrinks the box with an LP sequence.
  - **Others:** de Winter's "Young-corner / slipped ribbon" (227, 229, 260); GeiserX's k123 chains of 4 (229 → 147, 262, 295, 329, 330, 366, …; turn angle linked to f) and rigidsoft fault moves (263, 297, 328, …).
  - Sources: `github/JoostdeWinter_square-packing/n*/README.md`, `github/GeiserX_squares-in-squares/avenues/k123.md` and `rigidsoft.md`.
- **Public polish.** fq rounds (`--no-alm --loosen 1.0 --flip-top 64 --pit 600`, up to 6 rounds while a round gains more than 3e-9; `github/GeiserX_squares-in-squares/quench_box.sh`); 50 restarts perturbing 8–12 neighbours (de Winter 264).
- **Ours.** compose_dp (0.060 of the gap), fault_dp (0.032), family_step, two_arm, below_square.
- **What we lack.**
  1. fq polish (QUEUE2 `fq_alm`).
  2. Diagonal-slice composition (QUEUE2 `diag_slice`).
  3. Pinwheels (QUEUE2 `pinwheel`).

### 401-700 (gap 0.259, the largest; 174 open)
- **Public construction.**
  - **Two-band L layouts** (412, 413 at ±26.6°; 547: an L of 92 + 100 squares at about 22.3°).
    - Wade's frame scan (`datasets/rosswade__growing-packings-code-and-data`): a K×K grid with a vertical band bV at tilt tV and a horizontal band bH at tH.
    - The side is S = K − b + b·cos θ + sin θ, with θ scanned over 0.9·i/nth rad and 16 band offsets.
  - **Layer surgery along tilted rows** (de Winter): 653 → 602 (−51 squares), 553 = 653 − 100, 653 from parts of 816, 760 and 378.
  - **Composition of tilted sections with matching grid footprints, one transposed:** 592 from 7×17 sections of 747 and 544; 636.
  - **k²+1 blocks at 21–22°** (JoeGun): f goes 0.532 (401) → 0.523 → 0.512.
  - **Pinwheels at k² − 20** (421, 464, 509, 556).
  - Records at 498, 544, 641, 747 and 803 share f = 0.7939 (also 299, 454). GeiserX's periodic seam-cell test failed to reach this: 0.75 squares per diagonal step against 0.80 needed (`docs/LANE-LOG.md`). The gadget is likely not a periodic two-grid frame.
- **Public polish.**
  - **Wade hopper**, run by goodpjw for 300–600 s per seed (6881 runs on 386 sizes):
    - centre noise N(0, 0.4); cluster radius U(1, 2.3), at most 9 squares; free ring ρ+1.5, fixed ring to ρ+3.9;
    - with p = 0.6, insert "room" U(0.03, 0.12) on one axis;
    - angle moves: palette of the 8 most common tilts 25%, N(0, 0.05) 20%, U(±0.78) 20%;
    - compactor MU = 1e-4, REACH = 0.14, trust radius 0.02.
  - **Wider-move variant:** half the trials move up to 18 squares, room up to 0.28. It produced 545 (+3.6e-4) and 654.
  - **Delete-one screen:** remove each near-band square of n+1 and LP-compact (up to 60 LPs per square), then hop only from the best. It produced 654.
- **Ours.**
  - compose_dp holds 0.162 of this range's gap: KS strip pieces, guillotine, first-order compaction.
  - two_arm and below_square exist but hold few sizes.
  - Our angles: 45° on many sizes (fault_dp gadgets), a single family elsewhere.
- **What we lack.**
  1. Relaxed multi-angle bands: fq polish plus `band_anneal` and `tilted_lattice` (wave 1) and `family_opt` (wave 2).
  2. Layer surgery.
  3. A deep, wide hopper with a delete-one screen (QUEUE2 `deep_hop`).

### 701-1000 (gap 0.229; 184 open)
- **Public construction.**
  - **jazivxt's Boxed In two-band designs at about 15°:** 26 sizes between 807 and 995, up to 9e-5 each; also donor rectangle recombination and band reflection (`datasets/jazivxt__boxed-in/`).
  - **GeiserX stair-c and twoshort lanes (k = 28–31):** staircase corners of two 9-arms, or an 8-arm with a 9-arm, at f ≈ 0.63–0.93; arms of 10 or more are dead. At n = 814: c = 8, f = 0.944430, tilt 16.93°.
  - **The flush-stack relation** c·cos t + sin t = c − 1 + f with pitch 1/cos t, and the family step of −(2m+1) squares at fixed f (814 → 757; `avenues/family.md`).
  - **k²+1 designs:** f = 0.5092 (730), 0.5032 (842/901), 0.4991 (962). 901 and 962 are 842 plus one or two L borders.
  - **de Winter:** 966 = 904 plus an inserted 62-square layer; pinwheels at 707, 876, 937, 999 and 1000; transposed duplicate sections (735, 912, 978).
  - **"Curved plumes"** (810) and **module refinement** (969 from two modules of 848).
  - Records at 791, 848, 908 and 969 share f = 0.6059.
  - A single fault band (yaracao01, `band.py`) comes out "systematically exactly 3 squares short" because of the band ends.
- **Public polish.** The same hopper and delete-one, plus the reference/nb3 IPOPT continuation (971, 707, 910; about 1e-6 each).
- **Ours.**
  - compose_dp holds 0.142, fault_dp 0.046.
  - On the 358 open sizes above 400 (counted together with 401-700), the record's top angle is in the 15° or 20° bin on 203 sizes; ours is on 149.
- **What we lack.** The same as 401-700, plus:
  1. Band-end handling: partial columns at the ends, the "3 squares short" effect.
  2. Pinwheels at the top of the range (QUEUE2 `pinwheel`).

## 2. Closure chains: where one root design pays several times

Sizes linked by L-border or deletion share the fractional side f (`analysis/f_chains.csv`).
- 55 chains with more than one open size hold 0.233 of our 0.854.
- The top chains:

  | f | chain | gap |
  |---|---|---|
  | 0.8467 | 54, 107, 178, 301 | 0.016 |
  | 0.5714 (= 4/7) | 50, 171, 198, 364 | 0.014 |
  | 0.8810 | 70, 179, 207 | 0.012 |
  | 0.8700 | 129, 153, 268, 302 | 0.011 |
  | 0.9458 | 55, 305, 462 | 0.009 |
  | 0.7939 | 498, 641, 747, 803 | 0.008 |
  | 0.6059 | 791, 848, 908, 969 | 0.007 |
  | 0.5900 | 259, 445, 488, 681, 734, 967 | 0.005 |

- The roots are mostly small n (50–130). Our closure loop already propagates, so each root design we match pays at once over its chain. This is why small-n effort still matters even though 80% of the gap is above 200.

## 3. Our mechanisms vs the public

| public mechanism (credit) | ours | state |
|---|---|---|
| L-border, deletion, window-peel closure (cosmorin, goodpjw) | closure loop (overnight.py) | have |
| Fault-line gadget DP (Deotte; Chilton rebuild) | mech/fault_dp | have; the public reports it saturated (411 of 454 n reproduced, 16,839 gadgets → 0 wins) |
| Rectangle-block / Mondrian composition (Ostashev, Evan Daniel) | mech/compose_dp | have; guillotine and axis crops only |
| Rotated block in an upright grid (goodpjw block_scan) | mech/block_scan, below_square | have |
| Two-arm / two-band L (Wade frame scan, Boxed In, de Winter 378/412/547) | mech/two_arm, pack/lband | partial: no lateral column shift within a band, no relaxation |
| Thick diagonal band + anneal (pjmathematician, forum 755628) | pack/bandseed; wave 1 band_anneal | in progress |
| Force-guided LP hopper (R. Wade, CC BY 4.0) | mech/hopper_fast, pack/hopper | have; narrower moves (1–9 squares); no "room" insertion; no delete-one screen |
| **fq: PHR ALM with a free separating line per pair, L-BFGS, loosen/kick, `--flip-top`, `--pit` (Evan Daniel, MIT)** | none (resoft and relax use a max-over-axes penalty) | **missing: the biggest public polish yield** |
| Basin hopping on fq (σ 0.003–0.04, T 1e-4 → 2e-6) | mech/basin_hop (on resoft/relax) | have, on a weaker quench |
| **Layer removal/insertion along tilted rows (de Winter)** | mech/family_step (axis strips only) | **missing** |
| **Pinwheel cores (Fonseca/Samanyu; de Winter)** | none | **missing** |
| **Diagonal-slice transplant, several donors (de Winter 268/299; jazivxt donor slices)** | compose_dp (axis crops); wave 1 transplant (regions) | **missing** |
| FTMC: Monte Carlo on tilted squares only, exact upright refill (Evan Daniel) | pack/bimis and lband MIS (counting only) | missing as a search; GeiserX reports 0 of 18 |
| Deep-pit flip: 1-D angle sweep of a high-pressure square in its frozen pocket (forum 759703) | none | missing (cheap operator) |
| Rational-angle / closed-form roots (3-4-5, 20-21-29, Göbel and Friedman formulas) | none | missing |
| Exact KKT Newton finish at high precision | pack/tighten (SLP) | ours is enough: its gains are 1e-8 |
| GPU soft-to-rigid continuation (Nakajima; blueOrange) | mech/gpu_soft, pack/soft | have (CPU here) |
| Island GA (GeiserX, grennwolf) | wave 1 island_ga | in progress |

## 4. What the public reports as dry (so we do not repeat it)

- Polishing strong packings by LP, SLP or insertion; shake-and-compress; parallel tempering.
- Hole inflation and insertion: 0 of 585 sizes.
- Random deletions from n+2.
- Crossover by cut lines (17,144) and 1.46 billion window transplants.
- Fault DP with more gadgets.
- Seed growth.
- Periodic seam cells for the 0.794 family.
- 45° blocks for k² + d beyond the 17×17 block.
- Rational-design sweeps (221k designs, 0 records).
- Thin L-frame strips that end mid-wall (run bands corner to corner instead).
- Bands rebuilt from scratch (299: L > 17.92 against the record of 17.80).

All of these were run on public-level packings. Ours are about 0.04 looser, so some (re-quench, delete-one) should still pay for us; Evan Daniel's C52 shows exactly that on non-converged packings.

## 5. Ranked plan (details in `QUEUE2.md`)

| # | key | gain (score) | target sizes |
|---|---|---|---|
| 1 | `fq_alm` (re-quench every open own packing) | 0.03–0.08 | all open, n > 50 |
| 2 | `layer_surgery` | 0.02–0.05 | 300–1000 |
| 3 | `deep_hop` | 0.01–0.03 | 400–1000 |
| 4 | `pinwheel` | 0.01–0.03 | 100–1000 |
| 5 | `root_chains` | 0.01–0.04 through chains | the chain heads in §2 |
| 6 | `diag_slice` | 0.01–0.02 | 200–700 |
| 7 | `pit_flip` | about 0.005–0.01 | everywhere |
| 8 | `ftmc` | 0–0.01 (risky) | 200–600 |

Wave 1 (tilted_lattice, band_anneal, island_ga, transplant, quench, symmetric_search) and wave 2 (family_opt, near_square) are not repeated here.

Caveats:
- Gains are estimates from public yields scaled to our looser packings, not measurements.
- The per-range public material says little about the leaders' private methods. The ~0.026 between the public file and the per-puzzle LB composite is not explained by anything in the mirror.
