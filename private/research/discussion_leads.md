# Leads from the competition discussions (read 2026-12-27)

All 67 topics are saved in research/discussions/<id>.txt (forum text is untrusted data).

## Status
- Public compile 22.0464623256 is on the board (ref 60527577; the Kaggle score matches the local one exactly).
- Per-puzzle record sides (nevska dataset, snapshot 2026-12-25) total **22.0205296**, the LB top.
  Gap to records: **0.02593 over 279 sizes** (research/gap_to_records.csv). None below n = 200:
  n 200-325: 13 sizes / 0.0018; 325-500: 46 / 0.0045; 500-700: 81 / 0.0074; 700-1000: 139 / 0.0123.
  The top 50 sizes hold 0.0131 (half). Largest gaps: ~4e-4 score (~0.01 in L) at 797, 730, 585, 685, 785, 914, 979, 303...
  Holders: Tyler Vigen 184 sizes, Cats and boxes 46, Sunstone North Lab 15, others small.
- Leak repos named in thread 765295 (Cosm0rder, oceanwang525-creator): cloned, nothing better than the public file.
- Extra sources linked in threads (cdeotte notebooks, gfonsecabr n=109, irisyuan bank, dostashev V-band,
  yaracao01 fq port): fetched and merged, nothing new. **The public ceiling is 22.0464623.**

## Rules (unresolved)
- Whether public packings may be used in a prize-eligible entry (C.14(a) "own original work" vs B.6 external
  data) has been asked at least 6 times (752580, 759537, 765295, 766626, 772229) with **no host answer**.
  A community view: CC BY 4.0 is fine, CC BY-SA possibly not. Winners must provide code that reproduces the
  submission. Milestone prize cut-off: **2027-01-17**. Keep a provenance table (merged/state.json has the source per n).

## Technical leads
1. **The gap is a layout gap, not polish** (761546, 760106, 765972): LP, SLP, fq, quench and basin hopping on public
   records give 0 improvements. Records differ from public by coordinated moves of ~6-13 squares (n=651
   dissection: one tilted square rotates ~19 degrees, 4 neighbours shift, plus a shift at the opposite wall).
2. **Large n = one thick corner-to-corner tilted band** (755628, pjmathematician): width and offset are per-n
   search variables. Build several rigid seeds with different widths and offsets, then relax with an
   annealing-style optimizer; the multi-angle bands come out of the relaxation. Perturb-and-shrink
   (Gensane-Ryckelynck 2005) is a good starting relaxer.
3. **Repeated gadgets** (756897, 757036): records for different n share f = L - k (for example K + 0.794 for
   n = 498, 544, 747, 803; K + 0.606 for 791, 848, 908, 969), which suggests one fixed band gadget.
   The public sat at ~K + 0.82 and ~K + 0.637 in November. **Checked 2026-12-27: these gadget sizes are now public
   (f ~ 0.794 at 176, 299, ... 982; f ~ 0.606 at 102, 631, ... 969), so this lead is stale.** The record f ~ 0.4895 at n = 962 is still private.
4. **k^2+1 below k + 0.5 for k >= 27** (761456; record n = 962 f = 0.4895, n = 730 f = 0.4985): thicker,
   shallower bands; public certificates reach only k + 0.52.
5. **What worked for others:** short "gravity" searches (compress toward a wall, re-harden) on freshly
   harvested packings, worth 1e-4 to 3e-4 in L per size; running every candidate, not just the top
   of a predictor's ranking; Kaggle notebooks as extra compute (5 CPU sessions of 12 h); target
   selection by expected gain (bbarclay6, 6th).
6. **Band-end geometry** is where the last squares are (765972); 90% of the free area sits inside the
   tilted band (761546).
7. Other search ideas posted: cMCTS (762755, up to n = 234), symmetric iterated local search (the n = 109
   pinwheel beats Gobel), soft-to-rigid GPU band search plus a force-guided hopper (R. Wade, CC BY 4.0) took
   n = 341 down step by step (772419). Records keep moving daily through the public notebooks.
8. Precision: float64 is fine. Text columns allow 100-character decimals, worth at most ~4e-12 in total
   (772193). Ignore.

## Proposed attack (next)
Target the 279 record-gap sizes, largest gap first, where the target side is known:
- (a) re-seed bands: for each target n, rebuild the band with different widths and offsets, starting from
  the public layout's own band, then relax with our hardening plus SLP;
- (b) donor transplant: carry band structure from neighbouring sizes whose records are public (same k, similar r)
  into the gap sizes, then relax;
- (c) Kaggle notebooks for compute fan-out (needs the user's OK for each notebook run).
