# STATE (2026-12-26, after E001-E008)

## Headline
- **No wins.** No size has L below best_known. Our best matches the records at n = 5, 10, 11, 17, 18, 19, 26
  (within 1e-11; the 2e-12 margin accounts for the rest).
- **Own submission** `submission.csv` (snapshot `submissions_own_v1_23.9025.csv`): total **23.9025**, verified in both
  read modes, 0 failures, every size from our own code. For comparison: grid 28.9377, best_known 22.0465, public LB top 22.0205.
- A competitive score (~22.05) is reachable only by using public layouts, which the brief forbids. Not done.

## Experiments
| id | idea | result |
|---|---|---|
| E001 | multi-start compress + SLP (calibration) | matches only n=10; 0.01-0.11 behind elsewhere |
| E002/E003 | 4: shape continuation (hardening) | 7/10 non-grid n<=30 reach best_known (passes the small-n kill test); gap 0.02 at n~40, 0.03-0.12 at n=50-90 (fails the mid-n kill test) |
| E004 | 1: tilted-column strip enumerator | 0.03-0.08 worse in delta than best_known for every k=10..31; SLP tightening adds only ~0.004. **Killed as a win source** |
| E005 | 4: 10-30x longer schedules | aborted (user switched to the submission build) |
| E006 | strip enumerator, all n | 428 sizes stored (better than grid); 0 verification failures |
| E007 | closure over our own packings (drop squares, add-an-L) | 76 sizes improved, gain ~0.045; 2 add-L builds failed verification (105, 123), left as they were |
| E008 | SLP tightening of all stored tilted packings | running; probe: ~0.0005 score per size |
| (no id) | bipartite-MIS two-family design evaluator (exact count by Konig) | prototype could not reproduce the strip designs; unfinished, paused on user request |

## Where the gap is (own minus best_known, score units, before E008)
1-50: 0.030 | 51-100: 0.13 | 101-200: 0.36 | 201-400: 0.45 | 401-700: 0.51 | 701-1000: 0.37.
Mean L gap ~0.04 for every n > 100, spread evenly, so no single fix closes it. Public designs (bands at ~0.38 rad,
several angles, herringbone at n=800) are far better than plain Kearney-Shiu strips, mostly at the band ends.

## Lessons
- Our SLP tightener and the margin pipeline are reliable: ~1500 packings, zero verification failures apart from the 2 add-L builds.
- Classical strip constructions lose ~1.5 squares per design at the trapezium ends; that is the whole gap.
- Hardening search is strong only up to ~30 squares.

## Next 3 experiments
1. Finish E008 and re-assemble (cheap, ~0.2 expected).
2. Richer end-fill for strips: fill the trapezium ends with partial tilted columns plus small hardening runs inside the
   end region (the engine is good at n <= 30, which is the size of an end region). Targets the measured loss.
3. Fix and finish the bipartite-MIS evaluator (row cuts plus a vertical gap row) as a general exact design counter.

## 2026-12-27: full competitive mode (user)
- Compiled every public source: 138 notebook outputs (2.7 GB), 11 cited GitHub record repos (rational
  certificates converted with 2e-12 margin), 40 Kaggle datasets (2 access-denied). Best verified packing
  per n -> merged/submission.csv = 22.0464623256 (0 failures, both modes); submitted as ref 60527577.
  GitHub and datasets added nothing beyond the notebook outputs; 22.0465 looks like the public ceiling.
- LB top 22.0205: the remaining ~0.026 is private.
- Next session: read competition discussions for leads; run public optimizers (hopper, reclose, contact
  polish) on the merged file; target sizes where neighbours suggest slack.
- Tools: src/merge_public.py (incremental, hash-skips scanned files), src/convert_public.py (cert/txt/npz).
- 2026-12-27 (later): read all 67 discussion threads -> research/discussion_leads.md. Public compile scored
  22.0464623256 on the LB. The per-puzzle records total 22.0205296: the gap of 0.0259 sits at 279 sizes, all n > 200
  (research/gap_to_records.csv). Prize eligibility of public merges is still unanswered by the hosts.

## Gap attack, session of 2026-12-26 (A001-A005): no wins yet
Target: 279 sizes where the Kaggle records beat our bank (0.02593 total; gap_to_records.csv).
- A001 n+1 minus one square + our SLP: the side stays at L(n+1) and runs take 70-150 s at n~800. Aborted.
- A002 transplant (R. Wade, CC BY 4.0) over all bank sizes, 2 levels: 0 wins.
- A003 our hopper (pack/hopper.py, LP-dual loads from tighten.contact_loads): 0 wins on 303 in 3 min.
- A004 Wade Hopper (vendored at private/src/third_party/sq_engine.py): 19k trials in 60 s, 0 promising on 303.
- A005 our exact-count band seeds (pack/bandseed.py): seeds +0.10 above the bank; compaction stuck at +0.098.
Fixes along the way: tighten's kink rows are now exact at the current point, so the LP is feasible
at small trust radii. 303's public packing is confirmed LP-locally optimal.
Built, not pushed: private/notebook/ (kit dataset + 4 slice kernels running attack_run.py for 11.3 h).
Pushing needs the user's OK (notebook-push / dataset-publish dry runs first).
Next: Wade Compactor on n+1-minus-loaded-square seeds, then 10-min hopper runs at 797/730/585
(the goodpjw recipe that found 654). This waits on approval to run the vendored engine again.
- 2026-12-26 correction (user): the attack must not rely on public tools. The vendored Wade engine and
  attack_transplant.py are deleted; attack_run.py and the notebook kit use our own code only
  (pack/hopper, pack/tighten, pack/bandseed). A002, A004 and A006 used the public engine and don't count as our method.
