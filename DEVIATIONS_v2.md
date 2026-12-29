# Deviations after review (26 December 2026)

All three changes below were made AFTER the first results had been seen. The paper must say so.
The original `code/`, `kaggle_*` folders and results are unchanged.

## DEV-3: settings that do not vary in the source
- Problem: single-condition C-MAPSS sources (FD001, FD003) have settings that only jitter. Scaling divided by
  almost zero, so target settings reached about 2,400 (N1).
- Change: a setting with source SD below a physical tolerance (altitude 0.5 kft or 500 ft, Mach 0.01, TRA 1,
  T2 1) is set to 0 for source and target. Source data only. `rtd.py`, `rtd_e1.py`, `rtd_main.py` (N3).
- Tested: settings are now 0 in those transfers.
- NOT fixed by this: sensors that barely vary in a one-condition source still reach about 700 (N1) in
  six-condition targets. That is the real behaviour of source-only scaling, not a coding error, but the CNN
  may still give a constant output. The check cell in the main notebook tests this first.

## DEV-4: coverage D1
- Problem: identical operating conditions counted as not covered (the threshold was at jitter level).
- Change: scale floor and a minimum threshold equal to the tolerances above. `analysis_h2h4.py`.
- Tested: FD002 -> FD001 goes from 0.47 to 1.0; FD001 -> FD002 is 0.15.

## DEV-5: test of the pair-specific part (secondary part of H1)
- Problem: the permutation swapped raw values, including source and target effects, inflating the null.
- Change: flip the signs of the seed deviations of the antisymmetric residual. `analysis_h1.py`.
- Tested on the OLD runs: p = 0.0001 for both models and both datasets (before: M1 0.64, M2 0.52 on N-CMAPSS).

## Added output
- H4 now also reports raw RMSE under N1 and N2 (`h4_raw_rmse.csv`).

## Not addressed (reviewer points that are design choices, not coding errors)
- Pairs treated as independent in H3a, H3b, H4 and the cross-dataset test.
- H3b reference level; age-only baseline in the main analyses; source-selection test for the checklist.


## DEV-6 (26 December 2026, after the second review; results already seen)
The DEV-5 sign-flip test of seed deviations rejects a true null in about 20 % (6 pairs) to 31 % (36 pairs) of trials at alpha 0.05. Replaced by an F test on seed-level antisymmetric residuals (code/analysis_review.py). Pair-specific effect stays at p < 0.001.
The same script adds exploratory, post-review checks (Section 4.8 of the paper).


## DEV-7 (26 December 2026, additions after review; earlier results already seen)
Stronger model M4 (rules: STRONG_MODEL_RULES.md, fixed before the run; no fix or change was needed during it) and the NASA score from saved predictions. Exploratory; the primary tests are unchanged. Code: code/rtd_strong.py, code/analysis_m4.py, code/analysis_nasa.py. M4 predictions: kaggle_output/m4_v1/results/jobs_m4.


## DEV-8 (26 December 2026, after the review of v4)
The DEV-6 F test rejected a true null in about 25 % of trials (residual noise shrunk by the additive fit). F is now multiplied by df1/n_pairs with df2 = 4*df1 (size about 5 %). All p stay below 0.001. Code: analysis_review.py, analysis_m4.py.
Post hoc: shift measures from the target's first 10 cycles (code/analysis_early.py, results/early_checks.json).


## DEV-9 (29 December 2026, after three independent reviews of v5; all results already seen; post hoc)
Asked for by the reviewers and approved by the author ("Yes, revise to v6"). Saved results only, no retraining. Code: code/analysis_v6.py; output: results/v6_checks.json. Figures redrawn in code/make_figures.py (backup make_figures.py.bak_v5), output in figures_v6/.
1. Reference for R. The harder direction was recomputed with the constant model M0's in-domain RMSE and with raw RMSE as the reference. C-MAPSS: 6 of 6 directions unchanged. N-CMAPSS: 21 of 36 (M0) and 18 of 36 (raw) unchanged; rho of A with the paper's A = 0.36 and 0.27. The N-CMAPSS direction therefore depends on the noisy in-domain denominator.
2. Age-only rule. Its harder direction agrees with the trained models in 4 of 6 (C-MAPSS) and 17 of 36 (N-CMAPSS) pairs; rho of A = -0.37 and 0.25. The models' asymmetry is not a copy of the lifetime/label shift. H1 cannot be applied to it (no seeds).
3. Without the fault relation D4: risk-flag LOTO AUROC 0.81 (unchanged); within C-MAPSS 1.00, within N-CMAPSS 0.38. Early-life D1-D3: 0.78 / 1.00 / 0.32. Early-life D6 alone: 0.75 / 1.00 / 0.55. H2 LOTO rho without D4: 0.37 pooled, 0.88 C-MAPSS, 0.19 N-CMAPSS.
4. Pair-specific part: parametric bootstrap that resamples whole seeds (keeps the shared target reference), 5,000 draws. p = 0.0002 (the smallest possible) for LightGBM and CNN on both datasets. Size under a simulated null (200 trials, N-CMAPSS): 0.00 for both models, so the test is conservative. Replaces the DEV-8 scaled F test as the reported test; the F test is kept in the supplement.
