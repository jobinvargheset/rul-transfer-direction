# Deviations from DESIGN_v1 (frozen 23 Dec 2026)

## DEV-1 (APPROVED 23 Dec 2026: "Yes, apply DEV-1"): N-CMAPSS operating-condition baseline before N1/N2
- **Trigger:** stop rule S1 failed for DS01 in pilot v1 (23 Dec 2026, kernel `jobinvarghese1/rtd-pilot-rul-transfer-direction` v1). In-domain unit-grouped 5-fold CV, 2 seeds:
  - Best result: M2/N2 at 11.8. The other cells: M1/N2 13.7, M1/N1 15.0, M2/N1 21.7.
  - All four are worse than the age-only diagnostic (7.4). PM-07's grouped values were about 8.5-11.
- **FD001 passed:** M1 12.9 (both normalisations), M2 15.8 (N1) and 19.7 (N2).
- **Likely cause:** per-flight N-CMAPSS sensor means are dominated by flight conditions (altitude, Mach, TRA, ambient temperature). Global min-max (N1) keeps this variation. The tertile bins in N2 remove only part of it.
  - PM-07 removed it with a ridge regression of the sensors on the per-flight W mean, W SD and flight class.
  - That regression was fitted on the first 10 (healthy) flights of the training units only.
- **Proposed fix:** apply this regression to N-CMAPSS before N1/N2, fitted on source units only (no target information, so S2 still holds). Leave C-MAPSS unchanged. Re-run the pilot (about 15 min of CPU) before any transfer run.
- **Effect on H4:** N1 and N2 would then both act on condition-corrected residuals for N-CMAPSS, so the H4 contrast on N-CMAPSS becomes "global vs condition-wise scaling after baseline correction". The C-MAPSS H4 contrast is unchanged.
- **Status:** approved. Implemented in `code\rtd.py` (class `Baseline`, `make_norm`); fitted per training split on source training units only. Pilot v2 pushed 23 Dec 2026.
- **Pilot v2 result (23 Dec 2026, kernel v2, 10 min):** S1 passes.
  - DS01: M1 8.3 (N1) / 7.8 (N2); M2 9.6 (N1) / 7.9 (N2). This is in PM-07's range of about 8.5-11.
  - FD001: unchanged at 12.9-19.7.
  - The age-only diagnostic on DS01 (7.4) is still level with the best models. It will be reported as an extra reference row for every pair (no change to the hypotheses).

## Scope notes (approved by the first author, 23 Dec 2026)
- **Cap-130 sensitivity check:** the design does not set its scope. It is run on C-MAPSS only (the cap applies there), with M1 and M2, N1 and 5 seeds: 80 jobs.
  - Kernel: `jobinvarghese1/rtd-cap130-rul-transfer-direction`, pushed 23 Dec 2026 alongside the main run.
  - Code: env overrides `RTD_CAP_CMAPSS`, `RTD_SUBSET`. The defaults are unchanged, so the main run is not affected.
- **Cross-dataset arm E1 (gate G-E1):** approved by the first author. Per DESIGN_v1 §9 it runs only after the primary results. Not built yet.
- **In-domain CV references:** run for both N1 and N2: 13 x 4 x 2 x 5 = 520 CV jobs (2,600 fits). DESIGN_v1 §10 counted 975 fits for one normalisation. R under N2 needs its own reference, so this is a compute-count correction, not a change to the analysis.

## DEV-2 (APPROVED 23 Dec 2026: "Yes, apply DEV-2"): N2 SD floor and NaN guard
- **Trigger:** main run v1 (23 Dec 2026) stopped after about 500 of 1,040 jobs (8 min), all N-CMAPSS. A CNN/LSTM cross-validation job under N2 crashed.
  - Cause: on DS08a, sensor index 5 is near-constant within condition bins 1 and 9 of some training splits. Its SD there is about 1e-7, against a global SD of 1.
  - The N2 z-scores of held-out units reach about 1e7, the validation loss becomes NaN, and no model state is ever saved.
  - No transfer results were downloaded or viewed. Only the run log was read.
- **Proposed fix:**
  - (a) Floor the N2 within-bin SD at 1 % of the source global SD.
  - (b) Treat a non-finite validation loss as infinite, so a model state is always kept.
- **Effect checked locally:**
  - All 9 N-CMAPSS domains x 5 seeds x 5 folds x N1/N2 now give finite features.
  - The 16 DS08a/DS08c M2/M3 N2 jobs run at full settings.
  - C-MAPSS N2 is almost unchanged: max |z| on FD001-FD003 unchanged; FD004 8.6 -> 8.3.
  - N1 is not touched, so the cap-130 kernel (N1 only) is not affected.
- **Plan if approved:** re-run the main kernel from scratch (no resume), so every job uses the same code.
- **Status:** approved. Main kernel v2 pushed fresh (no resume) on 23 Dec 2026.

## CLAR-1: H1 test statistic, fixed BEFORE any transfer result was viewed (23 Dec 2026)
- DESIGN_v1 §8.2 names the statistic "sum of squared A" with "10,000 permutations that swap direction within each pair, preserving the seed structure".
  - Swapping direction for a whole pair only flips the sign of A, so a sum of squares is unchanged. The test as written has no power.
- **Reading used:**
  - A_k(s,t) = R_k(s->t) - R_k(t->s), with seed k matched to the in-domain reference of the same seed.
  - T = sum over unordered pairs of (mean_k A_k)^2.
  - Null: under no direction effect, each seed's two directions are exchangeable. Each permutation flips the sign of each A_k independently (10,000 permutations); one-sided p = P(T_perm >= T_obs).
- **Primary H1 test:** one p-value from T summed over M1 and M2, both blocks, N1. Per-model and per-block values are reported as secondary.
- **Secondary (as the design describes):** fit the additive model R ~ source + target on the pair means. Its antisymmetric residual (e(s,t) - e(t,s)) / 2 is the direction effect beyond source quality and target difficulty. Same seed-level sign-flip null, with the model refitted in each permutation.
- **S4 reading:** "within seed noise" means the primary H1 p-value is >= 0.05 (before Holm).
- Analysis code: `code\analysis_h1.py`, written before the results were opened.

## CLAR-2: open choices for H2-H4 and the shift measures, fixed BEFORE they were computed (23 Dec 2026)
- **Data for the measures:** the per-flight/per-cycle arrays `prep/*.npz` produced by the same `--prepare` code (copied from pilot v2's output; prepare is unchanged since then). Label-free: only X, W, Wsd, flight class and cycle order are used, never y.
- **Source space:** N1 fitted on **all** source units. For N-CMAPSS, the DEV-1 baseline is fitted on all source units first. Subsample: 2,000 points per domain, seed 0.
- **Measure definitions:**
  - D1: settings standardised by the source mean/SD. k = 5 nearest neighbours. The threshold is the 95th percentile of the source's leave-self-out kNN distance. D1 = share of target cycles at or below it.
    - C-MAPSS settings: the 3 operating settings. N-CMAPSS: the per-flight means of alt, Mach, TRA, T2.
  - D2: RBF-MMD² with the median-heuristic bandwidth on the pooled sample (primary). Sliced Wasserstein-1 with 200 projections (reported).
  - D3: share of target values outside [0, 1] after the source N1 scaling.
  - D4: fault-relation code from the documented component sets in DESIGN_v1 §3.
  - D5: Δ number of conditions, Δ number of fault components, Δ number of flight classes, all source minus target.
    - Conditions: C-MAPSS 1 or 6, N-CMAPSS 1. Flight classes: C-MAPSS 0, N-CMAPSS from the data.
  - D6: RBF-MMD² between the first 10 cycles of all source units and of all target units.
  - D7: mean over target windows of the SD of the 5 seed predictions. Model M1, N1.
  - D8: accuracy of a logistic-regression domain classifier, 5-fold CV, on a balanced 2,000 + 2,000 sample.
- **Outcome for H2/H3/risk:** pair-level R̄ = mean of R over M1 and M2 under N1, using pair_summary's R = log(mean RMSE_st / mean RMSE_tt).
- **H2:**
  - Model: ordinary least squares, R̄ ~ D1 + D3 + D2 + D4 dummies + block, with predictors z-scored on the training folds.
  - LOTO: for each target, fit on all pairs in which that domain is neither source nor target, then predict its incoming pairs. The same scheme with the roles swapped gives LOSO.
  - Primary statistic: Spearman ρ over the 84 LOTO predictions.
  - Comparators: MMD-only (D2 + block) and null (block only). The p-values come from a paired bootstrap over targets (2,000 resamples) of Δρ = ρ_model − ρ_MMD.
  - H2 p = the one-sided bootstrap p for Δρ > 0.
- **H3a:**
  - Ā = A averaged over M1 and M2 under N1.
  - The prediction is that higher coverage of the target by the source means lower R, so sign(Ā) should equal −sign(D1(s→t) − D1(t→s)).
  - Test: one-sided binomial test against 0.5, over unordered pairs where ΔD1 ≠ 0.
- **H3b:** coefficient of D4 = "source ⊃ target" in R̄ ~ D1 + D3 + D4 + block, fitted on all 84 pairs.
  - Equivalence (TOST): the 90 % CI must lie within ±0.1. The reported p is the TOST p; the 95 % CI is also reported.
- **H4:** two-sided Wilcoxon signed-rank test on |Ā| under N1 vs N2 (Ā averaged over M1 and M2), paired over the 42 unordered pairs. The direction is reported.
- **Holm** across the H1, H2, H3a, H3b (TOST) and H4 p-values.
- **Risk flag:**
  - Label: R̄ > ln 2.
  - Model: logistic regression (C = 1) on D1, D2, D3 and D4 dummies.
  - Report: LOTO AUROC, plus net benefit at thresholds 0.1-0.5 against "always deploy" and "never deploy".
- Code: `code\analysis_h2h4.py`.

## Cap-130 sensitivity result (23 Dec 2026)
- C-MAPSS, N1, 5 seeds; R and A under cap 130 vs cap 125.
- M1: Spearman ρ(R) = 1.00, mean ΔR −0.006, sign of A the same in 6/6 pairs, median |A| 0.25 → 0.21.
- M2: ρ = 0.94, mean ΔR +0.02, sign agrees in 5/6. The one flip is FD002↔FD003, where |A| ≈ 0.01. Median |A| 0.17 → 0.17.
- **Conclusion:** the C-MAPSS results are not sensitive to the cap.

## CLAR-3: E1 cross-dataset arm, choices fixed BEFORE it was run (23 Dec 2026; approved by the first author at gate G-E1)
- **Features:** 8 common sensors (T24, T30, T50, P2, P15, Ps30, Nf, Nc) and 3 settings (alt, Mach, TRA).
  - C-MAPSS columns: s2, s3, s4, s5, s6, s11, s8, s9. C-MAPSS altitude ×1000 (kft → ft).
  - N-CMAPSS: per-flight means, as in the main run. C-MAPSS: per cycle.
- **Condition baseline, the same for both datasets:**
  - Ridge (α = 1) of the sensors on the z-scored settings, fitted on the first 10 cycles of the source training units.
  - Residual / residual SD (from all source training cycles).
  - Then N1 min-max, fitted on source training units, over [residuals, settings].
  - The flight class and W SD of DEV-1 are left out because C-MAPSS has neither.
- **Label:** remaining life fraction RUL / (RUL at the first cycle + 1), no cap, predictions clipped to [0, 1]. RMSE is in life-fraction units.
- **Setup:**
  - L = 20 for every domain.
  - Models M1 and M2. Normalisation N1 only. 5 seeds.
  - The source split and CV scheme are the same as in the main run.
- **Pairs:** each trained model predicts all 12 other domains, giving 72 cross-dataset ordered pairs plus 84 within-block pairs on E1 features (the latter as a check against the main run only).
- **In-domain references:** 5-fold unit-grouped CV on the same E1 features. R = log(RMSE_st / RMSE_tt).
- **Reporting, exploratory only:**
  - Not pooled into H1-H4 and not in the Holm family.
  - Contents: heatmap of R; cross-dataset A for 36 unordered pairs; the same seed-level sign-flip statistic as CLAR-1; the mean R of C-MAPSS→N-CMAPSS vs the reverse.
- Code: `code\rtd_e1.py`. Kernel: `jobinvarghese1/rtd-e1-rul-transfer-direction`.
