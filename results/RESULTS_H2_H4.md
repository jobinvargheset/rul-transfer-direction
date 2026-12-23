# H2-H4, shift measures and risk flag (23 Dec 2026)

- Choices were fixed in DEVIATIONS.md CLAR-2 before computing.
- Code: `code\analysis_h2h4.py`.
- Output: `kaggle_output\main_v2\results\` (`shift_measures.csv`, `h2h4_pairs.csv`, `h2h4_results.json`).
- Outcome: pair-level R̄ = mean over M1 and M2 of R under N1, for 84 ordered pairs.

## Five primary tests (Holm-adjusted)

| Test | Result | p | p (Holm) | Verdict |
|---|---|---|---|---|
| H1: direction asymmetry beyond seed noise | T = 8.89 | 0.0001 | 0.0005 | **supported** |
| H2: compact model beats MMD alone (LOTO) | ρ 0.38 vs 0.39; Δρ −0.01 [−0.11, 0.07] | 0.57 | 0.57 | **not supported** |
| H3a: sign(A) follows coverage | 27 of 42 pairs | 0.044 | 0.13 | not supported after correction |
| H3b: multi-fault source → subset target does no harm (TOST ±0.1) | coef +0.006, 90 % CI [−0.18, 0.20] | 0.21 | 0.41 | **inconclusive**: no sign of harm, but too wide to show equivalence |
| H4: N2 lowers \|A\| | median \|A\| 0.14 (N1) vs 0.34 (N2); N2 lower in only 31 % of pairs | 0.004 | 0.016 | **significant in the opposite direction** |

## Descriptive results that matter for the paper

- **Label-free shift measures do rank transfer difficulty.** Spearman correlation with R̄:
  - D6, early-life MMD: 0.71
  - D2, MMD: 0.68
  - D1, coverage: −0.60
  - D3, out-of-range fraction: 0.57
  - D7, seed disagreement: 0.24
  - D8, domain-classifier accuracy: 0.26
- **H2 in detail:** LOTO ρ is 0.38 for the full model and 0.39 for MMD alone, against 0.05 for the null. Adding coverage, out-of-range share and fault codes adds nothing beyond MMD.
- **Pre-deployment risk flag:**
  - Risky means R̄ > ln 2, i.e. RMSE more than twice the in-domain RMSE: 11 of 84 pairs.
  - LOTO AUROC 0.81.
  - Net benefit is above both "flag all" and "flag none" at thresholds 0.1-0.4.
- **C-MAPSS:**
  - The direction pattern follows coverage of the operating envelope. Single-condition sources cover about 10 % of six-condition targets and are the worst pairs (R̄ 0.84-0.93).
  - Exception: FD003→FD001 (R̄ 0.03) vs FD001→FD003 (0.58). Coverage is equal (0.96 both ways) and D3 is near 0, so coverage does not explain this pair.
  - The fault relation does: a multi-fault source to a single-fault target works well here. That supports H3b's direction and contradicts RUL-DiT's N-CMAPSS explanation (multi-fault → single-fault is hard).
- **Fault relation overall:** mean R̄ is 0.16 for source ⊃ target, 0.23 for source ⊂ target, 0.17 for disjoint and 0.47 for identical. "Identical" is driven by the C-MAPSS one-condition ↔ six-condition pairs.

## What this means

1. Transfer direction matters (H1), but no single mechanism explains it.
   - Most of it comes from source generality and target difficulty (see RESULTS_H1).
   - A simple distribution distance (MMD) predicts it as well as the richer pre-specified model.
2. Condition-wise normalisation does not remove asymmetry. It increases it (H4 reversed).
   - This is a negative result for a common recommendation, and worth reporting.
3. The RUL-DiT claim that multi-fault → single-fault transfer is hard is not supported: no harm was found. Equivalence could not be shown with 23 such pairs.
4. A practical, label-free risk flag works (AUROC 0.81 LOTO).

## Not done yet

- Figures (DESIGN_v1 §11).
- Cap-130 comparison: output is in `kaggle_output\cap130_v1\`, not analysed yet.
- E1 cross-dataset arm (approved; runs after these results).
- Novelty re-check S7 before Draft 1.
