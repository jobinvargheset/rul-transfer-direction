# Old and new results (26 December 2026)

Old: `kaggle_output/main_v2`. New: `rerun_v2/kaggle_output/main_v3` (corrected code, see DEVIATIONS_v2.md).

## Holds
| Claim | Old | New |
|---|---|---|
| Direction matters beyond seed noise (H1) | p = 0.0001 | p = 0.0001 |
| Full model no better than MMD alone on held-out targets (rho) | 0.38 vs 0.39 | 0.33 vs 0.39 |
| Early-life MMD ranks difficulty (pooled rho) | 0.71 | 0.70 |
| Condition-wise normalisation raises asymmetry, median abs A (H4, p = 0.004) | 0.14 to 0.34 | 0.17 to 0.34 |
| Warning flag, C-MAPSS AUROC | 1.0 | 1.0 |
| N-CMAPSS medians of R and raw errors | | same |
| Cross-dataset arm (E1) | p = 0.0001 | p = 0.0001, matrix nearly the same |

## Changes
| Claim | Old | New |
|---|---|---|
| Pair-specific part after source and target effects | not distinguishable from noise | real, p = 0.0001 for LightGBM and CNN on both datasets (change of test, DEV-5) |
| Coverage (D1), pooled rho | -0.60 | -0.36 |
| Warning flag, N-CMAPSS AUROC | 0.48 | 0.38 (only 3 risky pairs) |
| H3a, direction agrees with hypothesis | 27/42, Holm p 0.13 | 27/40, Holm p 0.058 (still not significant) |
| H3b, multi-fault sources harm | coef 0.01, TOST p 0.21 | coef -0.06, TOST p 0.38: inconclusive, not "no harm" |

## Also to report
- Condition-wise normalisation lowers raw RMSE in 10 of 12 C-MAPSS pairs (median 33.8 to 27.2), but in only 16 of 72 N-CMAPSS pairs.
- Cap 130 (new): same sign of R as cap 125 in 21 of 24 cases, correlation 0.997.
- CNN constant output, seed 0 check: FD001 to FD002/4 about 78% at the cap under N1 and 100% under N2; FD003 to FD002/4 about 12% under N1 and 100% under N2. The fix did not remove it.
- The pair-specific test uses seed noise only; it does not include sampling of engine units.

## Not checked yet
Figures, tables and other numbers in the manuscript text.
