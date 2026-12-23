# Cap-130 sensitivity and E1 cross-dataset arm (23 Dec 2026). Both exploratory, outside the Holm family.

## Cap-130 (C-MAPSS, N1, M1/M2, 5 seeds)
- **Result:** robust. M1: Spearman ρ(R) = 1.00, A sign kept in 6/6 pairs. M2: ρ = 0.94, 5/6. The one flip has |A| ≈ 0.01.
- **Details:** DEVIATIONS.md.

## E1 cross-dataset (CLAR-3)
- **Setup:** 8 common sensors, life-fraction labels, M1/M2, 5 seeds.
- **Kernel:** `jobinvarghese1/rtd-e1-rul-transfer-direction`, 260 jobs in 53 min.
- **Output:** `kaggle_output\e1_v1\results\` (`e1_results.json`, `e1_pair_summary.csv`).

### Results
- **Cross-dataset transfer is poor in both directions:** mean R is 0.8-1.3, i.e. RMSE 2.2-3.6 × the in-domain value.
- **There is a strong direction effect.** C-MAPSS → N-CMAPSS transfers better than the reverse:
  - mean A = −0.31 (M1) and −0.30 (M2);
  - A < 0 in 34/36 (M1) and 33/36 (M2) pairs;
  - Wilcoxon p ≈ 1e-9;
  - seed-level sign-flip p < 0.0001.
- **N-CMAPSS → C-MAPSS is uniformly bad:** R is 1.0-1.34 for every pair. DS04 (fan only) is the least bad source.
- **DS04 is the easiest N-CMAPSS target from C-MAPSS** (R about 0.45). DS01 and DS03 are the hardest.
- **Within-block rank agreement with the main run is moderate:** ρ = 0.57 (M1) and 0.73 (M2). This is a different feature set and label, so only ranks are compared.

### Caveat for interpretation
Direction here is confounded with source size. C-MAPSS sources have 100-260 training units; N-CMAPSS sources have 9-15. The per-cycle vs per-flight representation also differs. The cross-dataset asymmetry therefore cannot be attributed to the operating envelope alone. It is reported as exploratory, with this confound stated.
