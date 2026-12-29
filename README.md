# Which way does it transfer? Screening direction-dependent zero-shot remaining-useful-life transfer between simulated turbofan fleets

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25555555.svg)](https://doi.org/10.5281/zenodo.25555555)

Code, pre-specified design, deviation log, per-run predictions and result tables.
Authors: Jobin Varghese (Villa College), Akhil V M (Amrita Vishwa Vidyapeetham), Anand Krishnan N (Jyothi Engineering College).

The DOI above is the concept DOI; it always resolves to the latest version. **Version 1.1.0 holds the corrected code and the results reported in the manuscript.** Version 1.0.0 (23 December 2026) holds the first run, before the corrections DEV-3 to DEV-9.

A remaining-useful-life (RUL) model trained on one turbofan fleet often transfers to a second fleet better than the reverse. This study trains three model families (LightGBM M1, 1-D CNN M2, LSTM M3) and a constant baseline (M0) with five seeds on each of the four C-MAPSS and nine N-CMAPSS subsets, applies them without target labels to every other subset of the same dataset (84 ordered pairs), and scales each transfer error by the target's own in-domain error, R = ln(RMSE_s→t / RMSE_t→t). Three normalisations are compared (N1 global min–max, N2 condition-wise z-score, N3 target-batch scaling as a transductive reference). A stronger sequence model (M4) was added after review.

## Main results (primary tests, Holm-corrected)
| Hypothesis | Result |
|---|---|
| H1 direction exceeds seed noise | supported (T = 9.13, Holm p = 0.0005) |
| H2 a pre-specified shift model beats MMD alone on held-out targets | not supported (Spearman 0.33 vs 0.39) |
| H3a harder direction = lower operating-condition coverage | not supported after correction (27 of 40 pairs, Holm p = 0.058) |
| H3b no harm from multi-fault sources on single-fault targets | inconclusive (−0.06, 90 % CI [−0.26, 0.13]) |
| H4 condition-wise normalisation reduces asymmetry | significant in the opposite direction (median 0.17 → 0.34) |

Post hoc checks (DEV-9): on C-MAPSS the harder direction is stable across models, error references and resampled engines; on N-CMAPSS the harder direction of a single pair changes with the model and with the error reference (21 and 18 of 36 pairs unchanged). Early-life MMD ranks pairs over both datasets (ρ = 0.70), but within N-CMAPSS held-out prediction is weak and the risk flag fails (AUROC 0.38).

## Contents
| Path | What it is |
|---|---|
| `DESIGN_v1.md` | Design and analysis plan, frozen on 23 December 2026 before any model was run (pre-specified, not filed in a public registry). |
| `DEVIATIONS.md`, `DEVIATIONS_v2.md` | DEV-1, DEV-2, CLAR-1 to CLAR-3 (before results); DEV-3 to DEV-9 (after results, post hoc), with dates and earlier values |
| `STRONG_MODEL_RULES.md` | Rules for M4, fixed before it was run |
| `DATA_SOURCES.md` | Where the data came from, with SHA-256 checksums |
| `code/rtd.py`, `code/rtd_main.py`, `code/rtd_e1.py`, `code/rtd_strong.py` | Data preparation, models, main runs, cross-dataset arm E1, stronger model M4 |
| `code/analysis_h1.py`, `analysis_h2h4.py`, `analysis_e1.py`, `analysis_extra.py` | H1 permutation test; shift measures D1–D8, H2–H4 and risk flag; E1; Kendall's W and age-only reference |
| `code/analysis_review.py`, `analysis_early.py`, `analysis_m4.py`, `analysis_nasa.py`, `analysis_v6.py` | Post hoc checks: pair-specific test, early-life measures, M4, NASA score, common reference, age-only direction, refits without D4, seed bootstrap |
| `code/make_figures.py`, `code/verify_draft_numbers.py` | Figures from the saved tables; number checks |
| `kaggle/` | Kaggle notebooks and logs (main, cap130, e1, m4) |
| `results/main/` | Main run: `jobs/` (predictions `.npz` + `.json` log per job), `targets/`, pair tables, `*_checks.json` of the post hoc analyses |
| `results/cap130/`, `results/e1/`, `results/m4/` | Cap-130 sensitivity run, cross-dataset arm, stronger model |
| `figures/` | Figures 1–9 of the manuscript (PNG and PDF) |

Notes: PM-07 and PM-09 are the authors' project names for two separate N-CMAPSS studies; no result from them is reused here. Some files mention Kaggle kernel names and folders on the first author's computer.

## Data
No raw data are included.
- C-MAPSS (Saxena et al., 2008, https://doi.org/10.1109/PHM.2008.4711414), training files FD001–FD004 from the NASA Prognostics Data Repository; `DATA_SOURCES.md` lists the checksums.
- N-CMAPSS (Arias Chao et al., 2021, *Data* 6(1):5, https://doi.org/10.3390/data6010005), read from the public Kaggle copy `bishals098/nasa-cmapss-2-engine-degradation`. DS08d was excluded.

## Reproducing
1. Attach both datasets to a Kaggle notebook (or set `RTD_CMAPSS_DIR` and place the N-CMAPSS `.h5` files under the input root).
2. Run the notebook in `kaggle/main/` (CPU, about 4 h); `kaggle/cap130/` and `kaggle/e1/` take about 1 h each; `kaggle/m4/` needs a GPU (about 2.8 h on two T4).
3. Analyses: `RTD_OUT=<run output> python code/analysis_h2h4.py`, then `analysis_extra.py`; `python code/analysis_h1.py <results folder>`. The post hoc scripts (`analysis_review.py`, `analysis_early.py`, `analysis_m4.py`, `analysis_nasa.py`, `analysis_v6.py`) take a base folder and read `kaggle_output/main_v3/results` (and `m4_v1/results`) under it, as on the authors' machine; copy `results/main` and `results/m4` to that layout first.

Requirements: see `requirements.txt` (Python 3.10+).

## Licence
MIT. Please cite the article (see `CITATION.cff`).
