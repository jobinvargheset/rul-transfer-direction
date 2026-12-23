# Which way does it transfer? Explaining and predicting direction-dependent zero-shot remaining-useful-life transfer between turbofan fleets

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25555556.svg)](https://doi.org/10.5281/zenodo.25555556)

Code, pre-specified design, deviation log, per-run predictions and result tables.
Authors: Jobin Varghese (Villa College), Akhil V M (Amrita Vishwa Vidyapeetham), Anand Krishnan N (Jyothi Engineering College).

A remaining-useful-life (RUL) model trained on one turbofan fleet often works on a second fleet but not the other way round. This study trains four model families (constant M0, LightGBM M1, 1-D CNN M2, LSTM M3) with five seeds on each of the four C-MAPSS and nine N-CMAPSS subsets, applies them without target labels to every other subset of the same dataset (84 ordered pairs), and scales each transfer error by the target's own in-domain error, R = ln(RMSE_s→t / RMSE_t→t). Three normalisations are compared (N1 global min–max, N2 condition-wise z-score, N3 target-batch scaling as a transductive reference).

## Main results (primary tests, Holm-corrected)
| Hypothesis | Result |
|---|---|
| H1 direction exceeds seed noise | supported (p < 0.001); on N-CMAPSS explained by source generality and target difficulty |
| H2 a pre-specified shift model beats MMD alone on held-out targets | not supported (Spearman 0.38 vs 0.39) |
| H3a harder direction = lower operating-condition coverage | not supported after correction (27 of 42 pairs) |
| H3b no harm from multi-fault sources on single-fault targets | inconclusive (no sign of harm; interval too wide for equivalence) |
| H4 condition-wise normalisation reduces asymmetry | significant in the opposite direction (median 0.14 → 0.34) |

Exploratory: a label-free risk flag (doubled error) reaches leave-one-target-out AUROC 0.81, but only separates C-MAPSS pairs; RUL cap 130 leaves conclusions unchanged; cross-dataset transfer (8 common sensors, life-fraction labels) is poor in both directions.

## Contents
| Path | What it is |
|---|---|
| `DESIGN_v1.md` | Design and analysis plan, frozen on 23 December 2026 before any model was run. Not filed in a public registry, so it is a pre-specified plan. Three planning sections were removed in this copy (see its first line). |
| `DEVIATIONS.md` | Deviations DEV-1, DEV-2 and clarifications CLAR-1 to CLAR-3, each logged before the affected results were seen |
| `DATA_SOURCES.md` | Where the data came from, with SHA-256 checksums |
| `code/rtd.py` | Data preparation, windows, normalisations N1–N3, models M0–M3, unit-grouped folds, pilot (`--prepare`, `--pilot`) |
| `code/rtd_main.py` | Main runs: 520 source-training and 520 in-domain cross-validation jobs (`--plan`, `--work`, `--collect`); `RTD_CAP_CMAPSS=130` gives the cap sensitivity run |
| `code/rtd_e1.py` | Exploratory cross-dataset arm E1 |
| `code/analysis_h1.py`, `code/analysis_h2h4.py`, `code/analysis_e1.py`, `code/analysis_extra.py` | H1 permutation test; shift measures D1–D8, H2–H4 and risk flag; E1 analysis; Kendall's W and age-only reference |
| `code/make_figures.py` | Figures 1–9 from the saved result tables |
| `kaggle/` | The Kaggle CPU notebooks (pilot, main, cap130, e1) and the scripts that build them |
| `results/main/` | Main run: `jobs/` (one `.npz` of predictions + `.json` log per job), `targets/`, `pair_summary.csv`, `rmse_long.csv`, `shift_measures.csv`, `h1_*`, `h2h4_*`, `extra_results.json`, `age_reference_pairs.csv`, `data_manifest.json` |
| `results/cap130/`, `results/e1/` | Cap-130 sensitivity run and cross-dataset arm |
| `results/RESULTS_*.md` | Working summaries of the results |
| `figures/` | Figures of the paper (PNG and PDF) |

Notes: PM-07 and PM-09 are the authors' project names for two separate N-CMAPSS studies; no result from them is reused here. Some files mention Kaggle kernel names and folders on the first author's computer.

## Data
No data are included.
- C-MAPSS (Saxena et al., 2008, https://doi.org/10.1109/PHM.2008.4711414), training files FD001–FD004 from the NASA Prognostics Data Repository. For the runs they were uploaded to a private Kaggle dataset; `DATA_SOURCES.md` lists the checksums.
- N-CMAPSS (Arias Chao et al., 2021, *Data* 6(1):5, https://doi.org/10.3390/data6010005), read from the public Kaggle copy `bishals098/nasa-cmapss-2-engine-degradation`. DS08d was excluded.

## Reproducing
1. Attach both datasets to a Kaggle CPU notebook (or set `RTD_CMAPSS_DIR` and place the N-CMAPSS `.h5` files under the input root).
2. Run the notebook in `kaggle/main/` (it calls `rtd.py --prepare` and `rtd_main.py --plan/--work/--collect`); about 3.4 h on one Kaggle CPU session. The cap-130 and E1 notebooks take about 1 h each.
3. From a folder holding `code/` and the run output: `RTD_OUT=<output folder> python code/analysis_h2h4.py`, then `analysis_extra.py` and `make_figures.py`; `python code/analysis_h1.py <results folder>`.

Requirements: see `requirements.txt` (Python 3.10+).

## Licence
MIT. Please cite the article (see `CITATION.cff`).
