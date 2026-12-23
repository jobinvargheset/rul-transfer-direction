> Release copy. Frozen on 23 December 2026 before any model was run. Three planning sections (target journal, proposed author roles, internal approval list) were removed for this release; nothing else was changed. It was not filed in a public registry, so it is a pre-specified, not a pre-registered, plan.

# DESIGN v1 (FROZEN): Which way does it transfer? Explaining and predicting direction-dependent zero-shot RUL transfer on C-MAPSS and N-CMAPSS

Status: **FROZEN v1, 23 Dec 2026. Approved by the first author.** The content is identical to DESIGN_v0. Any later change is a deviation logged in `DEVIATIONS.md` and needs the first author's approval (stop rule S6).
This approval covers the design only. Every item in §15 except item 1 still needs its own yes: the Kaggle data attach, the C-MAPSS upload, the pilot, the main runs and the co-author drafts. Nothing has been downloaded or run, and no co-author has been contacted.
Novelty verdict: **NARROWED**, see `NOVELTY_CHECK.md`.
Gap source: Fung et al., RESS 275 (2026) 112786 (RUL-DiT), which states that zero-shot gains "are transfer-direction dependent" and calls asymmetric transfer "an open challenge".

## 1. Claim we aim to support (narrowed)

We do not claim that transfer depends on direction; RUL-DiT, Yu et al. 2027 and Zhan & Zeng 2026 already report it. We aim to:

- **(a)** measure how large the direction effect is across every ordered pair, after removing how hard each target is on its own;
- **(b)** test which label-free, pre-deployment shift measures explain it;
- **(c)** test whether those measures **predict** the gap and its direction for an unseen target.

We also settle a disagreement in the literature:

- RUL-DiT attributes the effect to fault-mode complexity (multi-fault → single-fault is hard).
- Yu et al. attribute it to operating-condition diversity (for test-time adaptation).
- RUL-DiT's own Table 12 points to a third cause: source-only min–max scaling, under which a single-condition source cannot cover a multi-condition target.

## 2. Research questions and hypotheses (frozen in v1)

- **RQ1. Is zero-shot RUL transfer direction-dependent once each target's own difficulty is removed?**
  - **H1:** For the normalised gap R (§6), the antisymmetric (direction) part across unordered pairs is larger than seed-to-seed noise.
  - Test: permutation test that swaps the direction labels within each pair (§8.2).
- **RQ2. Do label-free shift measures computed before deployment explain and predict the gap?**
  - **H2:** A pre-specified compact model (coverage + out-of-range fraction + MMD + fault-relation code) predicts R for unseen targets better than a null model and better than MMD alone.
  - Evaluation: leave-one-target-out (LOTO) Spearman ρ and R².
- **RQ3. What drives the direction: operating-condition coverage, fault-mode relation, or normalisation?**
  - **H3a:** The sign of the asymmetry A(s,t) agrees with the sign of the coverage difference more often than chance.
  - **H3b:** Once coverage is in the model, "multi-fault source → single-fault target" adds no harm, contrary to RUL-DiT §4.6.
- **RQ4 (normalisation). Does source-only condition-wise normalisation shrink the asymmetry?**
  - **H4:** Median |A| is lower under condition-wise source-only normalisation (N2) than under global source min–max (N1, the RUL-DiT protocol).
- **RQ5 (secondary, exploratory). Is the pair ranking stable across model families?**
  - Measured by Kendall's W across M1–M3. No hypothesis test.

A null result for H1 or H2 is still reported. If H1 fails, see stop rule S4.

## 3. Domains (data permitting)

| Dataset | Domain | Operating conditions | Fault components (documented metadata) | Units (approx.) |
|---|---|---|---|---|
| C-MAPSS | FD001 | 1 | HPC | 100 train |
| | FD002 | 6 | HPC | 260 |
| | FD003 | 1 | HPC + fan | 100 |
| | FD004 | 6 | HPC + fan | 249 |
| N-CMAPSS | DS01-005 | real flights, classes 1–3 | HPT (E) | 10 |
| | DS02-006 | real flights | HPT (E) + LPT (E, F) | 9 |
| | DS03-012 | real flights | HPT (E) + LPT (E, F) | 15 |
| | DS04 | real flights (no class 1, per Yu et al.) | fan (E, F) | 10 |
| | DS05 | real flights | HPC (E, F) | 10 |
| | DS06 | real flights | LPC + HPC (E, F) | 10 |
| | DS07 | real flights | LPT (E, F) | 10 |
| | DS08a-009 | real flights | all components | 15 |
| | DS08c-008 | real flights | all components | 10 |
| | DS08d-010 | excluded: truncated or unreadable file (as in PM-07 and CruiseBench) | | |

- **Total:** 13 domains: 4 C-MAPSS + 9 N-CMAPSS.
- The N-CMAPSS fault and flight-class columns must be confirmed against the HDF5 metadata (`A` variables, health parameters `T`) when the data are loaded. We use the full engine lifetimes as shipped (dev and test units together) because no model trains on the target.
- The 100-cycle caveat from memory applies: do not write "run-to-failure" for all N-CMAPSS engines.
- **C-MAPSS:** only the training files, which run to failure, are used. The official test files are truncated, so their units are not used.
- **Data sources:**
  - C-MAPSS is already on disk: `Paper2_RUL_EdgeIoT\data\` (train/test/RUL FD001–FD004).
  - N-CMAPSS is not on disk. PM-07 and PM-09 used the public Kaggle dataset `bishals098/nasa-cmapss-2-engine-degradation` (US Government work), attached inside Kaggle. No local download is planned.

## 4. Pair matrix

| Block | Pairs | Status |
|---|---|---|
| C-MAPSS → C-MAPSS | 4 × 3 = **12** ordered (6 unordered) | primary |
| N-CMAPSS → N-CMAPSS | 9 × 8 = **72** ordered (36 unordered) | primary |
| **Primary total** | **84 ordered, 42 unordered pairs** | |
| C-MAPSS ↔ N-CMAPSS | 4 × 9 × 2 = 72 ordered | **exploratory E1 only**, behind gate G-E1 |

- **Why the cross-dataset arm is not primary:**
  - The sensor sets differ. The common set is T24, T30, T50, P2, P15, Ps30, Nf, Nc, plus the settings alt, Mach, TRA.
  - The time units differ: C-MAPSS cycles vs N-CMAPSS flights, about 200 vs about 80 per life.
  - E1 would therefore use the common sensors and life-fraction targets. It is reported separately and never pooled into H1–H4.
- **In-domain references:** 13 (each domain trained and tested on itself).

## 5. Pipeline

- **Preprocessing:**
  - C-MAPSS: the 14 informative sensors (drop the constant 1, 5, 6, 10, 16, 18, 19) and 3 settings.
  - N-CMAPSS: 14 physical sensors (X_s) and 4 settings (W). Virtual sensors and health parameters are **not** model inputs, to avoid label leakage; health parameters are used only to check the fault metadata.
  - N-CMAPSS is aggregated per flight (mean of each flight's samples, plus the mean over the cruise phase). This follows RUL-DiT and PM-07 practice, keeps CPU cost low and gives about 70–90 cycles per engine.
- **Labels:** piecewise RUL. Cap 125 for C-MAPSS (130 in a sensitivity check, the RUL-DiT value) and 65 for N-CMAPSS (the RUL-DiT value). Window length L = 30 cycles for C-MAPSS and 20 flights for N-CMAPSS. These values are fixed now and **not tuned on targets**.
- **Normalisation factor N (all fitted on source training units only, no target statistics):**
  - **N1** — global min–max on source training data (the RUL-DiT protocol).
  - **N2** — operating-condition-wise z-score:
    - C-MAPSS: k-means on the source settings (k = 6 for multi-condition sources).
    - N-CMAPSS: bins of altitude × Mach × TRA.
    - Each target window is mapped to its nearest **source** condition cluster. A target condition far from all source clusters stays unmatched and counts towards coverage.
  - **N3** — reference only, transductive: target-batch standardisation (label-free but uses target feature statistics). It is reported to connect with RUL-DiT Table 12, and is not part of H1–H3.
- **Models (CPU-friendly, standard, no new architecture):**
  - **M1** LightGBM on window summary features (last value, mean, slope, std per sensor).
  - **M2** a small 1D-CNN (3 conv layers, about 30k parameters).
  - **M3** a small LSTM (1 layer, 32 units).
  - **M0** reference: a constant-mean predictor, as the floor.
  - All hyperparameters are fixed in advance from common defaults, with early stopping on **source** validation units only.
- **Seeds:** 5 per (source, model, normalisation). Unit-level source split: 80 % train, 20 % validation.
- **Target evaluation:**
  - Zero-shot: the source model is evaluated on **all** units of the target.
  - In-domain reference RMSE_tt: unit-grouped 5-fold cross-validation **on the target**, so that every target unit gets an out-of-fold in-domain prediction. Both numbers are then on the same units.
- **Metrics:** RMSE (primary), NASA Score and MAE (secondary). All are computed on every window. Last-window RMSE for C-MAPSS is a sensitivity check.

## 6. Outcomes and equations

- **Normalised transfer gap** (removes the target's own difficulty):
  R(s→t) = log( RMSE_{s→t} / RMSE_{t→t} ).
  A value of 0 means "as good as training on the target".
- **Asymmetry**, defined for unordered pairs:
  A(s,t) = R(s→t) − R(t→s).
  Raw-RMSE asymmetry is also reported, but it is confounded by target difficulty.
- Each is averaged over seeds, with a bootstrap 95 % CI over seeds × target units.

## 7. Shift measures (computed before deployment, label-free)

Rules for these measures:
- They use source training data, documented metadata, and **unlabelled** target features from the first observed cycles or the whole target feature stream.
- They **never use target RUL or target life lengths.**
- Every directed measure is computed in the source's normalised space, so it is not symmetric.

| Code | Measure | Directed? | Notes |
|---|---|---|---|
| D1 | **Operating-condition coverage**: share of target cycles whose settings lie within the source support (kNN distance ≤ the source's 95th-percentile within-source kNN distance) | yes | main candidate mechanism |
| D2 | **Feature MMD** (RBF kernel, median heuristic) and **sliced Wasserstein-1** between source and target sensor features | weakly (via the source scaler) | standard distance baseline |
| D3 | **Out-of-range fraction**: share of target feature values outside the source's [min, max] under N1 | yes | the RUL-DiT failure mechanism |
| D4 | **Fault-relation code** from metadata: identical / source ⊃ target / source ⊂ target / partial overlap / disjoint | yes | tests the RUL-DiT explanation |
| D5 | **Complexity deltas** (Yu et al.'s rule): Δ number of conditions, Δ fault components, Δ flight classes (source − target) | yes | tests the qualitative rule quantitatively |
| D6 | **Early-life (healthy-state) distance**: MMD between each domain's first 10 cycles | weakly | label-free, known early in deployment |
| D7 | **Ensemble disagreement**: SD of the 5 seed predictions on target windows | yes | label-free model-side baseline |
| D8 | **Domain-classifier accuracy** (proxy A-distance, logistic regression) | no | standard transferability baseline |
| O1 | *Oracle, post hoc only*: life-length ratio, degradation-stage mismatch (EviAdapt's idea) | — | **explanation only, never in a predictive model**, because they need target labels |

## 8. Analysis plan

1. **Descriptive:** heatmaps of RMSE_{s→t} and R for each model and normalisation; the asymmetry matrix A.
2. **H1 (asymmetry):**
   - Fit R ~ source + target (two-way additive model, separately for each block × model under N1).
   - The antisymmetric residual component is the direction effect.
   - Test statistic: sum of squared A. Null distribution: 10,000 permutations that swap direction within each pair, preserving the seed structure.
   - Primary: M1 and M2 under N1, pooled over blocks with a block indicator.
3. **H2 (prediction):**
   - Pre-specified model: R ~ D1 + D3 + D2(MMD) + D4 + block, fitted on pair-level means.
   - Alternatives for reporting: ridge regression and a linear mixed model with random source and target intercepts.
   - Validation: **LOTO**. For each of the 13 targets, fit on pairs not involving that target and predict its incoming pairs. Also leave-one-source-out (LOSO).
   - Primary statistic: LOTO Spearman ρ between predicted and observed R, compared with MMD-only and null (intercept plus block), using a paired bootstrap over targets.
   - Because there are only 12 C-MAPSS pairs, C-MAPSS is not analysed alone; it is pooled with a block term and shown as a panel.
4. **H3:**
   - (a) Binomial sign test: does sign(A) equal sign(ΔD1) more often than 50 %, over the 42 unordered pairs (N1, M1/M2)?
   - (b) Coefficient of the D4 level "source ⊃ target" in a model that already contains D1 and D3. Equivalence bound: ±0.1 on the log scale.
5. **H4:** Wilcoxon signed-rank test on |A| for N1 vs N2, paired over unordered pairs.
6. **Practical output:**
   - A pre-deployment **risk flag**: a pair is "risky" if RMSE_{s→t} > 2 × RMSE_{t→t}, i.e. R > ln 2. The threshold is fixed now.
   - Classifier: logistic regression on D1, D2, D3, D4. Report LOTO AUROC and the decision curve against "always deploy" and "never deploy".
   - A one-page checklist for practitioners.
7. **Multiplicity:** Holm correction across the five primary tests (H1, H2, H3a, H3b, H4). Everything else is labelled exploratory.
8. **Dependence caveat:** pairs share sources and targets. The random effects and the LOTO/LOSO splits handle this; the effective n is reported. No claim relies on p-values from treating 84 pairs as independent.

## 9. Stop rules and gates

- **S1, sanity pilot:** M1 and M2 in-domain on FD001 and DS01 must be in a plausible range (FD001 RMSE ≤ 20 with cap 125; DS01 near the PM-07 values). Otherwise fix the pipeline before any transfer run. The pilot is one Kaggle CPU session.
- **S2, leakage:** assert that no target statistic enters N1 or N2, that the shift measures never touch target RUL, and that unit IDs are disjoint within each source split. Checked automatically and logged.
- **S3, data:** if any N-CMAPSS subset fails to load or has fewer than 5 complete units, drop it and record the reason. Below 6 N-CMAPSS domains, stop and ask the first author.
- **S4, H1 null:** if the direction effect is within seed noise, stop and report to the first author before any drafting. The paper would then become a "the asymmetry is mostly target difficulty" note, and the first author decides.
- **S5, compute cap:** if the main run passes 25 Kaggle CPU hours, drop M3 (LSTM) and keep M1 and M2.
- **S6, no peeking:** no hyperparameter or measure is changed after transfer results are seen. Any change is logged as a deviation (D1, D2, …) and needs the first author's approval.
- **S7, novelty re-check** immediately before Draft 1.
- **G-E1:** the cross-dataset exploratory arm runs only after the primary results and with the first author's separate yes.

## 10. Compute estimate (Kaggle CPU, no GPU)

- **Training jobs:** 13 sources × 3 models × 2 source-only normalisations (N1, N2) × 5 seeds = **390**. N3 needs no retraining because it only changes target scaling. Each trained model is evaluated on all its targets: 12 or 8 within its block.
- **In-domain cross-validation references:** 13 domains × 3 models × 5 folds × 5 seeds = 975 small fits.
- **Cost per fit (estimated):**
  - M1 LightGBM: under 30 s.
  - M2/M3 on C-MAPSS: about 1–3 min (about 15–50k windows).
  - M2/M3 on per-flight N-CMAPSS: under 1 min (about 1k windows).
- **Total:**
  - About 6–10 CPU hours for training and cross-validation.
  - About 1 hour for the shift measures (MMD subsampled to 2,000 points per domain).
  - About 1 hour for analysis and figures.
  - **Estimate about 8–12 Kaggle CPU hours** in 2–3 sessions under 12 h each, plus a 1-hour pilot.
- **Local:** design, analysis notebooks and figures only. Local tests stay under 2 GB (C-MAPSS FD001 only).
- **Reuse:** the PM-07 loader for N-CMAPSS (GitHub `jobinvargheset/ncmapss-protocol-sensitivity`, Zenodo 10.5281/zenodo.25116303).

## 11. Figure plan (planned before Draft 1; plain academic style, no rounded AI-looking flowcharts)

1. **Fig. 1, domain map:** a 2-D embedding of the 13 domains (operating-setting distributions, MDS on pairwise D2). Points are labelled. Directed arrows for the 20 most asymmetric pairs, coloured by A. Straight lines and square markers.
2. **Fig. 2, transfer matrices:** 13 × 13 block heatmaps of RMSE and normalised R (M2, N1), with the in-domain diagonal outlined. A companion antisymmetric A matrix uses a diverging palette.
3. **Fig. 3, 3-D operating-envelope plot:** altitude × Mach × TRA point clouds for two contrast pairs (FD001↔FD002 and DS01↔DS03). The source support is a translucent hull and uncovered target points are highlighted. This shows coverage, our candidate mechanism.
4. **Fig. 4, explanation:** a 3-D response surface of fitted R over (D1 coverage, D2 MMD) with the 84 pair points, plus partial-dependence panels.
5. **Fig. 5, prediction:** LOTO predicted vs observed R scatter, with points labelled by pair and a ρ comparison bar chart (full model vs MMD-only vs null).
6. **Fig. 6, direction:** A(s,t) against ΔD1 with sign quadrants. The 6 C-MAPSS pairs are marked, including the RUL-DiT contradiction FD003→FD001 vs DS03→DS01.
7. **Fig. 7, normalisation:** a slope chart of |A| under N1 → N2 → N3 for each pair.
8. **Fig. 8, engine-level example:** RUL trajectories (truth vs prediction, seed band) for one engine under its good and bad direction.
9. **Fig. 9, risk flag:** LOTO ROC and decision curves.
10. **Equations box in the Methods text** (not a figure): R, A, D1, D3, MMD.

**Tables:**
- T1: domains and metadata.
- T2: in-domain references against published values.
- T3: H1–H4 results.
- T4: LOTO prediction metrics.
- T5: the checklist.

## 14. How this differs from PM-07 and PM-09

| | PM-07 (at IJPHM) | PM-09 (at AST) | This study |
|---|---|---|---|
| Question | How much do evaluation-protocol choices change the in-domain N-CMAPSS scores? | Do physics-informed models generalise better to unseen **flight classes within** a subset? | Why is **source-only transfer between subsets** good in one direction and bad in the other, and can we predict it before deployment? |
| Shift studied | none (protocol variation) | flight class, within subset | subset → subset (different conditions and faults), both directions, both datasets |
| Unit of analysis | protocol cell | model × held-out class | ordered source–target pair (84) |
| Output | protocol guidance | model-family comparison | pre-deployment shift measures, risk flag, mechanism test |

- PM-07 and PM-09 are cited. Shared code (the PM-07 loader) is credited.
- No result from them is reused as a result here.

