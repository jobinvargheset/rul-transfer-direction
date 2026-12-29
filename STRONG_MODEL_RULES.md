# M4: stronger sequence model (rules fixed on 26 December 2026, before any M4 result)

Status: post hoc and exploratory. It was added because reviewers noted that the LSTM (M3) is no better than the
constant predictor on several N-CMAPSS subsets. All earlier results are known to us when writing these rules.

## Unchanged
Data, inputs, windows, RUL caps, N1 normalisation (with DEV-1 and DEV-3), source unit split (80/20, seeded),
in-domain unit-grouped 5-fold CV, seeds 0-4, R = ln(RMSE_s->t / RMSE_t->t).

## Model and selection
Three candidates: (A) dilated residual 1D-CNN, width 64; (B) the same, width 128; (C) 2-layer LSTM, 96 units.
AdamW (lr 1e-3, weight decay 1e-4), gradient clip 1.0, at most 120 epochs, patience 15.
For every training run the candidate with the lowest loss on the SOURCE validation units is kept.
The same rule is applied inside every CV fold. No target data and no target label is used for any choice.

## Fixed before the run
1. No further candidates or settings are tried after seeing M4 results. A crash or a non-finite loss may be fixed;
   any such fix is logged here.
2. Skill gate: M4 counts as competent on a domain if its in-domain RMSE is below 0.9 times that of M0.
3. Everything is reported, whatever the direction: M4 in-domain errors, H1 (direction beyond seed noise),
   the pair-specific F test, the additive model, source selection by MMD, and the raw-error view.
4. The primary tests with M1 and M2 stay as they are. M4 is shown beside them. If M4 disagrees with them,
   the paper says so and the affected claim is narrowed.
5. Only N1 is run, so H4 (normalisation) is not re-tested.
