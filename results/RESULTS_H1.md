# H1 results and stop rule S4 (23 Dec 2026)

Main run v2 (`jobinvarghese1/rtd-main-rul-transfer-direction` v2): all 1,040 jobs done in 3.4 h, 1,008 pair cells.
Analysis: `code\analysis_h1.py`, as fixed in DEVIATIONS.md CLAR-1. Output: `kaggle_output\main_v2\results\h1_*.{json,csv}`.

## Primary H1 (M1 + M2, N1, both blocks, 42 unordered pairs per model)
- T = 8.89. Seed-level sign-flip permutation p < 0.0001 (10,000 permutations).
- **S4 does not fire:** the direction effect is well outside seed noise.

## Secondary: is it a pair-specific direction effect, or source quality + target difficulty?
Antisymmetric residual of the additive model R ~ source + target, same seed-level null:

| | C-MAPSS | N-CMAPSS |
|---|---|---|
| M1 | p = 0.055 | p = 0.64 |
| M2 | p = 0.0025 | p = 0.52 |

- **N-CMAPSS:** the asymmetry is almost fully explained by additive main effects.
  - Some sources transfer well everywhere: DS06, DS05, DS03 (mean R about 0).
  - Some sources transfer badly: DS04 (fan only, no flight class 1) and DS02 (mean R about 0.45).
  - Some targets are hard to reach: DS01 and DS08c.
  - There is no evidence of an extra pair-specific direction effect.
- **C-MAPSS:** a pair-specific component remains for M2 and is borderline for M1. Only 6 pairs, so this is weak evidence.

## C-MAPSS check against RUL-DiT and Yu et al. (M1, N1, RMSE)
- FD003->FD001 13.3 vs FD001->FD003 17.9. Same direction as RUL-DiT (3.87 vs 14.74) and Yu et al. (15.5 vs 39.3).
- Single-condition -> six-condition sources are the worst: FD001->FD002 42.4, FD003->FD002 50.0.
  - The reverse directions are far better: FD002->FD001 23.4, FD004->FD003 21.0.

## Early signal for H4 (descriptive only; the formal test is not run yet)
- Median |A| is larger under N2 than N1 on C-MAPSS: M1 0.81 vs 0.25, M2 0.55 vs 0.17.
- H4 predicted the opposite.

## Implication for the paper's framing
The answer to "does direction matter?" is yes. On N-CMAPSS, the useful explanation is "which source is general and which target is hard", not a pair-specific direction rule. This is more a reframing than a null.
