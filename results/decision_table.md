# Which retraining policy is best, and when?

Best = lowest mean regret versus the hindsight oracle (pp) among never-retrain, periodic, ADWIN, drift, perf., paced drift, paced perf. and the RCCDA-style trigger. Unit = stream segment (regret averaged over the other factors). `A ~ B` = the two are within 0.25 pp. **Clear** = the 95% bootstrap CI of (runner-up minus best) excludes 0; it is exploratory because the best policy was chosen from the same data. Extended experiments (31 real segments, 50 synthetic streams) unless stated; cells show label delay L = 0 / 2 / 4.


## Drift dynamics (synthetic)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| stationary | 5 | Periodic ~ RCCDA-style (0.38) ? | Periodic ~ RCCDA-style (0.33) ? | RCCDA-style ~ Paced drift (0.35) ? | 0.38 | +0.04 (Paced drift) |
| virtual | 5 | Paced drift ~ Never retrain (0.35) ? | Never retrain ~ ADWIN (0.36) ? | Never retrain ~ ADWIN (0.36) ? | 0.41 | -0.07 (Paced drift) |
| single | 5 | Drift (0.57) ? | Paced perf. ~ Perf. (0.52) ? | Paced perf. ~ Perf. (0.51) ? | 2.84 | -0.49 (Paced drift) |
| abrupt | 5 | Paced drift ~ Drift (2.89) ? | ADWIN (2.33) | ADWIN (1.91) | 3.76 | -0.86 (Paced drift) |
| concept | 5 | RCCDA-style (3.26) ? | ADWIN (2.36) | ADWIN (1.74) | 3.9 | -0.30 (Paced perf.) |
| frequent | 5 | Never retrain (1.6) | ADWIN (1.1) | ADWIN (1.8) | 3.59 | -1.32 (Paced perf.) |
| gradual | 5 | Paced drift (1.59) | Paced drift ~ ADWIN (1.7) ? | Never retrain (1.22) ? | 2.11 | -0.52 (Paced drift) |
| incremental | 5 | Paced perf. ~ Perf. (1.15) ? | RCCDA-style ~ Periodic (1.12) ? | RCCDA-style ~ Periodic (1.04) ? | 1.19 | -0.04 (Paced perf.) |
| seasonal | 5 | ADWIN (1.02) ? | Never retrain (0.98) ? | Drift ~ Never retrain (1.07) ? | 4.02 | -2.61 (Paced perf.) |
| recurring | 5 | ADWIN ~ Paced perf. (2.03) | ADWIN (0.91) | ADWIN ~ Never retrain (0.77) | 3.94 | -1.71 (Paced perf.) |

## Real stream

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| electricity | 5 | Paced perf. ~ Paced drift (4.96) ? | Paced perf. ~ ADWIN (5.38) ? | ADWIN (5.37) ? | 6.63 | -1.68 (Paced perf.) |
| covertype | 9 | Periodic (5.99) | Periodic (6.75) ? | Periodic (7.08) ? | 5.99 | +1.47 (Paced drift) |
| airlines | 8 | Paced perf. ~ RCCDA-style (2.87) ? | ADWIN (2.88) ? | ADWIN (3.07) | 3.62 | -0.76 (Paced perf.) |
| weather | 3 | Never retrain ~ ADWIN (2.02) ? | Never retrain ~ ADWIN (1.76) ? | Never retrain ~ ADWIN (1.76) ? | 2.31 | +0.26 (Paced perf.) |
| rialto | 6 | Never retrain (9.91) ? | Never retrain (8.5) ? | Never retrain (8.46) | 15.46 | -4.83 (Paced drift) |

## Concept vs. no concept drift

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| no concept drift (stationary, virtual) | 10 | Paced drift ~ Periodic (0.38) ? | Periodic ~ RCCDA-style (0.35) ? | Periodic ~ RCCDA-style (0.37) ? | 0.4 | -0.01 (Paced drift) |
| concept drift (8 other synthetic types) | 40 | RCCDA-style ~ Drift (2.45) ? | Drift ~ Paced perf. (2.4) ? | Drift (2.54) ? | 3.17 | -0.28 (Paced drift) |

## Overall

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| real (31 segments) | 31 | Paced drift (6.56) ? | Drift ~ Paced drift (6.65) ? | ADWIN (6.77) ? | 6.96 | -0.40 (Paced drift) |
| synthetic (50 streams) | 50 | RCCDA-style ~ Drift (2.04) ? | Drift ~ Paced perf. (2.01) ? | Drift (2.12) ? | 2.62 | -0.23 (Paced drift) |

## Budget K (real)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| K=2 | 31 | Paced drift (5.98) ? | Periodic ~ Drift (6.29) ? | Periodic (5.89) ? | 7.02 | -1.04 (Paced drift) |
| K=4 | 31 | Paced drift (6.75) ? | Drift (6.63) ? | ADWIN (6.58) ? | 7.12 | -0.38 (Paced drift) |
| K=8 | 31 | RCCDA-style (6.36) ? | Drift ~ Paced perf. (6.99) ? | ADWIN (6.5) ? | 6.73 | -0.09 (Paced perf.) |

## Deployment delay D (real)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| D=0 | 31 | Paced drift ~ RCCDA-style (6.46) ? | Paced drift ~ Drift (7.22) ? | Drift ~ Periodic (6.93) ? | 7.11 | -0.65 (Paced drift) |
| D=1 | 31 | Paced drift ~ Periodic (6.59) ? | Drift (6.74) ? | Paced perf. ~ Drift (6.98) ? | 6.78 | -0.19 (Paced drift) |
| D=2 | 31 | Paced perf. ~ Paced drift (6.44) ? | Drift ~ Paced perf. (6.61) ? | ADWIN ~ Drift (6.61) ? | 7.0 | -0.57 (Paced perf.) |
| D=4 | 31 | ADWIN (5.49) ? | Drift ~ Paced drift (6.02) ? | ADWIN (6.03) ? | 6.94 | -0.65 (Paced perf.) |

## Budget K (synthetic)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| K=2 | 50 | RCCDA-style ~ Drift (2.02) ? | Paced perf. ~ RCCDA-style (2.0) ? | RCCDA-style ~ Drift (2.03) ? | 2.62 | -0.38 (Paced perf.) |
| K=4 | 50 | Drift ~ Perf. (2.36) ? | Drift ~ Perf. (2.01) ? | Drift ~ Paced drift (2.13) ? | 2.52 | -0.05 (Paced drift) |
| K=8 | 50 | RCCDA-style (1.61) | Drift ~ Perf. (1.99) ? | Drift (2.15) ? | 2.71 | -0.78 (Paced drift) |

## Deployment delay D (synthetic)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| D=0 | 50 | RCCDA-style (1.9) | Paced perf. ~ Perf. (1.29) ? | RCCDA-style ~ Paced perf. (1.81) ? | 2.69 | -0.27 (Paced drift) |
| D=1 | 50 | RCCDA-style ~ Drift (1.83) ? | Drift ~ Paced perf. (1.87) ? | Drift (1.93) | 2.66 | -0.46 (Paced drift) |
| D=2 | 50 | Drift ~ RCCDA-style (1.93) ? | Drift (1.71) | Drift ~ ADWIN (2.18) ? | 2.58 | -0.29 (Paced drift) |
| D=4 | 50 | Perf. ~ Paced perf. (1.89) ? | Drift ~ ADWIN (2.27) ? | Drift (2.17) ? | 2.53 | -0.57 (Paced perf.) |

## Cost of staleness (real, tertiles of never-retrain regret at L=0)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| low (0.6-5.6 pp) | 11 | Drift ~ Never retrain (2.76) ? | Never retrain ~ Drift (2.53) ? | Never retrain (2.45) ? | 3.65 | +0.12 (Paced perf.) |
| medium (5.8-12.6 pp) | 10 | ADWIN (7.19) ? | Drift ~ Never retrain (7.61) ? | Paced perf. ~ Perf. (7.16) ? | 10.12 | -2.20 (Paced drift) |
| high (12.8-35.5 pp) | 10 | Periodic (7.44) ? | Periodic (7.66) ? | Periodic (7.44) ? | 7.44 | +0.81 (Paced drift) |

## Cost of staleness (synthetic, tertiles of never-retrain regret at L=0)

| Level | n | Best at L=0 | Best at L=2 | Best at L=4 | Periodic regret (L=0) | Paced best vs periodic (L=0, pp) |
|---|---:|---|---|---|---:|---:|
| low (0.0-1.6 pp) | 17 | ADWIN ~ Never retrain (0.81) ? | Never retrain ~ ADWIN (0.73) ? | Never retrain ~ Drift (0.85) ? | 1.84 | -0.92 (Paced perf.) |
| medium (1.6-4.1 pp) | 16 | ADWIN ~ Perf. (2.43) ? | ADWIN (1.44) ? | ADWIN ~ Never retrain (1.41) ? | 3.26 | -0.68 (Paced perf.) |
| high (4.3-10.4 pp) | 17 | RCCDA-style (2.0) ? | Paced perf. ~ Perf. (1.82) | RCCDA-style ~ Paced perf. (1.8) ? | 2.78 | -0.05 (Paced drift) |

## Data window (real)

| Level | n | Best | Runner-up | Margin (pp) | Clear | Periodic | Best paced (regret) |
|---|---:|---|---|---:|---|---:|---|
| W=3, boosting (paper) | 15 | Paced drift (5.62) | Periodic | 0.32 | no | 5.93 | Paced drift (5.62) |
| W=5 | 15 | Periodic ~ RCCDA-style (4.89) | RCCDA-style | 0.15 | no | 4.89 | Paced perf. (5.27) |
| W=10 | 15 | Periodic (3.78) | Paced perf. | 0.34 | no | 3.78 | Paced perf. (4.13) |

## Data window (synthetic)

| Level | n | Best | Runner-up | Margin (pp) | Clear | Periodic | Best paced (regret) |
|---|---:|---|---|---:|---|---:|---|
| W=3, boosting (paper) | 30 | ADWIN ~ Perf. (2.03) | Perf. | 0.08 | no | 2.42 | Paced perf. (2.13) |
| W=5 | 30 | Perf. ~ Paced perf. (1.94) | Paced perf. | 0.04 | no | 2.45 | Paced perf. (1.97) |
| W=10 | 30 | Perf. ~ Paced perf. (1.41) | Paced perf. | 0.03 | no | 2.89 | Paced perf. (1.44) |

## Learner (real)

| Level | n | Best | Runner-up | Margin (pp) | Clear | Periodic | Best paced (regret) |
|---|---:|---|---|---:|---|---:|---|
| logistic regression | 15 | Periodic ~ Paced drift (5.66) | Paced drift | 0.25 | no | 5.66 | Paced drift (5.91) |

## Learner (synthetic)

| Level | n | Best | Runner-up | Margin (pp) | Clear | Periodic | Best paced (regret) |
|---|---:|---|---|---:|---|---:|---|
| logistic regression | 30 | ADWIN ~ Perf. (2.05) | Perf. | 0.0 | no | 2.49 | Paced perf. (2.08) |

`?` after a cell = not clear (CI of the gap to the runner-up includes 0).


## Cost of a false alarm (synthetic streams, L = 0)

Mean cost of one forced false-alarm retrain, in pp of accuracy: K=2: 0.67, K=4: 0.26, K=8: 0.1. The cost falls as the budget grows, which is why the K rows above matter.

Share of live retrains that were wasted (gain below 1 pp) and mean alarms with no accuracy drop (L = 0):

| Policy | wasted share, real | wasted share, synthetic | alarms with no drop, real | alarms with no drop, synthetic |
|---|---:|---:|---:|---:|
| Periodic | 0.39 | 0.62 | n/a | n/a |
| ADWIN | 0.34 | 0.17 | 0.73 | 0.22 |
| Drift | 0.41 | 0.36 | 1.13 | 1.65 |
| Perf. | 0.32 | 0.15 | n/a | n/a |
| Paced drift | 0.42 | 0.51 | 1.52 | 2.52 |
| Paced perf. | 0.31 | 0.2 | n/a | n/a |
| RCCDA-style | 0.37 | 0.39 | 1.66 | 1.73 |

n/a: periodic logs no alarms, and the performance triggers fire only after a drop above 5 pp, so a no-drop alarm is impossible by construction. Counts are per run, so policies that retrain more often have more.
