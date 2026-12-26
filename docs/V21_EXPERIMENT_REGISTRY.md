# V2.1 experiment registry

One entry per registered experiment. Question, arms and decision rule are written before the first score is read; results
are added below them and never edited afterwards. Numbers come from stored files; each result names its folder and commit.
Unless stated otherwise: Nonastreda, cohort `wear110`, inner roles only, equal weight per tool, exploratory (the ten tools
have been used for development since WP05, see `EXPOSURE.md`).

## V21-B0 Which distribution around the ridge point is the fair baseline?

- **Handbook:** 8.5, 8.6, 12.1 ("calibrated ridge").
- **Why now:** the first real smoke run showed an untrained forecast with a mean error near 5,800 s on the monitor tool of
  fold 0, inner0. The ridge itself is fine; its log-ratio errors have a spread of 1.2 to 1.7 because predictions clipped at
  1 s produce errors near 7 in log units (T1: 9 of 30 pass ends), and a lognormal with that spread has a mean about three
  times its median. The spread is a fitted constant, so these few events set it for the whole life of every tool.
- **Arms (same cross-fitted ridge, no network):** `ridge/none`, `ridge/median` (the handbook's reference), `ridge/mean`
  (mean-preserving), `ridge/seconds` (added: errors in seconds given a positive life, matched by mean and variance to the
  lognormal the experts correct), `age/median`, `age/seconds`, `age/lifetime` (conditional lifetime distribution).
- **Roles and views:** 10 outer folds x 4 inner rotations; the nine fixed monitor views of V21-D6.
- **Measures:** NLL, CRPS, 90% interval score, coverage and width, MAE of mean and median, raw and with
  `filter_existing_m3`, overprediction in the last 600 s, each per tool first.
- **Decision rule (fixed before scoring):** the network's starting distribution is the ridge arm with the lowest equal-tool
  NLL, half undamaged and half mean of the eight altered views (the criterion that also chooses epochs), unless its MAE of
  the mean is more than 3% worse than the best ridge arm's; then the next one. `ridge/median` stays a registered control arm
  of the full model whatever wins. The same treatment is applied to the age-only anchor (factor A off).

**Result (2026-12-26, `runs-v21/B0`, 280 forecast files, scores in `results/v21/B0.json`).** Seconds; mean over ten tools.

| Arm | NLL undamaged | NLL altered | Criterion | MAE mean | MAE median | MAE mean + M3 | CRPS | Interval score | Coverage | Width | Overprediction, last 600 s | Worst tool |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ridge/none | 9.170 | 9.153 | 9.161 | 3627 | 550 | 3639 | 932 | 20335 | 0.92 | 19862 | 1583 | T6 5791 |
| ridge/median | 9.169 | 9.152 | 9.160 | 5031 | 736 | 5041 | 1149 | 25591 | 0.92 | 25118 | 2020 | T6 9070 |
| ridge/mean | 9.521 | 9.496 | 9.508 | 550 | 1224 | 468 | 768 | 7305 | 0.92 | 6716 | 435 | T10 1274 |
| ridge/seconds | 8.342 | 8.369 | 8.356 | 545 | 550 | 472 | 394 | 3372 | 0.82 | 2083 | 593 | T10 1207 |
| age/median | 8.499 | 8.499 | 8.499 | 776 | 749 | 783 | 569 | 5880 | 0.89 | 5392 | 662 | T5 1768 |
| age/seconds | 8.714 | 8.714 | 8.714 | 719 | 737 | 748 | 522 | 4213 | 0.76 | 2525 | 764 | T10 1376 |
| age/lifetime | 8.310 | 8.310 | 8.310 | 725 | 708 | 743 | 521 | 4398 | 0.79 | 2626 | 697 | T5 1555 |

**Decision by the registered rule:** `ridge/seconds` starts the network (lowest NLL among ridge arms, MAE of the mean within
3% of the best). `ridge/median` stays as a control arm. The age-only anchor of factor A gets the same treatment.

**What else this shows.** The age-only lifetime distribution has the best likelihood of all (8.310) although its point error
is a third larger than the ridge's. A model has to beat both: the ridge on error and the lifetime distribution on likelihood.
Coverage of `ridge/seconds` is 0.82 for a nominal 0.90.
