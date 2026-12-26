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

## V21-F0 Pilot: the complete course on real recordings

- **Handbook:** 11.3 step 6, 17 (first integrated milestone).
- **Run:** arm `full`, seed 0, outer fold 0, four rotations. Registered 2026-12-26 before its forecasts were scored.
- **Checks:** every stage ends with finite losses and an accepted epoch; time and memory per stage; the trace of handbook 17
  (duplicate report, missing force, delayed inspection, no new observation) on the monitor tool. Its four roles are also part
  of V21-F1, so nothing is chosen from their scores. A code change after this point starts a new code folder and is recorded.

## V21-F1 Factorial screening (all 16 cells)

- **Handbook:** 12.1 to 12.4, 12.6. **Registered** 2026-12-26, before any V2.1 network forecast was scored.
- **Arms:** `full` and `f0000` to `f1110` of `configs/v21_arms.yaml`. A: ridge against age-only start. B: wear progression and
  shared speed against levels only. C: predicted usefulness and withheld-evidence revision against integrity and novelty.
  D: time-band adjustment against none.
- **Roles:** 10 outer folds x 4 rotations, seed 0, 40 trainings per cell. Outer test tools are not touched.
- **Views:** the nine monitor views, WP05's 16 views, and the severity curves (6 force, 4 photo).
- **Controls on the same queries:** `ridge/seconds`, `ridge/mean`, `age/lifetime`, `age/seconds` (V21-B0), the earlier
  `m4_repaired`, `m4_latest`, `wp09_A1`; each raw and with `filter_existing_m3` whose gain never comes from the tool scored.
- **Unit and order:** each tool is validation tool in several roles; its errors are averaged first, then tools count equally.
- **Primary measure of each factor:**
  A: undamaged MAE of the mean and CRPS. B: error of the next same-position wear reading and early-life NLL (first third of
  the queries). C: NLL over the outage views and the 90th percentile of absolute endpoint revisions between queries without
  new measurements, against the revision at informative inspections. D: mean positive error in the last 600 s and the Brier
  score at 300 s.
- **Contrasts:** main effect = mean over the eight one-bit pairs of the per-tool difference; two-way interactions as defined in
  12.4. 2,000 paired tool resamples, seed 0. All intervals are descriptive.
- **Screens (12.3), fixed now:** accuracy module, 3% lower equal-tool MAE than its parent; robustness module, 5% lower
  increase from undamaged to outage (if that increase is below 15 s, an absolute gain of 10 s in outage MAE). Flags: natural
  MAE or 90% interval score more than 2% worse, positive error in the last 600 s more than 5% worse.
- **Claim against simple controls:** accuracy only against the paired ridge under the same processing; likelihood only against
  `age/lifetime`, which had the best likelihood in V21-B0.
- **Finalists:** `full` in any case; the cell with the lowest criterion (half undamaged NLL, half mean of the altered monitor
  views) that raises no flag; `f0000`. A cell that is not promoted stays in the report.

## V21-M Mechanism checks (waves 3 and 4 of `configs/v21_arms.yaml`)

- **Handbook:** 12.5, 12.7, 6.11, 7.9, 8.8 to 8.10, 9.2, 9.3, 9.7, 10.4, 16.5, 16.6. **Registered** 2026-12-26.
- **Arms:** every arm of waves 3 and 4, each with one change from its named parent; same roles, seed and views as V21-F1.
- **Reading:** the arm's own intermediate measurement first (rank and retrieval for R-arms, wear error for D- and W-arms,
  integrity against simulated damage for G-arms, revisions for C- and S-arms), then the held-out forecast, both paired per tool.
  A mechanism whose intermediate measurement does not improve is reported as unsupported even if the forecast improves.
- **Order if time is short:** wave 3 before wave 4. An arm that has not run is reported as not run.

## V21-K1 Sequence and tree controls

- **Handbook:** 12.1. **Registered** 2026-12-26, before the controls were trained.
- **Arms:** GRU (64), causal convolution (3 layers, width 3, 64 channels, dilations 1, 2, 4), causal transformer (2 layers, 64,
  4 heads, 128), feed-forward single head; each on raw tokens averaged per source and on the aggregated numbers the ridge uses.
  200 survival trees (depth 3, at least 10 rows and 2 tools per leaf), discrete-time hazard on the same numbers, a network that
  refines the ridge distribution.
- **Training:** the same observed-data likelihood, AdamW 3e-4, dropout 0.1, 50 epochs at most, patience 10, same roles, same
  altered replays with half of the weight, same monitor criterion.
- **Rule:** the strongest control on the criterion of V21-F1 becomes "strongest same-input control" in every later table.

## V21-L1 How much depends on the fitted endpoint?

- **Handbook:** 2.2.2. **Registered** 2026-12-26.
- **Arms:** stored forecasts of V21-F1 scored against the released draws, leave-one-position-out fits, isotonic and
  position-offset wear curves; eligibility recomputed for each, common queries shown as well.
- **Reading:** does the order of `full`, `f0000`, `ridge/seconds` and `age/lifetime` survive? No arm is chosen from this.
