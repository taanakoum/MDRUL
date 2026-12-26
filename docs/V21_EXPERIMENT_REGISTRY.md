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

## V21-N1 Does the predicted usefulness choose anything?

- **Handbook:** 16.6.1, 6.11. **Registered** 2026-12-26, before any trained network was intervened on.
- **Networks:** arm `full` (and `c_value_only`, `g_quality` when trained), all inner roles, parameters frozen. Validation tool only.
- **Interventions, each replayed through the whole trajectory:** usefulness shuffled among the tool's own events within source,
  third of its recorded exposure and pattern of new sources (20 draws); integrity shuffled the same way; usefulness zero;
  usefulness with opposite sign; equal weights; integrity and age only. Upper bound: at every query the best of three
  forecasts that trust one source only, chosen with the outcome (not attainable).
- **Reported:** change in NLL and MAE per tool, mean absolute change of the forecast, share of queries where the sign of the
  predicted usefulness agrees with the measured gain, and the headroom of the bound.
- **Reading:** if shuffling changes nothing and the bound shows headroom, the gate is unused; if the bound shows none, the
  sources are redundant. Synthetic positive control: a workshop in which only a quality flag tells which source is right.
- **Paths:** loss of the force recording split into total, neural-only and physical-forecast-only effect, with the interaction.

## V21-N2 Does repeating a source add evidence?

- **Handbook:** 16.6.2, 6.5. **Registered** 2026-12-26.
- **Views of the same recordings:** the report delivered again word for word; the report in its second wording; a second
  recording of the same pass with a new identity and slightly different values (its moderately noisy copy); the parent recording
  deleted at its source; only its delivery lost.
- **Requirement:** the repeated report changes no output by more than 1e-6 relative. The second recording must be able to change
  the state. Paraphrase drift is reported as measured.

## V21-N3 What identifies the speed of a tool?

- **Handbook:** 16.6.3, 7.10. **Registered** 2026-12-26.
- **Posteriors at the same prefixes (25%, 50%, 75% of the recorded passes):** survival only, force only, photo only, both.
- **Question:** which of them ranks the validation tools by the wear they gain per 100 s after the prefix? Because each role has
  one validation tool, ranks are taken within an outer fold's four roles and pooled over folds.
- **Wear controls on the same later readings at the same position:** last reading at that position; population curve with
  position offsets; the same with a tool-specific slope from the readings so far; independent slopes per position; a Kalman
  filter with level, slope and offsets; and the network's level and rate, which never saw a reading of the tool. Position
  labels shuffled within tool as the negative control.

## V21-N4 Is usefulness a property of the source or of the forecaster?

- **Handbook:** 16.6.4. **Registered** 2026-12-26.
- **Compared:** measured gains on the same tools, replays and queries by the full and by the compact teacher (rank correlation per
  source); usefulness learned from one teacher judged against gains of the other; computing time of both.

## V21-N5 Is the forecast coherent, or only quiet?

- **Handbook:** 16.6.5, 9.7. **Registered** 2026-12-26, before scoring.
- **Paths:** `full`; its fixed-gain filter (M3, gain chosen on other tools); arms without revision terms, with the point penalty,
  with unconditional transport, with the evidence-gated term.
- **Compared at the same number of false warnings per tool** (threshold set on the other tools) and on the same queries: warning
  delay, missed ends, implied-end steps of the updates with and without news, log score of each update against the transported
  previous forecast, separately for informative and uninformative updates, zero drift and the Brier identity.
- **Failure:** fewer revisions with a worse log score at informative updates.

## V21-N6 What does the time-band adjustment add?

- **Handbook:** 16.6.6, 8.9. **Registered** 2026-12-26.
- **Compared on identical inputs:** `full`, no adjustment (`f1110`), one adjustment (`t_single`), global offsets (`t_global`), bounds 1
  and 4, bands 20% earlier and later, temperature (scale fitted on other tools), smooth hazard reshaping, the discrete-time
  hazard control and the refinement network of V21-K1.
- **Reported:** log score, Brier score at 100, 300 and 600 s, number of tools and queries that end inside each band. The bands
  are not chosen again after the shifted versions are seen.

## V21-N7 How many new tools would confirm the main contrasts?

- **Handbook:** 16.6.7. **Registered** 2026-12-26.
- **Method:** per-tool paired differences of this study are resampled with the observed variance, a share of censored tools (0, 20%)
  and a shift between operating strata (0, half a standard deviation); the effect is shrunk by 0, 25 and 50% because it was found
  on the tools that chose it. Smallest number of tools with 80% power of a two-sided 5% signed-rank test, up to 200.

## V21-Q1 Replacement decisions

- **Handbook:** 14. **Registered** 2026-12-26, before scoring. Costs are illustrative units, not plant costs.
- **Costs:** planned replacement 1, unplanned end c in (2, 5, 10, 20), reference 10; unused life costs 0 or 1 per mean life.
- **Policies, decided at every pass end, first replacement ends the record:** age (best on the fit tools for that c), mean life,
  mean forecast below 300 s, 20% quantile below 300 s, P(end within 300 s) of at least 1/c, the same with a threshold from 0.05
  to 0.95 chosen on the other validation tools, risk before the next pass, estimated wear at the next pass of at least 110 um,
  last measured wear plus the usual step (needs measurements). Replacement at once, and at the next pass end.
- **Reported:** cost per lifecycle and per 1000 s cut, life used, missed ends, lead time, premature replacements, warnings.
- **Abstention:** error against share of forecasts kept, ordered by interval width, distance from the fit tools, state entropy,
  acquisition flags and (with several seeds) disagreement; threshold for 80% kept chosen on other tools.

## V21-Q2 When is it worth taking a photo?

- **Handbook:** 14.1. **Registered** 2026-12-26, before scoring.
- **Response model:** wear below 60, 60 to 90, from 90 um, given the state before the photo; soft counts of the fit tools plus 0.5.
- **Approximation:** the photo speaks about the state only. Component masses after the time-band adjustment, their own truncated
  distributions; for a delay, transported by survival, the state moved by the fitted chain. Averaging over the results must give
  back the forecast without a photo (tolerance 1e-9). The chain's own state masses are logged against the transported ones.
- **Simulation:** a photo exists only where one was recorded; without a request neither tool nor chip photo reaches the network, and
  the whole recording is replayed. Costs per photo 0.02, 0.05 and 0.1 of a planned replacement; delay 0 and 1 pass; at most
  5 photos or no limit.
- **Policies:** none, all, every fourth pass, interval width, risk between 0.5/c and 1/c, expected value. Bound: replacement at
  the last pass before the end without any photo.
- **Validation:** log score of the predicted wear class against its frequency; predicted against realized change of the 300 s risk.

## V21-X1 MATWI: does the design hold on a second dataset, and do known cutting conditions help?

- **Handbook:** 2.2.6, 2.3, 4.2, 7.2, 13. **Registered** 2026-12-26, before any MATWI network was trained and before any MATWI score.
- **Endpoint:** end of the recording (`end_of_recorded_cutting_v1`), an administrative end and not a failure. No maintenance claim follows
  from it. MATWI is trained and scored apart from Nonastreda and never averaged with it.
- **Roles:** the five released outer folds, their four inner folds, WP09's own choice of the monitor tool. Inner roles only, seed 0. Set17
  is one unit.
- **Arms:** `full`; `f0000`; `cut` (one change: the 8.192 s window ends with the last cutting block); `settings` (one change: speed, feed
  and depth are read); `cut_settings`; `l_none`; `wear200` (endpoint: first reading of at least 200 um, interval or censored). Controls on
  the same roles and views: the seven physical baselines of V21-B0, for both windows.
- **Views:** the nine monitor views, WP05's 16 views, the severity curves.
- **Primary measures:** undamaged NLL and MAE of the mean for `cut` and `settings` against `full`; error of the next wear reading; rank of the
  fitted speed of a tool against its measured wear rate, with and without settings.
- **Screens and intervals:** as in V21-F1, over 17 tools.
- **Reading fixed now:** `settings` is supported only if it lowers NLL on tools whose settings lie inside the range of the fit tools as well.
  With 8 or 9 fit tools and three settings that vary together with the material, a gain is an association, not an effect of speed or feed.
- `wear200` is scored by the likelihood of its intervals and censored ends, never by an absolute error.
