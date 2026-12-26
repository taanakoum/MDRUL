# V2.1 requirements matrix

Source of authority: `docs/guide/MDRUL_V2_1_Audited_Handbook.md` (sha256 `176391ad…cd6d`), "HB" below.
Checked before every milestone. A status never rests on code alone:

NOT_STARTED, IN_PROGRESS, IMPLEMENTED (code exists), UNIT_TESTED, INTEGRATION_TESTED (runs inside the whole course),
EXPERIMENTALLY_EVALUATED (registered run scored), VALIDATED (evaluated and its acceptance rule met), FAILED_EXPERIMENT
(evaluated, claim not supported; kept), BLOCKED, NOT_APPLICABLE_WITH_JUSTIFICATION.

"Arm" names refer to `configs/v21_arms.yaml`; experiment IDs to `V21_EXPERIMENT_REGISTRY.md`; decisions (D) to
`V21_DECISIONS.md`. Kind: M mandatory, C comparison that the handbook requires, O optional or conditional.

Last audit: 2026-12-26, after the pilot, the controls K1 and with wave 1 running.

## A. Data, endpoints, replay

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| A01 | 2.1 | M | Tool lifecycle is the only statistical unit | `v21/training/roles.py`, `v21/evaluation/scores.py` | `test_v21_evaluation`, `test_v21_training` | all | UNIT_TESTED | equal-tool reduction in every loss and score |
| A02 | 2.2.1 | M | Released labels, folds and query IDs unchanged; streams never cut by a fitted crossing at inference | `data/release.py`, `v21/training/replays.py` (`whole`) | `test_manifest`, `test_v21_stages` | all | INTEGRATION_TESTED | training streams end at the endpoint, forecasts run to the last record |
| A03 | 2.2.2 | C | Label sensitivity: leave-a-block-out, isotonic and block-offset endpoint curves; common-prefix results | `data/endpoints.py` (`version`) | `test_outcomes` | L1 | IN_PROGRESS | released draws readable; isotonic and block-offset refits missing |
| A04 | 2.2.3 | M | 4 screening rotations, 9 for finalists, refit on nine, predict the tenth | `v21/training/roles.py`, `runs.py` | `test_v21_runs` | F1, F2 | INTEGRATION_TESTED | screening runs on real tools; refits tested on synthetic ones |
| A05 | 2.2.4 | M | Separate provenance of force, tool photo, chip photo, clock, clauses | `v21/data/root_ledger.py`, `clauses.py`, `events.py` | `test_v21_data` | S-series | UNIT_TESTED | |
| A06 | 2.2.4 | M | No workpiece image or derived clause anywhere | `data/provenance.py`, `v21/data/clauses.py` | `test_provenance`, `test_v21_data` | all | UNIT_TESTED | D-006 |
| A07 | 2.2.5 | M | Cutoff-safe class join with missing mask; class support shown before classification is reported | `v21/training/roles.py`, `targets.py` | `test_v21_training` | F1 | INTEGRATION_TESTED | classes follow the wear reading in 487 of 512 passes: no independent evidence |
| A08 | 2.2.6, 2.3 | M | MATWI: released folds, per-channel masks, Set17 grouped, recording end named as such | none | none | X1 | NOT_STARTED | raw data local; licence unconfirmed |
| A09 | 2.3 | C | MATWI physical threshold sensitivity (200 µm) | none | none | X1 | NOT_STARTED | |
| A10 | 2.4 | M | QIT-CEMC: audit, eight views as one acquisition, external use only | none | none | X2 | BLOCKED | data not available; owner's approval needed |
| A11 | 2.5 | M | Exact, interval, right-censored labels stored apart from inputs; audit table | `data/endpoints.py`, `v21/training/targets.py` | `test_outcomes`, `test_v21_training` | L1 | UNIT_TESTED | measured-crossing analysis still to run |
| A12 | 3 | M | Two clocks, event order, past forecasts never rewritten | `v21/data/streams.py`, `v21/evaluation/records.py` | `test_v21_streams`, `test_v21_evaluation` | all | UNIT_TESTED | wall time unknown in this release, marked so |
| A13 | 3, 6.5 | M | Ledger: ancestry, duplicates, feed loss versus source loss, consumption | `v21/data/root_ledger.py`, `streams.py` | `test_v21_data`, `test_v21_streams` | S2 | UNIT_TESTED | |
| A14 | 3, 6.8 | M | A log written after damage describes the damaged recording | `v21/data/events.py`, `clauses.py` | `test_v21_data` | S-series | UNIT_TESTED | |
| A15 | 4.2 | M | Tensor contracts, five quality values with known flags per source | `v21/data/streams.py`, `bank.py` | `test_v21_streams`, `test_v21_network.Contracts` | all | UNIT_TESTED | photo focus is being measured |
| A16 | 4.3 | M | Fit-only scalers, trailing 8.192 s window, frozen encoders, hashed caches | `data/features.py`, `v21/data/bank.py`, `factors.py` | `test_features`, `test_v21_data` | all | UNIT_TESTED | |
| A17 | 4.3.6 | O | MOMENT, DINOv2-B/14, E5 encoder swaps | none | none | E-swap | BLOCKED | owner's approval needed for encoder swaps |
| A18 | 4.2, D3 | M | Operating settings with known flags; effect on rates | `v21/data/regime.py`, `phase_generator.py` | `test_v21_data` | `d_regime` | UNIT_TESTED | one parameter set for all ten tools: nominal effect not identifiable; measured load and duration form the arm |

## B. Representation (P1 to P3)

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| B01 | 4.4 | M | Adapters, axis and pair descriptors, causal prefix reference | `v21/models/factors.py`, `data/reference.py` | `test_v21_network`, `test_features` | all | UNIT_TESTED | |
| B02 | 4.4 | M | 180-coordinate physical bypass | `factors.py` | `test_v21_network` | `e_no_bypass` | UNIT_TESTED | |
| B03 | 4.5, 5.4 | M | Shared, private, context parts; separation penalties | `factors.py`, `objectives/supervised.py` | `test_v21_network`, `test_v21_training` | `r4`, `r5`, `r6` | UNIT_TESTED | |
| B04 | 5.1 | M | P1: masked force, descriptor kinds, relit photos, paraphrase | `v21/objectives/pretrain.py`, `training/pretrain.py` | `test_v21_pretrain` | `r0`, `r1` | INTEGRATION_TESTED | runs on real tools since the pilot |
| B05 | 5.2, 5.8 | M | P2: soft within-tool pairs, reverse targets, retrieval against chance | same | same | `r2`, `r7` | INTEGRATION_TESTED | |
| B06 | 5.5, 5.7 | M | Cross-tool pairs, wear-change alignment, conditional reversal | same | same | `r6_no_adversary`, `r7_*` | INTEGRATION_TESTED | |
| B07 | 5.3, 5.6, 5.8 | M | P3: clock-adjusted change at 1, 2, 4 passes; moving average; order; variance floor | same | same | `r3`, `r8` | INTEGRATION_TESTED | |
| B08 | 5.7 | M | Effective rank, wear probe, rate probe, identity probe after each stage | `training/pretrain.py` | `test_v21_pretrain` | R-series | INTEGRATION_TESTED | |
| B09 | 12.7 | C | R0 to R9 | `configs/v21_arms.yaml` | `test_v21_runs.Arms` | R0 to R9 | IMPLEMENTED | |
| B10 | 5.6.3 | C | Time2Vec, with doubled and halved delivery gaps | `root_attention.py` | `test_v21_network` | `a_time2vec` | IMPLEMENTED | gap test in evaluation missing |

## C. Fusion, integrity, usefulness

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| C01 | 6.1, 6.10 | M | Integrity 24→24→1, age decay, content gate 52→16→1, value 28→16→1, exact wiring | `root_attention.py`, `network.py` | `test_v21_network` | `g_*` | UNIT_TESTED | |
| C02 | 6.2, 6.7 | M | Four roles, history of two captures plus same position, mixer from 0.5 | `root_attention.py` | `test_v21_network` | `a_*` | UNIT_TESTED | |
| C03 | 6.5 | M | Root budget: repeated text or memory cannot add weight | `root_attention.py`, `root_ledger.py` | `test_v21_network` | N2 | UNIT_TESTED | |
| C04 | 6.5 | M | Only direct measurements update the state | `network.py` (`direct`, `measurement`) | `test_v21_network` | N2 | UNIT_TESTED | |
| C05 | 6.8 | M | Six alteration families, two severities, bursts, twin replays, ramp | `events.py`, `replays.py`, `stages.py` | `test_v21_stages` | `c_clean_only`, `c_outages_only` | INTEGRATION_TESTED | |
| C06 | 6.8, 6.10 | M | Integrity loss with ranking on matched pairs | `objectives/supervised.py` | `test_v21_training` | `g_no_rank` | UNIT_TESTED | |
| C07 | 6.9, 10.5 | M | Excluded-tool usefulness teachers, both insertion orders, sealed before labels | `training/usefulness.py` | `test_v21_course.Isolation`, `test_v21_runs.Teacher` | `f1101`, `c_light_teacher` | INTEGRATION_TESTED | |
| C08 | 6.11 | C | Total, neural-path and anchor-only interventions with their interaction | `network.py` (`branch`, `rebase`), `crossfit.py`, `v21/evaluation/interventions.py` (`paths`) | `test_v21_network.Branches`, `test_v21_interventions` | N1 | UNIT_TESTED | to run on finished roles |
| C09 | 6.11 | C | Confidence arm: lost evidence should not narrow | `treatments.py` | `test_v21_course.Treatments` | `c_wider` | UNIT_TESTED | |
| C10 | 6.11 | C | Squared-error usefulness target; separation loss in P9 | `usefulness.py`, `stages.py` | `test_v21_runs.Arms` | `c_mean_target`, `r_factors_late` | IMPLEMENTED | |
| C11 | 6.3, 16.5 | C | 83→64→16 against PCA-16 and a 32-wide observation | `emission.py`, `network.py` | `test_v21_runs.Switches`, `test_v21_network` | `d_pca`, `d_obs32` | UNIT_TESTED | |
| C12 | 9.7 | C | Integrity versus novelty override; strongest root instead of the product | `usefulness.py`, `supervised.py` | `test_v21_runs.Surprise` | `c_override`, `c_change`, `c_max_root` | UNIT_TESTED | operating condition is constant in the release |

## D. State model and diagnosis

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| D01 | 7.2, 7.4 | M | Phases [2, 2, 2, 1], tied rates, log-space kernel with checked gradients | `phase_generator.py` | `test_v21_kernels` | `d_*` | UNIT_TESTED | own kernel after `matrix_exp` gradients overflowed |
| D02 | 7.6 | M | Nine Gauss-Hermite speeds, joint normalization over speed and phase | `speed_grid.py`, `joint_filter.py` | `test_v21_kernels` | `d_speed`, `d_five_speeds` | UNIT_TESTED | |
| D03 | 7.7 | M | Fresh-source patterns shift the mean, poor capture adds variance | `emission.py` | `test_v21_kernels` | `d_no_shift`, `d_no_inflation` | UNIT_TESTED | |
| D04 | 7.2, 7.6 | M | Sequence likelihood with exact, censored and interval ends; exact against composite | `supervised.py` | `test_v21_training`, `test_v21_runs.Switches` | `d_exact` | UNIT_TESTED | |
| D05 | 7.3, 7.7 | M | Class probability from the same posterior only | `progression.py` (`ClassMap`) | `test_v21_network` | `w_ordered` | UNIT_TESTED | |
| D06 | 7.4, 7.7 | M | Wear read from states with ordered levels; event-level order | `progression.py` (`StateWear`) | `test_v21_runs.Switches` | `w_event_order` | UNIT_TESTED | |
| D07 | 7.8, 7.9 | M | Same-position progression, positive drift with downward correction, rate per speed node | `progression.py` | `test_v21_network` | `f1011`, `w_no_offsets` | UNIT_TESTED | |
| D08 | 7.10 | C | Conditional decoder with prior wear only | `emission.py`, `network.py` (`expected`), stage P6w | `test_v21_runs`, `test_v21_network` | `d_factored`, `d_wear_decoder` | INTEGRATION_TESTED | V21-D15 |
| D09 | 7.10 | C | Speed from survival alone, force, photo, both; later wear increments; shuffled positions | `v21/evaluation/interventions.py` (`speeds`), `studies.py` | `test_v21_interventions` | N3 | UNIT_TESTED | to run on finished roles |
| D10 | 7.9, 16.6.3 | C | Fixed-offset, random-slope, independent-slope, hierarchical-filter controls; power-law extrapolation; innovation gain | `v21/evaluation/progression.py` | `test_v21_progression` | N3 | UNIT_TESTED | to run on finished roles |
| D11 | 8.4, 8.10 | C | Structural first passage as comparator; weak agreement arm | `joint_filter.py`, `treatments.py` | `test_v21_kernels`, `test_v21_course` | `s_agreement`, N6 | UNIT_TESTED | |

## E. Prognosis

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| E01 | 8.6, 10.5 | M | Cross-fitted ridge, nested residual statistics, usage and age fallbacks, provenance | `crossfit.py` | `test_v21_training.Anchors` | B0 | VALIDATED | own outcome proved irrelevant |
| E02 | 8.6 | M | Uncorrected, median-corrected, mean-preserving starts | `crossfit.py`, `evaluation/physical.py` | `test_v21_evaluation.Residuals` | B0 | EXPERIMENTALLY_EVALUATED | NLL 9.170, 9.169, 9.521 |
| E03 | 15.7 | M | Additive residual where the ridge reaches its floor | `crossfit.py` (`positive`, `matched`) | same | B0 | VALIDATED | NLL 8.342, MAE 545 s; adopted by the registered rule |
| E04 | 8.8 | M | Exact 120 inputs, four experts over nine speeds, correction gate, zero-residual identity | `prognosis.py`, `network.py` | `test_v21_network`, `test_v21_lifetime` | `e_*` | UNIT_TESTED | |
| E05 | 8.9 | M | Four bands, bound 2, exact mass, moments, CDF | `lifetime.py`, `prognosis.py` | `test_v21_lifetime` | `f1110`, `t_*` | UNIT_TESTED | |
| E06 | 8.2 | M | Stable likelihood of exact, censored and interval endpoints | `lifetime.py` | `test_v21_lifetime` | all | UNIT_TESTED | |
| E07 | 8.7 | M | Horizon risks from the one distribution; known labels only; action quantile | `supervised.py`, `evaluation/scores.py` | `test_v21_training`, `test_v21_evaluation` | F1 | UNIT_TESTED | action correction with tolerance 0 and 30 s missing |
| E08 | 8.6 | C | Stack of age, ridge and neural distributions, weights from other tools | `v21/evaluation/calibration.py` (`best_stack`, `Blend`) | `test_v21_analysis.Calibration` | P1 | UNIT_TESTED | P1 to be registered before it is scored |
| E09 | 8.9, 16.6.6 | C | Smooth hazard, direct hazard, refinement network, temperature | `calibration.py` (`Reshaped`), `piecewise.py`, `v21/controls/` | `test_v21_analysis`, `test_v21_controls` | N6 | UNIT_TESTED | hazard and refinement network trained on all 40 inner roles |
| E10 | 9.7 | C | Absolute endpoint including "already reached", eight states without survival, endpoint emission | `prognosis.py`, `network.py`, `stages.py` (PA) | `test_v21_course.Prospective` | `p_absolute*` | INTEGRATION_TESTED | exact endpoints only; interval version not used |

## F. Revision, stability, uncertainty

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| F01 | 9.5, 9.6 | M | Paired branches from one snapshot; transported anchor; withheld evidence | `network.py`, `crossfit.py`, `supervised.py` | `test_v21_network.Branches`, `test_v21_training` | `f1101` | UNIT_TESTED | |
| F02 | 9.7 | M | Survival below a fitted threshold is never assumed; mask logged | `supervised.py` (`revision`), `stages.py` | `test_v21_training` | `c_transport` | UNIT_TESTED | primary arm: zero-gap term only |
| F03 | 9.7 | C | Moment penalty 0.1, 0.01, 0 at fixed deadlines | `treatments.py` | `test_v21_course` | `c_moments*` | UNIT_TESTED | |
| F04 | 9.7 | C | Forecast-sequence diagnostics: zero drift, Brier identity | `v21/evaluation/revisions.py` (`deadlines`, `sequence`) | `test_v21_analysis.Revisions` | N5 | UNIT_TESTED |  |
| F05 | 9.1 | C | Split of each revision into reweighting and experts; exact sum | `v21/evaluation/revisions.py` (`split`) | `test_v21_analysis.Revisions` | N5 | UNIT_TESTED | adds up exactly with time bands and nine speeds |
| F06 | 9.2 | C | Raw, M3, countdown, one weak penalty, penalty plus filter | `scores.py`, `treatments.py` | `test_v21_evaluation` | `s_clock`, `s_monotone` | IN_PROGRESS | M3 gain never sees the tool it is for |
| F07 | 9.3 | C | Last 600 s: positive error, bias, p90, median; late penalty; Brier | `scores.py`, `treatments.py` | `test_v21_evaluation` | `s_late`, `s_brier` | UNIT_TESTED | |
| F08 | 9.4, 9.6 | M | Variance split inside experts, states, speeds, seeds | `lifetime.py` (`parts`) | `test_v21_lifetime` | F2 | UNIT_TESTED | seeds part needs finalists |
| F09 | 9.4, 9.6 | M | Scale grid 0.5 to 2.0, mean-preserving variant, 50/80/90/95% | `lifetime.py` (`scaled`), `calibration.py` | `test_v21_analysis.Calibration` | P1 | UNIT_TESTED | scale never sees the tool it is for |
| F10 | 9.7 | C | One conformal score per held-out tool; unsupported index reported | `calibration.py` (`conformal`, `widened`) | `test_v21_analysis.Calibration` | P1 | UNIT_TESTED | an index beyond the number of tools is reported as unsupported |

## G. Training contract

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| G01 | 10.1 | M | AdamW, decay on matrices, warm-up 5%, cosine to 1%, clip 1, patience 10, exact restoration | `training/loop.py` | `test_v21_stages.Loop` | all | UNIT_TESTED | |
| G02 | 10.3, 10.4 | M | P0 to P9 with ownership of parameters per stage | `stages.py` | `test_v21_course.Ownership` | all | INTEGRATION_TESTED | |
| G03 | 10.4 | M | Every loss with its weight; individual values and gradient norms logged | `supervised.py`, `loop.py` | `test_v21_training`, `test_v21_course` | all | UNIT_TESTED | |
| G04 | 10.1 | M | Measurement likelihood cannot shape the observation | `stages.py` (`joint`) | `test_v21_course.Isolation` | all | UNIT_TESTED | |
| G05 | 10.1 | M | Refuse epochs with collapsed observations; occupancy and scale watched | `stages.py` (`joint`, `score`) | `test_v21_runs.Switches` | all | UNIT_TESTED | |
| G06 | 10.4 | C | Gradient conflicts recorded; PCGrad as an arm | `gradient_audit.py` | `test_v21_course.Arithmetic` | `o_project` | UNIT_TESTED | |
| G07 | 10.3 | M | Stage checkpoints, resume, rollback to the start of a stage | `store.py`, `loop.py` | `test_v21_course.Resuming` | all | INTEGRATION_TESTED | |
| G08 | 10.2 | M | P10: median epochs, refit on nine, forecast sealed | `runs.py` (`--refit`), `roles.py` (`refit`) | `test_v21_runs` | F2 | INTEGRATION_TESTED | synthetic tools; real refits only for finalists |
| G09 | 10.3 | M | P11: adaptation on support only | none | none | X3 | NOT_STARTED | |
| G10 | 10.2 | M | Seeds 0, 1, 2 for finalists | `runs.py` (`--seeds`) | `test_v21_runs` | F2 | IMPLEMENTED | seed 0 running; seeds 1 and 2 for finalists |

## H. Experiments and evaluation

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| H01 | 12.1 | M | Constant, elapsed, lifetime, three ridges, calibrated ridge | `evaluation/controls.py`, `v21/evaluation/physical.py` | `test_metrics`, `test_v21_evaluation` | B0 | EXPERIMENTALLY_EVALUATED | |
| H02 | 12.1 | M | WP09 and M4 zero, latest, repaired | old arms | old suite | waves 1 to 3 | EXPERIMENTALLY_EVALUATED | `EXPERIMENTS.md` |
| H03 | 12.1 | M | GRU, temporal convolution, transformer, on raw and aggregated inputs | `v21/controls/networks.py`, `inputs.py` | `test_v21_controls` | K1 | IN_PROGRESS | trained on all 40 inner roles 2026-12-26; not all scored |
| H04 | 12.1 | M | 200 survival trees, depth 3, two tools per leaf | `v21/controls/trees.py` | `test_v21_controls` | K1 | IN_PROGRESS | same |
| H05 | 12.4 | M | All 16 cells, interactions per tool | `arms.py`, `runs.py`, `v21/evaluation/factorial.py` | `test_v21_runs.Arms`, `test_v21_analysis.Contrasts` | F1 | IN_PROGRESS | wave 1 running |
| H06 | 12.5 | M | Mechanism checks of every row | `configs/v21_arms.yaml` | `test_v21_runs.Arms` | M-series | IMPLEMENTED | |
| H07 | 12.2, 12.6 | M | Per tool first, paired tool bootstrap, worst tool, leave-one-tool influence | `v21/evaluation/scores.py`, `factorial.py` | `test_v21_analysis` | all | UNIT_TESTED | paired bootstrap, wins, influence, Holm |
| H08 | 12.2 | M | 16 and 88 views, severity curves, no-text panels | `records.py` | `test_v21_evaluation` | all | UNIT_TESTED | |
| H09 | 12.3, 12.6 | M | Gates, primary claims, Holm for three claims | `v21/evaluation/analysis.py` (`screen`, `finalists`), `factorial.py` (`holm`) | `test_v21_analysis` | F2 | UNIT_TESTED |  |
| H10 | 12.7 | M | Parameters, hours, memory, latency median and p95, equal updates and equal time | `runs.py` | none | F1 | IN_PROGRESS | |
| H11 | 12.8, 16.2 | M | Publication tables and figures | none | none | F2 | NOT_STARTED | |
| H12 | 16.6.1 | M | Shuffled usefulness, shuffled integrity, zero, equal, negative, oracle, synthetic positive control | `v21/evaluation/interventions.py`, `positive_control.py` | `test_v21_interventions`, `test_v21_positive_control` | N1 | IN_PROGRESS | the first positive control (12 made-up tools) did not react to shuffled integrity, see P14; a larger one is running |
| H13 | 16.6.2 | M | Verbatim repeat, paraphrase, second acquisition, deleted parent | `interventions.py` (`redelivered`, `deliveries`) | `test_v21_interventions` | N2 | UNIT_TESTED |  |
| H14 | 16.6.4 | M | Usefulness transferred between two forecasters | `usefulness.py` (light), `v21/evaluation/exchange.py` | `test_v21_runs.Teacher`, `test_v21_exchange` | N4 | UNIT_TESTED | needs `c_light_teacher` |
| H15 | 16.6.5 | M | Forecast coherence at matched false alarms | `revisions.py` (`warning`) | `test_v21_analysis.Revisions` | N5 | IN_PROGRESS | summary at matched false alarms missing |
| H16 | 16.6.7 | M | Simulated number of new tools for confirmation | `v21/evaluation/power.py` | `test_v21_power` | N7 | UNIT_TESTED | needs the paired differences of F1 |
| H17 | 15.1 | M | Every required automated test | `tests/` | itself | none | IN_PROGRESS | map in `V21_VALIDATION.md` |
| H18 | 15.4, 15.6 | M | Executable numerical references | `tests/test_v21_kernels.py`, `test_v21_lifetime.py` | itself | none | UNIT_TESTED | |

## I. Transfer, adaptation, decisions

| ID | HB | Kind | Requirement | Code | Tests | Experiment | Status | Evidence, limits |
|---|---|---|---|---|---|---|---|---|
| I01 | 13.1 | M | Three rotations of held-out datasets | none | none | X2 | BLOCKED | third dataset not available |
| I02 | 13.2 | M | L0 to L4 with 5, 10, 20 readings; steps chosen inside source tools | `evaluation/transfer.py` (old model) | old suite | X3 | NOT_STARTED | |
| I03 | 13.2 | M | L5: LoRA on encoder attention | none | none | X3 | BLOCKED | owner's approval needed |
| I04 | 14 | M | Threshold, quantile, fixed-age and wear policies at ratios 2, 5, 10, 20 | `v21/evaluation/policies.py` | `test_v21_decisions` | Q1 | UNIT_TESTED | to run on finished roles |
| I05 | 14 | M | Abstention: distance and disagreement against quality flags | `policies.py` (`doubts`, `abstention`) | `test_v21_decisions` | Q1 | UNIT_TESTED |  |
| I06 | 14.1 | M | Expected value of an inspection with delay, consistency check, budget | `v21/evaluation/inspection.py`, `studies.py` (`photos`) | `test_v21_decisions` | Q2 | UNIT_TESTED |  |

## Documents

| Document | Status |
|---|---|
| `V21_REQUIREMENTS_MATRIX.md`, `V21_EXPERIMENT_REGISTRY.md`, `V21_DATA_EXPOSURE.md` | kept current |
| `V21_DECISIONS.md`, `V21_PROBLEMS.md`, `V21_PROGRESS.md`, `V21_NEXT_ACTIONS.md` | kept current |
| `V21_MASTER_PLAN.md`, `V21_ARCHITECTURE.md`, `V21_REPOSITORY_AUDIT.md`, `V21_VALIDATION.md` | in work |
| `V21_FINAL_RESULTS.md`, `V21_RESEARCH_CONTRIBUTIONS.md`, `V21_REPRODUCTION_GUIDE.md`, `V21_FINAL_AUDIT.md` | written at the end |
