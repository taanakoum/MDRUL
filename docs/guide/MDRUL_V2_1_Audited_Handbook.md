# MDRUL V2.1 • Standalone implementation handbook • Audited research edition

## Multimodal tool monitoring, wear progression and probabilistic remaining life

**Project 14 · 26 December 2026 · Research design and engineering specification**

**Primary question.** Can a tool monitor learn how much a measurement should change its remaining useful life (RUL) distribution? The critical test is whether it ignores duplicate evidence and corrupted readings while responding quickly to genuine damage. The second test is whether that behavior beats a strong predictor built from cutting time and force descriptors on unseen tools.

**One build.** Implement the full candidate defined here. Every component has an explicit data path, training signal or experimental role. A control is an isolated comparison. No earlier handbook is required. Names under the pinned repository denote existing code where stated. New files, parameter choices and expected mechanisms are proposals. Results below belong to development controls. There is no trained result for the full candidate.

**Audit note.** The full P0–P11 architecture and experimental controls are retained. The source audit is the December 24 snapshot. Read §6.11 for source value, §8.10 for structural comparisons, §9.7 for the prospective endpoint experiment and §16.4–16.6 for novelty and falsification. Numerical checks of examples do not constitute training or an empirical result.

### What survives training

| Component | Learned during | Used online |
|---|---|---|
| Frozen Mantis-8M, DINOv2-S and Qwen3-Embedding-0.6B | Independent extraction, optional separate adaptation | Yes, or use matching cached features |
| Force, image and report adapters | P1 through P4 and controlled P9 | Yes |
| Shared 32, private 16 and context 16 per modality | P2, P3 and supervised stages | All three |
| Masked reconstruction, VICReg, contrastive and adversarial heads | P1 and P2 | Discard auxiliary heads, retain projections |
| Multi-horizon latent prediction and ordering | P3 | Discard pretext predictor, retain adapter weights |
| Source integrity, utility, history and progression memory | P4, P6, P8a and P9 | Yes, one causal state per tool |
| Hierarchical continuous-time hidden Markov model (CT-HMM) | P5, P9 | Yes, one joint posterior for both tasks |
| Physical anchor, four experts and short-term risk correction | P0, P7, P8b, P9 | Yes |
| Intervention teachers and revision regularizer | P8–P9 | No intervention teachers or point filter. Retain the frozen P7 feature path for the reference utility model and measure its latency. |
| Calibration and policy | P10–P11 | Frozen mapping and recommendations |

### Contents
1. [Source snapshot and baseline](#baseline)
2. [Data and endpoints](#data)
3. [Event replay and leakage controls](#replay)
4. [Architecture and tensor contracts](#architecture)
5. [Adapter pretraining](#ssl)
6. [Fusion and robustness](#fusion)
7. [Temporal state model and diagnosis](#hmm)
8. [Probabilistic prognosis](#rul)
9. [Stability and calibrated uncertainty](#stability)
10. [Training schedule](#training)
11. [Implementation runbook](#runbook)
12. [Experiments and promotion rules](#experiments)
13. [Transfer and adaptation](#transfer)
14. [Maintenance decisions](#decisions)
15. [Verification and troubleshooting](#tests)
16. [Prior work and publication](#literature)
17. [Release checklist](#release)

<a id="baseline"></a>

## 1. Research target and measured controls

[Audited MDRUL source tree](https://github.com/taanakoum/MDRUL/tree/44fcfd53935262b44a01ed954a0f0110e355ac3b) · [Results and experiment tables](https://github.com/taanakoum/MDRUL/tree/44fcfd53935262b44a01ed954a0f0110e355ac3b/docs/results)

### 1.1 Scope and reproducibility

The Git remote advertised one head, `step-07-robustness` at `44fcfd53935262b44a01ed954a0f0110e355ac3b`, timestamp 2026-12-24 11:45:08 +0200. A full non-shallow clone contained 52 reachable commits including three merges. The history includes work from step-03-first-arms and step-06-attention. Neither was a separate advertised head. No tags appeared locally. Deleted, inaccessible and unpushed refs cannot be inferred. The clone required a per-command TLS certificate verification bypass after a self-signed chain error. A second heads query agreed and Git object integrity checked cleanly. These checks do not independently authenticate the remote. No project code was executed. Data below come from static inspection and independent arithmetic on tracked JSON. The repo’s reported model tests and scores have not been independently retrained.

| Commit | Consequence for V2.1 |
|---|---|
| `44fcfd5` superseding `1624076` | Both wave 4 and the robustness repeat are waiting. Five of 200 repeat fits exist with scores unread. No outcome is available for the repeat. |
| `5ff56d6` and `01e6af5` | Step 7 status and regression evidence. Repository records equivalence for 23 configurations covering 920 fits. Treat the checks as regression evidence, not 920 independent replications. |
| `7f150c1` and `690e3a4` | Quality scaling repair and damage audit. Earlier M5 comparisons have a known confound. Compact elapsed input did not close the gap. |
| `06b841f`, `61529a8` and `53ee77f` | Wave comparisons and attention audit. Head diversity improved while the mixer barely moved. |
| `cbffc86` and `1afda0c` | Corrected pretraining probes and predictive control. Stage gains on prognosis remain open. |
| `206e67d`, `3170580` and `e0198ca` | Existing trainer, endpoint likelihoods and streaming network should be extended in place under new flags. |

Use `PLAN.md`, `docs/DECISIONS.md` D-003–D-028, `docs/EXPOSURE.md`, `docs/progress/step-06.md` through `step-08.md`, and `docs/results/*.json` over the stale README training statement. Vendor pin `07de0dc` and separate assets from `d82e40c` have distinct purposes. Validate both via the manifest. The model snapshot and the old handbook are different sources of evidence.

### 1.2 Direct numerical comparison

All figures below are exploratory inner Nonastreda wear110 results. Ten folds, four registered rotations, primary seed 0. Most entries are rounded tool-balanced means. Filtered columns are point postprocessing using the existing countdown filter. Probability and late-error columns describe raw outputs. A dash means not supplied on the same basis.

| Model | MAE s | M3 s | Late positive error s | CRPS s | Average within-tool p90 endpoint movement, raw → M3 s |
|---|---:|---:|---:|---:|---:|
| Ridge usage + absolute descriptors | 551 | 462 | — | — | — |
| WP09 A1 | 708 | 587 | 767 | 522 | 871 → 146 |
| M1 physical | 723 | 584 | 777 | 540 | 860 → 148 |
| M4 zero | 699 | 574 | 776 | 518 | 822 → 155 |
| M4 latest | 682 | 576 | 802 | 511 | 787 → 141 |
| M4 repaired | 667 | 512 | 703 | 496 | 804 → 126 |
| M5 damage, pre-repair | 683 | 532 | 825 | 497 | 852 → 120 |
| M6 split | 747 | 545 | 833 | 534 | 867 → 116 |
| M11 compact | 708 | 617 | — | — | — |

**Reanalysis.** From `docs/results/wave3.json` and `docs/audit/exposure-check.json`, ridge validation MAE is 768.66 s force-only, 731.48 s elapsed-only, 550.62 s together. Combining them reduces error 24.7% relative to elapsed-only. The corresponding combined fit error is 330.85 s. Training a residual model on in-sample ridge predictions would give it a substantially easier problem. M4 repaired needs about 17.5% lower raw MAE to reach ridge. Its worst tool T10 is better than ridge’s worst T10 (1,092 vs 1,271 s), so investigate complementary errors without claiming a per-event ensemble benefit from these aggregates.

**Stability and optimism are separate.** M4 repaired shows about 84.4% reduction in mean within-tool p90 revision with M3. The raw forecast overestimates on a tool-averaged 96.17% of eligible final-600-second cases. Positive error averages 703.18 s for the mean and 523.33 s for the median. Switching to a median removes about 180 s but leaves a large bias. Nominal 90% coverage is 84.05% at mean width 3,530 s. First-passage MAE is 1,591.49 s. Do not equate smooth output with accurate early warning. Compute the missing filtered late metrics and ridge distributional controls before comparative claims. The existing jitter calculation can include all issued predictions. Add a paired eligible-only panel and count excluded transitions.

**Distributions tell a different story.** M4 repaired NLL 8.406 versus age-only 8.310 and cross-validated age/neural blend 8.280. M4 latest has a blend score of 8.210. This is postprocessor validation within the exploratory roles. It motivates distributional stacking and a latest-image control. It does not show that a ridge distribution or an adaptive stack already wins. Check `evaluation/report.py` where outer blended MAE uses a median and raw MAE uses a mean. Add matched mean-versus-mean and median-versus-median columns.

**Attention.** Recomputed unweighted means across 30 natural audit rows per arm give query likeness 0.9993 → 0.3631 and current share 0.8998 → 0.9007. Mean absolute change when history is removed falls from 96.65 to 69.05 s. Distinct queries alone establish little. Repaired beats zero on 8/10 tools, latest on only 4/10. Removing one tool at a time from the reported per-tool differences leaves the mean advantage over latest between 3.46 and 23.69 s. The historical screen missed the predeclared seed hurdle of 6.7% raw and 11.9% filtered. That hurdle is a development heuristic estimated from a different arm. Keep its original decision unchanged and use paired seeds for new hypotheses.

**Robustness.** Pre-repair M5 damage cuts severe photo error rise from 202 to 79 s, yet increases natural error and late positive error. The raw outage rise increases from 128 to 135 s. M5 quality gives a +0.23 trust change on damaged force. A dead axis was scaled to about 6,667 standard deviations. The repaired minimum spread 0.1 brought the one-role maximum to 9.8. No corrected full-wave result is inferred. Separate damaged-but-present, absent and delayed sources in every report.

<a id="data"></a>

## 2. Data and endpoints

### 2.1 Immutable sample unit

A physical tool lifecycle is the statistical unit. An operation is a machining interval. An event is a delivery or pass end. A query is an eligible forecast request. An image crop, force window, copied report or outage view never becomes another independent tool.

### 2.2 Primary dataset, splits and source restrictions
1. **Nonastreda primary.** Use `nonastreda-wear-v1`, the fitted power-law time to 110 µm. Preserve `nonastreda-loto-v1` and released positive query IDs. The input timeline spans 512 passes and 1,024 events. The wave 3 aggregate reports 357 eligible queries. Never stop an input stream by consulting a retrospectively fitted crossing. Generate causally, seal predictions, then apply evaluation eligibility. The threshold is a modeled wear endpoint, not independently observed catastrophic failure. Use the original first-dulled protocol only for parity. Its initial labels on T6 and T8 were at 76 and 65 µm.
2. **Target uncertainty.** Keep the exact released proxy for comparability. Run a separate sensitivity study refitting labels by dropping blocks of measurements and using isotonic or block-offset curves. Store each tool’s endpoint samples separately from inputs. Typical reported uncertainty spans 26–57 s. Do not treat this spread as a confidence interval or a universal bound on paired accuracy gains. For each draw recompute eligibility and report common-prefix results as well. If a simulated crossing precedes a landmark, exclude it from the conditional positive-life draws and report retained mass. Distinguish interpolated and extrapolated crossings. The prediction clock is exposure, the delivery clock is wall time.
3. **Protocol.** Each screening role has seven fit tools, one monitor and one validation tool from nine outer-training tools. Run the four registered rotations, all nine for finalists, then refit the nine for median best epochs and predict the tenth. This gives 40 screening fits without refits or 100 finalist pipelines per seed including refits, before auxiliary cross-fitting. Cache fold-only base predictions. Nonastreda has prior outer exposure. Treat every reanalysis as exploratory and seek untouched compatible tools for confirmation.
4. **Sources.** Force, tool photo, chip photo, clock and synthetic report clauses require separate provenance. A chip clause can carry information absent from force and tool photo. Give the chip acquisition a physical ID. It may enter once as a numeric feature or a report proxy. Remove workpiece images and every derived clause throughout training, including SSL and teachers. Test new templates for dependence on later passes. Keep log phrasing separate from chip content. Preserve only 12 new relative descriptor coordinates in the 180-wide path under the registered mask.
5. **Current condition.** In the inspected `data/cohort.py` the standard loader supplies wear but leaves `Labels.classes` at its empty default. `training/refit.py` exports existing class labels only. Require a trace of nonempty class support before reporting supervised classification. Implement a cutoff-safe label join with known timestamps, a missing-label mask and separate validity for sharp/used versus terminal labels. When unavailable retain unsupervised state trajectories and measured wear only. Never turn predicted states into their own ground truth.
6. **External transfer.** MATWI uses the five released folds, masks per channel, Set17 grouped and recording end named explicitly. Compare the published window with one ending at the last detected cutting block using a causal detector, since the audit reports little cutting in most final eight-second windows. Keep physical threshold sensitivity separate. QIT-CEMC stays an external wear case unless comparable endpoints and independent units are verified. Test transport of representations and reliability under shift separately from transport of seconds-to-endpoint.

### 2.3 MATWI

Use `matwi-inclusive-ns-v1`. Preserve `remaining_recorded_operation` for the WP09 comparison. The public description refers to tools run to failure, but the reviewed processed endpoint is recording end. Report this proxy by its actual name. Development terminal wear spans 45–450 µm. Investigate Set17's two inserts and keep both in one split group unless a documented physical dependency analysis supports a different design.

The repository reports no valid force in Set03, dead or clipped Fz in Sets 04, 05, 06, 10 and 11, and substantial Fx problems in Sets 12 and 16. Recorded valid fractions were 0.98 for acceleration, 1.00 for microphone, 0.75 for Fx, 0.90 for Fy and 0.59 for Fz. Recheck these with the raw release. Mask failed axes before encoding and remove dependent features. Fit a force-only common trunk before adding vibration or acoustic streams. Keep extra sensors separately tagged and document whether each setting is genuinely measured.

For an additional physical endpoint, register a flank-wear threshold and measurement convention before evaluation. The previously examined 200 µm sensitivity yielded seven crossing sets among twelve eligible development sets. Sets 1, 6, 9 and 13 never reached 200 µm in the prior audit. A threshold study does not repair invalid sensors. Establish whether the relevant measurement is mean, maximum, per-edge or per-insert wear. Do not silently mix them.

### 2.4 QIT-CEMC

Defer until the core model and endpoints are fixed. Audit acquisition order, physical cutter count, edge IDs, end versus side views, measurement units, change points, missing acquisitions and tool replacement. Group all eight wear views of an acquisition together. Treat the 68 acquisitions as a possible single-lifecycle case until verified. The reported long force and vibration recordings require windowing. Verify actual sample rates and existing filters before resampling. At 10 kHz, inspect raw force and vibration spectra, choose a common physically supported passband, anti-alias before downsampling and retain native-band features separately. Torque, vibration and acoustic signals require independent channel definitions. Never apply an acoustic high-frequency cutoff to a lower-rate force signal.

Use a defined edge aggregation, for example maximum valid flank wear when the endpoint is defined by the most worn edge. Include view count and missing-edge status. Compare crop pooling with an individual-edge model under the same grouping. With one lifecycle, use frozen external testing or a chronological adaptation case. Do not infer population-level tool generalization from windows.

### 2.5 Label construction

Let $E_i$ denote accumulated cutting seconds at the query. Store labels separately from inputs. For an exact recorded event at $T$, $R_i=T-E_i$ for $E_i<T$. At or beyond the endpoint exclude positive-life loss. For a known event in $(T_L,T_U]$, store $(L_i,U_i]=(T_L-E_i,T_U-E_i]$ at eligible queries known to be event-free. For a last event-free inspection at $C$, store the lower bound $c_i=C-E_i$. A zero lower bound provides no positive survival information. Exclude ambiguous queries after the last known event-free measurement unless a proper observation model supports them.

For a separate measured-crossing analysis use the following rule. Preserve the released fitted endpoint for the primary experiment.

1. Sort inspections by real eligibility. Resolve duplicate readings from the acquisition rules.
2. Locate the first verified crossing. Retain the last valid below-threshold inspection and the first above-threshold inspection.
3. For an observed-inspection endpoint use its recorded time exactly. For unknown physical crossing use interval censoring. A tool already above threshold at entry requires left-censoring or exclusion from incident-event analysis.
4. If no crossing occurs, use right censoring at the last confirmed observable event-free exposure. Document informative stopping risk when operators stop for suspected damage.
5. Freeze endpoint version, units, eligibility and edge aggregation. Publish an audit table of tools, events, censored cases, ambiguous rows and exclusions.
6. Never use final life, future availability, post-failure notes, a fraction of eventual life or endpoint labels as input features. A known target for training is distinct from a feature available at deployment.

<a id="replay"></a>

## 3. Event replay and leakage controls

Maintain two clocks. $E$ measures cutting exposure. Wall time determines what has been delivered. In MATWI's reviewed manifest the recorded inspection delay relative to the associated sensor availability has minimum 29.34 s, median 31.35 s, 90th percentile 48.98 s and maximum 239,559.52 s. Audit that extreme against raw timestamps, sequence boundaries and synchronization. It is not proof of actual inspection latency.

### Minimum records

| Record | Fields |
|---|---|
| Event | dataset, split group, tool, insert, event ID, operation, kind, exposure, exposure increment, availability time or ordered sequence, query flag |
| Reading | source hash, modality, acquisition time, delivery time, parent IDs, feature-cache key, token mask, channel validity, quality values and known flags |
| Context | speed, feed, depth, material, geometry where real, unit schema, known flags, effective interval |
| Outcome, separate table | event ID, wear values and masks, class, label availability, endpoint version, exact/interval/right-censored bounds |
| Prediction | event ID, fold, seed, arm, policy, view, model hash, state posterior, expert parameters, mean, median, bounds, risks, source IDs, reliability and clocks |

**Primary query.** Issue the forecast at pass end. At an inspection with zero extra cutting exposure update the model only after the inspection arrives. Do not rewrite the earlier forecast. A post-inspection forecast is a separate task, using a distinct query ID and the same cutoff for every comparator. For datasets lacking reliable wall time, preserve release event order and mark clock age unknown.

**Example.** At cutting exposure 500 s, issue the forecast with force 5 and image 4. Thirty wall seconds later, image 5 arrives while cutting exposure remains 500 s. Apply an identity time transition and one new image emission. At exposure 600 s image 5 can condition the new force readout. It cannot enter again as a fresh emission.

```python
# Pseudocode. One state object per tool and replay view.
for event in chronological_events:
    advance_by = event.exposure_s - state.exposure_s
    assert advance_by >= 0
    history = state.snapshot_before_delivery()
    delivered = replay_policy(event, history, source_graph)
    fresh = validate_and_deduplicate(delivered, state.processed_roots)
    prior = transition_surviving_mass(state.posterior, advance_by,
                                      state.previous_interval_conditions)
    if fresh:
        observation = encode_new_evidence(fresh)
        posterior = condition_on_observation(prior, observation, history)
    else:
        posterior = normalize_surviving_mass(prior)
    readout = interact_with_history(fresh, history, posterior)
    if event.is_query:
        emit_once(event.id, predict(readout, posterior, history))
    state.commit(event, fresh, posterior)
```

Keep the survival normalizer for the sequence likelihood. On empty events do not pass an all-masked tensor through softmax. For stale-only readout use the most recent eligible summaries with ages and seen flags. If nothing has ever arrived use a learned empty-history vector and exposure-only fallback. Never backfill from later readings.

**Source ancestry.** Use `wp05/replay.py` and the controlled generator in `reference/maintenance_logs.py`. Distinguish removal of a delivery feed from loss of the physical source. If a parent is destroyed, regenerate derived text from surviving information or remove it. A synthetic report and its force recording share one source. A later duplicate rendering must not create another independent likelihood update. Preserve a list of parent keys and rendered variants. Use only allowlisted facts available by the event. Ban measured target wear, condition labels, RUL, future faults, final inspection counts, filenames encoding outcomes and eventual stopping reasons.

For a log derived from force and maintenance metadata, remove only the force-dependent segment when applicable. Validate that a synthetic log produced after a simulated sensor corruption does not describe the clean reading. Keep a force-plus-image baseline, structured metadata, source-tagged logs, paraphrases and shuffled eligible logs as controls.

<a id="architecture"></a>

## 4. Architecture and tensor contracts

### 4.1 Execution graph

```text
fit-only asset registry ──→ out-of-tool physical forecasts and residual statistics
causal source ledger ─────→ delivery, validity, ancestry, age and novelty
cached signals/images/logs → adapters → shared / private / context
previous joint mass + prior conditions → survival propagation → predictive state
fresh physical tokens → quality-weighted observation → joint update → class map
history + delivered tokens → four-role attention → supervised readout
prior wear + interval rate → progression update → present wear and speed features
physical anchor + posterior + readout → four experts over nine speed nodes
36-component CDF → four time-bin adjustments → probabilities and moments
calibrated CDF → warnings, uncertainty report and inspection decision
```

Compute the prior before extracting any state-dependent utility. Current controls can enter the readout when known. Only the controls governing the elapsed interval enter its propagation. Keep per-event outputs for training and emit immutable operational records only at declared cutoffs.

### 4.2 Tensor notation
$B$ is a batch of tools, $L$ the padded event count, $S_T$ the number of log segments, $K=4$ the number of transient states in the one-regime model. All tensors below have leading dimensions $[B,L]$ unless noted. Boolean masks use true for valid entries in the data layer. Translate explicitly into each attention library's mask convention.

| Field | Trailing shape | Contract |
|---|---|---|
| Force features | 12 × 256 | Three axes and four temporal bins from Mantis-8M |
| Descriptor values and known flags | 60 each | Existing causal physical bank, fixed order |
| Image features | 9 × 384 | DINOv2-S CLS plus 2 × 4 region grid |
| Text features | S_T × 1024 | Qwen3-Embedding-0.6B, four slots in the full model, one in the pooled control |
| Force, image, text tokens | 16 × 64, 9 × 64, S_T × 64 | Independent token masks |
| Available, new, usable, seen | 3 each | Separate semantics for every field |
| Quality and known | 3 × 5 each | Unknown quality is distinct from poor quality |
| Capture ages | 3 × 2 | Exposure age and wall age, with known flags |
| Condition vector | 16 | Prior interval and current event separately |
| Shared and private pooled | 3 × 32, 3 × 16 | Missing private vectors zeroed after projection |
| Interaction outputs | 4 × 32 | Project flattened 128 to 32 |
| Fresh observation input | 83 | 32 shared, 48 private, 3 fresh-valid indicators |
| Observation | 16 | Valid only when new evidence exists |
| Protected descriptor feature | 16 | Enabled in the full model |
| Posterior | 4 | Conditional on being operational |
| Expert outputs per speed node | 4 × 2 | Log-location and unconstrained scale |
| Wear output | number of targets | Dataset-specific unit and target masks |

Maintain separate padding, observation, query and target masks. A padded event has no effect, a real empty event advances exposure, and a valid observation without a query can alter the posterior. Never infer one flag from another.

**Additional tensor contract.** B is the number of independent tool streams in the minibatch. L is their padded event length. Store the following trailing shapes after [B,L], except persistent state which omits L. Use float32 neural features, bool masks, int64 IDs and float64 exposure, matrix exponentials, distribution scoring and integrated metrics. H below denotes the number of requested risk horizons.

| Tensor | Shape | Meaning |
|---|---|---|
| Modality token masks | 16 / 9 / 4 | Four padded report slots, one each for clock, force, chip and status |
| Pooled and factorized | 3×64 → 3×32, 3×16, 3×16 | Two attention pool slots averaged within each family |
| Chip side feature | 17 → 16 → 32 | Optional representation replacement for chip clause |
| Root membership | 29×R | Sparse token ancestry over R available capture IDs, never a learned ID embedding |
| Prior and posterior | 9×7 each | Probability of speed node and transient phase |
| Full generator and kernel | 9×8×8 and 9×7×7 | Include absorbing state in generator only |
| Joint macro mass and class | 9×4 and 2 | Class probability only on supported targets |
| Progression state | 9×16 plus 9 levels and 9 rates | One hidden vector per speed node |
| Integrity and utility inputs | 3×24 and 3×28 | Chip inherits its own root attributes in the report slot |
| State expert input and output | 9×120 → 9×64 → 9×4×2 | Parameters per speed and macro state |
| Time tilt and CDF | 3 free logits → 4 masses, H probabilities | Last logit fixed at zero |
| Revisions | 12 | Survival grid per adjacent eligible update |

R varies by prefix. The 29 rows cover direct adapter outputs. Append memory rows with their own ancestry in attention. For synthetic multi-root clauses retain the segment ancestry. To score more than one physical parent in a slot, broadcast the same family network over its distinct roots and aggregate for the three family summaries. Chip-only numeric mode replaces the chip slot and never creates an additional likelihood channel.

**Fixed design conventions.** Feed measured speed, feed per tooth and depth of cut, with three known flags, through 6→16 GELU→16 for operating context. Use an unknown 16-vector when all three are absent. Set missing raw coordinates to zero after fit standardization. Use separate masks for feed per revolution and feed per tooth if conversion is unsupported. In the generator use the three standardized observed controls, zero for unknown. Use one wear target for the main experiment. For every extra target replicate only the final output axis and eligibility mask. Use $10^{-6}$ for positive numerical floors unless specified. Compute all feature means with equal total weight per fit tool.

For the five quality inputs use missing fraction, invalid-channel fraction, clipping fraction, flatline fraction and finite-window fraction for force. For photos use missing-pixel fraction, low-light fraction, saturated fraction, focus score and valid crop fraction. For reports use missing clauses, unverified clauses, invalid parent references, duplicated clauses and available clauses as fractions. For 8-bit imagery use intensity ≤5 or ≥250 for the two tail fractions and log one plus variance of the grayscale Laplacian for focus. Use instrument limits where recorded. Flag absent bounds unknown, rather than estimating hard saturation from a held-out maximum. For exogenous emission quality use the fraction of declared valid axes for force and the acquisition-valid flag for images. Average over fresh families. Keep pixel-derived and forecast-derived quality on the task path only.

### 4.3 Preprocessing and cache discipline

1. Reuse WP01 clocks and data split IDs. Fit every data-dependent scaler, reference fallback, principal component basis and augmentation calibration on the fit tools of the current role.
2. Keep the existing trailing 8.192-second force representation. Check the end boundary, units, clipping, flatlines and sampling frequency. A shorter interval gets padding plus a validity mask. No future samples, zero-phase smoothing across query boundaries or future-dependent normalization.
3. Preserve the existing 60 descriptors and their source dependencies. Compare simple ridge with usage, absolute features and relative features before the neural branch. Keep amplitude information lost by per-window normalization as explicit descriptors.
4. Use the existing tool crop and spatial grid. Verify that annotation lines, filenames, labels and measurement overlays do not expose ground truth. Freeze crop selection rules on fit data. Cache optional mild photometric views and corruptions under separate transform hashes. No random geometric change that alters measured wear.
5. Freeze encoders in evaluation mode, run extraction once, and save feature dtype, shape, raw hash, model checksum and transform version. Applying a fixed public encoder independently per record is distinct from fitting SSL on target-domain records. Keep target caches out of training loaders.
6. Retain the original force/photo/report input as the comparison arm. Encoder swaps to MOMENT-base, DINOv2-B/14 or E5-base require new caches, parameter accounting and one-at-a-time comparisons. The original sensor model has not demonstrated superiority to descriptors.

### 4.4 Adapters and early reference

For modality $m$ and token $j$ compute

$$
h_{mj}=\operatorname{LN}(W_m\operatorname{scale}_m(x_{mj})+b_m)+e_m+e_{position,j}.
$$

Add force axis and bin embeddings where relevant. Mask invalid values before nonlinear layers and again after biased projections. Use the repository's existing axis feature assembly and cross-feature assembly. The force stream has 12 encoder tokens, three axis-descriptor tokens and one cross-feature token. The existing axis MLP is 35→32→64 and the cross-feature MLP is 24→32→64. These are assembled features with masks, not a new partition of 60 independent scalars. Use one pre-norm Transformer layer, four heads, hidden width 64, FFN 128, GELU and dropout 0.1. Image and text use 384→64 and 1024→64 projections, then residual LN→64→128→64 FFNs. Pool by two learned queries per modality, retaining token features for attention. For new projections define the pooled 64-vector as the mean of the two pooled slots or use the pinned pooling output for baseline parity.

Use `wp09/reference.py::prefix_reference` for A1r. At event $i$, take the median at each token position from available observations $j<i$ with operation index at most four. Use a tool-balanced fit fallback when no eligible history exists. Mark unknown, partial and frozen status. Recompute the reference from the actual replay view. Altering operation four must never change predictions at operations one through three.

For physical coordinate $j$,

$$
\phi^{rel}_{ij}=(\phi_{ij}-\phi^{ref}_{ij})/(s_{j,fit}+\epsilon).
$$

Preserve both scaled absolute and relative values. For a minimal bypass use $[\phi^{abs},\phi^{rel},m_\phi]$ of width 180, followed by 180→32→16 and GELU. This contains 6,320 linear parameters including biases. Use the valid intersection for the relative term and a documented fallback when the reference is missing. If independent validity flags are required, use 240→32→16 instead and record the changed dimension. A missing channel must suppress all descriptors that depend on it. Use gated zero output for all-missing force. A stale descriptor can enter only as flagged historical context.

**Physical implementation.** Match `models/physical.py`. Inside each 16-descriptor axis block, slots 8–15 already encode relative values using zero-based indexing. Route those into the relative half and put zeros in their absolute slots. Add newly computed relative values only for the last 12 joint coordinates. Apply axis and pair availability before scaling. Chip numeric control uses eight standardized values, eight validity flags and one log age, with 17→16 GELU then 16→32 linear. The full model uses source-tagged report segments and excludes a duplicate numeric chip representation.

### 4.5 Shared and private features

$$
s_m=\operatorname{LN}(P^m_sz_m),\qquad v_m=P^m_vz_m,\qquad S_m=P^m_sZ_m.
$$

Here $z_m$ is pooled, $Z_m$ token-level, $P_s^m$ maps 64→32 and $P_v^m$ maps 64→16. Reuse the shared projection weights for tokens and pooled features. Use L2 normalization specifically for cosine comparisons. The full model uses the separated projections. Use a single projection at comparable capacity as a control.

Weak redundancy penalty, computed for each fit tool with enough valid observations, is

$$
L_{sp}=\sum_m\|\operatorname{Cov}(s_m-\bar s_{u,m},v_m-\bar v_{u,m})\|_F^2/(32\cdot16).
$$

Tool means here are loss statistics only. Never center test features on the complete future lifecycle. A zero private vector also minimizes this loss. Monitor private variance and downstream changes when private inputs are zeroed. Remove the branch if it has no incremental value. Shared/private is a useful inductive bias, not a proof of causal disentanglement.
<a id="ssl"></a>

## 5. Representation learning • P1–P3

All three stages initialize the full candidate on the current fit tools. No target-domain pretraining in zero-shot evaluation. Build the supervised path first for plumbing tests. The experimental train order remains P1, P2, P3, P4. Excluding a stage creates a separately named ablation.

### 5.1 P1a • Masked sensor features

Sample contiguous blocks covering about 40% of the 12 valid force tokens. With probability 0.15 hide one complete valid axis. Resample if nothing remains visible or no target is valid. Replace hidden inputs with a learned mask vector before token mixing. Do not mask an originally absent axis and call its missing value a reconstruction target.

For every masked target, hide derived axis descriptors, cross-axis descriptors and synthetic reports that could reveal it. Build a dependency map from the actual descriptor code. Masking a contextualized cached embedding is weaker than masking the waveform before the encoder. Report the task as cached feature reconstruction.

$$
L_F=\frac{1}{|\Omega|}\sum_{j\in\Omega}
\rho(D_F(Z_{F,j}),\operatorname{sg}(\widetilde H_{F,j}))
+0.5\,\rho(D_\phi(z_F),\operatorname{sg}(\widetilde\phi))_{\mathrm{hidden}} .
$$

Use a 64→256 linear decoder and a 64→60 descriptor decoder. Tildes mean fit-scaled targets, $\rho$ is mean Huber loss with initial delta 1, and sg stops target gradients. Average each term over its own valid coordinates. Discard decoders at inference. Compare reconstruction with a training-mean baseline, then test a frozen wear probe. Improved reconstruction alone is insufficient.

#### P1b • Visual consistency without collapse

Prepare four mild photometric variants per eligible training photo. Sample two distinct views. Severe blur and occlusion belong to the corruption suite. Use a small projection, for example 64→32, and compute across balanced batches of separated observations. With few independent tools, covariance estimates remain noisy even for many images.

$$
I=\operatorname{mean}\|z^a-z^b\|^2/d,\quad
V(z)=d^{-1}\sum_j[1-\sqrt{\operatorname{Var}(z_j)+10^{-4}}]_+,
$$

$$
C(z)=d^{-1}\sum_{j\ne k}\operatorname{Cov}(z)_{jk}^2,\qquad
L_I=25I+25[V(z^a)+V(z^b)]/2+[C(z^a)+C(z^b)]/2.
$$

Use a single mean over examples for $I$, summing coordinates before dividing by $d$. Check effective rank, within-tool variability and sensitivity to genuine edge damage. Plain cosine agreement admits a constant solution. Reduce projection width if the sample covariance is unstable. Do not use the test tool in a feature queue.

#### P1c • Synthetic language

No standalone language-model pretraining. Use four tagged slots for clock, force, chip and status. Retain a single pooled report as a control. A controlled paraphrase may receive $0.1(1-\cos(z_T,z_T'))$ alongside a predictive objective. Do not optimize agreement alone. A segment that is unavailable, deleted or generated from the same source cannot create a new physical positive pair.

### 5.2 P2 • Within-tool contrastive learning

Join fit-tool force and image records by verified operation and source correspondence. The pair is permitted offline for pretraining even though the image arrives after the earlier forecast. The online readout may only access it after delivery. Use aligned pairs as rows and columns. Within a tool all eligible candidate inspections can compete. Exclude ambiguous associations, duplicate roots and unavailable pairs. Do not mask every off-diagonal entry, which would produce a trivial zero loss.

$$
l_{pq}=\cos(s_F^p,s_I^q)/\tau,\qquad
Y_{pq}=\frac{\exp(-|E_p-E_q|/h)}{\sum_{j\in\mathcal C_u}\exp(-|E_p-E_j|/h)}.
$$

Initialize $\tau=0.1$, constrain it to a positive range such as 0.03–0.5, and use $h=0.05$ times median fit lifecycle exposure when a training endpoint scale is allowed. For strict label-free pretraining use a preregistered multiple of observed training inter-event spacing, for example three median positive gaps. Record which variant was used. Recompute the reverse targets by column normalization.

$$
L_{FI}=\tfrac12\left[CE(Y_{F\to I},\operatorname{softmax}_{row}l)+
CE(Y_{I\to F},\operatorname{softmax}_{row}l^\top)\right].
$$

Skip anchors with fewer than two distinct candidates. Compare same-operation hard positives, exposure soft positives, and a separately named supervised variant with targets proportional to $\exp(-|w_p-w_q|/h_w)$. Choose $h_w$ from training measurement precision or an inner-only scale. Abrupt chipping can invalidate proximity. Include cross-tool negatives only as an ablation after prefix referencing. Align text only where the segment carries genuinely matching independent information.

Assess same-operation retrieval, within-tool wear ranking, a fit-trained linear wear probe evaluated on held-out tools, and a blocked tool-ID probe on known training identities. A decrease in tool-ID accuracy accompanied by loss of wear information is a failure.

### 5.3 P3 • Temporal latent prediction

Before fusion exists, form an availability-weighted shared summary from eligible observations. Group related synthetic evidence by physical root. Build a chronological sequence at a fixed cutoff, preferably pass end. Skip padding and invalid targets. Feed 32-wide summaries to a temporary causal GRU of width 32. Predict the next valid summary with an MLP 32→32. A scheduled future interval may enter only if known when forecasting.

$$
L_{next}=\rho(g(\operatorname{GRU}(s_{1:p})),\operatorname{sg}(s^{EMA}_{p+1})),\qquad
\theta_{EMA}\leftarrow0.99\theta_{EMA}+0.01\theta.
$$

Initialize the EMA from the trained student, update after each optimizer step and exclude the teacher from gradients. Track feature variance. A stopped EMA target does not by itself guarantee informative features. Compare against predicting the current representation unchanged.

For $p<q$ with a gap at least 10% of the fit exposure scale, use $d_p=w^\top s_p$ and

$$
L_{ord}=[0.1-(d_q-d_p)]_+ .
$$

Larger scores mean more degradation. Skip known interruptions, replacements and pairs whose implication is unsupported. Compare against exposure-only ranking. Discard the temporary GRU, ordering head and EMA after this stage. Retain the adapters only if they improve a downstream task.

### 5.4 Factorized adaptation and conditions

Use pooled 64-wide vectors from §4.4. Apply separate 64→32, 64→16 and 64→16 linear maps to get $s_m,v_m,c_m^{learn}$. Project the concatenation back through 64→64→64. Predict the detached unmasked reference-adapter embedding with smooth L1. Keep a frozen snapshot after P1 as the target so both sides cannot shrink together. Predict measured speed, feed and depth from the learned context with a masked linear probe on standardized continuous values and a categorical cross-entropy for known settings. Exclude constant targets. For missing context, store an explicit unknown indicator in the metadata encoder. Never fabricate a setting from a dataset name.

$$
L_{fact}=L_{recon}+0.25L_{ctx}+0.05L_{sp}
+0.02\sum_m\|\operatorname{Cov}(s_m,c_m^{learn})\|_F^2/512.
$$

Use the empirical cross-covariance only on jointly observed pairs. Compute it after removing within-fit-tool means, with at least eight valid passes and denominator $n-1$. Do not whiten away a true load effect merely to reduce a penalty. Compare detached condition probes on $s,v,c$ and current wear probes at matched exposure. Track smallest singular values, private branch removal and retrieval across conditions. A low covariance does not establish independence.

For the readout, combine measured metadata $c^{obs}$ with a residual $W_c\sum_m\alpha_m c_m^{learn}$, applying LayerNorm after addition. Initialize $W_c$ to zero. Store the two terms separately. The generator for the preceding interval can only consume controls established by its start. Newly inferred context affects future intervals at the earliest. Always compare measured-only dynamics. Unknown future schedules require separate scenarios.

### 5.5 Cross-tool pairing and conditional adversarial training

Extend the within-tool loss above using a supervised second sampler. Draw two or more tools with compatible wear units and overlapping operating regimes. Select one pass per eligible wear neighborhood per tool. Build a detached soft target $q_{ij}\propto M_{ij}\exp(-|W_i-W_j|/s_W)$ across tools, with $s_W$ the fit-only median nonzero absolute pair difference. Use measured wear only where both labels exist, never future interpolated wear. Exclude own descendants, shared raw windows, duplicates and incompatible wear definitions. Normalize over the eligible comparison set, including distant eligible negatives. Skip anchors with no close positive or no meaningful negative. Use the same symmetric soft cross-entropy as §5.2. Report this as supervised alignment, separately from SSL. If wear labels are unavailable retain the within-tool branch. Preserve private features outside this objective.

A conditional discriminator uses $[s,\operatorname{sg}(c^{obs}),\operatorname{sg}(e_W)]$, with $e_W$ a three-level one-hot wear bin (fit tertiles, 51→32→number of fit tools) from fit-only cut points. Use a hidden layer of width 32 and a softmax over fit tools. On balanced overlapping strata minimize $L_D=-\log D(u\mid s,c^{obs},e_W)$ for the discriminator. A gradient reversal layer multiplies only the shared input gradient by $-\lambda_D$, ramping from 0 to 0.05 over the first half of P2. Never reverse the classifier weights or provide the wear bin to the deployed adapter. Compare a context-only discriminator to identify label shortcuts. If a stratum identifies one tool uniquely, omit its adversarial loss and report excluded support. Compare accuracy of an independent held-out-pass tool probe together with wear MAE and estimated speed recovery. Discard domain suppression if it erases genuine differences. In tiny folds with no overlap the adversarial estimand is unavailable.

### 5.6 Physical reconstruction and multiscale prediction

1. Mask a descriptor family jointly with corresponding summary tokens. Predict standardized descriptor values through 32→64→60 from remaining force content. Mask the bypass and full-pass summaries that would reveal the answer. Set $L_{phys}$ to mean Huber error on held-out valid cells. Compare reconstruction from context alone. Preserve the unmasked bypass for supervised inference.
2. Train future prediction at 1, 2 and 4 subsequent passes using separate MLP readouts of the causal predictor. Average over horizons within each tool, masking censored suffixes. Use elapsed exposure to the target only as a training query for this discarded predictor. Compare a fixed-horizon version if future sampling is informative. The deployable input never includes time to the next recorded inspection.
3. Compare raw log gaps with an eight-component Time2Vec encoding $[a_0x+b_0,\sin(a_jx+b_j)_{j=1}^7]$, $x=\log(1+\Delta E/100)$. Use separate parameters for wall age and a known flag. Project into the attention age embedding. Retain the physical clock in the transition matrix. Test aliasing by doubling and halving delivery gaps while holding physical exposure fixed.
4. Save all fit-only sampler probabilities, EMA decay, target masks and selected epoch. Evaluate the pretrained features with a frozen ridge probe using the same fit/monitor roles. Compare random adapters, P1 alone, P1+P2 and all three stages. A high reconstruction score coupled with worse wear transfer is negative transfer.

### 5.7 Progression-aware alignment
Keep P1–P3 with frozen Mantis, DINOv2 and Qwen. The repository setup probe reports retrieval 2/43 versus 1/43 by chance, weaker photo wear readout after the repository contrastive stage and roughly halved effective rank after temporal pretraining. These are one-role warnings. Run the existing objectives unchanged as controls. For the new variant align increments of the shared features across compatible same-block intervals. Predict detached future change after subtracting a fit-only clock prediction. Compare clock-only, current-feature persistence and average-increment baselines. Do not obtain target wear from the fitted endpoint.

Use cross-tool positives only within common measured wear/rate neighborhoods and compatible regimes. Exclude ambiguous pairs instead of forcing negatives. Retain private features for block appearance and signal-specific information. Use effective rank $\exp(-\sum p_j\log p_j)$ from normalized covariance eigenvalues, measured on the same held-out rows. Compare a variance floor to the V2 covariance penalty. Report rate-probe error, wear-probe error, identity probe and downstream skill. A gain in retrieval alone does not establish useful pretraining. Test GRL only on shared content conditional on measured overlap, keeping speed outside the reversal path. Retain the ambitious shared/private/context model and measure whether improvement survives removal of each branch.

### 5.8 Exact pretraining minibatches and losses

Draw eight separated anchor operations per fit tool per update where available, without replacement within a draw. Use every eligible anchor when fewer exist. Shuffle eligible windows with the registered seed. A pretraining epoch visits every fit anchor once as a primary example. Pad shorter tool lists by masked rows and rotate longer lists across updates. Use the actual contiguous prefix for temporal tasks. For VICReg pool valid projections across tools in one update. Require at least four valid paired images for its variance term. Disable empty terms with explicit counts. Never treat a missing target as zero. For deployment all look-ahead training targets are absent.

P1 uses $L_1=L_F+L_I+0.25L_{phys}+0.1L_{para}$. The decoder in $L_F$ reconstructs descriptors hidden with the masked token. $L_{phys}$ is a separate family holdout from the shared 32-vector. Use disjoint target cells or separate draws. $L_{para}=1-\cos$ on audited paraphrases only. Freeze the report projection when no independent positive target exists until supervised fusion. Use view brightness and contrast multipliers independently uniform on [0.95,1.05], no spatial warp, check that wear annotations are excluded. Compare mask-before-encoding on a small raw subset.

P2 uses $L_2=L_{FI}+0.25L_{cross}+0.25L_{inc}+0.2L_1+0.2L_{fact}+L_D$. The reversal operator implements the sign for $L_D$. Cross-tool measured wear and progression matching constitute supervised auxiliary learning. Keep a label-free contrastive arm with both terms removed and no wear-conditioned discriminator.

Construct one interval row $(j,t)$ per valid same-location pair using its predecessor. Let $x^m_{jt}=(s^m_t-s^m_j)/\max((E_t-E_j)/100,10^{-3})$. Learn separate bias-free linear maps 32→32 for force and image and normalize their outputs. Use the symmetric CE formula in §5.2 with logits $\cos(W_F x^F_i,W_I x^I_j)/0.1$. The row targets are proportional to $\exp(-|v_i^*-v_j^*|/s_v)$ over eligible intervals, including the matched interval. Use within-tool comparisons plus other tools in a compatible measurement regime. Reject overlapping raw segments outside the matched pair, ambiguous block IDs and duplicate roots. Require at least one matched and one distinct candidate. Use $s_v=\max(10^{-3},1.4826\,MAD(v^*))$ on fit intervals. If every rate is identical skip the term. Store pair counts and target entropy. Avoid pushing identically wearing tools apart.

P3 uses an EMA copy, three predictor heads and exposure-adjusted residuals. For each horizon $h$ fit a fixed ridge map $C_h$ from [1, log exposure, log last positive gap] to the 32-vector change of the frozen P2 summaries on fit tools. Standardize the two nonconstant columns and use penalty 0.1 excluding the intercept. Freeze this map throughout P3. Predict

$$
y_{t,h}=\operatorname{sg}(s^{EMA}_{t+h}-s^{EMA}_t-C_h(x_t)),\qquad
L_{future}=\operatorname{mean}_{h\in\{1,2,4\}}\rho(P_h(H_t)-y_{t,h}).
$$

The future index counts verified subsequent passes, not arbitrary event deliveries. Skip missing targets instead of silently shifting the horizon. Set $L_3=L_{future}+0.1L_{ord}+0.2L_{FI}+0.1V(s)$ with the variance hinge from §5.1. Use 32→32 GELU→32 predictors. Keep the unadjusted next-step objective as a comparator. At stage exit discard $C_h$, the pretext GRU, temporary decoders, discriminator and contrastive heads. Retain the trainable projections, adapters and full provenance logic. The progression GRU in §7 is a different deployed module.

<a id="fusion"></a>

## 6. Source-aware fusion and robustness

### 6.1 Availability and quality-only control

For each modality keep $a_m$ available, $b_m$ newly delivered, $v_m^{ok}$ usable, and $j_m=a_mb_mv_m^{ok}$. These are distinct from the learned confidence. Compute quality from measured validity, signal saturation, clipping, missing segments or image properties supported by the actual schema. Keep five quality-known indicators. Use a consistency score against detached summaries of other independent sources, excluding own descendants.

$$
c_m=\cos(s_m,\operatorname{sg}(\bar s_{other})),\quad
r_m=\operatorname{sigmoid}g_m([q_m,k_m,c_m,\ell_E,\ell_t]).
$$

Use these 15 inputs for the quality-only control. The full model uses the 24 inputs in §6.10. Ages are $\log(1+\Delta E/100)$ and $\log(1+\Delta t/100)$ in seconds. Use zero plus missing flag for unavailable wall clocks. Disagreement can signify newly visible damage. Never deterministically discard a disagreeing image.

$$
f_m=\exp[-\Delta E_m/(\operatorname{softplus}\eta_m+\epsilon)],\quad
w_m=j_mr_m f_m,\quad \alpha_m=w_m/\sum_n w_n,\quad h_A=\sum_m\alpha_m s_m .
$$

For zero eligible sources skip the emission. Normalize in log space with a Boolean mask. Initialize the freshness scale near a typical positive training exposure gap. Compare a gate with ages alone against explicit decay to detect double penalization.

**Single-source issue.** With only one source, normalized weight is one regardless of its quality. Retain the absolute reliability separately in emission context, readout and fallback diagnostics. Test that degrading the sole force axis can change uncertainty. Relative softmax weights alone cannot do this.

### 6.2 Four-query historical interaction

Use four learned queries of width 32 and four heads of width eight. Condition queries on $h_A$ and attend to fresh shared tokens plus one or two stored summaries per independent historical source. Historical capture and delivery must precede or equal the current cutoff. Use pre-delivery memory. Include type, age, status and provenance embeddings. Keep a fixed memory size so long tools cannot accumulate unlimited evidence.

$$
Q_p=Q+W_q h_A,\qquad
A_{ij}=q_i^\top k_j/\sqrt8+\log(r_j+\epsilon)+b_{age}(\Delta E_j)+M_{ij}.
$$

The accessibility mask is zero for allowed keys and negative infinity otherwise. Compare an additional $-\log n_m$ for each of the $n_m$ usable keys of modality $m$ to offset token-count imbalance. Apply attention dropout only in training. Concatenate the four outputs, project 128→32, and call the result $h_B$. Compare the repository's four-query mean and a two-query concatenation with matched projection cost.

Use $[h_A,h_B,a_1,a_2,a_3,n_{sources}]$ of width 68 in a 68→16→1 mixer. Initialize the final bias and weights at zero. Compare +2.2 as a separate control. Then

$$
\beta=\operatorname{sigmoid}(g_{mix}),\qquad h_{read}=\beta h_A+(1-\beta)h_B.
$$

With no independent interaction, bypass B. On an empty event use a separate history readout and seen flags. Record interaction frequency on natural and delayed views, attention mass by physical source, pairwise query cosine, branch weights and performance when history is removed. If attention concentrates on redundant reports, group keys by root or exclude those reports from that branch.

### 6.3 Observation bottleneck

Reference A uses existing fit-only, tool- and view-balanced PCA-16 in `wp05/observation.py`. Compare B using

$$
x^{obs}=[h_A,j_Fv_F,j_Iv_I,j_Tv_T,j_F,j_I,j_T]\in\mathbb R^{83}.
$$

Apply Linear 83→64, GELU, dropout 0.1 and Linear 64→16. Fit per-coordinate center and scale on fit-tool fresh observations with equal tool weights after supervised training. This is standardization. Full whitening would also rotate by covariance eigenvectors. Persist the transformation, scale floor and training scope. Compare 32 dimensions once, holding all other inputs fixed.

### 6.4 Robustness controls
| Stress | Moderate | Severe | Required implementation |
|---|---|---|---|
| Force | Noise or short gap | Dead axis, clipping, drift | Recompute affected descriptors, embeddings and logs |
| Vision | Mild blur or lighting shift | Obstruction or loss | Change pixels before frozen extraction |
| Delay | One operation | Multiple operations | Preserve capture time, alter delivery |
| Text | Segment omission | Conflicting or stale narrative | Preserve provenance and label the intervention |
| Cross-source | Independent disagreement | Combined dropout and corruption | Separate plausible damage from simulated faults |

### 6.5 Source ledger and evidence conservation

Give each physical capture an immutable key (tool, pass, acquisition, channel group). The image and force roots for a pass can be distinct without being statistically independent. Maintain a sparse set $R(j)$ of ancestor capture IDs for every token or report segment. A report derived from force and image has both roots. Keep a second set of delivery IDs, so a retransmission cannot look like a measurement. Validate that the dependency graph is acyclic and has no edge from a later available ancestor in the standard generator. If a separate reporting service can arrive before the raw feed, record the upstream acquisition time and delivery mechanism explicitly.

For each decision, partition records into new physical measurements, previously assimilated evidence, derived summaries and unavailable sources. Apply physical outages upstream and regenerate logs. Apply network outages downstream, so an already created report can legitimately survive a feed failure. Never regenerate test text from held-out labels. If provenance is unknown, withhold the segment from the likelihood and report a sensitivity run excluding it from the readout.

**Root budget.** Aggregate keys within a root before mixing roots. For a multi-parent key use $d_{jr}=1/|R(j)|$ on its ancestors and zero elsewhere. For each attention head with raw score $a_j$ compute

$$
A_{jr}=\frac{d_{jr}\exp a_j}{\sum_\ell d_{\ell r}\exp a_\ell},
\qquad h=\sum_{r\in\mathcal R}w_r\sum_j A_{jr}V_j,\qquad
\sum_r w_r=1.
$$

Deduplicate identical token sets by content and capture before computing this normalization. Determine $w_r$ from physical root summaries alone. For memory use a first softmax over physical source families and a second over eligible captures in each family, so storing two older images does not automatically double the image budget. Skip roots with no eligible keys. Derived tokens can alter the within-root representation. They cannot create additional root mass. Independently validate the hard rule by cloning reports 1, 5 and 20 times and comparing state and risk outputs in evaluation mode.

**Primary likelihood policy.** Assimilate direct measurements only. Set $j_T=0$ in the fresh 83-vector for generated text. Text remains active in the contextual readout and robustness tasks. If a raw feed is missing and a derived proxy is available, compare a separate proxy policy. Permit one proxy update only for wholly unconsumed ancestry. Mark every parent consumed and skip their later direct updates, or explicitly replay from the pre-proxy checkpoint with the higher fidelity packet replacing the proxy. Replay can change the present forecast only. Keep earlier issued predictions immutable. For partially overlapping summaries split into auditable segments or use readout only. Report lost information from this approximation. Genuine independent technician observations would need their own validated provenance class.

### 6.6 Predictive reliability and task utility

Compute the predictive state distribution before using the current packet. Start with the 15 inputs in §6.1 and append four prior probabilities, a detached unimodal log-scale, a novelty statistic, two known flags for those statistics and the fraction of unconsumed ancestors. Total width 24. Use 24→24→1 with GELU for each family. The scale comes from a 32→16→2 auxiliary lognormal head trained on fit data with the observed-data loss in §8.2. Novelty is one minus cosine to the last eligible same-source representation. A first observation has unknown novelty. Use zeros and explicit masks, and log the range and missing counts. P4 uses the population initial state until a fitted filter exists. In P9 regenerate priors online and compare gate behavior with and without that feature.

Distinguish estimated quality $r_m$ from task usefulness $u_m=g([s_m,\operatorname{sg}(\gamma^-),c^{obs}])$ using 52→16→1. Clip utility to $[-3,3]$ and normalize eligible root logits $u_m+\log(r_m+\epsilon)+\log(f_m+\epsilon)$. Keep absolute confidence $a=\sum_m w_m r_m$. Compare a quality-only gate, a utility-only gate and constant weights. Use the utility network on the task path. For a generative emission, construct the fresh vector using only raw availability and exogenous quality gates, avoiding feature-dependent density conditioning. If content-based weights enter that vector, describe the result as a learned embedding likelihood. Do not claim a normalized density over raw sensor streams.

### 6.7 Four attention roles

| Query | Keys and bias | Counterfactual test |
|---|---|---|
| Shared | Shared tokens of eligible sources, root normalized | Replace one source with a matched-condition unrelated pass |
| Complementary | Private tokens projected 16→32 with source tags | Zero private content while preserving masks |
| Change | Current minus previous same-source summaries, elapsed gap and known flag | Permute historical order within the available prefix |
| Conflict | Independent-root residuals to the other-source mean, quality and age | Corrupt one source while leaving its descendants consistent |

Skip a role with no valid keys and return a zero vector plus an internal diagnostic mask. Project the four 32-vectors by the original 128→32 mixer. History keys never re-enter the emission path. Use the same-head output cosine penalty $L_{div}=\operatorname{mean}_{p<q}\cos^2(o_p,o_q)$ on valid nonzero pairs. Compare 0 and 0.01 weight. Orthogonal vectors can still encode identical information. Require role-specific interventions and compare against unconstrained learned queries of equal capacity. Log activation and ablation frequency separately on pass ends and inspections.

### 6.8 Matched corruption experiments during fitting

Use complete chronological twin replays of the same tool. Start P4 with clean examples for 10% of updates. Ramp perturbed replay probability to 0.5 by 40% of updates. Sample one of source outage, feed interruption, degradation of signal/image quality, delayed inspection, report contradiction or coupled outage uniformly. Use burst lengths 1, 3 and 5 passes, plus a held-out persistent outage. Define noise relative to fit-only signal scale. Save the raw transformation and recompute affected features for true physical corruption. Feature dropout is a separate cheap approximation. Keep a held-out family such as clipping plus delayed inspection unseen in fitting.

For matched observed packets with detectable degradation, use $L_q=[0.1-r_{clean}+r_{bad}]_+$. An absent modality has a hard mask and no ranking target. Compare clean and perturbed RUL distributions using fixed bin edges at 0, 100, 300, 600, 1200, 2400 seconds and infinity. Compute bin masses by CDF differences. Include the tail, floor at $10^{-8}$ and renormalize.

$$
L_{rob}=M_{redundant}\sum_b \operatorname{sg}(p_b^{clean})
\log\frac{\operatorname{sg}(p_b^{clean})}{p_b^{bad}}.
$$

Set $M_{redundant}=1$ for redundant report edits or duplicate delivery with unchanged usable physical evidence. Extend to mild corruption only in a registered sensitivity analysis. For genuine information loss train both views against the available labels, permit wider uncertainty and score the resulting distribution. Enforcing identical predictions after removal of essential information is an invalid teacher target. Pair at equal cutoffs and avoid aligning to a future delayed record. Use a separate deterministic teacher or EMA in evaluation mode. Aggregate over views within tool before averaging tools.

### 6.9 Integrity and counterfactual predictive value
**Integrity** estimates acquisition validity using known quality measurements and simulated corruption labels. Keep the repaired 0.1 minimum spread for quality shares from `models/fusion.py`. Verify finite inputs before every nonlinear layer, attach unknown flags, log saturation and audit outliers above 100 standard deviations. Distinguish invalid axes from entire missing force. Keep the repaired repeat separate from historical M5. Train a masked corruption classifier plus within-pair severity ranking. Real high wear must not be a synthetic fault label.

**Usefulness** estimates expected improvement in a proper score after an observation arrives. For a fit-only out-of-tool teacher, replay the identical prefix with the new root and with it suppressed. For a physical removal regenerate dependent features and text. For a feed loss preserve legitimately delivered derivatives. Define

$$
d_{tm}=\ell(F_t^{-m},y_t)-\ell(F_t^{+m},y_t),
\qquad L_{value}=\operatorname{mean}\rho((u_{tm}-d_{tm})/s_d).
$$

Use observed-data NLL for $\ell$, with sensitivity to CRPS on exact events. Positive values indicate a useful source. Winsorize targets at fit-only quantiles for training and report the uncapped distribution. Use a lightweight 24+4→16→1 predictor on §6.6 reliability features plus estimated rate, rate uncertainty, anchor disagreement and prior risk. Freeze the teacher. Recompute target traces under exclusion of each fit tool. Never feed realized improvement to the deployed model. Condition the utility predictor on available evidence and validate by predicted-value bins with tool-level uncertainty. A root can be valid yet uninformative. If a high-quality observation contradicts the prior, a large revision may be justified.

For two interacting sources calculate both insertion orders and average the marginal gains. For more sources sample permutations of independent roots, never report clauses. Use physical deletions for acquisition loss and a separate delivery-only intervention. This estimates model-specific predictive contribution under replay assumptions, not a causal effect of manufacturing changes.

#### Make history accountable

Keep four attention roles, but compare latest-only, uniform memory, history-zero, learned attention and a direct residual update from the last same-block photo. Initialize the new mixer at 0.5 and compare with the historical 0.9 current-share setting. Feed query outputs to a residual correction pathway. Fit $L_{value}$ on independently trained paired replay predictions. Retain the source budget and duplicate-invariance tests in §6.5. Evaluate useful history by comparing observed log-score improvement against predicted utility. Report behavior when the most useful source is absent, delayed or contradictory. No claim follows from different head directions alone.

### 6.10 Exact gate wiring

There are three distinct scores. The 24→24→1 integrity network predicts $r_m$. The fast 52→16→1 content gate predicts $u^{fast}_m$. The 28→16→1 value predictor with GELU estimates signed held-out NLL improvement $u^{value}_m$. Keep their namespaces separate. For the 24-vector concatenate five quality values, five known flags, cosine, two ages, cosine-known and wall-time-known, four prior state probabilities, auxiliary log-scale, novelty, two corresponding known flags and unconsumed-root fraction. Use zero plus a flag for unknown attributes. No inference-time score reads a future error.

The value network appends the preceding predicted rate, its standard deviation, absolute difference of log physical and age forecasts and prior 300 s risk. Use the transported previous risk or the age-only risk for initialization. Use the same defaults and transformations on teacher and student. Pre-update inputs avoid a loop through current wear. Scale utility by $s_d=\max(0.01,1.4826\,MAD(d))$ nats. Clip training targets to the 1st and 99th fit percentiles. Use $u_m^{fast}$ alone before P8a. Then use

$$
a_m=\log(r_m+10^{-6})+\log(f_m+10^{-6})+
\operatorname{clip}(u^{fast}_m,-3,3)+\operatorname{clip}(u^{value}_m/s_d,-3,3).
$$

Apply a masked softmax over physical roots, followed by within-root normalization. Age decay starts at the fit median positive gap. Use four distinct roles, dropout 0.1, two recent captures per family plus a pointer to the most recent matching block. Deduplicate pointers. Use log exposure and wall ages by default, Time2Vec as a named controlled comparison. For the supervised $h_A$ use weighted available summaries. For the 83-wide emission vector use a separate $h_A^{fresh}$ formed from direct measurements with exogenous quality weights. The image replay memory and report attention never enter the likelihood again. Keep the third private slot zero when only generated reports are available. For entirely missing observations use the transition only.

Train integrity with $L_{int}=L_q+0.5\,BCE(r,1-c)$ on simulated clean/corrupt pairs of known severity $c\in\{0,0.5,1\}$. Exclude unknown and intentionally missing sources. Primary perturbation replay draws half clean, half altered after ramp-up. Within altered draws choose each of the six families in §6.8 equally, moderate or severe with probability 0.5. For repeatability use noise SD 0.1 or 0.5 fit SD, lost contiguous samples 10% or 40%, single-axis flatline at the fit median, Gaussian image blur SD 1 or 3 pixels at encoder resolution, occlusion 10% or 35% area, and delays 1 or 3 operations. Whole-life removal, clipping combined with delay and unseen hardware faults belong in held-out stress tests. Preserve the repository stress bank separately for parity.

### 6.11 Interventions, private information and restored controls

The P8a target is a difference of two prediction losses. Under an ideal conditional predictor, one observation’s expected log-score gain given the newly seen observation is a conditional KL divergence. Before acquisition its expectation is conditional mutual information. The actual teacher is imperfect. Huber fitting with clipping estimates a robust predictive gain location, not conditional mutual information, causal value or expected maintenance savings. Report a squared-error regression on untrimmed finite differences as a mean-target comparison. A target accurate on average need not be reliable enough to gate a rare chip.

Measure three paired interventions on identical queries. In total removal delete the physical root and every dependent feature, including the ridge input. In the incremental comparison keep the physical predictor fixed and suppress just the neural pathway, labeling this a pathway intervention. In the third comparison retain the neural pathway and switch only the anchor. Report their interaction. Otherwise utility attributed to the neural fusion may be almost entirely the force ridge. For each mask train the teacher on matching missingness patterns. Include a naturally absent panel, since random deletion does not reproduce informative loss.

For utility interactions involving multiple roots, the features of the current root must be visible to estimate post-arrival value. For pre-acquisition inspection use §14 instead. At P8a and during evaluation record the frozen P7 path cost separately from the training-only excluded-tool teachers. Compare distilling its 28 inputs into current student features on fit prefixes only.

**Restored confidence experiment.** Preserve the pairwise integrity loss and add a separate confidence arm with $0.05L_{unc}$ where
$$
L_{unc}=m_{loss}[\log(\operatorname{sg}(w_{clean})+10^{-6})-\log(w_{bad}+10^{-6})]_+ .
$$
Use differentiable predictive SD from the actual corrected moments. The indicator selects verified synthetic removal of informative evidence at unchanged exposure. This is a soft hypothesis, never an invariant. Some observations legitimately increase uncertainty. Report width and interval score together and keep the unpenalized model. For the shared/private representation test reattach $0.05L_{fact}$ during P9 versus P2/P4 only, monitoring private variance and downstream value. Compare pairwise attention-head cosine and role-output diversity separately.

<a id="hmm"></a>

## 7. Temporal state model and diagnosis

### 7.1 Generator and time units

Use `wp03/core.py` and `wp03/model.py`. Start with one operating regime. There are four active states and one absorbing endpoint. With three regimes there are twelve active combinations and an endpoint. Marginalize regimes when reporting degradation classes. Keep the four-expert main model separate from factorial sensitivity runs.

$$
Q=\begin{bmatrix}
-\lambda_1&\lambda_1&0&0&0\\
0&-\lambda_2&\lambda_2&0&0\\
0&0&-\lambda_3&\lambda_3&0\\
0&0&0&-\lambda_4&\lambda_4\\
0&0&0&0&0
\end{bmatrix},\quad
\lambda_k=10^{-6}+\operatorname{softplus}(a_k).
$$

Initialize using fit-tool mean lifetime as in the repository. For an equal-rate sanity test with everyone starting in state one and desired lifetime $T$ seconds, set $\lambda_k=400/T$. Expected lifetime is $100\sum_k1/\lambda_k$. For censored fits avoid the naive mean of censored records. Use a fitted survival scale or prespecified engineering prior with sensitivity analysis.

For known operating conditions evaluate $Q(c)$ using the conditions governing the elapsed interval. Do not apply a change reported at the end of the interval retrospectively. For unknown conditions retain the unknown code. The repository normalizes time by 100 seconds. Pass raw seconds to `log_kernel`, which already performs the division.

$$
P_i=\exp(Q_i\Delta E_i/100).
$$

Use float64 and the existing short-step/log-semiring implementation. Test nonnegative off-diagonals, zero generator row sums, normalized kernel rows, identity at zero interval, an absorbing final row, and semigroup consistency for constant conditions.

### 7.2 Filtering and observation likelihood

Let $T_i$ be the transient subgenerator and $K_i=\exp(T_i\Delta E_i/100)$. Use row probabilities. For eligible observation $V_i$ and pre-delivery history $\chi_i$,

$$
b_{ik}=\mathcal N(V_i;\mu_k(\chi_i),\operatorname{diag}\sigma_k^2(\chi_i)),\quad
0.05\leq\sigma_{kj}\leq10.
$$

Use current measured quality and availability as known conditioning inputs, preserving the original Packet interface. An empty event has $b_{ik}=1$. From previous posterior $\gamma_{i-1}$ calculate

$$
u_i=(\gamma_{i-1}K_i)\odot b_i,\quad
z_i=\sum_k u_{ik},\quad \gamma_i=u_i/z_i .
$$

Retain $\log z_i$ before normalization. The transient kernel is sub-stochastic because probability can reach the endpoint. Discarding that loss of mass before scoring changes the likelihood. Use structural negative infinity for impossible transitions and the existing safe log-sum-exp. A missing observation can still update the conditional state through elapsed exposure. Padding changes nothing.

For a final filtered row $\gamma$, transient matrix $T$ and endpoint exit vector $q=-T\mathbf1$, define for a fixed tail condition

$$
S_H(t)=\gamma e^{Tt/100}\mathbf1,\qquad
f_H(t)=\gamma e^{Tt/100}q/100.
$$

The tail factor is $f_H(g)$ for an exact positive gap, $S_H(c)$ for a right-censored gap, or $S_H(L)-S_H(U)$ for a crossing interval. Reuse the repository time convention for the original benchmark. For variable future conditions freeze the current known setting or use a documented schedule already known at prediction. Do not use the subsequently observed future controls. Intervals containing observations require a compatible interval likelihood, not an endpoint-only shortcut.

$$
L_H=\operatorname{mean}_u\left[-n_u^{-1}\sum_{i=1}^{n_u}\log z_i-\log B_u\right]+10^{-4}L_{reg}.
$$

$B_u$ is the tail probability or density after the last eligible input. This is the repository-style length-normalized composite criterion. Do not multiply a separate endpoint factor for every prefix into this sequence objective. Report prefix expert losses separately. Do not compare raw emission NLL across changing embedding dimensions as evidence of better prognosis.

### 7.3 One CT-HMM for classification

The latent state is $\arg\max_k\gamma_{ik}$. For a physical condition label with a different number of categories use a row-stochastic state-to-label mapping $A$,

$$
P(C_i=c)=\sum_k\gamma_{ik} A_{kc},\qquad
L_{class}=-\log\sum_k\gamma_{ik}A_{k,c_i}.
$$

For binary sharp/used set $A_{k,used}=\operatorname{sigmoid}(a_k)$ and $A_{k,sharp}=1-A_{k,used}$. If training wear increases consistently with state index, test $a_{k+1}=a_k+\operatorname{softplus}(b_k)$. Compare the unconstrained mapping. Fit it first with frozen posteriors and only then test weak supervised feedback. No extra HMM or free classifier is needed. Fit label mappings on fit tools only. Without independent labels report state occupancy, progression and wear associations as diagnostics.

Record normalized entropy $H_i=-\sum_k\gamma_{ik}\log(\gamma_{ik}+\epsilon)/\log K$, state dwell behavior, posterior mass by tool and operating condition, transition rates, effective states, wear distributions and whether the same ordinal interpretation transfers. Optional severity $d_i=\sum_k a_k\gamma_{ik}$ and velocity $(d_i-d_j)/(E_i-E_j)$ require a validated state ordering and positive exposure difference. Omit velocity for same-exposure image updates.

### 7.4 Physical wear head

Concatenate $h_{read}$ (32), $V$ (16), physical bypass (16) and $\gamma$ (4). Use 68→32→number of targets. Provide a documented null observation or historical summary for empty events. During P4, before the HMM is available, use a temporary 64-wide input or reserve the final four entries as zeros with a defined stage flag. Do not initialize these slots from true states.

$$
L_{wear,u}=\frac{\sum_{i,j}m_{ij}\rho((\hat w_{ij}-w_{ij})/s_j)}
{\sum_{i,j}m_{ij}}.
$$

Use fit-only positive scales $s_j$ and skip tools without a measured target for that loss. Report native physical units per target. Apply nonnegativity in physical units when justified. Do not apply Softplus directly to standardized targets that may legitimately be negative. Include per-target counts, MAE, RMSE and $R^2$ where variance is nonzero. Separate current-photo measurement, pre-inspection estimation and outage evaluation. No current ground-truth wear enters the same prediction.

### 7.5 Hierarchical continuous-time degradation

Use physical macro states $k=1,\ldots,4$, phase counts $d=(2,2,2,1)$, $J=7$ transient phases, and one endpoint. Let $G_{jk}=1$ if phase $j$ belongs to macro state $k$. The phase-to-state index is [0,0,1,1,2,2,3] in Python. Use one shared emission per macro state. A phase is a timing device, not another clinical or physical label. For a tool $u$ let $b_u\sim N(0,\sigma_b^2)$. Condition on a constant $b_u$ over its full life.

$$
\lambda_{uk}(c)=\operatorname{softplus}(\alpha_k+\beta_k^\top c+b_u)+10^{-6},
\quad Q_{j,j+1}=d_k\lambda_{uk},\quad Q_{jj}=-d_k\lambda_{uk}.
$$

The final transient jump enters the absorbing endpoint. All other entries are zero. Parameterize $\sigma_b= \operatorname{softplus}(\rho)$, initialize at 0.2 and use a half-normal penalty with scale 0.5. Start with a tied $\beta$ across states and three recorded slots for varying standardized recorded conditions. Set unobserved, constant or confounded effects to zero. Estimate $\alpha_k$ from the inverse Softplus of the equal-rate initialization in §7.1, preserving the original residence scale. A positive $b$ accelerates all states, without being a fixed multiplicative ratio. Compare $\lambda=\exp(\alpha+\beta^\top c+b)$ with centered $b$ if a proportional speed effect is desired.

At fixed controls and speed, a complete macro-state residence has mean $100/\lambda_k$ seconds and variance $10^4/(d_k\lambda_k^2)$. Matching the rate without the $d_k$ factor would inadvertently lengthen life. Under changing controls multiply transition kernels in chronological order. Do not average noncommuting generators. For known new tools initialize phase one. For left-truncated recordings use a fitted initial distribution or a known-exposure survival-conditioned initial prior, with a sensitivity analysis. Starting every partial trajectory as new biases the speed estimate.

### 7.6 Joint filtering over speed and phase

Obtain $D=9$ Gauss–Hermite nodes $(x_d,w_d)$ under weight $\exp(-x^2)$. Set $b_d=\sqrt2\sigma_b x_d$ and $\omega_d=w_d/\sqrt\pi$. Retain the joint tensor $A_{dj}=\omega_d\pi_j$ at initialization, shape [B,9,7]. No resampling at pass boundaries. Conditioned on the observed operational status at the next event,

$$
U_{dj}=\sum_l A_{dl}^{prev}[\exp(T_d\Delta E/100)]_{lj},
\quad s=\sum_{dj}U_{dj},\quad A^-_{dj}=U_{dj}/s.
$$

Compute $\gamma^-_k=\sum_{dj}A^-_{dj}G_{jk}$ for the current gate. For a measurement let $B_k$ denote its macro-state likelihood, and $B_k=1$ for an empty update. Then

$$
Z=\sum_{dj}A^-_{dj}B_{k(j)},\quad
A_{dj}=A^-_{dj} B_{k(j)}/Z,\quad \log z=\log s+\log Z.
$$

Aggregate $\Gamma=AG$ with shape [B,9,4], $\gamma_k=\sum_d\Gamma_{dk}$, $p_d=\sum_k\Gamma_{dk}$, $\bar b=\sum_dp_db_d$ and $v_b=\sum_dp_d(b_d-\bar b)^2$. **Normalize over both axes.** Per-node normalization without carrying the node evidence would prevent learning a tool-specific speed. As an alternative implementation retain normalized phase rows and update log node weights by each row's normalizer. Both must agree.

Compute the terminal factor by summing $A_{d,:}$ times the node-specific tail kernel in §7.2 across nodes before taking logs. Multiply by no extra prior weights. The exact negative joint sequence log score is $-\sum_t\log z_t-\log B_u$. The V1 event-normalized score is a composite training objective. Compare exact and composite fits with the same per-tool reporting. Use a single speed prior per tool. Avoid injecting an extra fitted $b_u$ or deriving speed from the final observed lifetime at inference.

**Numerics.** Compute matrix exponentials and survival subtraction in float64 outside mixed precision. Batch [B,D,J,J] per event and reuse a kernel only when controls, gap, parameters and node agree. Do not cache detached kernels across optimizer steps. Use logsumexp for likelihood updates and exact zeros for unreachable transitions. Validate the full generator row sums and transient probability loss before clipping roundoff. Split long gaps into substeps if normalization underflows. Accumulate all survival log factors. Check quadrature at 5, 9 and 17 nodes near posterior boundary concentration. If mass collects at outer nodes, refine the grid and inspect misspecified units and initial age.

### 7.7 Emission uncertainty and posterior supervision

Let $p$ denote the admitted fresh sensor pattern and $q$ exogenous quality metadata. Use $\mu_k+\delta_p$ with shrinkage toward a common mean. Set

$$
B_k=\prod_{l=1}^{16}\mathcal N(V_l;\mu_{kl}+\delta_{pl},
\sigma_{kl}^2+\nu_l^2(1-a_q)^2),
\qquad \nu_l=2\,\operatorname{sigmoid}(\xi_l).
$$

Use an exogenous quality score $a_q$ computed from acquisition flags available independently of $V$ or a deterministic quality tier. Compare against a separately trained content reliability estimate in a conditional scoring model. The latter is not guaranteed to be a normalized likelihood for $V$. Start with one tied $\nu$ and disallow a separate variance for each tool. Penalize $\|\delta_p\|^2$ and $\|\nu\|^2$ with coefficients 0.01 and 0.001 on standardized units. Compare masking-only, variance-only and combined variants. Measure change in posterior entropy and in wrong confident classifications. Increasing additive variance need not increase posterior entropy on every event.

For wear target $a$ use the 68-wide §7.4 trunk with four outputs per target. In standardized space predict $\hat w_{ka}=m_{ka}+g_a(h)+e_{ka}(h)$. Center residuals across states and penalize their squared norm. Use $\hat w_a=\sum_k\gamma_k\hat w_{ka}$, then invert the fit-only transform. Apply $L_{wo}=\operatorname{mean}_{k,a}[\delta+m_{ka}-m_{k+1,a}]_+$ with initial $\delta=0.05$ standardized units only for monotonically meaningful wear measurements. Compare the hinge on per-event predictions as a stronger variant. Ordered intercepts alone do not ensure ordered predictions. Keep the §7.3 class map as the only class output. Measure state occupancy, class-map rank, wear overlap and expert mass on every fold. State ordering and class accuracy cannot validate unobserved critical states by themselves.

**Identifiability ladder.** Simulate tools under the actual gap and missingness patterns with known speed variance and identical emissions within each macro state. Fit homogeneous, phases-only, speed-only and combined versions. Repeat at zero and nonzero speed variance and with weakly separated emissions. Record true versus inferred speed, interval coverage, transition-rate bias, and endpoint calibration. A population variance that depends primarily on its prior, or similar likelihood under very different dwell structures, is evidence of weak identification. Retain the four-state control and qualify any inferred personalization. Do not interpret posterior concentration solely from surviving to a long age as sensor-based recognition.

### 7.8 Repeated-location progression
The repository reports detrended lag-four correlation 0.59 versus approximately −0.12 over the intervening lags. Decreases occur in 37.8% of consecutive measurements but just 0.2% of same-block comparisons four passes apart. Treat B1–B4 as repeated locations. Physical edge identity remains a hypothesis. Read the actual block ID rather than relying on row modulo four after missing passes. No observation means no synthetic measurement.

#### Auxiliary progression model

Use a shared latent wear level $W_t$, positive rate $v_t$ and centered block offsets $o_b$. Advance a causal model in cutting time,

$$
v_t=\operatorname{softplus}(f_{rate}(h_{t-1},c_{t-1},b_d)),\qquad
W_t^-=W_{t-1}^++v_t\Delta E_t/100,\quad
\hat w_{tb}=W_t^-+o_b,\quad \sum_b o_b=0.
$$

Rate units are µm per 100 cutting seconds. Start with population offsets, shrunk toward zero, and conditional initial wear from a fit prior. At delivery update the estimate with an inferred photo measurement and its uncertainty. A scalar innovation gain $K=P^-/(P^-+R_{photo})$ is a comparator for the wear channel, separate from M3 on RUL. For the main learned estimator use a causal GRU of width 16 on current features and prior level with residual correction bounded by the fit distribution of wear innovations. Report predicted pre-inspection and post-inspection wear separately. Never input a true wear measurement in the primary no-label stream. Run measured-prefix adaptation as a distinct protocol.

For a valid pair $j<t$ at the same block define $v^*_{jt}=100(w_t-w_j)/(E_t-E_j)$. Use positive exposure gaps only, retain genuine negative measured differences and fit a robust objective,

$$
L_{prog}=L_{wear}+0.3\operatorname{mean}\rho((\hat W_t-\hat W_j-w_t+w_j)/s_\Delta)
+0.1\operatorname{mean}\rho((\bar v_{jt}-v^*_{jt})/s_v)
+0.01\|o\|^2.
$$

Use exposure-weighted interval rate $\bar v_{jt}$, fit-only positive robust scales and unit-normalized offsets. Validate on systematic block dropout, shuffled IDs, neighboring passes, same-block pairs and irregular gaps. Compare a linear age-rate baseline, the unstructured wear head and a no-offset model. A positive drift prior belongs to latent accumulated wear. It must not prohibit downward posterior correction when new evidence arrives.

#### Couple rate and state without duplicate evidence

Keep the seven phases, nine speed nodes and common four macro states. Let the same static speed node influence transition rates and the auxiliary progression head. Run a first arm with shared posterior features and supervised auxiliary gradients only. A second arm uses a **single** measurement likelihood factored into wear-related and residual coordinates. Do not separately multiply a force/photo emission by a wear estimate deterministically derived from that same emission. Test an alternative conditional decoder $p(V_t\mid k,d,W_t^-)$ with prior wear only. Gate on prior information, then update once. Keep $[B,D,J]$ joint mass and $[B,D,16]$ progression memory. Derive mean rate and uncertainty by marginalizing nodes. Compare posterior speed against a survival-only posterior and test early-prefix prediction of future measured increments.

The lifetime target was fitted from wear. A wear head can learn the label construction mechanism. Show forecast quality on independent later physical measurements, held-out block measurements and alternate crossing conventions. Compare a causal power-law extrapolation from past **estimated** wear under identical inputs. A predictor with measured prefix labels belongs in the support-enabled panel. Do not return to first passage as the main forecast.

### 7.9 Exact state and wear update

For each node initialize $H_{0d}=0$ in 16 dimensions and $W_{0d}=\operatorname{softplus}(w_0)$ in µm, with $w_0$ initialized to the inverse Softplus of the greater of 0.1 and the fit median first measurement. No personal initial measurement is supplied. Compute the rate before the interval via 33→32→1 GELU and Softplus on [previous hidden 16, controls 16, node 1]. Initialize final rate bias from the positive median fit same-block rate. Use the prior rate for the elapsed gap and a newly computed posterior rate for future prediction.

The deployed GRUCell has 68 inputs [readout 32, standardized observation 16, measured context 16, pre-update level 1, speed node 1, valid-observation bit 1, log exposure gap 1], hidden width 16. Mask out updates without new physical evidence. A linear 16→1 head supplies $\Delta W_d=c_W\tanh(w^\top H_{td}+b)$ with $c_W$ the 95th percentile of absolute fit same-block changes floored at 1 µm. Initialize its last layer to zero. Set $W^+_{td}=\max(0,W^-_{td}+\Delta W_d)$. Predict the common wear as $\bar W_t=\sum_d p_dW^+_{td}$. Infer offsets by subtracting the mean of four learned scalars. At an unknown block use the common level and skip block-specific losses. The main wear readout is $\bar W_t+o_b$ with the common-level difference in §7.8. The §7.7 state wear head is an auxiliary probe sharing the same posterior. Its outputs do not become measurements for further filtering. Keep micrometers in state, scale inputs by fit wear scale, and normalize all loss residuals before applying Huber.

Rate mean and SD for the RUL trunk are moments over $p_d$. The progression head receives gradients from measured wear and RUL, while only the original fresh embedding updates the joint likelihood. For P4 before filter fitting, use one zero-speed node and uniform four-state placeholder with no class supervision. Transfer the shared progression weights across nine nodes in P6. The four macro states are latent. Do not equate any particular state with a verified chip or dulling event without held-out labels.

<a id="rul"></a>

## 8. Probabilistic prognosis

### 8.1 State-specific experts

The full network uses a 120-wide trunk specified below. First define the state lognormal distribution with generic raw parameters. For the direct control alone use an 87→64→64 trunk and four 64→2 heads with the following bounded scale. The full model uses the residual parameterization in §8.8.
$$
\sigma_k=0.05+1.95\operatorname{sigmoid}(b_k),\qquad
Y=R/100,\quad Y\mid k\sim\operatorname{LogNormal}(\mu_k,\sigma_k).
$$

Begin with $\pi=\gamma$. No positive-life head is assigned to the absorbing state. The conditional event being forecast must still be in the future. If the endpoint is already confirmed, return endpoint status rather than evaluate $\log0$.

$$
p_R(r)=\sum_k\pi_k f_{LN}(r/100;\mu_k,\sigma_k)/100,\qquad
F_R(r)=\sum_k\pi_k\Phi((\log(r/100)-\mu_k)/\sigma_k).
$$

Use $F_R(0)=0$. Report the full mixture mean, median, 5th, 10th and 95th percentiles, and $F_R(300)$. Find quantiles by bracketing the CDF and bisection. Never average component quantiles. The observed RUL point metric in WP09 uses the mean. Retain the mean as primary even when the median looks better.

$$
m_k=100e^{\mu_k+\sigma_k^2/2},\quad
v_k=10^4(e^{\sigma_k^2}-1)e^{2\mu_k+\sigma_k^2},\quad
\hat R=\sum_k\pi_km_k.
$$

As a unit test with all experts identical, $\mu=0,\sigma=1.5$ gives a median of 100 s and mean about 308.02 s. A large optimistic mean can arise from dispersion alone.

### 8.2 Stable likelihood for three endpoint types

For exact $r$, censored $c$, or interval $(l,u]$ take the negative logarithm of the mixture of the corresponding probabilities or densities.

$$
L_i=\begin{cases}
-\log\sum_k\pi_k f_k(r)&\text{exact}\\
-\log\sum_k\pi_k S_k(c)&\text{right censored}\\
-\log\sum_k\pi_k[F_k(u)-F_k(l)]&\text{interval}.
\end{cases}
$$

Implementation outline with all times in seconds and positive exact values:

```python
# Work in float64 on separate masks for each endpoint kind.
z = (log(t / 100) - mu) / sigma
log_F = log_ndtr(z)
log_S = log_ndtr(-z)
log_f_seconds = -0.5*z*z - log(sigma) - log(t) - 0.5*log(2*pi)
# logdiff(a,b) for a > b, with a,b log probabilities
def logdiff(a, b):
    return a + log(-expm1(b - a))
# interval probability, select the stable tail per component
log_interval = logdiff(log_F_upper, log_F_lower)  # lower tail
# or logdiff(log_S_lower, log_S_upper) for upper-tail intervals
loss_i = -logsumexp(log_weights + log_component_term, dim=-1)
```

Evaluate only the valid branch to avoid NaNs from unevaluated-looking tensor expressions. Use boundary values directly for lower bound zero or infinite upper bound. Reject reversed or empty intervals. Handle impossible HMM weights via safe logs. Flag nonfinite results with tool, event, component and endpoint kind. The normalized-time exact NLL differs from seconds NLL by $\log100$. Use the registered objective for original training parity, and seconds density for reported NLL. Probability and survival terms require no Jacobian.

For the exact benchmark use $L_R=L_{mixture}+0.1\rho(\hat R/100-R/100)$ as in WP09. Apply Huber only on exact examples. Test pure NLL. Average first within each tool over eligible landmarks, then over tools. Repeated landmarks share one endpoint. Treat this as a composite prediction objective, never as independent experimental replicates.

Extend `load_outer` and label joins to supply kind, exact, lower, upper and eligibility. Replace the exact-only mean-log initialization with the fit survival scale for mixed records. Extend P4, P7, P9, stopping, interval coverage, warning labels and scoring in the same change. A right-censored record with bound below a decision horizon has an unknown event status at that horizon.

### 8.3 Are state experts useful?

Compare a direct head, posterior as features with one head, four posterior-weighted heads, and a matched GRU. Report $\operatorname{mean}\pi_k$, per-expert curves, posterior entropy, pairwise separation of means and ablation under uniform weights. Distinguish an unused expert from an expert whose output duplicates another. A posterior concentrated near one state calls for state-model diagnostics before adding a learned gate.

Only if direct weighting demonstrably limits accuracy, test

$$
\pi=\operatorname{softmax}(\log(\gamma+\epsilon)+2\tanh g_\Delta(x)),\qquad
L_\Delta=0.01\,\operatorname{mean}\|\Delta\|^2 .
$$

Zero-initialize the correction, preserve structural zero probabilities with a mask and verify recovery of the HMM weights. Classification always uses $\gamma$. Report divergence from the original posterior and compare against an unconstrained gate only as a control.

### 8.4 First-passage diagnostic

Keep the existing absorption prediction as a secondary output. For fixed current conditions,

$$
\hat R_{FP}=100\,\gamma(-T)^{-1}\mathbf1 .
$$

Use a linear solve, never explicit inversion. Record first-passage means and five-minute risk next to neural estimates without selecting on outer results. The user's earlier threshold experiment was unstable and inaccurate. The repository also contains encouraging second-half development diagnostics with qualifications. These results concern different scopes. Retain the direct mixture as primary and test both at identical queries.

### 8.5 Baseline-relative prediction and negative transfer

Fit a regularized lifetime survival baseline on fit-tool endpoints only, one endpoint contribution per physical lifecycle. A simple lognormal or Weibull fit with minimal context is appropriate. For lifetime survival $S_0$ conditional on conditions known at forecast time,

$$
S_{base}(r\mid E,c)=S_0(E+r\mid c)/S_0(E\mid c).
$$

Use log-survival subtraction for numerical stability. Require adequate support at $E$ and flag extrapolation. Dynamic future conditions need a declared schedule assumption. Keep constant, elapsed-life, usage/context and descriptor ridge as separate point controls.

Test two interventions separately. First predict a residual relative to $b_i=\log(\operatorname{median}(R_{base})/100)$ with $\mu_{ik}=b_i+\delta_{ik}$. A zero location correction does not reproduce an arbitrary baseline distribution. Second, blend actual distributions:

$$
F_{final}(r)=(1-g)F_{base}(r)+gF_{neural}(r),\qquad 0\leq g\leq1.
$$

Fit one scalar per dataset and outer-training fold on inner out-of-fold predictions, for example use a fixed grid from zero to one by 0.05 minimizing equal-tool log score. Refit the base and neural models on outer-training groups and apply the locked coefficient. Do not report the same optimized inner score as final evidence. For estimates of incremental selection benefit use cross-fitting or a separate development rotation. Only test an event-level gate after the scalar is useful. Limit inputs to observable evidence quality, availability and independently estimated disagreement. Recompute the combined mean, quantiles, variance and warning risk. Compare neural-only, baseline-only and blend. A coefficient near zero indicates a lack of neural skill for that endpoint.

### 8.6 Physical forecast and nested residual calibration
Reuse `evaluation/controls.py` and the WP02 `usage_abs` probe with its original regularization 0.1, scaling, clipping and feature order. For each fit set $F$, train $|F|$ inexpensive base regressors. Generate every training prefix of tool $u$ with a regressor trained on $F\setminus\{u\}$. Refit preprocessing within that exclusion, including any learned source normalization. For monitor, validation and test queries use the corresponding whole fit set. At outer refit reconstruct all nine out-of-tool training traces. Store role, fold, excluded tool, input hash, source mask and predictor fit IDs with each number. Assert exclusion at load time.

Let $a_t=\max(1,\hat R^{ridge}_t)$ seconds. Preserve unclamped-to-one original ridge as the point control. When force is absent, use a separately cross-fitted usage-only fallback and include a branch indicator. When force is corrupted, recompute its descriptors and the base prediction on the corrupted prefix. A clean anchor hidden behind a damaged neural branch would invalidate the robustness result. Include the age-only survival distribution as a third path when exposure is the sole information.

#### Turn the ridge point into a fair probabilistic benchmark

Compute out-of-tool residuals $e_{ut}=\log(R_{ut}/a_{ut})$. Fit a Gaussian location $m$ and variance $s^2$ to these residuals with weights $1/(|F|n_u)$ for exact targets. For censored outcomes use the observed-data likelihood in §8.2 with location $\log(a/100)+m$. Floor $s$ at 0.05. Compare an uncorrected point, a median-corrected lognormal and a mean-preserving lognormal with $m=-s^2/2$. Distinguish their point predictions. For strict meta-features of a training tool, estimate residual statistics using only other tools with base predictions regenerated inside that exclusion. Cache by sorted training set. Fit the equivalent age-only distribution with the same nesting.

Compare a global predictive stack $F=w_AF_{age}+w_RF_{ridge}+w_NF_{neural}$, nonnegative weights summing to one on a 0.05 grid, minimizing equal-tool validation NLL. Fit weights only on inner predictions. Leave each evaluated validation tool out of weight selection and refit the final weights before the outer score. If validating the entire stacking algorithm strictly, also exclude that tool from all base fits used to form its calibration pool. Label ordinary reused inner predictions as screening estimates. A constant stack is the essential comparator for adaptive correction.

### 8.7 Risk labels and operational asymmetry
Use horizons $H=(100,300,600)$ in cutting seconds and actual next planned service gaps when known. Compute $p_h=F_t(h)$ using the same distribution. Exact events have $y_h=1[R\le h]$. For $R\in(L,U]$, label 1 if $U\le h$, 0 if $L\ge h$, and unknown otherwise. For $R>C$ label 0 only for $h\le C$. Enforce these inequalities at grid boundaries. Average only observed labels within horizon and tool.

$$
L_{risk}=-\operatorname{mean}_{h,t:\,known}
[y_h\log p_h+(1-y_h)\log(1-p_h)].
$$

Compute log CDF and log survival via weighted logsumexp. Do not train independent horizon logits that cross. Equal horizon weights are the reference. Label-dependent weighting changes the optimum. Censoring-dependent exclusion may bias the observed subset, so retain the observed-data likelihood as primary. Use inverse censoring weights only with defensible conditional independence, positive support and fit-only nuisance estimates. Report support counts and a sensitivity bound assigning unknown horizon labels both ways.

For the operational point, minimize $c_o(a-R)_++c_u(R-a)_+$, whose optimal action is quantile $c_u/(c_o+c_u)$. Example $c_o=4,c_u=1$ gives the 20th percentile. Estimate this directly from the calibrated mixture. As a secondary supervised policy fit a scalar action correction with detached forecast features and add $\lambda_o1[R\le600][(a-R-\delta)/100]_+^2$, using exact endpoints only and a prespecified tolerance $\delta$. Compare 0 and 30 seconds. Do not apply a true late-life mask at inference. Keep mean, median, operational action and early warning in separate columns.

### 8.8 Four state experts and the 120-coordinate input

| Slice in Python | Feature | Width |
|---|---|---:|
| 0:16 | New standardized emission or zeros | 16 |
| 16:48 | Supervised multimodal readout | 32 |
| 48:64 | Physical bypass | 16 |
| 64:80 | Fused operating context | 16 |
| 80:84 | Macro posterior | 4 |
| 84:85 | Normalized posterior entropy | 1 |
| 85:87 | Log exposure and log gap in 100 s units | 2 |
| 87:90 | Speed mean, SD and current node | 3 |
| 90:106 | Difference from previous same-pattern valid emission | 16 |
| 106:107 | Difference valid | 1 |
| 107:110 | Absolute family reliabilities | 3 |
| 110:111 | Emission valid | 1 |
| 111:114 | Log physical anchor, log usage-only estimate and signed difference | 3 |
| 114:116 | Residual scale and force-anchor validity | 2 |
| 116:120 | Estimated common wear, rate, rate SD and rate-valid indicator | 4 |

For the rate-valid indicator require at least one earlier eligible same-location pair in the causal history. Zero differences for incompatible patterns. Use log seconds floored at one second in both scalar features. Recompute the raw unstandardized anchor separately for the analytic formula. All noncategorical auxiliary features are scaled only from the matching fit distribution. Broadcast shared fields across nodes.
Reuse the joint speed/phase filter and four state-specific residual heads. Append to the first 111 coordinates the log physical anchor, usage-only log anchor, their difference, base scale, physical-valid flag, estimated current common wear, estimated same-block rate, its uncertainty and a rate-valid flag. Width 120. Use fit-only scaling. Keep 120→64→64 and four 64→2 heads. Start their final layers at zero. For speed node $d$, macro state $k$ and posterior mass $\Gamma_{dk}$,

$$
\mu_{dk}=\log(a_t/100)+m+g_t\Delta_{dk},\qquad
s_{dk}=s\exp(g_t\,\operatorname{clip}(v_{dk},-1,1)).
$$

Use a bounded correction gate $g_t$ learned from the predictive evidence features in §6.10. Initialize at 0.5 so gradients flow. At zero corrections the distribution recovers the calibrated ridge distribution regardless of the posterior. Fit a correction penalty $0.001\sum_{dk}\Gamma_{dk}(\Delta_{dk}^2+v_{dk}^2)$. Compare the same network with $g=1$, age-only anchoring, no HMM and a free mixture gate. Recompute the physical base and neural correction under every intervention. This tests incremental information beyond the strongest observed control instead of asking the neural trunk to relearn a known relationship.

Set $g_t=\sigma(MLP_{8,16,1}([\max_m r_m,\operatorname{mean}_m r_m,\max_m u_m^{value}/s_d,H(\gamma),\sqrt{v_b},m_{force},m_{obs},m_{rate}]))$. Use 0 for unknown usefulness before P8a. Initialize gate output weights and bias at zero. Apply GELU and dropout 0.1 between trunk layers. Share the gate across nodes. Clamp log standard deviation to the numerical range corresponding to [0.02,4] and constrain the initial base scale to that range too. Compute mixtures and survival probabilities in log space. The additional four two-output linear heads have 520 parameters combined. The shared trunk has 11,904 linear parameters including biases.

### 8.9 Short-horizon distribution correction
A location change moves the whole distribution. Give the model independent control over early probability while preserving relative shape inside supported time intervals. Start from the expert mixture $F^0$. Use boundaries $(0,100,300,600,\infty)$ seconds. Let $p_j^0=F^0(b_j)-F^0(b_{j-1})$. A 64→16→3 head on the posterior-averaged trunk predicts bounded adjustments $\eta_j=2\tanh z_j$ with the last fixed at zero. Initialize outputs at zero.

$$
q_j=\frac{p_j^0 e^{\eta_j}}{\sum_l p_l^0 e^{\eta_l}},\quad
F(r)=\sum_{l<j}q_l+q_j\frac{F^0(r)-F^0(b_{j-1})}{p_j^0},
\quad b_{j-1}<r\le b_j .
$$

Thus $\log f(r)=\log f^0(r)+\eta_j-\operatorname{logsumexp}_l(\log p_l^0+\eta_l)$. Use log differences for very small bin masses and exact zero mass for unreachable bins. Right-censored and interval labels use the new CDF. Never export old component means after this adjustment. Compute moments by integrating each truncated component. For $X=100\exp N(\mu,s^2)$,

$$
E[X^h1_{L<X\le U}]=100^h e^{h\mu+h^2s^2/2}
\left[\Phi((\log(U/100)-\mu-hs^2)/s)-\Phi((\log(L/100)-\mu-hs^2)/s)\right].
$$

Use $h=0,1,2$ and infinite endpoint limits. Multiply each component-bin contribution by $\Gamma_{dk}e^{\eta_j}/Z$. For uncertainty analysis use the resulting reweighted joint component masses and conditional moments, while preserving the original diagnostic posterior separately. The final calibrated distribution is a transformation of the state mixture. Include the pure state-weighted distribution as a comparator. Recompute CRPS by numerical integration splitting at every boundary and the target. The original closed-form mixture CRPS does not apply after tilting.

Train with full observed-data NLL plus $0.2L_{risk}+0.01D_{KL}(q\Vert p^0)$ using the known-label masks. Compare a single 300-second adjustment and smooth cumulative-hazard calibration to diagnose sparse bins and boundary artifacts. Keep the unweighted population likelihood. Oversampling late pairs for optimization requires inverse sampling weights. Compare signed bias, missed warnings, premature interventions, early MAE and late positive error jointly. An asymmetric operating action is still computed separately.

For a query in bin $j$ the final density is the base mixture density multiplied by $e^{\eta_j}/Z$. To compute log survival use a logsumexp of the remaining piece of this bin and all bins to its right. Avoid subtracting the CDF from one in the extreme tail. For observed intervals crossing boundaries split into pieces and sum tilted masses. Use a single shared 64→16→3 tilt network on $\sum_d p_dh_d$ with GELU and zero-initialized final layer. At zero corrections all 36 components reproduce the same calibrated base and the tilt is the identity. Test this with a nonuniform posterior.

### 8.10 Structural disagreement experiment

Retain the neural mixture as the primary output. Compute first-passage survival for each posterior speed and phase and aggregate with joint mass. Compare absolute risk disagreement at 100, 300 and 600 s. In a separate registered sensitivity arm, if inner first-passage Brier skill is positive against age-only at the same horizon, add $0.01\,\operatorname{mean}_h(F_t(h)-\operatorname{sg}F_H(h))^2$ on supported horizons during P8b. Recompute the reference with known future controls only. Report eligibility even if no horizon passes. Never force agreement with an inferior structural forecast. For operational decisions evaluate whether disagreement predicts large future errors beyond entropy and interval width.

**Do not assume the tilt can fix severe underestimation.** A first-bin prior probability p, with the last bin as the only other mass, can reach at most $pe^2/(1-p+pe^2)$. At p=0.01 this is approximately 0.0695. With other adjustable bins the ceiling differs. Log saturation at each bin, baseline mass and attainable risk under the bounded logits. Compare bounds 1, 2 and 4 and a direct hazard baseline. A saturated correction calls for revising the base predictor before attributing failures to the gate.

<a id="stability"></a>

## 9. Stability and calibrated uncertainty

### 9.1 Locate the jitter first

For consecutive eligible queries of the same tool,

$$
\hat R_i-\hat R_{i-1}=
\sum_k(\pi_{ik}-\pi_{i-1,k})m_{i-1,k}
+\sum_k\pi_{ik}(m_{ik}-m_{i-1,k}).
$$

The first term measures reweighting and the second changes within experts. Plot both against delivery times, quality and missingness. With a fallback blend include its baseline as an additional component or report decomposition before blending. Verify the sum recovers each observed change to numerical tolerance. This is an accounting identity, not a causal attribution.

Define the estimated endpoint $\hat T_i=E_i+\hat R_i$. Report median and 90th percentile of $|\hat T_i-\hat T_{i-1}|$, upward-revision rate, and second differences on equally spaced queries. Analyze updates at zero exposure separately. Stratify by natural source loss, clean continuation, new inspection, late life and abrupt damage. A constant endpoint estimate looks smooth even when wrong. Always pair stability with accuracy, warning lead time and endpoint bias.

### 9.2 Competing stability treatments

1. Unfiltered direct mixture.
2. Current M3 learnable constant-gain implementation, after locating and pinning the actual implementation and initialization. If absent, label any recreation as a reconstruction.
3. Countdown-aware benchmark with $R_i^-=\max(0,\hat R^{KF}_{i-1}-\Delta E_i)$ and $\hat R_i^{KF}=R_i^-+K(\hat R_i^{raw}-R_i^-)$, $K=\operatorname{sigmoid}(k)$. Initialize from the first valid forecast and reset at tool boundaries. Fit gain on training/inner predictions only.
4. Unfiltered mixture with one weak trajectory objective.
5. Winning trajectory objective plus the same filter.

$$
L_{clock}=\rho((\hat R_i-\hat R_{i+1}-\Delta E_{i+1})/100),\qquad
L_{mono}=[(\hat R_{i+1}-\hat R_i)/100]_+^2 .
$$

Use separate ablations with initial weights 0.02 each, one at a time. Never use blanket hard monotonicity. Sudden wear or better evidence justifies forecast revision. Use cutting seconds only if targets are cutting seconds. A stable forecast matching elapsed-life skill has not demonstrated learned degradation. A smoother applied only to the point estimate does not automatically yield a filtered probability distribution. Report unfiltered intervals as such, or explicitly model and recalibrate the filtered distribution.

### 9.3 Optimism near end of life

For exact events in the last 600 seconds report mean positive error $\operatorname{mean}[\hat R-R]_+$, overprediction rate, signed bias, MAE, median error, 90th percentile positive error and high quantile contributions. Compare the same metrics for the median. Count tools that never enter this evaluation region. Audit threshold and late-state occupancy before changing losses.

First choose asymmetric decision quantiles from a calibrated distribution. For excess prediction cost $c_o$ and underprediction cost $c_u$ under asymmetric absolute loss, use $F^{-1}(c_u/(c_o+c_u))$. A fourfold excess cost selects the 20th percentile. Retain the predictive mean for baseline scoring.

Only if bias persists evaluate $L_{over}=(1+2\mathbf1[R\le600])[(\hat R-R)/100]_+^2$ with initial weight 0.05 for exact labels. Compare five-minute Brier comparison $L_{Brier300}=(F_R(300)-\mathbf1[R\le300])^2$ on known outcomes. Score both the central estimate and full distribution to detect artificial pessimism. Avoid jointly turning on overprediction, clock and monotonic penalties.

### 9.4 Uncertainty

$$
\operatorname{Var}(R)=\sum_k\pi_kv_k+\sum_k\pi_k(m_k-\hat R)^2.
$$

Report within-expert dispersion and between-state disagreement independently. For a model ensemble report mean within-model variance plus variance of model means. These are descriptive components. They are not uniquely identified physical noise sources. Average predictive CDFs before taking ensemble quantiles. Keep the original registered seed-0 run, then use repeated fixed seeds for finalists if compute permits.

Fit the WP09 calibration scale using only natural-view inner out-of-fold estimates. With $c=\log q_{50}$, scale log distances to the median. Use the smallest scale in 0.50–3.00 by 0.05 reaching 90% equal-tool coverage. Report failure if no candidate reaches it. Preserve raw and adjusted intervals. Scaling endpoints alone does not calibrate the entire CDF or five-minute risk. Fit any risk calibration and thresholds separately. Use the original `wp07_repair.warning` protocol for baseline comparisons.

Report 50%, 80%, 90% and 95% empirical coverage and width, NLL, calibration by life region, and for central $1-\alpha$ intervals

$$
IS_\alpha=(U-L)+2(L-y)_+/\alpha+2(y-U)_+/\alpha.
$$

For exact outcomes, $\mathrm{CRPS}=\int_0^\infty(F(r)-\mathbf1[r\ge y])^2dr$. Evaluate numerically with a checked adaptive tail bound or Monte Carlo using the absolute-difference identity. Validate convergence. For censored outcomes use a censoring-aware time-dependent Brier score over a supported time grid. Estimate censoring weights from training lifecycles, inspect extreme weights and avoid horizons lacking support. Ordinary MAE and coverage on uncensored cases alone are conditional diagnostics.

Repeated passes are correlated. With eight independent calibration tools, ordinary 90% split-conformal order index is $\lceil9(0.9)\rceil=9$, beyond the eight observed scores. Inner OOF scaling is empirical calibration, not a distribution-free guarantee on a new tool. A tool-level maximum residual targets simultaneous coverage, a different estimand from a randomly chosen event. State the estimand before reporting results.

### 9.5 Survival transport and paired forecast revisions
Define $S_{t-1}(r)=P(R_{t-1}>r\mid\mathcal H_{t-1})$. At the next forecast, the tool has survived $g$ additional cutting seconds. With unchanged prospective conditions and no informative observation beyond survival, conditional probability gives

$$
\widetilde S_t(r)=S_{t-1}(g+r)/S_{t-1}(g).
$$

This identity applies to residual life only under the declared information set. A changed load schedule, informative missing inspection or new damage finding can legitimately break the no-news comparison. At $g=0$ the transported curve equals its predecessor, but a newly delivered image may change the posterior sharply. The conditional mean need not decrease by exactly $g$ for a broad distribution.

**Worked example.** Suppose $S_{t-1}(100)=0.8$ and $S_{t-1}(400)=0.32$. After 100 seconds the no-news probability of failure within 300 seconds is $1-0.32/0.8=0.60$. A refreshed estimate of 0.62 differs by 0.02. An estimate of 0.95 differs by 0.35. Whether to discourage the latter depends on what arrived. A credible crack may justify it. A duplicate generated report cannot supply fresh physical evidence.

Use the grid $r=(25,50,100,150,200,300,450,600,900,1200,1800,2400)$ and add a fit-only long-tail grid when supported. Integrate with normalized trapezoidal weights $v_j$ for a uniform-in-time criterion, or use equal grid mass as a separate near-term emphasis. Evaluate in log survival using logsumexp and log normal survival. Never divide two underflowed values. Keep the previous prediction detached.
From the previous issued curve transport survival as in §9.5. Construct a second counterfactual forecast at the same cutoff using the current controls and no new measurement. Compare this second curve with transport on stable schedules. This separates drift caused by the model’s clock from changes justified by arriving measurements.

$$
I_t=1-\prod_{m\in new}\left[1-r_m(1-e^{-[u_{tm}]_+/s_d})\right],
\quad D(A,B)=\sum_jv_j(S_A(r_j)-S_B(r_j))^2,
$$
$$
L_{rev}=M_t\{D(F_t^{empty},\widetilde F_t)+(1-\operatorname{sg}I_t)^2D(F_t,F_t^{empty})\}.
$$

Apply a stopped target in each difference, transport in the first, empty in the second. Use independent root IDs only. Compare maximum aggregation to avoid correlated evidence inflation. Empty means withheld at this update, not an outage that resets the last reliable force anchor. Preserve prior source memory and propagate the previous anchor through survival. No informative arrival and no schedule change should leave only the transport constraint. Skip unsupported tails and report exclusions. Exempt verified condition changes and test sudden credible damage separately. A rare valuable event can be missed by an average-utility gate. Include a high-quality novelty override trained without future outcomes at inference, and measure its false-alarm cost.

The primary architecture has no external RUL filter. For an explicit comparator mix the two CDFs with predicted evidence weight $I_t$ rather than mixing quantiles. Report direct, direct+M3, transported mixture and countdown-only results on identical query IDs. No posterior conditioning on future labels is allowed.

**Stress tests.** On duplicated packets measure the maximum change in 300-second risk and posterior. On a clean prefix with no observation compare against the conditional curve. At documented damage measure delay to an alert threshold selected inside training, risk change at the first valid inspection and missed-event rate. If no independent damage annotation exists, call injected shifts sensitivity tests only. Plot revision magnitude versus true reduction in absolute error, stratified by source, quality and evidence. A lower revision metric with worse error correction fails the stability claim.

### 9.6 Nested predictive uncertainty

For each ensemble member $e$ and speed node $d$, take the seconds-scale moments from §8.1. Use $p_e=1/M$, $p_{d|e}=\sum_k\Gamma^e_{dk}$ and $p_{k|ed}=\Gamma^e_{dk}/p_{d|e}$. Mask zero-mass nodes. Apply total variance in a declared order.

$$
\operatorname{Var}(R)=
E_{edk}v_{edk}
+E_{ed}\operatorname{Var}_{k|ed}(m_{edk})
+E_e\operatorname{Var}_{d|e}(E_{k|ed}m_{edk})
+\operatorname{Var}_e(E_{dk|e}m_{edk}).
$$

Verify the sum against $E[v+m^2]-E[m]^2$. Components quantify within-expert spread, state ambiguity conditional on speed, speed ambiguity and model disagreement. The allocation depends on conditioning order. An ensemble of seeds cannot measure all forms of distribution shift. Average CDFs before inversion. Report central 50, 80, 90 and 95 percent intervals and both tail miss rates on exact data. Use observed-data scores or interval-compatible bounds for censored records.

Fit a global scale multiplier using inner out-of-fold predictions on a grid from 0.5 to 2.0 by 0.05, minimizing tool-balanced observed-data NLL. Apply to component log scales, recompute means and all quantiles, and report raw and calibrated predictions. A scalar scale modifies the lognormal mean and may worsen late optimism. Compare a mean-preserving correction $\mu'=\mu+(\sigma^2-\sigma'^2)/2$. Choose the calibration family inside development, freeze before outer evaluation, and evaluate revision metrics again afterwards. Do not silently substitute calibrated points for raw primary results.

**After tilting.** For component $i=(d,k)$ compute weighted truncated moments $M_{ih}=\sum_j e^{\eta_j} E_i[X^h1_{j}]/Z$. Replace component weights in the variance decomposition by $\Gamma_i M_{i0}$, means by $M_{i1}/M_{i0}$ and variances by $M_{i2}/M_{i0}-(M_{i1}/M_{i0})^2$. Renormalize node masses from these weights. Keep the original posterior for diagnosis. Recalculate the tilt normalizer for every candidate scale. A mean-preserving change to the untilted lognormal generally changes the final tilted mean.

**Revision implementation.** Use two parallel prefixes with a shared pre-event snapshot. In the empty branch propagate the prior, retain prior memory, suppress all newly arriving evidence and use the transported physical distribution’s conditional median as the log-anchor input. Hold previous valid feature flags separately from fresh flags. Re-evaluate the empty-path neural head so the drift penalty has a gradient. Transport the preceding issued distribution without gradient. In the actual branch detach the empty-path target and the evidence weights. Keep a fixed P8a scorer snapshot for the revision weight, including its feature generator, so P9 cannot switch the penalty off. Sum root evidence across intervening deliveries if computing pass-end-only revisions. Skip denominator survival below $10^{-6}$ and count skips. Compare the maximum-root aggregator against the product rule. No new roots means zero evidence.

### 9.7 Distinguish predictable drift from justified surprise

**Primary correction to the interpretation.** The transported curve is the forecast conditional on having survived the exposure gap under unchanged prospective conditions. It is not necessarily the forecast conditional on receiving no measurement. A missing inspection can be informative. For an endpoint retrospectively fitted to wear, reaching another pass need not imply remaining below the modeled threshold. A retrospective positive-life eligibility mask must never be supplied to inference.

Define $M_t$ as one only when the two predictions concern the same tool and endpoint, timestamps are ordered, there is no reset or schedule change, current survival to that endpoint is independently observable, missingness is ignorable by protocol or imposed by randomized withholding, and the previous survival denominator exceeds $10^{-6}$. Otherwise set it to zero. Log the reason and the fraction of surviving pairs. For $g=0$ an artificial withhold at the same information cutoff requires no additional survival assertion. Count a zero-gap identity check separately from real time transport. When eligibility is unknown, restrict survival-conditional results to an explicitly identified retrospective estimand and run the prospective arm below. Do not silently score unknown survival as true.

**Prospective arm for the fitted endpoint.** Implement an auxiliary absolute endpoint distribution on calendar-free cutting exposure $T$, including probability that the fitted threshold was already reached. At each event let $\pi_t$ be a logistic output from the posterior-averaged 64-vector (64→16 GELU→1). Set $\pi_0=0$ at zero exposure for a verified fresh tool. For $0<T\le E_t$ model $T/E_t$ by a beta density with two positive shape parameters from a 64→2 projection, Softplus plus 0.1. Above $E_t$ use the positive residual density of §8.9. The resulting density is
$$
p_t(T)=
\begin{cases}
\pi_t\,\mathrm{BetaPDF}(T/E_t;\alpha_t,\beta_t)/E_t,&0<T\le E_t,\\
(1-\pi_t)f_t(T-E_t),&T>E_t .
\end{cases}
$$
For discretized equality use a measurement-width interval and CDF differences. Train with tool-balanced absolute endpoint NLL at all available times including post-threshold records. Use the existing exact positive-life loss only on its original control, avoiding duplicate NLL. For an interval spanning the cutoff add both integrated pieces. Verify gradients of beta CDF differences with a trusted numerical reference before using the interval version. Restrict to the exact proxy if that implementation is unavailable. Evaluate threshold-already-reached calibration and false reassurance without deleting post-crossing queries. If recordings stop before the fitted endpoint for every tool, there is no empirical support for this branch. Report that limitation.

In this arm, propagate the full eight-state chain without conditioning on unknown survival. Never use the positive-branch state posterior as the probability of having survived. For positive experts condition transient mass on survival internally. For post-threshold observations use a distinct endpoint emission trained on fit-only supported data or a separate unconditional encoder readout for the auxiliary head. Preserve original conditional benchmark results separately. At a fixed absolute deadline $D$, calculate $P_t(D)=P(T\le D\mid\mathcal H_t)$ using the integrated density above. Compare consecutive predictions on the same deadlines, never moving horizons. Use $D=E_{prior}+\{100,300,600\}$ and reevaluate the current CDF at those same absolute values.

**Forecast-sequence diagnostic.** If the filtration contains all information and the forecasts are correct, the conditional mean of $P_t(D)-P_{t-1}(D)$ given prior information is zero. This condition permits large useful revisions. With exact labels $Y_D=1[T\le D]$, also examine the Brier identity
$$
E[(Y_D-P_{t-1})^2-(Y_D-P_t)^2]=E[(P_t-P_{t-1})^2].
$$
It follows by expanding the squares and using $E[Y_D-P_t\mid\mathcal H_t]=0$. This is a population diagnostic, not a requirement on each update. Average differences within tools first. Use prespecified prior exposure and prior risk bins. Do not group the zero-drift test by currently observed damage, since that selects on the new information. Analyze response to damage separately. With few tools show intervals and raw counts, not a proof of calibration. For observed survival only, compare the survival-conditioned prior with the corresponding current probability, using the same conditioning event.

**Ambitious competing training objective.** Replace the blanket squared revision penalty at fresh arrivals in one registered arm by a conditional moment penalty. Let $\phi$ contain a constant, prior probability, standardized prior exposure and prior availability. For each tool average $\phi_{t-1}(P_t-\operatorname{sg}P_{t-1})$ over valid adjacent events. Penalize the squared norm of the mean across training tools using coefficient 0.1 and compare 0.01 and 0. No current-arrival variables enter $\phi$. Compute the moment over complete training roles or a multi-tool batch, never one observation. Keep observed-data NLL and the separate no-news penalty only where admissible. This finite set of moments is an approximation. Test held-out functions and distinguish artificial schedule-dependent effects.

**Integrity versus novelty override.** Define $n_m$ as the fit-only percentile of the pre-update same-source innovation norm matched by block and operating condition. Use at least 20 reference observations, fallback to family-wide fit observations and log unsupported cases. On the prespecified override arm take the maximum of $I_t$ and $\max_m r_m n_m$ for direct fresh roots with $r_m\ge0.8$. Never use true damage labels to compute this score. Compare to the no-override, fixed novelty and utility-only paths on false alarms and independently documented damage.

**Calibrated interval sensitivity.** Use one nonconformity score per fully held-out calibration tool, the maximum across its eligible queries of the nonnegative excess beyond the raw central interval. Apply the order statistic at $\lceil(n+1)(1-\alpha)\rceil$ and enlarge both ends, flooring lower life at zero. If the index exceeds n, report the finite interval unsupported. Do not claim a split-conformal guarantee for pooled repeated validation folds, distribution shift or unidentified censoring.


<a id="training"></a>

## 10. Training schedule

### 10.1 Optimizer and objective conventions
**Optimizer.** AdamW, initial weight decay 0.01 on matrices only, gradient norm clipping 1.0, 5% warm-up and cosine schedule over the stage ceiling. Reproduce the original WP09 optimizer unchanged for controls. Use two complete tools per update for supervised stages. Seven fit tools give four updates per epoch. Shuffle tool order deterministically and rotate the singleton. For strict equal weighting over an epoch account for the final small batch or use balanced accumulation. Keep full event order inside each tool. When chunking, carry forward pre-delivery history, posterior and reference state. Avoid restarting at each window or scoring overlapping query events twice.

**Monitoring.** Use patience 10, restore the actual best state including buffers, and save a separate checkpoint per stage. Record best epoch, realized updates, gradient norms, monitor trajectories, mask counts, occupancy and numerical faults. Use the existing 16-view monitor criterion for comparable exact endpoints. For censoring use a preregistered observed-data log score over the same views, checking sufficient eligible observations. Do not select only on uncensored MAE. If the sole monitor is entirely uninformative for a task, use a predefined fixed ceiling or alternate registered monitor rule, and document the decision before inspecting scores.

**Two-pass P9b gradient contract.** Produce a differentiable $V$. Evaluate task predictions using the differentiable filter. Evaluate the HMM generative loss on detached observation and detached representation-derived context, with HMM parameter gradients enabled. Sum the scalar objectives once. Avoid a second stochastic dropout realization by reusing the forward features. Assert with an autograd unit test that the isolated HMM loss cannot update the bottleneck, while task loss can. Freeze fit scaling, monitor drift and reject a checkpoint whose observation rank collapses.

Use AdamW betas (0.9,0.999), epsilon $10^{-8}$, no weight decay on bias, rates, priors or normalization. Clip after accumulation. Warm up linearly for max(1, ceil(0.05 × planned updates)), cosine decay to 1% of initial LR. Reset optimizer at each phase, save weight and buffer snapshots with their fit IDs. Initialize linear hidden layers with Xavier uniform and zero biases, LayerNorm gain one, epsilon $10^{-5}$, embeddings normal SD 0.02 and GRU recurrent blocks orthogonal. Explicit special initializations elsewhere take priority. Unless a dropout is specified, use zero. Use CPU float64 as the deterministic mathematical reference and disable automatic mixed precision by default.

Let $\mathcal A$ denote mean within valid coordinates, then queries, then views, then tools with support. Report each denominator. Never fill unsupported terms by fake negatives. For a tool with both natural and altered paths use half of each for supervised terms. For all stages use mean Huber with delta 1 on scaled targets. Compute class CE only on confirmed independent labels. Use an unweighted mean over the 100, 300 and 600 s risk loss terms with known outcomes. One record with three labels is still one correlated forecast.

### 10.2 Nested fitting and refitting
```python
for dataset, outer in registered_outer_folds:
    for arm in preregistered_arms:
        inner_records = []
        for rotation in registered_rotations(dataset, outer, mode):
            fit, monitor, validation = locked_roles(dataset, outer, rotation)
            assert_all_disjoint(fit, monitor, validation, outer.test)
            assets = fit_assets(fit)             # scalers, references, baseline
            model = fresh_model(arm, assets)
            for stage in enabled_stages(arm):
                model = train_restore_best(model, stage, fit, monitor)
            inner_records.append(forecast_then_score(model, validation))
        save_validation_predictions(inner_records)
        if mode == "screen":
            continue
        epochs = round_half_up_median_by_stage(inner_records)
        postprocess = fit_from_oof_only(inner_records)
        final = fresh_model(arm, fit_assets(outer.train))
        for stage in enabled_stages(arm):
            final = train_fixed_epochs(final, stage, outer.train, epochs[stage])
        write_forecasts_before_labels(final, postprocess, outer.test)
# Score only after the comparison and output hashes are frozen.
```

In a screening run stop after saving the four validation rotations. For Nonastreda finalists run nine rotations, refit on nine tools using the per-stage median best epoch and generate one held-out trajectory. MATWI uses the published five outer groups and its registered training roles. Derive role counts from the manifest. Refit all feature statistics, excluded-tool predictors, pretraining and teachers within each new scope. The score for validation can only be used after predictions are frozen. An inner monitor is separate from the validation tool.
 

### 10.3 Complete schedule

The LR column gives starting learning rate. Epoch caps count full passes over the assigned fit tools. For phases with separate rates the lower value applies to previously trained modules. Each stage restores its selected checkpoint. P8a and P8b are substeps of P8. P9a and P9b are substeps of P9.

| Stage | Trainable components | LR / maximum epochs | Selection statistic |
|---|---|---|---|
| P0 | Scalers, ridge and age controls, out-of-tool residual distribution | Closed form or deterministic likelihood fit | Predictor identity and exclusion tests |
| P1 | Adapters, SSL projectors and decoders | 3e−4 / 50 | Masked validation loss and rank |
| P2 | Adapters, three projections, domain discriminator, reconstruction and pair heads | 1e−4 and 3e−4 / 40 | Held-out alignment and frozen wear probe |
| P3 | Adapters, shared projections, EMA student and temporary GRU | 1e−4 / 30 | Future-change error versus persistence |
| P4 | Fusion, integrity, adapters, direct anchored head, bypass, wear, auxiliary unimodal heads and bottleneck | 1e−4 and 3e−4 / 50 | Natural and altered forecast score |
| P5a | Homogeneous four-state initializer and emission parameters | 1e−3 / 40 | Monitor sequence loss |
| P5b | Tied phase model, speed prior, rates and observation uncertainty | 1e−3 / 60 | Sequence loss, finite mass and occupancy |
| P6 | Deployed progression memory, wear readout and class mapping | 3e−4 / 35 | Native wear MAE, class CE if supported |
| P7 | Shared RUL trunk, correction gate and four heads | 3e−4 / 50 | Observed-data NLL |
| P8a | Signed source-value estimator only | 3e−4 / 25 | Held-out improvement prediction error |
| P8b | Tilt head, residual experts, task mixer and prior-input columns | 1e−4 / 25 | Proper score plus response checks |
| P9a | Dynamics, diagnostic readouts and prognostic heads | 1e−4 dynamics, 3e−4 heads / 15 | Joint monitor and safety constraints |
| P9b | Also adapters and fusion | 3e−5 adapters, 1e−4 fusion/dynamics, 3e−4 heads / 15 | Same selection applied to both checkpoints |
| P10 | Out-of-fold calibration, ensemble and independent adaptation experiments | Grid or §13 support schedule | Tool-balanced calibration NLL |
| P11 | Freeze all parameters and policy values | One evaluation per registered policy | Cost, warnings, utilization and coverage |

For P1–P3 select the lowest specified primary loss, with ties going to the earlier epoch. Log rank and wear probe separately. For P4 use mean NLL on natural and fixed perturbation views. P5 rejects nonfinite epochs. P6 uses wear MAE divided by fit wear scale plus 0.2 available class CE. For P7–P9 primary distribution selection uses equal-tool observed-data NLL on natural plus registered perturbed views with equal group mass. Publish the exact raw-MAE selection control separately. When no monitor support exists, use the fixed epoch ceiling and document the limitation. Compare safeguards to the immediate parent under §12; an unpromoted model remains in the study.

### 10.4 Loss ledger and gradient ownership

P1–P3 use the exact $L_1,L_2,L_3$ definitions in §5.8. For P4 let $L_{pair}$ be the provisional anchored single-head observed-data NLL on both paths and $L_{uni}$ the mean available unimodal NLL. Use the same input width with unused slots explicitly masked. Use a single provisional direct head at zero speed. $L_{fact}$ excludes the discriminator. Adaptation penalties must not leak target data into development.

$$
L_4=L_{pair}+0.3L_{prog}+0.1L_{int}+0.05L_{rob}
+0.01L_{div}+0.1L_{uni}+0.05L_{fact}.
$$

P5a uses the sequence objective in §7.2. Initialize the phase model by copying macro means and rates and expanding phases with the duration multiplier. Use the whole-tool likelihood in §7.6 for P5b with

$$
L_5=L_{sequence}+0.01\operatorname{mean}\delta_p^2+
0.001\operatorname{mean}\nu^2+0.5(\sigma_b/0.5)^2/N_{fit}+10^{-4}\|\beta\|_2^2.
$$

P6 uses $L_6=L_{prog}+0.2L_{class}+0.1L_{auxwear}+0.05L_{wo}+0.001\operatorname{mean}e_{ka}^2$. The auxiliary wear loss uses §7.4 Huber applied to the §7.7 state prediction. Disable unsupported target dimensions. P7 uses initial untilted NLL $L_7=L_{obs}^0+0.001L_{\Delta}$ with $L_{\Delta}$ the unweighted-by-coefficient posterior mean squared corrections of §8.8. P8a uses $L_{value}$ exclusively. P8b and P9 use

$$
L_{8b}=L_{obs}^{tilt}+0.2L_{risk}+0.01D_{KL}(q\Vert p^0)
+0.1L_{rev}+0.001L_\Delta,
$$
$$
L_9=L_{8b}+0.3L_{prog}+0.1L_{class}+0.1L_{int}
+0.05L_{rob}+0.01L_{div}+0.1L_5+0.05L_{auxwear}+0.01L_{wo}.
$$

The Huber term on seconds is a comparison for the point objective. Do not add P7 NLL a second time. P9a logs frozen terms without backpropagating to frozen layers. Apply the generative objective once on the natural stream with detached neural observations. Exclude value-teacher snapshots and calibration from the optimizer. Compare gradient norms and CE/Huber support before tuning coefficients. P10 and P11 use no joint neural loss.

**Break the gate–filter dependency.** P4 learns with the initial state or a state-blind gate. Freeze the fresh path, then fit P5. P6–P8 replay the causal priors as task gate inputs, initializing their newly active input columns at zero. Train those columns with the readout in P8. P9 first permits task gradients through the joint posterior with prior-to-gate feedback detached. Then enable adapter updates under §10.1. Recompute the chronological posterior after each parameter update. Features from a previous epoch cannot serve as current states. Monitor state occupancy and embedding scale against P5.

**Gradient conflicts.** Record cosine similarities among quality, wear, prognosis and transition gradients on shared parameters before clipping. If persistent negative alignment coincides with validation degradation, compare ordinary addition with PCGrad on task gradients only. In randomized order replace $g_i$ by $g_i-(g_i^\top g_j)g_j/(\|g_j\|^2+\epsilon)$ when the dot product is negative, using reference $g_j$. Average projected gradients, keep task-specific heads unchanged, and add generative gradients only on permitted state parameters. Unscale mixed-precision gradients first. Verify by isolated backward tests. Compare wall time and stability against simply freezing more blocks.

**Remaining initialization choices.** Initialize the temperature at 0.1 and freeze it for the first registered comparison. Use three median positive fit gaps for label-free alignment. Use the same gap bandwidth for reverse pairs. Set projection normalization epsilon to $10^{-6}$. The P1 family decoder owns its 32-wide shared projection at initialization. Pass that projection to P2. Retain the P1 teacher as a frozen reconstruction target. For P2 start the domain coefficient at zero and end at 0.05. Use covariance statistics only on the present fit batch. Use scalar quality variance inflation with initial $\nu=0.25$, macro emission scales one and zero pattern offsets. Initialize macro means by the four quartiles of elapsed exposure on fit observations only. This initialization is an optimization device. Evaluate a shuffled initialization to detect age shortcuts. Set initial state mass to phase one for a verified new tool and initialize the binary class mapping logits to zero. For unsupported actions or supervision output missing values with a reason.

For reporting M3 choose gain from 0.05 through 1 in 0.05 increments using out-of-tool MAE. Retain the larger gain on ties for responsiveness. Use equal weight across the three finalist seeds. For a planning cost ratio $c$ with unit planned cost use a primary warning threshold $1/c$ under the one-step cost assumptions in §14. Use ratio 10 for the reference scenario. Use a second threshold chosen from 0.05 to 0.95 by 0.05 on inner validation cost as a sensitivity study. Count the first threshold crossing, record subsequent alert changes separately, and report a missed alert when no timely crossing occurs. No site costs or safety limits are inferred from these defaults.

### 10.5 Nested utility teachers without circular training

For each fit set $F$ and $u\in F$ train a **separate teacher** on $F\setminus\{u\}$ up to P7 with utility disabled. Use its own internal excluded-tool bases. Use predetermined teacher epochs from within this scope or fixed stage caps. Never let $u$ choose its stopping time. Generate clean and intervened traces on $u$ with this same checkpoint. Join $u$'s labels after both forecasts are sealed. Generate the 28 input features with the same excluded teacher so its predictions and utility labels have identical information. A label may affect its own supervised target but may not affect that teacher. Repeat independently for the external monitor using a teacher fit only on $F$. For P8a fit a small regressor on these traces. At inference feed features from the current frozen P7 snapshot, retaining a copy of its state-producing path for the detached reliability calculation. Quantify its extra runtime. Compare student features with a frozen copy as a cost-saving ablation. Teacher training stops at P7, so this recursion terminates.

Never share a fitted encoder, teacher, label-dependent transform or trained gate between different exclusions. Cache unmodified frozen backbone outputs by content hash. Cache fitted assets only by the full sorted scope, config, seed, endpoint and transform version. An explicitly cheaper teacher may use a 64-wide two-layer multimodal network trained for 25 epochs on fit-only features. It must see the modality it assesses. Report its own held-out score and compare full teachers for the main utility hypothesis.

<a id="runbook"></a>

## 11. Implementation runbook

### 11.1 Establish the environment

Pin the reviewed project and vendor revision. Commands are for a fresh machine with Git and uv. Supply legitimate local raw data and weight paths in the copied YAML. Keep the vendor checkout read-only. Distinguish an unavailable private data path from a model test failure.

```bash
git clone https://github.com/taanakoum/MDRUL.git mdrul
cd mdrul
git checkout --detach 44fcfd53935262b44a01ed954a0f0110e355ac3b
git -c core.autocrlf=true submodule update --init
git -C vendor/hmm_model rev-parse HEAD
git switch -c research/mdrul-v21
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements.lock
cp paths.example.yaml paths.local.yaml
# After configuring the local asset paths
.venv/bin/python -B scripts/build_manifest.py --check
.venv/bin/python -B scripts/run_tests.py --jobs 3
```

On Windows use `.venv\Scripts\python.exe`. Do not change validation hashes to conceal missing assets. Compare the pinned vendor code, labels and synthetic generator separately. The steps below define new implementation work, not an already shipped training command.

### 11.2 Code ownership
| Where | Change and test |
|---|---|
| `data/cohort.py`, `data/endpoints.py`, `data/provenance.py` | Add block-pair index and verified class joins. Assert no workpiece ancestors, future reference or test labels. |
| `evaluation/controls.py` → proposed `training/crossfit.py` | Preserve original predictor. Materialize nested base traces, masks, support IDs and counterfactual views. |
| `models/physical.py`, `models/prognostics.py` | Add zero-residual identity path, 120-wide trunk, state-specific expert parameters and bin adjustment. |
| `models/wear.py`, `models/state_mapping.py`, `models/mdrul.py` | Introduce causal block-rate memory, joint filter and posterior mapping. Keep a single endpoint and four macro states. |
| `models/memory.py`, `models/reliability.py`, `models/fusion.py` | Separate root identification, integrity and usefulness. Restore pre-event states for paired interventions. |
| `objectives/survival.py`, `objectives/trajectory.py`, `objectives/robustness.py` | Implement tilted likelihood, conditional transport, intervention supervision and per-tool reductions. |
| `training/arms.py`, `training/stages.py`, `training/refit.py` | New V21 flags default off. Preserve existing config hashes and job plan records. Save teacher and base identities. |
| `evaluation/metrics.py`, `evaluation/report.py`, `evaluation/calibration.py` | Accept a CDF interface, matched point estimates, common query intersections, filtered late metrics and tail support. |
| `evaluation/stress.py`, `evaluation/decisions.py` | Recompute affected base features. Add injury-response timing, inspection utility and negative controls. |

### 11.3 Build in dependency order
1. **Data spine.** Add `data/root_ledger.py` with pure functions to expand ancestry, remove corrupted roots, deduplicate deliveries and return consumption decisions. Save one hand-audited trace per dataset. Ensure the event order agrees with §3 under no corruption.
2. **Mathematical kernels first.** Implement `models/phase_generator.py`, `models/speed_grid.py` and `models/joint_filter.py` against analytic fixtures before neural embeddings. Include a one-node zero-speed mode with four single phases and compare to the reference filter. Save graph-free synthetic smoke outputs.
3. **Representation.** Implement `models/factors.py`, `models/root_attention.py` and `objectives/domain.py`. Test padded batches, one valid token, all sources absent, unknown quality, duplicate paragraphs and context-only settings. Verify branch gradients with toy losses. Recompute the initial-state task gate independently of generator code.
4. **Distribution object.** Implement `models/lifetime.py` with logpdf, logcdf, logsf, interval log probability, quantile, moments and conditional survival. Reduce both node and state axes. Accept grids [B,L,H] and emit [B,L,H]. Test seconds versus normalized units and support at zero. Store the component arrays so a new horizon can be scored offline.
5. **Optimization.** Add `objectives/transport.py`, `training/phase_registry.py` and `training/gradient_audit.py`. Set trainable parameter allowlists by module path. Assert zero optimizer overlap, no teacher gradients, and no old optimizer moments after an intentional reset. Use deterministic evaluation to compare a full sequence to chunked replay.
6. **Run paired pilots.** Overfit two synthetic tools, then run one real inner split from cache through P9, logging all masks, update counts and finite losses. A tiny overfit test validates plumbing only. Reproduce control predictions with the same query hash and match scores from a second script.
7. **Scale up.** Profile one real role including teacher generation, then multiply by actual scope counts. Record cache, latency, peak memory and number of trained parameters per phase. Run one seed for screening and three for finalist comparisons. Keep any unrelated existing jobs separate.
8. **Evaluation.** Build `evaluation/paired_replay.py`, `evaluation/revision_events.py` and `evaluation/inspection_value.py`. Store each forecast before label joins. Generate a long table by tool, query, view and seed. Separate latent-state diagnostics from observed class accuracy.

### 11.4 Proposed experiment configuration

The following new manifest is an implementation target for the experiment parser. Keep existing controls unmodified. Version datasets, reference hashes, transforms, teacher scopes, and exact lists of views beside the manifest.

```yaml
experiment: mdrul_v21_full
dataset: nonastreda
cohort: wear110
endpoint: first_passage_power_flank_wear_110um_v1
folds: nonastreda-loto-v1
screen_rotations: 4
final_rotations: 9
seeds: [0, 1, 2]
query: pass_end
primary: physical/natural
tokens: {force: 16, image: 9, report: 4, width: 64}
factors: {shared: 32, private: 16, context: 16}
pretrain: {masked: true, vicreg: true, contrastive: true, temporal: true}
fusion: {queries: 4, heads: 4, width: 32, mixer_bias: 0.0, history: 2}
gate: {integrity: 24, utility: 28, minimum_quality_spread: 0.1}
state: {phases: [2, 2, 2, 1], nodes: 9, time_scale: 100, observation: 16}
progression: {hidden: 16, blocks: 4, rate_input: 33}
anchor: {kind: usage_abs, penalty: 0.1, crossfit: tool, floor_s: 1}
expert: {input: 120, hidden: [64, 64], heads: 4, outputs: 2}
tilt: {bound: 2.0, edges_s: [100, 300, 600], terminal_logit: 0}
loss: {risk: 0.2, tilt_kl: 0.01, revision: 0.1, correction: 0.001}
train: {tools_per_batch: 2, patience: 10, clip: 1.0, decay: 0.01}
monitor: {near_end_s: 600, service_s: 300, bootstrap: 2000, seed: 0}
```

### 11.5 Online prediction procedure

```python
# Pseudocode. Each event is a delivery or scheduled query.
def step(e, old, net):
    if e.padding:
        return None, old
    pre = old.snapshot()
    prior, log_survival = net.propagate(pre.joint, e.gap, pre.controls)
    roots = pre.ledger.preview(e)
    x = net.adapters(e, pre.reference)
    integrity = net.integrity(x, prior.detach(), pre)
    value = net.frozen_value(e, pre, roots)
    obs, valid = net.direct_only(x, roots, e.acquisition_quality)
    joint, log_measure = net.update(prior, obs, valid)
    gamma = net.marginalize(joint)
    h = net.history(x, roots, pre.memory, integrity, value, prior.detach())
    wear = net.progress(pre, h, obs, e, joint)
    base = net.physical_anchor(e, pre, roots)
    features = net.pack120(h, obs, base, joint, wear, e, pre)
    mu, sigma, hidden = net.experts(features, base, value)
    forecast = net.tilt(mu, sigma, hidden, joint)
    out = net.record(forecast, gamma, wear, log_survival + log_measure)
    return out, pre.commit(e, roots, x, joint, wear, out)
```

For the revision loss fork the same snapshot with no new delivery. Never commit that fork to the operational stream. Keep independent memory per tool, intervention, seed and calibration path. A delayed image with positive intervening cutting exposure is an aged observation. Compare delivery-time conditioning with replay from capture time through the current prefix, preserving original issued records. Serialize every uncalibrated component, tilt, postprocessor version, horizon probability and decision. Store a checksum of the exact available event IDs.

<a id="experiments"></a>

## 12. Experiments and promotion rules

### 12.1 Registered comparisons

Run the following series with identical cutoff IDs, budgets and source eligibility. A model trained with fewer sources gets a separately named information set. Every compared candidate returns raw and matched-filter point predictions. Report a probabilistic score only when a genuine predictive distribution is available.

| Family | Implementation | Question |
|---|---|---|
| Controls | Constant, elapsed, conditional lifetime, ridge usage-only, usage+absolute, usage+relative, calibrated ridge | What can exposure and simple descriptors explain? |
| Neural controls | Existing WP09, M4 zero, M4 latest, M4 repaired, feed-forward single head and free mixture | What do history and state gating buy? |
| Non-HMM sequence | One-layer GRU width 64, temporal convolution with 3 causal width-3 layers of 64 channels and dilations 1,2,4, and two-layer causal transformer width 64, four heads, FFN 128 | Does the structure outperform generic temporal capacity? |
| Landmark model | 200 survival trees, max depth 3, minimum leaf 10 rows and at least two unique fit tools where feasible, equal-tool sampling and the same prefix features | Does a nonlinear non-neural predictor suffice? |
| Full system | Four main switches enabled, P1–P11, source-by-transport mechanism experiments | Which claims survive all comparisons? |

Use the same observed-data objectives for neural controls, dropout 0.1, AdamW 3e−4, cap 50 epochs, patience 10 and same fit roles. Evaluate both identical raw features and comparable aggregated covariates where architecture requires them. For interval-censored data restrict comparisons to compatible estimators. Report unsupported arms instead of changing labels.

### 12.2 Scoring

For tool $u$ let $e_{ui}=\hat R_{ui}-R_{ui}$. Calculate per-tool MAE and MSE first. Primary MAE is the mean of per-tool MAEs and group RMSE is the square root of the mean of per-tool MSEs. Use the same query intersection for paired comparisons and publish excluded IDs and coverage. Report query counts, means, dispersion, individual tools, worst tool, and differences to a prespecified control. Never pool seconds across incompatible endpoints.

$$
\operatorname{Skill}=1-\frac{MAE_{model}}{MAE_{control}},\qquad
\Delta_{out}=MAE_{outage}-MAE_{natural}.
$$

Report both absolute degraded error and the change from clean. A weak clean model can exhibit small degradation. For stress severity plot error, interval score, coverage, source weights and refusal rate, reporting both policies. Reuse 16 monitor views and registered large evaluation suite of 88 views, checking names against `wp05.pilot.suites`. Avoid treating repeated views as independent evidence. For observed missingness compare matched eligible cases and report case mix separately.

Use the registered paired tool bootstrap of 2,000 resamples with seed 0 for comparable metrics. Resample physical tools together with all their views and predictions. Report per-tool signed gains, seed variation, and uncertainty on differences. Small sample sizes and reused development tools limit power. Do not select on a favorable bootstrap draw or interpret folds as independent randomized replications. Mark secondary exploratory comparisons.

### 12.3 Decision gates

Proposed development screens are 3% relative equal-tool MAE improvement for an accuracy module or 5% reduction in positive outage degradation for a robustness module. When clean-to-outage degradation is near zero use an absolute predeclared error margin. As a starting proposal, flag more than 2% deterioration in natural MAE or interval score and more than 5% in near-end positive error. For NLL compare additive differences in nats, since its sign and scale make percentages misleading. Choose tolerances with development data and lock them before final comparisons. Report failures, especially a single catastrophic tool. Treat these as practical screens, not significance levels.

Use a capped development budget. Freeze the final candidate and the equivalent control before opening new outer scores. Register every architecture inspected, including failed runs, reused folds, manual corrections and parallel VLT-HMM access. If an outer result motivates a change, label the later claim exploratory or obtain a new untouched cohort.

### 12.4 Factorial design

Use the Cartesian product of the four binary switches below. Compare one-bit neighbors under common seeds. For each pair estimate the interaction as loss with both enabled minus the two single-enabled losses plus the both-disabled loss, averaging over matched settings of the other two switches. Use loss units with lower better. Report per-tool contrasts before averaging.

| Switch | Off | On | Main reading |
|---|---|---|---|
| A | Age-only anchor | Cross-fitted physical anchor | Natural MAE, CRPS, worst tool |
| B | Level-only diagnosis | Block progression and shared speed | Future same-block wear, early speed, bias slope |
| C | Integrity plus novelty | Incremental utility and counterfactual revision | Outage NLL and p90 versus alert delay |
| D | Untilted experts | Finite-horizon calibration | Late positive error, calibration, early costs |

Run all 16 cells on screening roles as the full design. For a lower-cost exploratory design choose eight cells with D equal to A XOR B XOR C, where each switch is 0/1. This aliases two-factor interactions. Run the complementary eight before attributing an interaction. The full 16-cell design at three seeds and 40 fits per seed requires 1,920 primary pipelines plus teachers. For the key C mechanism cross source-value supervision on/off with transport on/off at fixed A,B,D. Include original fixed-gain M3 on each point output.

Report per-tool differences paired by seed, split, source intervention and query. Summarize mean, median, worst, wins, leave-one-tool influence and seed spread. Plot raw, filtered and matched-delay curves. Preserve original screen thresholds and show comparisons against both the immediate parent and strongest same-input control. Use absolute outage loss beside increase from clean. Compare against prevalence-only Brier and report 100/300/600-second support. Define the first timely warning using a fixed validation-chosen threshold and measure false alarms, delay and misses on tools with enough observed warning opportunities. Exclude no tool because the model missed its alert. Include cases without damage timestamps as unidentifiable for damage response.

**Decision rules.** Claim an accuracy win only against paired ridge under the same processing. A raw improvement over raw ridge is distinct from a filter-free win over ridge+M3. Require a robust improvement to retain natural accuracy and late safety under the original flags. Reject a stability win that delays valid warnings or simply removes a difficult query. Report conflicting results on a Pareto plot. For maintenance, validate whether predicted source value ranks actual reductions in decision cost after inspection delay. Predictive score gain is not monetary value. Use §14.1’s decision model separately.

### 12.5 Mechanism checks beyond the factorial

| Mechanism | Required variants | Failure signature |
|---|---|---|
| Language | No text, template-only, correct synthetic, shuffled, paraphrases, report-only outage | Shuffled language performs identically or duplicate logs tighten intervals |
| Features | Descriptors alone, frozen Mantis, combined, remove bypass, adapters only | Gains come entirely from descriptor bypass |
| Private/context | Shared only, shared/private, three branches, measured context only | Private branch unused or learned context identifies tool |
| Pretraining | Random start, P1, P1+P2, P1–P3, remove cross-tool matching, remove GRL | Better proxy, worse test tool |
| Attention | Gate, current-only attention, historical, one/two/four queries, unconstrained versus roles | Attention almost never receives independent keys |
| Reliability | Masks only, quality, state utility, add novelty, variance inflation, perturbation rank | High reliability assigned to known faults |
| Source model | Ordinary dropout, source outages only, add ledger budgets, add consistency | Improvement only on seen simulated failures |
| Dynamics | Four states, phases only, speed only, both, controls on/off | Grid and prior sensitivity dominate inferred speed |
| Diagnosis | RUL only, frozen label map, joint map, ordered wear, independent multitask readout as comparator | State trajectory loses wear agreement |
| Experts | One head, free MoE gate, state gate, posterior moments, full node mixture | Unsupported experts or no specialization |
| Baseline | Direct, residual anchor, scalar blend, exposure-only, remove elapsed features | Anchor explains all performance |
| Stability | Raw, countdown, M3, point penalty, unconditional transport, gated transport, exact no-news propagation | Slower alerts offset fewer revisions |
| Risk | NLL, NLL+Huber, add horizon score, action quantile, asymmetry on action | Systematic early underprediction |
| Adaptation | Population, online speed only, support wear, adapters, LoRA, full fine-tune | Gains require outcome leakage or substantial support |
| Calibration | Raw, scalar, mean-preserving, ensemble, ensemble plus scaling | Higher coverage with worse interval score |
| Inspection | Fixed, uncertainty threshold, risk threshold, EVSI with delay, oracle bound | Policy relies on unavailable outcomes |

For focused ablations change one factor from the matched parent. Save realized capacity, update count and cache cost. Run the entire comparison set on development roles. Predeclare which contrasts receive outer evaluation. If resources prohibit full outer factorial confirmation, restrict claims to the contrasts actually run and label the others exploratory.

### 12.6 Analysis protocol

Define the primary deployment query as a pass end before later inspection. Report a second panel after inspection. For each dataset and endpoint calculate paired per-tool differences before averaging. Show both mean and median change, win count, worst deterioration, individual dots and leave-one-tool-out influence. Average stochastic replicas within each tool or evaluate the ensemble as deployed. Do not count three seeds as three new tools. Generate 2,000 paired tool resamples of the locked predictions for descriptive intervals. Overlapping training folds create dependence that this procedure does not reproduce. Report this limitation and use independent replication for confirmatory inference.

For exact events compute $\mathrm{CRPS}(F,y)=\int_0^\infty(F(r)-1[y\le r])^2dr$ by adaptive quadrature or a documented grid with tail convergence. For a central interval $[l,u]$ at miscoverage $\alpha$, use $IS=(u-l)+2(l-y)_+/\alpha+2(y-u)_+/\alpha$. Compare outages with $D_u=J_{u,outage}-J_{u,clean}$ on paired eligible rows. Plot severity versus $D_u$, plus raw outage loss. A poor clean model may have small degradation. For right censoring use observed-data scores and a declared supported time range. Do not compute ordinary MAE by setting a censored bound equal to truth.

**Primary claims.** Register source robustness on equal-tool outage log score, temporal consistency on 90th percentile absolute endpoint revisions during low-information intervals, and personalization on unseen-tool log score. Pair each with a constraint on natural MAE, late overprediction, 90% interval score and warning delay. For example, predeclare at most one extra pass of median alert delay and no additional missed critical events on observed eligible tools. Always report raw counts. Use development screens in §12.3 for model choice. For simultaneous formal tests specify a family such as the three primary contrasts and apply Holm adjustment, with tool-level pairing assumptions stated. Results on ten tools may be inconclusive. Never interpret a wide interval crossing zero as equivalence.

**Worked reporting template.** Each row stores dataset, outcome, cutoff, tool count, eligible query count, exact/interval/censored counts, model, seed policy, support policy, MAE, NLL, CRPS, 90% coverage/width/score, late positive error, revision p90, damage lag, missed events, cost and wall time. Use NA with a reason where a metric is unidentified. Publish the absolute V1 and V2 columns alongside differences, including failures.

### 12.7 Direct tests of representation complexity

| Run | Change from full model | Secondary measurement |
|---|---|---|
| R0 | Random adapter initialization, skip all three pretraining phases | Downstream training gap |
| R1 | Remove P1, retain P2 and P3 | Force reconstruction and wear probe |
| R2 | Remove contrastive terms, retain projections and reconstruction | Retrieval, incremental wear and transfer |
| R3 | Remove P3 only | Estimated rate error and temporal rank |
| R4 | Replace split with one 64-wide shared projection and same-width readout | Private-feature intervention and parameter count |
| R5 | Remove private only, then learned context only, in separate arms | Complementary information and load sensitivity |
| R6 | Remove covariance regularization, then reversal, separately | Effective rank and tool-identity probe |
| R7 | Replace interval alignment with same-operation positives | Bias by block and operating condition |
| R8 | Replace exposure-adjusted future change with unadjusted prediction | Clock-only probe and late error |
| R9 | Freeze all adapters after P3 versus gradual unfreezing | Representation drift and seed variance |

Use two forms of evidence for each extra module. First show its intermediate measurement improves under an appropriate intervention. Then test the held-out outcome it is supposed to improve. Measure parameter count, training hours, peak memory, median and p95 streaming latency at batch one, serialized per-tool memory and extra backbone evaluations. For compute parity report performance at equal optimizer updates and at equal total runtime. Record a failure if one perspective reverses the ranking. A mechanism can earn a robustness claim without improving clean MAE, provided its declared guardrails hold.

### 12.8 Minimum publication outputs

1. Equal-tool primary table with 10 individual differences, all seeds, descriptive interval, median and worst tool.
2. Same prefixes plotted with predicted wear by block, macro posterior, speed, observed measurements, acquisition markers and true endpoint only on the scoring overlay.
3. Calibration at each horizon including counts, both tails of the 90% interval, interval score, reliability diagrams and cross-view risk curves.
4. Conditional revision versus actual improvement, missed warnings, false alarms and time to correction for independent inspection changes. Include flat-line and countdown controls.
5. Outage versus corruption severity, confidence saturation, ancestry interventions, chip-only effects and incremental score by predicted utility bin.
6. Factorial interactions with per-tool variation, ablation performance versus cost and external transfer panels. Document which analyses were decided after reading development scores.

<a id="transfer"></a>

## 13. Transfer and adaptation

### 13.1 Dataset holdout

Train Nonastreda + MATWI and test QIT-CEMC, then rotate the held-out dataset. Keep outer target records out of SSL, thresholds, preprocessing fits, stopping and architecture selection. Fixed per-record feature extraction and causal prefix normalization can be specified in advance. Fit source scalers only on source tools. Sample a source domain first, then a tool, then events. Compare equal-domain against equal-tool weighting. Keep common force axes and tool images as the first harmonized input. Document image scale, sampling rate, tool geometry, edge metric and labels for each domain.

Use physical wear error in compatible units as the first transfer target. Where wear measurements differ, compare representation probes under an explicit target-label allowance. For latent states validate ordering against wear on the target without remapping using target test outcomes. Run cross-domain RUL only after registering a shared physical endpoint, exposure scale and censoring policy. Otherwise train separate domain heads for their own tasks. Three rotated domains provide three case studies with overlapping training sets, not three independent estimates of universal generalization.

### 13.2 Parameter-efficient adaptation

Keep these settings distinct, with support and query IDs saved for every run.

| Level | Target information and trainable part |
|---|---|
| L0 | Strict zero-shot with frozen source model |
| L1 | Label-free prefix reference or separately reported bias-only supervised adaptation |
| L2 | Modality adapter updates with measured wear |
| L3 | Adapters plus reliability MLP |
| L4 | Rank-limited updates to fusion attention |
| L5 | LoRA on selected foundation attention projections, with raw inputs and fresh encoding |

Use 5, 10 and 20 labeled inspection observations when supported. Prefer separate support tools and query tools. With one available lifecycle use a chronological prefix and report personalized future prediction, never unseen-tool testing. For a comparable historical diagnostic retain the WP09 first-ten support, embargo operations 11–12 and forecast from 13. True remaining lifetime of a still-running support tool is unavailable online. Its use is retrospective target exposure. Wear-only adaptation is the primary realistic supervised case.

$$
L_{adapt}=L_{wear}+\lambda_{prox}\|\theta-\theta_0\|_2^2,\qquad
W'=W_0+(\alpha/r)BA .
$$

Begin with rank 4, scaling parameter 8, dropout 0.05, selected query and value projections, one zero-initialized factor and frozen original weights. Compare rank 8 in a separately registered sensitivity run. Select step count and regularization with simulated support/query episodes within source tools. Never stop using target query labels. After updating adapters replay the eligible support prefix to rebuild memory and the posterior. Never reuse a hidden state computed by a different parameter set without a consistency check. Report adapted parameter count, labels, compute and change in the original domains.

**Support optimization.** For L2–L4 start at 1e−4, for foundation LoRA at 1e−5. Use AdamW with weight decay 0.01, gradient clipping 1, proximal coefficient 0.01 on the mean squared displacement per trainable scalar and 10 updates per episode. Compare 1, 5 and 20 steps in source simulations only. Full fine-tuning comparator uses 1e−6 and at most 10 steps. Replay history after every adaptation and stop before the first query. Keep online posterior-only personalization as the zero-label control. Report the exact fraction of eligible query exposure lost to support.

<a id="decisions"></a>

## 14. Maintenance decisions

For a planning horizon $h=300$ cutting seconds, compute risk $p_h=F_R(h)$. Call this risk of the registered endpoint. MATWI recording-end probability is not physical breakage probability. Reserve physical maintenance conclusions for validated physical endpoints.

For an illustrative one-step comparison,

$$
C_{continue}=C_{operation}+p_hC_{unplanned},\qquad
C_{replace}=C_{tool}+C_{planned\ downtime}.
$$

With operation cost 0, replacement cost 1 and incident cost 10 in illustrative units, intervention is preferred above risk 0.10. Evaluate ratios such as 2, 5, 10 and 20, plus inspection and lost-life costs. These are simulation assumptions, not estimated plant costs. Use the actual time to the next service opportunity for scheduled replacement. A repeated policy must count each incident or replacement once.

| Evidence | Decision candidate |
|---|---|
| Low risk, observations trustworthy | Continue to next scheduled check |
| High disagreement, failed acquisition or unfamiliar conditions | Abstain and request inspection |
| Risk before the next maintenance opportunity exceeds policy tolerance | Schedule earlier replacement |
| Critical wear confirmed or site rules triggered | Follow existing stop/replacement procedure |

The research system provides recommendations only. It cannot authorize continued use contrary to plant rules. For unfamiliar conditions compare a fit-only shrinkage Mahalanobis distance and ensemble disagreement against simple quality flags. Tune abstention on inner results. Plot risk versus decision coverage. An outlier score is not a failure probability.

If an inspection response model exists, compare expected reduction in decision cost with inspection cost:

$$
EVSI=\min_a\mathbb E[C(a)\mid X]-
\mathbb E_I[\min_a\mathbb E[C(a)\mid X,I]].
$$

Without that model, simulate a request only at realistically available inspections and charge the delay. Never give the policy an unrecorded future measurement. Compare fixed-age, last measured wear, mean RUL, conservative quantile, risk-only and risk-plus-inspection policies. At the first simulated replacement terminate the recorded lifecycle. No post-replacement trajectory can be claimed from that same tool. Report utilization, premature replacement, observed missed events, warning lead time, false alarms, inspection frequency, abstention and cost per lifecycle or exposure. Treat right-censored outcomes as unknown where necessary and show sensitivity bounds. No causal factory savings claim follows from retrospective replay alone.

### 14.1 Active inspection under delay

**Consistency requirement.** For the state-only approximation use the *forecast* component masses after tilting and the respective conditional truncated distributions in prospective outcome averaging. Verify numerically that averaging the hypothetical post-observation forecasts recovers the no-inspection distribution under the chosen approximation. If this fails, apparent value can come from mixing incompatible distributions. Preserve the unmodified diagnostic posterior separately. An alternative is to estimate joint outcomes using a held-out inspection-response model, validating on eligible observed inspections. Never use post-arrival utility to decide whether to acquire that same observation. Mark unavailable intervention outcomes explicitly.

Model the possible inspection result $Y$ with a small observation model fitted entirely on eligible training inspections. A first implementation uses two or three validated wear bins and a missing-result category. Estimate $O_{ky}=P(Y=y\mid k)$ from soft pre-inspection counts $\sum_i\gamma^-_{ik}1[Y_i=y]$ and add 0.5 pseudocount per bin. Use the actual prefix immediately before the inspection, with earlier same-pass force already assimilated if available. Validate bin probabilities and missingness on inner held-out tools. Use fewer bins when sparse. If inspection selection is informative, report the observed acquisition policy and sensitivity to changes in selection.

For the untilted comparison, at zero exposure delay calculate $p_y=\sum_{dk}\Gamma_{dk}O_{ky}$ and $\Gamma^y_{dk}=\Gamma_{dk}O_{ky}/p_y$. Reweight the existing expert distributions by $\Gamma^y$ to estimate prospective risk. This assumes the inspection affects prognosis through state weights alone. Test it against realized post-inspection predictions. A full conditional image generator is unnecessary for this first approximation. Never feed an imagined label to the actual live state.

For a positive cutting delay $g$, estimate $p_{early}=F_t(g)$ from the direct forecast. Propagate the joint state conditional on survival with the CT-HMM. Update the surviving risk curve by conditional survival transport. For a state-only lookahead, compare conditional forecasts from the propagated expert mixture with the transported marginal and log their discrepancy. Use a single declared approximation, not an extra multiplication of survival probabilities. With pre-delivery failure charged once,

$$
C_{inspect}=C_I+C_{delay}+p_{early}C_{incident}+
(1-p_{early})\sum_y p_y\min_a C(a\mid y,\text{survived}).
$$

Compare to the best feasible action without inspection over the same horizon. Charge wall delay even when $g=0$. Respect the minimum scheduling lead time, unavailable inspections and a finite daily budget. Define stop as immediate removal, schedule as commitment at the next feasible slot and continue as operation to the next review. In replay stop after the first removal. Keep incident, planned cost, unused-life penalty, downtime and inspection count separate. Test cost-ratio reversals and measurement-model misspecification. If early failures are unobservable or alternative acquisition times lack support, give partial bounds and restrict the policy claim to simulation.

<a id="tests"></a>

## 15. Verification and troubleshooting

### 15.1 Required automated tests

| Test | Procedure and expected result |
|---|---|
| Split integrity | Intersect fit, monitor, validation and outer-test group sets. Every forbidden intersection is empty. Audit aliases and insert IDs. |
| Future mutation | Change all later images, text, timestamps and labels. Earlier forecasts, references and masks must remain unchanged. |
| Report-label isolation | Replace report outcomes with random values. Forecast tensors and selected epochs remain identical. |
| Duplicate source | Re-deliver a force hash and its report. A second independent likelihood update must not occur. |
| Dependency outage | Remove force at the physical source. Force-derived text and descriptors disappear or are regenerated only from surviving roots. |
| Unknown quality | Missing quality must retain a separate known flag. It must not be encoded as verified poor quality. |
| One source | Normalized weight is one. Absolute trust, quality context or decision uncertainty remains available. |
| Empty event | No NaN, no observation update. Positive exposure advances conditional survival. Zero exposure leaves the posterior unchanged. |
| Streaming parity | Process the same trajectory in a batch, event by event and in resumed chunks. Match query IDs, posterior, moments and quantiles. |
| Padding | Add padded events with extreme values. All real outputs and losses remain identical. |
| Reference | Alter the fourth operation. Earlier reference values are invariant. After operation four the reference freezes. |
| Attention mask | Perturb inaccessible keys and values by large finite values. Accessible outputs remain identical. |
| Masked reconstruction | Hide an axis and modify its hidden descriptor values. Visible inputs must not reflect the change. |
| Gradient path | Check frozen encoder gradients absent, active adapters nonzero, and detached HMM density gradients absent at the bottleneck. |
| CTMC analytic | For one transient rate 2 per 100 s, survival after 50 s is $e^{-1}$ and mean life is 50 s. Verify time units. |
| Four stages | With all rates 1 and initial state one, expected absorption time is 400 s. Verify the linear solve. |
| Mixture | Equal expert distributions recover that distribution. A one-hot posterior recovers its expert. Zero probabilities remain valid. |
| Censoring | With median 100 s, survival at 100 s is 0.5. Check loss $\log2$. A zero censor bound contributes zero. |
| Interval | Verify CDF difference equals survival difference in benign ranges. Test narrow, far-tail and zero-lower intervals. |
| State labels | Each state-to-label mapping row sums to one. Verify only filtered posterior is used. |
| Calibration | Fitting on any external query group triggers an error. Verify reported coverage by recomputation. |
| Revision | State and expert contributions sum to the actual forecast revision. Reset at each new tool. |
| Filter | With gain one recover raw current predictions. With zero gain follow the countdown after initialization. |
| Reproducibility | Reload a checkpoint and reproduce forecasts. Log differences if CPU/GPU tolerances exceed the source protocol. |

For float64 algebra begin with absolute and relative tolerances near $10^{-8}$ on small well-conditioned examples. Use the pinned baseline's device comparison tolerance for GPU parity. Never loosen a tolerance until the source of a discrepancy is understood. Test probability normalization, finite losses and interval ordering on every training batch.

### 15.2 Failure diagnosis and repair

| Symptom | First diagnostic | First corrective experiment |
|---|---|---|
| Good train, bad held-out tools | Tool-ID probe and epoch curves | Shorter training, lower capacity, causal relative features |
| Multimodal loses to ridge | Zero out added feature blocks | Protected bypass and scalar OOF blend |
| MATWI error remains high | Plot terminal wear and channel validity | Separate recording proxy and censored wear endpoint |
| Attention unused | Count distinct fresh roots and historical eligibility | Add causal history and compare latest-image concatenation |
| Queries identical | Pairwise similarity and intervention test | Two queries or mean pooling |
| Force dominates | Remove force, then remove images at identical cutoffs | Source balancing and supervised wear on historical evidence |
| Logs appear unusually predictive | Shuffle, remove parent, inspect templates | Exclude leaking segments and rebuild caches |
| Image SSL constant | Effective rank and variance | VICReg, balanced batch or skip the stage |
| Private features disappear | Private ablation has no effect | Preserve supervised route or remove redundant projection |
| HMM density improves while tasks degrade | Embedding spread and emission floor | Freeze observation and compare PCA |
| One state dominates | Per-tool occupancy and inferred rates | Fewer states, fit-only rate initialization, investigate observation scaling |
| Experts interchangeable | Compare single head and utilization | Share more trunk or retain single head as simpler result |
| Overoptimism | Mean/median gap, state mass, scale, endpoint and filter lag | Quantile policy, calibrated risk, then asymmetric-loss ablation |
| Jitter | Decompose revisions | Address posterior noise or expert sensitivity before smoothing |
| Uncertainty too narrow | Worst-tool/outage coverage and interval score | OOF calibration, ensembles, corrected quality loss |
| Excessive uncertainty | Interval score and width | Remove indiscriminate variance penalties and inspect tails |
| Clock term makes forecasts flat | Compare endpoint revision and elapsed-life skill | Reduce or remove clock objective |
| Invalid censor metrics | Check follow-up support and weights | Shorten horizon or report identifiability limitation |
| OOM or slow extraction | Profile sequence, cache and attention sizes | Precompute features, reduce tokens, carry streaming state correctly |
| Domain transfer fails | Compare units, definitions and acquisition | Common channels, explicit support adaptation or narrow the claim |

### 15.3 Iteration discipline

For every failure record the affected cohort, layer, preceding configuration, diagnostic plot, one proposed change, expected effect and stopping condition. First reproduce with a deterministic fixture. Then test one matched inner comparison. If it fails, revert and retain the result. If it succeeds, repeat on the other dataset and document where the behavior differs. Avoid repeated optimization against an opened outer test.

### 15.4 Executable numerical reference

Run with Python, NumPy and SciPy. This independent fixture was executed during guide preparation. It checks a toy generator, speed quadrature, joint update, variance and survival arithmetic. It uses no dataset and does not validate trained models. The fixture takes the zero rate-floor limit for ease of replication.

```python
import numpy as np
from scipy.linalg import expm
from numpy.polynomial.hermite import hermgauss
from scipy.special import ndtr
x,w=hermgauss(9)
w=w/np.sqrt(np.pi)
b=0.2*np.sqrt(2)*x
assert np.allclose([w.sum(),w@b,w@(b*b)],[1,0,0.04])
k=np.array([0,0,1,1,2,2,3])
d=np.array([2,2,2,1])
G=np.eye(4)[k]
def kernel(offset,g):
    rates=np.logaddexp(0,offset)*d[k]
    Q=np.zeros((8,8))
    Q[np.arange(7),np.arange(7)]=-rates
    Q[np.arange(7),np.arange(1,8)]=rates
    P=expm(Q*g/100)
    assert np.allclose(P.sum(1),1) and P.min()>-1e-12
    return P[:7,:7]
U=w[:,None]*np.stack([kernel(z,200)[0] for z in b])
assert 0<U.sum()<1
V=U*np.array([0.1,0.2,0.6,0.1])[k]
A=V/V.sum()
W=A@G
assert np.isclose(W.sum(),1)
assert np.allclose(kernel(0,25)@kernel(0,75),kernel(0,100))
mu=b[:,None]-np.arange(4)[None,:]*0.1
s=0.5
m=100*np.exp(mu+s*s/2)
v=np.expm1(s*s)*m*m
p=W.sum(1)
md=(W*m).sum(1)/p
mean=p@md
total=(W*(v+m*m)).sum()-mean**2
parts=(W*v).sum()+(W*(m-md[:,None])**2).sum()+p@((md-mean)**2)
assert np.isclose(total,parts)
def sf(r):
    return (W*ndtr((mu-np.log(r/100))/s)).sum()
assert np.isclose((sf(125)/sf(25))/(sf(100)/sf(25)),sf(125)/sf(100))
assert np.isclose(1-0.32/0.8,0.6)
print("survival %.8f mean %.8f variance %.8f"%(U.sum(),mean,total))
```

Expected rounded output is `survival 0.98309806 mean 101.25629394 variance 3436.81278857`. Use these as float64 regression values with absolute tolerance 1e−7. Also compare gradients to finite differences away from clipping boundaries when porting to PyTorch.

### 15.5 Failure drills

| Observation | Discriminating check | Repair and rerun |
|---|---|---|
| Speed stays at prior | Compare joint normalization to per-node normalization on synthetic data | Carry marginal evidence across events and test survival-only updates |
| Speed reaches outer nodes | Plot posterior by grid size and initial age | Increase quadrature support, check clock and left truncation, shrink random effects |
| Phases duplicate state labels | Check tied emissions and total dwell mean | Tie phase parameters and multiply jump rate by phase count |
| Report duplication sharpens risk | Compare root counts and token budgets before and after verbatim copies | Deduplicate before softmax, exclude generated reports from emissions |
| Delayed image appears to predict the past | Mutate later delivery and compare the serialized earlier forecast | Use separate capture and issue fields and append-only forecasts |
| Revision weight goes to zero | Plot novelty by root and age on clean and damaged passes | Freeze evidence teacher, calibrate percentiles on fit prefixes, audit pair exclusions |
| Smooth forecast misses damage | Compare alert timing to raw expert and M3 at equal false-alarm rate | Reduce consistency coefficient and allow credible innovations to override it |
| Mean appears optimistic but median is accurate | Inspect large-scale experts and lognormal moment decomposition | Test mean-preserving calibration and separate action quantiles |
| Censoring improves apparent warning recall | Count excluded labels by horizon, tool and arm | Use common eligibility and report unknown-outcome bounds |
| Inspection policy always requests a photo | Evaluate delay, cost and information gain under uninformative observation rows | Charge once per request and ensure identical rows produce zero immediate information value |
| Adversarial loss improves tool confusion alone | Measure wear, speed and transfer with a frozen probe | Restrict overlapping strata or remove the reversal term |
| Full model beats WP09 but loses to exposure | Recompute identical cutoffs, target definitions and paired skill | Report limited incremental evidence and identify which branch causes harm |

### 15.6 Validate the nonlinear distribution layer

The following executable check complements §15.4. It independently integrates an unequal mixture and checks that the adjusted mass, mean and second moment agree with the truncated-moment formulas. Python dependencies are NumPy and SciPy. It is a synthetic numerical test.

```python
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from scipy.stats import lognorm

bounds = np.array([0., 100., 300., 600., np.inf])
logs = np.array([-np.inf, 0., np.log(3), np.log(6), np.inf])
mu = np.array([-0.5, 0.4, 1.1])
sd = np.array([0.6, 0.7, 0.8])
prior = np.array([0.25, 0.30, 0.45])

def pieces(h):
    z = (logs[None, :] - mu[:, None] - h * sd[:, None]**2) / sd[:, None]
    pref = 100.**h * np.exp(h * mu + 0.5 * (h * sd)**2)
    return pref[:, None] * np.diff(ndtr(z), axis=1)

def density(x):
    return prior @ lognorm.pdf(x, sd, scale=100 * np.exp(mu))

for eta in [np.zeros(4), np.array([0.6, 0.4, -0.2, 0.])]:
    mult = np.exp(eta)
    mult /= prior @ pieces(0) @ mult
    mass, mean, second = [prior @ pieces(h) @ mult for h in range(3)]
    assert np.isclose(mass, 1) and second >= mean**2
    for h, exact in enumerate([mass, mean, second]):
        direct = sum(mult[j] * quad(lambda x: x**h * density(x), l, u)[0]
                     for j, (l, u) in enumerate(zip(bounds, bounds[1:])))
        np.testing.assert_allclose(direct, exact, rtol=1e-7, atol=1e-8)
    print(round(mass, 6), round(mean, 6), round(second, 6))
```

### 15.7 Integration failures and targeted repairs

| Symptom | Reproduce and isolate | Corrective action |
|---|---|---|
| Huge corrections near zero ridge | Count anchors at floor, compare unclamped output | Preserve point control, add floor indicator in a separately dimensioned arm, compare additive residual |
| Base score implausibly good | Replace excluded tool outcomes by noise and rebuild base | Regenerate every supervised transform inside each exclusion |
| Student utility predicts nothing | Inspect score variance of teacher with and without each physical root | Use a teacher with real access to each modality, check source synchronization |
| P9 hides disagreements | Freeze scorer inputs and compare evidence distributions before/after tuning | Use stopped snapshots and remove feedback through prior inputs |
| Same-block gains disappear | Compare verified IDs to row offset after omitted passes | Use acquisition keys, never modulo padded rows |
| Tilt improves NLL yet hurts warnings | Plot risk on both sides of each bin boundary | Compare single horizon and smooth hazard, recalibrate with held-out forecasts |
| Interval mass is zero | Compare extreme-tail cases against numerical integration | Split at bin edges, use log differences, preserve precision through normalization |
| Class accuracy looks perfect | Audit target provenance, availability and event IDs | Remove outcome clauses, rejoin labels and rerun from empty caches |
| Source dropout still leaves a good anchor | Check all descriptor and ridge feature hashes after root removal | Rebuild derived paths before paired scoring |
| Earliest forecasts become identical | Trace unknown masks, population priors and effective channels | Separate genuine cold start from silent input failure |
| P3 predicts future by clock alone | Shuffle same-age features across tools, compare raw and detrended losses | Block endpoint features, use residual change and an age-matched probe |
| Teacher cost dominates | Count unique scope hashes versus actual retrains | Memoize only identical scopes, compare smaller teacher, report tradeoff |

**Before data training.** Check zero-residual equality for all state weights, zero-tilt identity, CDF continuity, tail normalization, analytic versus numerical moments, censored gradients and equivalent units. Check speed-node normalization, missing-block gaps, empty events and duplicated reports. Perturb the excluded tool’s labels and assert identical teacher/base predictions for that tool. Check that masking a force root changes both ridge and neural inputs. Confirm cutoff-aware joins by replacing all future images with random data and comparing earlier serialized forecasts. A zero class count must disable supervised diagnosis and emit an explicit report warning.
<a id="literature"></a>

## 16. Prior work and publication

### 16.1 Targeted reading and reuse map

These links support design choices and comparisons. They are a targeted reading list from the earlier review. Recheck publication status, implementation version, license and data compatibility before citing a final manuscript or vendoring code.

| Study or resource | Use in this project |
|---|---|
| [Nonastreda release](https://data.mendeley.com/datasets/m892d2wtzh/1) | Verify acquisition unit, wear targets and tool grouping against the processed release. |
| [MATWI official description](https://iiw.kuleuven.be/onderzoek/eavise/MATWI/MATWI) and [repository](https://doi.org/10.48804/GK6LHH) | Reconcile public run-to-failure language, signal validity and recorded endpoints. |
| [QIT-CEMC](https://www.nature.com/articles/s41597-024-04345-2) | Verify edge mapping, sample rates, chronological support and external evaluation. |
| [OmniFuser](https://arxiv.org/abs/2511.01320) | Closely related sensor–vision fusion. Compare shared/private processing and adaptive weighting. |
| [Multimodal tool condition and RUL under variable conditions](https://www.sciencedirect.com/science/article/pii/S0278612525001967) | Comparator for joint monitoring, transfer and prognosis. |
| [Multi-task dual-level adversarial transfer for milling](https://doi.org/10.1016/j.knosys.2025.113152) | Establish prior art in transfer. Reserve domain alignment for supported shifts. |
| [Uncertainty-guided multimodal tool wear](https://www.sciencedirect.com/science/article/pii/S095741742600713X) | Contrast separate source quality and predictive dispersion with uncertainty weighting. |
| [Multi-view contrastive learning for tool wear](https://www.sciencedirect.com/science/article/pii/S1474034624003148) | Compare with within-tool soft alignment and exposure controls. |
| [Switching hidden semi-Markov tool-wear monitoring](https://ieeexplore.ieee.org/document/9123581/) | Duration modelling comparator if residence-time diagnostics warrant it. |
| [Trustworthy multimodal tool-wear prediction](https://www.mdpi.com/2673-2688/7/10/400) | Motivate high-wear bias and lifecycle-stratified failure analysis. |
| [MISA](https://declare-lab.github.io/projects/misa/) | Shared/private projections and redundancy reduction, adapted across tasks. |
| [VICReg official code](https://github.com/facebookresearch/vicreg) | Reuse variance and covariance principles with small-batch safeguards. |
| [TS2Vec](https://arxiv.org/abs/2106.10466) | Temporal representation comparison, separating within-pass dynamics and lifecycle evolution. |
| [ModDrop](https://arxiv.org/abs/1501.00102) | Basic random modality deletion control. |
| [QMF](https://github.com/QingyangZhang/QMF) | Low-quality dynamic fusion comparison. Reproduce relevant components under identical cutoffs. |
| [MulT](https://arxiv.org/abs/1906.00295) | Cross-modal interaction with unaligned sequences, restricted here to eligible history. |
| [MultiBench](https://github.com/human-ai-lab/multibench) and [missing-modality robustness](https://arxiv.org/abs/2310.06383) | Stress curves and comparisons under partial evidence. |
| [Deep Survival Machines](https://github.com/autonlab/DeepSurvivalMachines) | Parametric mixture survival reference. Compare learned mixture gating and CT-HMM weighting. |
| [PyCox](https://github.com/havakv/pycox) | Discrete-time hazard baseline with censoring. |
| [Scikit-survival Brier score](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.metrics.brier_score.html) | Evaluate censoring assumptions and support. |
| [Proper scoring rules](https://doi.org/10.1198/016214506000001437) | Distribution evaluation with sharpness and calibration. |
| [LoRA](https://arxiv.org/abs/2106.09685) | Efficient adaptation baseline. Confirm architecture-specific target layers. |

### 16.2 What would support a research contribution?

**Primary hypothesis.** Source-aware interaction between new evidence and eligible history improves unseen-tool wear estimation and probabilistic prognosis under missing or delayed inputs, beyond matched exposure and descriptor controls.

1. **Asynchronous robustness.** Demonstrate meaningful interaction coverage, superior degradation curves and maintained calibration over simple memory, F0, F1 and modality dropout. Explicitly test physical outages versus delivery-feed loss and synthetic report dependence.
2. **Incremental multimodal value.** Demonstrate positive paired skill over simple controls. Establish whether protected physical descriptors and a residual survival baseline prevent harm under domain shift. An improvement caused solely by the baseline is a valuable negative result about the neural component.
3. **Joint diagnosis and prognosis.** Establish that one filtered posterior supports condition mapping and improves state-conditioned predictive distributions. Compare independent-task, shared, direct-head and expert models at fixed cutoffs.
4. **Practical impact.** Quantify warning reliability, temporal responsiveness and simulated cost under multiple policies. Wear-only adaptation is a secondary question.

Existing attention, HMM, SSL, LoRA and multitask learning are prior methods. Do not claim first use without a dedicated novelty search. Avoid claiming causal discovery, independent language evidence, universal cross-domain RUL, verified physical fault classes for unlabelled states, or real factory savings. If the main gain is robustness while average errors are unchanged, write a robustness paper. If sensor value vanishes under strict controls, report the limits of transfer and the diagnostic evidence.

**Figures to generate.** Two-clock event timeline, independent-source activation rate, per-tool paired MAE, wear trajectories by target, state posterior with inspection markers, expert contribution and revision decomposition, raw and calibrated interval ribbons, calibration by outage, corruption-severity curves, risk–coverage and cost–risk frontiers. Label every figure with dataset, endpoint, query cutoff, support allowance and number of tools. Avoid selecting only visually successful trajectories.

### 16.3 Testable novelty hypotheses
**New literature supporting the choices.** These sources inform the comparisons and do not establish priority for this combination.

- [Yao et al., Using stacking to average Bayesian predictive distributions](https://sites.stat.columbia.edu/gelman/research/published/stacking.pdf). Use proper-score predictive stacking as a hard comparator. Our resampling unit is the tool.
- [Dynamic predictions using joint modeling and landmarking](https://arxiv.org/abs/1306.6479). Contrast shared longitudinal wear dynamics with direct forecasts at matched landmarks. The paper’s application is different.
- [Dynamic risk prediction triggered by intermediate events using survival tree ensembles](https://arxiv.org/abs/2011.07175). Use inspection-triggered updates and an event-based non-neural comparator. Keep the pass-end and post-inspection estimands separate.
- [Ma et al., Calibrating Multimodal Learning](https://arxiv.org/abs/2306.01265) and [Provable Dynamic Fusion for Low-Quality Multimodal Data](https://arxiv.org/abs/2306.02050). Compare quality and confidence calibration against paired proper-score utility. Verify applicability to regression and dependent modalities empirically.
- [OmniFuser](https://arxiv.org/abs/2511.01320) remains a direct architecture comparator. Shared/private projections alone are already prior art.

**Proposed paper.** *When should a tool-life forecast change? Source-dependent evidence and distributional revision under asynchronous wear monitoring.* The central hypothesis links the measured incremental value of a physical source to how strongly a conditional lifetime distribution should change. A second contribution tests repeated-location progression as an observable constraint on latent speed. The residual anchor and short-horizon adjustment provide strong controls and a way to isolate where any gain originates. Claim a new method only after a dedicated overlap search. Retain the full advanced model as a reported candidate even if simpler methods win. A credible paper should show exactly which predictions improved, what information arrived, and what decision changed.
Before submitting, record search date, publications and preprints, forward citations, datasets, outcome definitions, comparator code and licenses. Search combinations of “dynamic survival prediction temporal coherence”, “remaining useful life forecast revision”, “landmark prediction consistency”, “dependent modalities evidence double counting”, “random effects continuous time hidden Markov degradation” and “tool wear missing modality”. For each close paper mark whether source ancestry, survival transport, evidence-conditioned update and direct state experts are jointly present. If an equivalent method appears, narrow the claim to the experimental protocol or demonstrable improvement. This guide proposes a method and a novelty test. It does not certify publication priority.

### 16.4 Critical novelty review • 26 December 2026

**Verdict.** This is a credible research proposal. There is no demonstration yet that the combined system beats the best same-input baseline or that its mechanisms are original as a group. The most defensible paper tests a single claim linking physical evidence ancestry to calibrated changes in a lifetime distribution. The full architecture remains mandatory for evaluation. The narrower paper claim does not narrow the implementation.

This is a targeted comparison of accessible papers and abstracts, including 2026 preprints. It is not a systematic review or a certification of priority. Linked papers outside machining establish methodological overlap, not direct benchmark performance. No paper result is a substitute for testing the same split and endpoint.

| Research element | Closest work and overlap | Defensible difference to test | Evidence that would defeat the claim |
|---|---|---|---|
| Shared/private/context and joint tasks | [OmniFuser](https://arxiv.org/abs/2511.01320) already separates shared and modality-specific sensor/vision content in milling. [Condition-adaptive HMM](https://www.sciencedirect.com/science/article/pii/S0888327019304042) already estimates state and RUL. | Alignment of same-location progression after removing exposure prediction, with a retained private branch | Capacity-matched fusion or shuffled block assignments give the same transfer |
| Integrity and predictive usefulness | [SHAPE](https://arxiv.org/abs/2205.00302) addresses modality contributions and interactions. [Credibility-aware fusion](https://arxiv.org/abs/2603.26629) models conditional reliability. [Quality-aware fusion diagnostic](https://arxiv.org/abs/2606.26473) tests whether quality scores affect decisions. | Group acquisition roots and descendants, learn out-of-tool incremental distribution score and use it to govern revision under asynchronously delivered evidence | Permuted scores work as well, or improvements arise from forcing dropout only |
| Repeated locations and speed | [SCTCN-LA](https://www.sciencedirect.com/science/article/abs/pii/S0263224126017562) addresses collaborative multi-flute wear with uncertainty. [Switching HSMM](https://ieeexplore.ieee.org/document/9123581/) models time-varying tool degradation. | Determine whether a common speed variable, learned from repeated positions, predicts later physical increments beyond survival to date | Latent speed collapses, is age-only, or different locations have incompatible slopes |
| Physical feature anchor and tilt | [Distributional Refinement Network](https://arxiv.org/abs/2406.00998) adjusts baseline distribution probabilities. Stacking also predates this design. | Retain conditional shape inside each time band and test identifiable gains in late calibration with interval-censored likelihood | Equal performance from global recalibration or a direct discrete hazard head |
| Forecast revision | [Temporal structure in RUL](https://www.mdpi.com/2076-3417/16/17/8865) addresses inconsistent forecasts. [Wilkinson and Ferro](https://arxiv.org/abs/2606.31621) study forecast sequences and martingale calibration. | Distinguish unjustified drift, useful surprise and forecast error using paired source replay and fixed-deadline diagnostics | A constant filter matches the full accuracy, revision and warning-delay frontier |
| Inspection policy | [Value-of-information inspection scheduling](https://www.sciencedirect.com/science/article/pii/S0951832020306347) already optimizes inspection and maintenance. | Test prospective source selection with delayed delivery, shared ancestry and uncertain response under a fixed budget | Predicted benefit fails to rank actual held-out gains or loses to periodic checks after costs |

### 16.5 Audit against the original research commitments

| Commitment | Required implementation and reporting disposition |
|---|---|
| Frozen backbones and trainable adapters | Preserve all three and the 180-coordinate bypass. Run the selected encoder alternatives from §4.3 separately. Report cache costs. |
| Shared/private/context, SSL, contrastive and temporal training | P1–P3 and R0–R9 remain required. Report the individual P1 tasks and P2 terms separately. Include gradient reversal with and without supported overlapping strata. |
| Learned time encoding, PCGrad, LoRA | Implement as separate named experiments, never silently delete or turn on in the reference. Time encoding is a sensitivity test. PCGrad is a conflict intervention. LoRA uses support-only adaptation. |
| Four queries, original gated average, PCA-16 and learned bottleneck | Keep original mixer and PCA controls alongside the 83→64→16 fresh route. Compare a 32-coordinate emission through a learned 32→16 task bridge, leaving the other 120 expert coordinates unchanged. |
| Reliability and robustness | Retain source outage versus delivery loss, natural missingness, paired perturbations, integrity ranking, utility, and the explicit confidence-width control restored in §6.11. |
| One posterior, current wear, state diagnosis and prognosis | Keep all interfaces. A zero label count prevents a classification result. Predicted condition and measured wear are distinct outcomes. |
| First passage and direct experts | Direct prediction remains primary. Preserve structural comparison and separate weak agreement arm in §8.10. |
| Filter-free stability, M3, 90% interval, asymmetric error | Compare both point filter variants, raw distributions, revision penalties and the separate action output. A filtered point cannot inherit raw interval coverage. |
| Two-source transfer to a third dataset | Run three domain rotations for compatible outcomes. Use wear or a separately labeled probe when endpoints differ. Report test-tool counts and source-only versus target-adapted results. |
| Distributional uncertainty and adaptive inspection | Preserve the complete §9 and §14 paths. Add the empirical conformal sensitivity and independent inspection response tests. |

### 16.6 Required novelty challenge experiments

Keep the full 16-cell design. The following are diagnostic additions, with matched cohorts and paired seeds. Declare confirmatory versus exploratory tests before accessing the next cohort.

1. **Utility intervention.** Freeze all model parameters. Shuffle only predicted utility within source, exposure stratum and acquisition pattern, then separately shuffle integrity. Replay the entire downstream trajectory, including recurrent feedback. Compare to zero utility, equal weights, negative utility, quality alone and a post-hoc best-source oracle used only as an unattainable upper bound. Include a synthetic positive control where a quality flag selects the correct source. Report score changes, forecast sensitivity and utility sign accuracy. Permutation invariance can reflect redundancy or an unused gate. Distinguish by verifying oracle headroom.
2. **Provenance intervention.** Compare an identical repeated report, a paraphrase, a second independent acquisition of similar content and deletion of the physical parent. Require numerical invariance to a verbatim retransmission. Report paraphrase drift without claiming exact text invariance. The model must be capable of using genuinely independent evidence even when its values are similar. Match the count and timing of tokens across controls.
3. **Progression identification.** Compare fixed-offset mixed effects, random-slope wear regression, independent block slopes, the hierarchical filter and shared-speed progression. Permute block IDs within tool while preserving frequencies. Compare survival-only speed posterior, force-only, image-only and multimodal inference at fixed prefixes. Forecast measured increments on later blocks and later passes. Verify B1–B4 against acquisition metadata before using the word flute. If mapping remains unknown report a repeated-position hypothesis only.
4. **Chronological utility transfer.** Fit a utility teacher using one architecture, evaluate its utility predictions on a second frozen forecaster, and reverse. If ranking does not transfer, state that the learned value is predictor-specific. Compare a compact teacher with a full one and report the marginal compute cost of both.
5. **Forecast coherence.** Compare §9.7 against raw, point, fixed gain and evidence-gated paths. Match warning false alarms and forecast query IDs. Show changes in proper score at informative inspections and uninformative updates separately. A method that merely suppresses all revisions fails.
6. **Tilt test.** Compare global bin offsets, temperature scaling, state-specific experts alone, a baseline refinement network and a discrete-time hazard predictor. Use identical input sets. Count observed outcomes in each bin by independent tool. Repeat with time boundaries shifted by ±20% without reselecting the best grid. Publish failures at sparse horizons.
7. **Independent confirmation.** Freeze models and all decision parameters before a new tool collection. Determine the number of new tools by simulation using plausible paired effects, variance, censoring and operating-condition strata. Publish sensitivity to effect inflation from the original ten tools. The historical ten remain development evidence irrespective of how many models are fitted.

**Claim hierarchy.** If the source and revision interaction replicates, lead with that mechanism. If its interaction vanishes but the skill gain persists, report additive improvements. If speed predicts independent wear progression, a second study can focus on interpretable personalization. If only a simpler predictor wins, the most credible contribution is a benchmark identifying where multimodal complexity fails. Do not describe a descriptor ridge as a first-principles physical law.


<a id="release"></a>

## 17. Release checklist

- [ ] Pin code, data, encoder and scoring hashes. Record which development tools have been examined in either parallel project.
- [ ] Document clocks, source graph, label availability, endpoint semantics, censoring and excluded rows.
- [ ] Reproduce the baseline semantics and validate replay, time scaling and the registered controls.
- [ ] Run analytic fixtures and causal future-mutation tests before using expensive compute.
- [ ] Freeze the comparison matrix, arm names, losses, thresholds, stopping criteria and compute budget.
- [ ] Save each fold's fit, monitor, support, validation and query IDs. Refit all stages with the stated protocol.
- [ ] Log failed runs, selected epochs, trainable parameters, timing, cache sizes and state/feature diagnostics.
- [ ] Produce predictions before attaching test outcomes. Verify scores independently from saved predictions.
- [ ] Publish per-tool, natural and outage results with endpoint-specific denominators and uncertainty.
- [ ] Report both unsuccessful and successful adaptations. Separate target-exposed analyses from strict evaluation.
- [ ] Verify checkpoint replay, dependency licenses, clean source checkout and reproduction instructions.
- [ ] State exactly which hypotheses the evidence supports and which remain unresolved.

- [ ] Run duplicate, ancestry, quadrature, transport and variance fixtures.
- [ ] Archive complete factorial contrasts, unsupported tasks, adverse outcomes and response delays.
- [ ] Separate the full scientific comparison from selection of an operational model.
- [ ] Verify all 120 expert coordinates, dual physical and neural intervention paths and zero-correction recovery.
- [ ] Publish separate outcomes for current wear, state classification where labeled, and probabilistic prognosis.
- [ ] Freeze the prospective protocol before acquiring further confirmation tools.

**First integrated milestone.** Run the numerical fixtures, then produce one end-to-end trace on a single locked inner role. Include the exact controls, evidence exclusions, progression estimates, 9×7 posterior, 36 expert components, four probability masses, 12 survival comparisons and both raw and calibrated predictions. Repeat the trace with a duplicate report, missing force, delayed inspection and no new observation. Inspect every difference before launching the multi-seed comparison.
