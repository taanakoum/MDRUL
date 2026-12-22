# Project 14 | MDRUL
## Source-aware multimodal degradation learning for joint tool diagnosis and probabilistic prognosis

**Engineering specification and experimental protocol · 22 December 2026 · Revision 1**

**Decision.** Preserve the WP09 event stream, locked tool splits, frozen encoders, one continuous-time hidden Markov model (CT-HMM) and four state-specific remaining useful life (RUL) experts. First establish whether a small model can use physical descriptors, earlier inspections and current evidence better than the existing predictors. Add representation learning only after the comparison is working. Every proposed improvement below is a hypothesis until tested.

**Scope.** This document specifies a parallel MDRUL research project. It includes the data contract, implementation order, equations, optimizer schedule, controls, falsification tests and decision evaluation. It does not report a trained MDRUL model. Existing results come from the pinned repository. Design choices and thresholds are proposed starting settings. The previous MDRUL notes informed this revision. Where those notes differ, this document explicitly resolves the difference.

### Navigation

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
## 1. Source snapshot and baseline

Pin [HMM-model at 07de0dc](https://github.com/taanakoum/HMM-model/tree/07de0dcc3abff3b0c3a0c353fd43a8be20f299fc). The WP01 release identifier is `ac0d595d6273a04d3004056e5a62db24691516a9fdffbdff752efdd562951c40`. Verify its manifest against `artifacts/wp01/CURRENT.json`. Record the full commit, release, encoder checksums, configuration hash, hardware, dependencies, random seed, dataset and forecast cutoff in every run.

The [results ledger](https://github.com/taanakoum/HMM-model/blob/07de0dc/RESULTS.md) reports the following grouped development MAE in cutting seconds. These are source rotations from outer fold zero, with eight Nonastreda tools and thirteen MATWI sets. Do not compare them directly with a different endpoint, forecast time or final outer-test aggregate.

| Feature experiment | Nonastreda | MATWI |
|---|---:|---:|
| Constant | 1,034 | 1,629 |
| Usage and context | 902 | 1,991 |
| Usage plus Fourier exposure | 928 | 1,863 |
| Physical descriptor bank | **824** | 3,085 |
| Descriptors plus causal trends | 849 | 3,061 |
| Descriptors plus spectral features | 845 | 2,890 |
| Condition interaction | 824, inapplicable | 2,972 |
| Frozen Mantis | 965 | 1,969 |
| Mantis plus descriptors | 856 | 2,848 |

The descriptor bank reduced Nonastreda error by about 8.6% relative to usage. Adding Mantis to the bank increased MAE by 32 seconds. On MATWI all arms in this table lost to the constant predictor. In a separate earlier comparison, elapsed-life MAE was 929.1 and 1,468.0 seconds respectively. The earlier A1 pilot reached 1,184.7 and 1,582.2 seconds with one epoch per phase. That pilot cannot establish convergence. A reported 87.9% average MATWI interval coverage concealed a worst tool near 49.5%. Longer strict training in a separate diagnostic increased unseen-tool error from 820 to 1,266 seconds and from 1,079 to 2,094 seconds. Use these observations to prioritize controls, short training and worst-tool analysis.

The pinned `status/WP09.json` records zero completed registered training fits out of 150 planned, with no outer scores read. `artifacts/wp09/smoke.json` contains smoke runs. Verify any newer results against the actual run registry before treating them as evidence. Run WP09 unchanged. The registration in `configs/wp09.json` takes precedence over stale descriptions of sealing in older reports. The registered run is unsealed for reporting. Keep report labels inaccessible to all model selection, normalization and adaptation steps. For MDRUL, write forecasts before joining report labels.

### What the current implementation actually does

- A0 uses F0 with one operating regime. A1 uses F1 with one regime. A1r adds early references. A2 uses three operating regimes. A1c adds 0.3 condition dropout on MATWI. Retain all registered controls.
- F1 attends over two pooled tokens per modality with four queries. It averages the query outputs and adds a gated residual initialized with logit −3. It requires two fresh physical sources, which almost never coincide on natural Nonastreda events. A weak A1–A0 difference cannot establish that historical interaction is useless.
- `wp06/model.py` computes neural mixture weights directly from the filtered posterior. Its current trunk consumes readout history and regime embeddings. Four transient states plus one absorbing endpoint imply four positive-life experts in the one-regime case.
- The integrated encoding path uses `torch.no_grad()`. WP09's joint phase updates the HMM, trunk and heads. Representation-level joint fine-tuning needs a deliberately separate gradient-enabled path.
- The CTMC math supports endpoint censoring, but `wp09/train.py::load_outer` requires exact endpoints. The expert objective accepts positive exact labels. A new endpoint protocol must change the data loader, initialization, training, stopping, scoring and calibration together.
- The supplied plan's 240k parameter estimate omits potentially substantial pooling, context and history costs. Measure parameters rather than using that estimate as a result.

<a id="data"></a>
## 2. Data and endpoints

### 2.1 Immutable sample unit

A physical tool lifecycle is the statistical unit. An operation is a machining interval. An event is a delivery or pass end. A query is an eligible forecast request. An image crop, force window, copied report or outage view never becomes another independent tool.

| Released manifest count | Nonastreda gap clock | MATWI inclusive clock |
|---|---:|---:|
| Tool or set identifiers | 10 | 17 |
| Pass ends | 313 | 1,700 |
| Inspections | 303 | 1,663 |
| Valid positive RUL queries | 303 | 1,683 |
| Queries without force source reference | 76 | 0 |
| Inspections at zero additional cutting exposure | 303 | 1,663 |

These counts come from the reviewed release. A non-null source field does not establish a valid signal. Nonastreda has 132 duplicate force groups with 134 redundant group members in its upstream decisions. The reduced timeline has 79 pass ends without a force reference, including 76 valid queries. These counts describe different populations. Keep the latest logical member of each duplicate group according to the release. Retain elapsed exposure for earlier operations.

### 2.2 Nonastreda

Use `non-gap-v1` and keep `non-recorded-v1` as a clock sensitivity study. The public dataset's 512 observations are distinct from the reduced prognostic timeline. Primary outcome is time in cutting seconds to the first recorded dulled inspection. Do not train on the endpoint photograph as a precursor. T6 and T8 were recorded dulled at 76 and 65 µm in the development audit, compared with about 109–119 µm on six other tools. Replacing the endpoint by 100 µm changes the scientific question.

Preserve three force axes, tool photographs, and available flank-wear, gaps and overhang measurements with their individual units and validity flags. Treat chip and workpiece images as extra visual views only after verifying availability. A scalogram and the force recording from which it was computed share one physical parent. Operating settings absent from this release receive an unknown context embedding. Never insert tool ID as a predictive feature.

Use sharp/used labels on eligible pre-endpoint inspections. A terminal dulled classification requires a separate post-inspection diagnostic protocol with independent held-out labels. Do not set transient state four equal to a verified dulled label.

### 2.3 MATWI

Use `matwi-inclusive-ns-v1`. Preserve `remaining_recorded_operation` for the WP09 comparison. The public description refers to tools run to failure, but the reviewed processed endpoint is recording end. Report this proxy by its actual name. Development terminal wear spans 45–450 µm. Investigate Set17's two inserts and keep both in one split group unless a documented physical dependency analysis supports a different design.

The repository reports no valid force in Set03, dead or clipped Fz in Sets 04, 05, 06, 10 and 11, and substantial Fx problems in Sets 12 and 16. Recorded valid fractions were 0.98 for acceleration, 1.00 for microphone, 0.75 for Fx, 0.90 for Fy and 0.59 for Fz. Recheck these with the raw release. Mask failed axes before encoding and remove dependent features. Fit a force-only common trunk before adding vibration or acoustic streams. Keep extra sensors separately tagged and document whether each setting is genuinely measured.

For an additional physical endpoint, register a flank-wear threshold and measurement convention before evaluation. The previously examined 200 µm sensitivity yielded seven crossing sets among twelve eligible development sets. Sets 1, 6, 9 and 13 never reached 200 µm in the prior audit. A threshold study does not repair invalid sensors. Establish whether the relevant measurement is mean, maximum, per-edge or per-insert wear. Do not silently mix them.

### 2.4 QIT-CEMC

Defer until the core model and endpoints are fixed. Audit acquisition order, physical cutter count, edge IDs, end versus side views, measurement units, change points, missing acquisitions and tool replacement. Group all eight wear views of an acquisition together. Treat the 68 acquisitions as a possible single-lifecycle case until verified. The reported long force and vibration recordings require windowing. Verify actual sample rates and existing filters before resampling. At 10 kHz, inspect raw force and vibration spectra, choose a common physically supported passband, anti-alias before downsampling and retain native-band features separately. Torque, vibration and acoustic signals require independent channel definitions. Never apply an acoustic high-frequency cutoff to a lower-rate force signal.

Use a defined edge aggregation, for example maximum valid flank wear when the endpoint is defined by the most worn edge. Include view count and missing-edge status. Compare crop pooling with an individual-edge model under the same grouping. With one lifecycle, use frozen external testing or a chronological adaptation case. Do not infer population-level tool generalization from windows.

### 2.5 Label construction

Let $E_i$ denote accumulated cutting seconds at the query. Store labels separately from inputs. For an exact recorded event at $T$, $R_i=T-E_i$ for $E_i<T$. At or beyond the endpoint exclude positive-life loss. For a known event in $(T_L,T_U]$, store $(L_i,U_i]=(T_L-E_i,T_U-E_i]$ at eligible queries known to be event-free. For a last event-free inspection at $C$, store the lower bound $c_i=C-E_i$. A zero lower bound provides no positive survival information. Exclude ambiguous queries after the last known event-free measurement unless a proper observation model supports them.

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
    state.commit(event, fresh, posterior)
    if event.is_query:
        emit_once(event.id, predict(readout, posterior, state))
```

Keep the survival normalizer for the sequence likelihood. On empty events do not pass an all-masked tensor through softmax. For stale-only readout use the most recent eligible summaries with ages and seen flags. If nothing has ever arrived use a learned empty-history vector and exposure-only fallback. Never backfill from later readings.

**Source ancestry.** Use `wp05/replay.py` and the controlled generator in `reference/maintenance_logs.py`. Distinguish removal of a delivery feed from loss of the physical source. If a parent is destroyed, regenerate derived text from surviving information or remove it. A synthetic report and its force recording share one source. A later duplicate rendering must not create another independent likelihood update. Preserve a list of parent keys and rendered variants. Use only allowlisted facts available by the event. Ban measured target wear, condition labels, RUL, future faults, final inspection counts, filenames encoding outcomes and eventual stopping reasons.

For a log derived from force and maintenance metadata, remove only the force-dependent segment when applicable. Validate that a synthetic log produced after a simulated sensor corruption does not describe the clean reading. Keep a force-plus-image baseline, structured metadata, source-tagged logs, paraphrases and shuffled eligible logs as controls.

<a id="architecture"></a>
## 4. Architecture and tensor contracts

### 4.1 Data flow

```mermaid
flowchart TD
    F[Force and descriptors] --> A[Frozen encoders and adapters]
    I[Inspection] --> A
    T[Source-tagged logs] --> A
    A --> S[Shared and private features]
    S --> G[Fresh evidence gate]
    S --> H[Prior event memory]
    G --> Z[16D observation]
    Z --> C[One CT-HMM]
    H --> Q[Four-query interaction]
    G --> Q
    C --> Y[Health class probabilities]
    C --> R[Four RUL experts]
    Q --> R
    Q --> W[Wear regression]
    C --> W
    F --> D[Descriptor projection]
    D --> R
    D --> W
    R --> P[Predictive mixture]
    B[Exposure survival control] --> P
    P --> U[Calibrated decisions]
```

Memory in the diagram always means a snapshot taken before the current delivery. Current evidence enters future memory after the update. The diagram shows the full candidate. The first implementation reuses the original observation map and adds only one intervention per experiment.

### 4.2 Tensor notation

$B$ is a batch of tools, $L$ the padded event count, $S_T$ the number of log segments, $K=4$ the number of transient states in the one-regime model. All tensors below have leading dimensions $[B,L]$ unless noted. Boolean masks use true for valid entries in the data layer. Translate explicitly into each attention library's mask convention.

| Field | Trailing shape | Contract |
|---|---|---|
| Force features | 12 × 256 | Three axes and four temporal bins from Mantis-8M |
| Descriptor values and known flags | 60 each | Existing causal physical bank, fixed order |
| Image features | 9 × 384 | DINOv2-S CLS plus 2 × 4 region grid |
| Text features | S_T × 1024 | Qwen3-Embedding-0.6B, initially one segment, optionally up to four |
| Force, image, text tokens | 16 × 64, 9 × 64, S_T × 64 | Independent token masks |
| Available, new, usable, seen | 3 each | Separate semantics for every field |
| Quality and known | 3 × 5 each | Unknown quality is distinct from poor quality |
| Capture ages | 3 × 2 | Exposure age and wall age, with known flags |
| Condition vector | 16 | Prior interval and current event separately |
| Shared and private pooled | 3 × 32, 3 × 16 | Missing private vectors zeroed after projection |
| Interaction outputs | 4 × 32 | Project flattened 128 to 32 |
| Fresh observation input | 83 | 32 shared, 48 private, 3 fresh-valid indicators |
| Observation | 16 | Valid only when new evidence exists |
| Protected descriptor feature | 16 | Optional compact bypass |
| Posterior | 4 | Conditional on being operational |
| Expert outputs | 4 × 2 | Log-location and unconstrained scale |
| Wear output | number of targets | Dataset-specific unit and target masks |

Maintain separate padding, observation, query and target masks. A padded event has no effect, a real empty event advances exposure, and a valid observation without a query can alter the posterior. Never infer one flag from another.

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

### 4.5 Shared and private features

$$
s_m=\operatorname{LN}(P^m_sz_m),\qquad v_m=P^m_vz_m,\qquad S_m=P^m_sZ_m.
$$

Here $z_m$ is pooled, $Z_m$ token-level, $P_s^m$ maps 64→32 and $P_v^m$ maps 64→16. Reuse the shared projection weights for tokens and pooled features. Use L2 normalization specifically for cosine comparisons. In the first model use a single projection without decomposition, then compare against the separated version at comparable capacity.

Weak redundancy penalty, computed for each fit tool with enough valid observations, is

$$
L_{sp}=\sum_m\|\operatorname{Cov}(s_m-\bar s_{u,m},v_m-\bar v_{u,m})\|_F^2/(32\cdot16).
$$

Tool means here are loss statistics only. Never center test features on the complete future lifecycle. A zero private vector also minimizes this loss. Monitor private variance and downstream changes when private inputs are zeroed. Remove the branch if it has no incremental value. Shared/private is a useful inductive bias, not a proof of causal disentanglement.

<a id="ssl"></a>
## 5. Adapter pretraining

All three stages below can update adapters. The backbone stays frozen. First build the supervised system without these stages, then insert successful pretraining stages before supervised fitting. Train with fit tools only, including for label-free objectives. Monitor tools may be evaluated with fixed held-out transformations for stopping but never contribute gradients, target statistics or negative queues.

### S1a. Masked sensor features

Sample contiguous blocks covering about 40% of the 12 valid force tokens. With probability 0.15 hide one complete valid axis. Resample if nothing remains visible or no target is valid. Replace hidden inputs with a learned mask vector before token mixing. Do not mask an originally absent axis and call its missing value a reconstruction target.

For every masked target, hide derived axis descriptors, cross-axis descriptors and synthetic reports that could reveal it. Build a dependency map from the actual descriptor code. Masking a contextualized cached embedding is weaker than masking the waveform before the encoder. Report the task as cached feature reconstruction.

$$
L_F=\frac{1}{|\Omega|}\sum_{j\in\Omega}
\rho(D_F(Z_{F,j}),\operatorname{sg}(\widetilde H_{F,j}))
+0.5\,\rho(D_\phi(z_F),\operatorname{sg}(\widetilde\phi))_{\mathrm{hidden}} .
$$

Use a 64→256 linear decoder and a 64→60 descriptor decoder. Tildes mean fit-scaled targets, $\rho$ is mean Huber loss with initial delta 1, and sg stops target gradients. Average each term over its own valid coordinates. Discard decoders at inference. Compare reconstruction with a training-mean baseline, then test a frozen wear probe. Improved reconstruction alone is insufficient.

### S1b. Visual consistency without collapse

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

### S1c. Synthetic language

No standalone language-model pretraining. Initially use the existing single report. Optionally add source-tagged segments for schedule, maintenance, data/machine status and force observations. A controlled paraphrase may receive $0.1(1-\cos(z_T,z_T'))$ alongside a predictive objective. Do not optimize agreement alone. A segment that is unavailable, deleted or generated from the same source cannot create a new physical positive pair.

### S2. Within-tool contrastive learning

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

### S3. Temporal latent prediction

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

<a id="fusion"></a>
## 6. Source-aware fusion and robustness

### 6.1 Reliability, availability and absolute evidence strength

For each modality keep $a_m$ available, $b_m$ newly delivered, $v_m^{ok}$ usable, and $j_m=a_mb_mv_m^{ok}$. These are distinct from the learned confidence. Compute quality from measured validity, signal saturation, clipping, missing segments or image properties supported by the actual schema. Keep five quality-known indicators. Use a consistency score against detached summaries of other independent sources, excluding own descendants.

$$
c_m=\cos(s_m,\operatorname{sg}(\bar s_{other})),\quad
r_m=\operatorname{sigmoid}g_m([q_m,k_m,c_m,\ell_E,\ell_t]).
$$

The previous 13-input proposal has no explicit flag for unknown consistency or wall time. Use 13→16→1 only with unambiguous sentinels. The recommended explicit version adds two known flags for a 15→16→1 MLP. Ages are $\log(1+\Delta E/100)$ and $\log(1+\Delta t/100)$ in seconds. Use zero plus missing flag for unavailable wall clocks. Disagreement can signify newly visible damage. Never deterministically discard a disagreeing image.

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

Use $[h_A,h_B,a_1,a_2,a_3,n_{sources}]$ of width 68 in a 68→16→1 mixer. Initialize the final bias to +2.2 and final weights near zero. Then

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

The earlier 115-dimensional proposal combined private features, context and a fused representation differently. The explicit 83-vector above keeps history and operating context out of the fresh observation. Feed context separately to avoid generating apparent fresh evidence from a repeated old photograph. Never allow the generative density to improve simply by shrinking a trainable observation toward the emission floor.

### 6.4 Robustness curriculum

Keep `wp05.replay.training_view` and registered suites untouched for comparisons. In a separate training arm, use a proposed initial mix of 50% natural, 30% registered outage and 20% corruption draws after a clean warm-up. These are training draw probabilities, not estimates of factory occurrence rates. Sample a complete replay per tool so references and histories remain coherent. Use paired clean and degraded examples when training quality rankings.

| Stress | Moderate | Severe | Required implementation |
|---|---|---|---|
| Force | Noise or short gap | Dead axis, clipping, drift | Recompute affected descriptors, embeddings and logs |
| Vision | Mild blur or lighting shift | Obstruction or loss | Change pixels before frozen extraction |
| Delay | One operation | Multiple operations | Preserve capture time, alter delivery |
| Text | Segment omission | Conflicting or stale narrative | Preserve provenance and label the intervention |
| Cross-source | Independent disagreement | Combined dropout and corruption | Separate plausible damage from simulated faults |

For cache-only comparison, precompute a transform bank with recorded seed, parent and severity. A proposed image bank uses four mild training views plus six corruption families at two levels. If features instead of pixels were perturbed, report a feature-noise test. Hold out at least one corruption family or severity to test overfitting. Never use clean descriptors or log content to repair unavailable inputs.

$$
L_q=[\eta-r^{clean}+r^{bad}]_+,\qquad
L_{unc}=[\log(s^{clean}_{det}+\epsilon)-\log(s^{bad}+\epsilon)]_+ .
$$

Start with ranking margin 0.1. Compare BCE on $1-d_m$ only when severity is well defined. Use full predictive standard deviation or a fixed interval-width statistic for $s$. The sign above penalizes unjustified narrowing. The supplied notes used the opposite sign. Apply only to paired information-destroying corruptions where the ordering is justified. Never demand wider intervals for every disagreement.

Directly supervise clean and degraded task predictions. Optionally add detached clean-teacher Huber consistency divided by a floored clean scale where enough information remains. Skip it when losing an essential modality or a real damage event justifies revision. Check interval score to catch indiscriminate variance inflation.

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

Concatenate $h_{read}$ (32), $V$ (16), physical bypass (16) and $\gamma$ (4). Use 68→32→number of targets. Provide a documented null observation or historical summary for empty events. During S4, before the HMM is available, use a temporary 64-wide input or reserve the final four entries as zeros with a defined stage flag. Do not initialize these slots from true states.

$$
L_{wear,u}=\frac{\sum_{i,j}m_{ij}\rho((\hat w_{ij}-w_{ij})/s_j)}
{\sum_{i,j}m_{ij}}.
$$

Use fit-only positive scales $s_j$ and skip tools without a measured target for that loss. Report native physical units per target. Apply nonnegativity in physical units when justified. Do not apply Softplus directly to standardized targets that may legitimately be negative. Include per-target counts, MAE, RMSE and $R^2$ where variance is nonzero. Separate current-photo measurement, pre-inspection estimation and outage evaluation. No current ground-truth wear enters the same prediction.

<a id="rul"></a>
## 8. Probabilistic prognosis

### 8.1 State-specific experts

First reproduce the source trunk. For the proposed readout concatenate 16 observation coordinates, 32 interaction features, 16 physical features, 16 operating features, four posterior probabilities, one normalized entropy and two exposure features. This totals 87. The last two can be $\log(1+E/100)$ and $\log(1+\Delta E/100)$. Compare removing both to detect exposure shortcuts. Use an 87→64→64 shared trunk with GELU and four 64→2 heads. Each expert returns $\mu_k$ and raw scale $b_k$.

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

Extend `load_outer` and label joins to supply kind, exact, lower, upper and eligibility. Replace the exact-only mean-log initialization with the fit survival scale for mixed records. Extend S4, S6, S7, stopping, interval coverage, warning labels and scoring in the same change. A right-censored record with bound below a decision horizon has an unknown event status at that horizon.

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

Only if bias persists evaluate $L_{over}=(1+2\mathbf1[R\le600])[(\hat R-R)/100]_+^2$ with initial weight 0.05 for exact labels. Compare five-minute Brier supervision $L_{risk}=(F_R(300)-\mathbf1[R\le300])^2$ on known outcomes. Score both the central estimate and full distribution to detect artificial pessimism. Avoid jointly turning on overprediction, clock and monotonic penalties.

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

<a id="training"></a>
## 10. Training schedule

### 10.1 The fitting algorithm

Research order and training order differ. Implement the supervised model first. When an SSL stage is approved it initializes the supervised model in every eligible inner fit, never by pretraining once on all tools.

| Stage | Trainable | Objective | LR and epoch ceiling | Checkpoint criterion |
|---|---|---|---|---|
| S0 | None | Release tests and WP09 certification | No new training | Manifest, roles and forecast parity |
| S1 | Adapters and temporary decoders | Separate $L_F,L_I$ | 3e−4, 50 | Monitor reconstruction and variance checks |
| S2 | Adapters, shared and private projections | $L_{FI}+0.2L_{S1}+0.05L_{sp}$ | 1e−4 adapters, 3e−4 projections, 40 | Monitor alignment plus blocked probes |
| S3 | Adapters, shared projections, temporary predictor | $L_{next}+0.1L_{ord}+0.2L_{FI}$ | 1e−4, 30 | Monitor next-step loss versus persistence |
| S4 | Fusion, bottleneck, physical features, direct RUL and wear, adapters | $L_{R,direct}+0.5L_{wear}+0.1L_q+0.05L_{sp}$ | 1e−4 adapters, 3e−4 others, 50 | Registered small-suite monitor criterion |
| S5 | HMM prior, rates and emissions | $L_H$ | 1e−3, 100 | Monitor HMM composite |
| S6 | Experts, readout, wear and class mapping | $L_R+0.5L_{wear}+0.1L_{class}$ | 3e−4, 50 | Monitor prediction criterion |
| S7a | HMM plus S6 modules | $L_H+L_{S6}$ | 1e−4 HMM, 3e−4 heads, 30 | Same criterion and state diagnostics |
| S7b | Optional adapters, fusion and bottleneck plus S7a | Task gradients through HMM, generative input detached | 3e−5 adapters, 1e−4 fusion/HMM, 3e−4 heads, 30 | Compare with S7a |
| S8 | Calibration and optional scalar blend | Inner OOF log score, coverage and warning policy | Grid or bounded fit | Frozen before outer evaluation |

Coefficients are initial settings. Omit unavailable terms and document the support count. Use normalized targets, per-tool reduction and explicit scale conventions. Never divide losses by a signed first-epoch mean. A continuous NLL may be negative. If magnitudes differ sharply use a fixed positive detached median absolute scale or gradient-norm diagnostic. Limit tuning to two coefficients, initially wear and robustness, on development data. If auxiliary gradients conflict, inspect per-task norms and cosine similarity, then reduce the auxiliary weight or separate readouts before introducing task-weighting algorithms.

**Optimizer.** AdamW, initial weight decay 0.01 on matrices only, gradient norm clipping 1.0, 5% warm-up and cosine schedule over the stage ceiling. Reproduce the original WP09 optimizer unchanged for controls. Use two complete tools per update for supervised stages. Five tools give three updates per epoch. Shuffle tool order deterministically and rotate the singleton. For strict equal weighting over an epoch account for the final small batch or use balanced accumulation. Keep full event order inside each tool. When chunking, carry forward pre-delivery history, posterior and reference state. Avoid restarting at each window or scoring overlapping query events twice.

**Monitoring.** Use patience 10, restore the actual best state including buffers, and save a separate checkpoint per stage. Record best epoch, realized updates, gradient norms, monitor trajectories, mask counts, occupancy and numerical faults. Use the existing 16-view monitor criterion for comparable exact endpoints. For censoring use a preregistered observed-data log score over the same views, checking sufficient eligible observations. Do not select only on uncensored MAE. If the sole monitor is entirely uninformative for a task, use a predefined fixed ceiling or alternate registered monitor rule, and document the decision before inspecting scores.

**Two-pass S7b gradient contract.** Produce a differentiable $V$. Evaluate task predictions using the differentiable filter. Evaluate the HMM generative loss on detached observation and detached representation-derived context, with HMM parameter gradients enabled. Sum the scalar objectives once. Avoid a second stochastic dropout realization by reusing the forward features. Assert with an autograd unit test that the isolated HMM loss cannot update the bottleneck, while task loss can. Freeze fit scaling, monitor drift and reject a checkpoint whose observation rank collapses.

### 10.2 Nested fitting and refitting

```python
for dataset, outer in registered_outer_folds:
    for arm in preregistered_arms:
        inner_records = []
        for rotation in range(4):
            fit, monitor, validation = locked_roles(dataset, outer, rotation)
            assert_all_disjoint(fit, monitor, validation, outer.test)
            assets = fit_assets(fit)             # scalers, references, baseline
            model = fresh_model(arm, assets)
            for stage in enabled_stages(arm):
                model = train_restore_best(model, stage, fit, monitor)
            inner_records.append(forecast_then_score(model, validation))
        epochs = round_half_up_median_by_stage(inner_records)
        postprocess = fit_from_oof_only(inner_records)
        final = fresh_model(arm, fit_assets(outer.train))
        for stage in enabled_stages(arm):
            final = train_fixed_epochs(final, stage, outer.train, epochs[stage])
        write_forecasts_before_labels(final, postprocess, outer.test)
# Score only after the comparison and output hashes are frozen.
```

Preserve the role rule in `wp09/train.py::roles_split`. The monitor is selected deterministically from the inner training pool. Never use inner validation in SSL, feature queues, references, monitor stopping or quality calibration. For refit use the median of four inner best epochs rounded half up, no monitor, and the same ceiling-based LR schedule. No inner checkpoint that saw a different fold should be reused as a refit initialization. The historical WP09 seed is 0. Predeclare two additional seeds for finalists if resources allow. Never pick the best seed on test.

<a id="runbook"></a>
## 11. Implementation runbook

### 11.1 Preserve the source comparison

Work in a separate `p14-mdrul` directory alongside HMM-model and VLT-HMM. Pin the source via a read-only dependency or a licensed vendored snapshot. Preserve attribution, verify licenses before redistribution and keep raw datasets and weights outside Git. Build a shared exposure ledger across projects so prior exploratory access remains visible.

The following commands refer to the **existing** source checkout. Adapt data paths and the cluster environment to [RUCHE_RUNBOOK.md](https://github.com/taanakoum/HMM-model/blob/07de0dc/RUCHE_RUNBOOK.md). Commands that submit work consume compute. The guide does not execute them.

```bash
git clone https://github.com/taanakoum/HMM-model.git HMM-model
cd HMM-model
git checkout --detach 07de0dcc3abff3b0c3a0c353fd43a8be20f299fc
git status --short
git rev-parse HEAD
python -B -m unittest discover -s tests
python -B -m unittest discover -s tests/unit
```

Use the project's compatible Python, PyTorch/CUDA and `requirements-ruche.txt` environment. Supply the correct raw-data package and released feature inputs before real acceptance tests. Report missing resources separately from logic failures. On the prepared Ruche login node use the source runbook's `python -B -m wp09.prefetch` and verify checksums. Follow its staging and GPU checks, then `bash slurm/run_all.sh gpu` for the registered baseline. Use `bash slurm/status.sh` to inspect progress. Do not combine CPU and GPU inner fits in one refit. Verify `wp09.score` and `wp09.recompute` agree on saved forecasts. Do not change the pinned run to accommodate MDRUL.

### 11.2 Proposed package and interfaces

The following new module names are implementation targets. They do not exist merely because they are named here.

| New package path | Job and source to reuse |
|---|---|
| `configs/{datasets,architecture,training,robustness,experiments}.yaml` | Version data definitions, losses, role policies, ablations and promotion rules |
| `vendor/hmm_model` | Pinned code and source checksums, scoring read-only |
| `data/release.py` | Load WP01, validate hashes, audit groups and event counts |
| `data/events.py` | Typed events, two clocks, channel masks, delivery order, WP05 replay |
| `data/endpoints.py` and `data/censoring.py` | Produce separate exact, interval and censored records |
| `data/provenance.py` | Parent graph, allowlisted synthetic logs, duplicate policy and unknown clocks |
| `models/adapters.py` and `models/physical.py` | Extend WP04 tokens, WP02 descriptors and WP09 prefix reference |
| `models/decomposition.py` | Pooling, shared/private projections, probe features |
| `models/memory.py` | Per-tool replay state, eligible historical keys and absolute trust |
| `models/reliability.py` and `models/fusion.py` | WP05 parity, quality MLP, causal attention and residual mixing |
| `models/observation.py` | Existing PCA, supervised bottleneck and frozen scaler |
| `models/state_mapping.py` | WP03 posterior to observed labels, regime marginalization |
| `models/wear.py` and `models/prognostics.py` | Wear, WP06 experts, conditional lifetime control and probability blend |
| `objectives/{masked_features,vicreg,contrastive,temporal}.py` | S1–S3 supervision, valid-pair accounting |
| `objectives/{robustness,survival,trajectory}.py` | Masked quality ranking, log densities, censoring, stability |
| `training/{stages,trainer,monitor,refit}.py` | WP09 role interfaces, checkpoint restoration, per-phase trainability |
| `evaluation/{baseline,calibration,stability,robustness,transfer,decisions}.py` | Preserve original scores and add separate outcome-specific reports |
| `tests`, `experiments`, `slurm`, `docs` | Fixtures, registries, jobs, runbooks, result tables and model cards |

**Interface boundaries.** The feature loader returns only inputs and eligibility. Target joins are separate functions. A forward call consumes an event batch and optional streaming state, and returns a prediction dictionary and next state. No outcomes, final lengths, fold labels or target-derived quality enter the network. A loss consumes the prediction dictionary and outcome batch after the forward pass. Checkpoint loading restores model weights, scalers, reference fallback, output transforms, endpoint version and architecture. Save current tool memory only in the streaming session, never in the shared model.

### 11.3 Step-by-step build sequence

1. **Audit.** Recalculate all counts in Section 2 from the release. Write a per-group table of source coverage, delays, missing axes, label availability and endpoint kind. Verify no duplicate hash crosses groups without investigation.
2. **Parity.** Route unmodified A0 and A1 through the new wrapper. Compare identical event IDs, masks, posterior vectors, expert parameters, forecasts and metrics to the original. Do not proceed on a silent mismatch.
3. **Miniature fixture.** Create three short tools containing zero-time inspections, one copied force input, one stale image, an absent axis and a censored endpoint. Test batch and streaming equivalence before using real labels.
4. **Outcome branches.** Add separate endpoint versions and exact/interval/censored likelihoods. Validate against analytic examples. Verify exact-only mode reproduces the source objective and time units.
5. **Minimal supervised model.** Reuse PCA, direct posterior weights and F0. Add the descriptor bypass alone, then wear supervision, then compare scalar fallback. Each arm has a named parent.
6. **Interaction.** Add memory, attention eligibility counters, then historical attention. Verify that same-pass inspection cannot alter a stored pass-end result. Compare with simple concatenation of the latest valid image.
7. **Robustness.** Extend the dependency graph to masks and corrupted views. Log physical-source counts, absolute confidence and quality ranks. Run the predeclared natural and stress suites.
8. **Representation.** Add the shared/private split. Insert S1, S2 and S3 in separate runs. Use cache-only variants first. Remove decoders after pretraining and check that inference is identical before and after removal.
9. **Temporal model.** Compare PCA against supervised 16D and 32D projections. Refit HMM parameters whenever observations change. Validate the absorbing-state tail and state occupancy before training experts.
10. **Readouts.** Add the state label mapping, controlled S7 fine-tuning, expert diagnostics, revision decomposition and proper probability reporting.
11. **Selection.** Freeze candidate list, inner procedure and reporting thresholds. Refit winners. Generate the same registered test views and join report outcomes only afterwards.
12. **External testing.** Finish strict domain evaluation before opening any target adaptation loop. Produce error, calibration, robustness, decision and reproducibility reports.

### 11.4 Example configuration for a first candidate

```yaml
experiment_id: m1_physical
parent: wp09_A1
seed: 0
endpoint: first_recorded_image_label_dulled_v1
clock: non-gap-v1
forecast: pass_end
backbones: [Mantis-8M, DINOv2-S, Qwen3-Embedding-0.6B]
freeze_backbones: true
token_width: 64
physical_bypass: true
relative_reference: false
fusion: F1_original
observation: pca16
regimes: 1
transient_states: 4
absorbing_states: 1
expert_weights: filtered_posterior
ssl_stages: []
primary_point: mean
horizon_s: 300
near_end_s: 600
tools_per_update: 2
patience_epochs: 10
stage_ceilings: {fusion: 50, hmm: 100, expert: 50, joint: 30}
```

For the isolated M1 contrast, use the same physical-vector width and replace relative features by masked zeros. Test relative reference separately. The baseline uses its original trunk. Add a matched-width control with a zero bypass to separate information from extra parameters.

**Compute budget.** WP09 documents 309,542 parameters for A0, 343,527 for A1, 343,911 for A1r and 346,768 for A2. A rough downstream MDRUL estimate is 261–328k, subject to pooling and history implementation. Aim near 350k or demonstrate value against a matched model. Count unique parameter objects with and without gradients, include temporary heads separately, and record cache GB, maximum VRAM, wall time, feature-extraction cost and streaming milliseconds. One dataset and arm across five outer folds and four inner roles plus refit requires 25 fits per seed. Two datasets require 50. Screening only fold-zero inner roles is exploratory, and cannot be reported as a final result. Benchmark one complete role before allocating an array.

<a id="experiments"></a>
## 12. Experiments and promotion rules

### 12.1 Registered experimental ladder

Keep one parent per ablation and the same inputs, training roles, forecast query IDs and stopping rule. Do not use a whole chain of cumulative changes as the only evidence. Remove the main contributions from the winning model one by one to test whether gains survive interactions.

| ID | Isolated change | Primary question and failure condition |
|---|---|---|
| M0 | Constant, elapsed, ridge usage/context/absolute/relative, WP09 A0/A1/A1r/A2/A1c, bag | Can the original controls be reproduced? |
| M1 | Protected physical bypass | Does it improve accuracy over a matched-width control without damaging MATWI? |
| M2 | Wear supervision | Does joint training improve wear or prognosis versus independently fitted tasks? |
| M3 | Baseline-relative location, then scalar OOF blend | Does the neural model add information beyond exposure? |
| M4 | Current-only F1 vs latest-image concatenation vs causal attention | Is the interaction active and useful at the same cutoff? |
| M5 | Source-aware quality, delays, ranking and corruption curriculum | Does error and overconfidence under natural or synthetic failures fall? |
| M6 | Shared only, shared/private, optional redundancy | Does private evidence survive and help? |
| M7 | Masked force and visual SSL separately, then jointly | Are frozen downstream probes and held-out predictions better? |
| M8 | Same-operation vs within-tool soft vs supervised alignment | Does wear alignment improve without increased tool memorization? |
| M9 | Persistence vs EMA next-pass prediction, with/without ordering | Is there value beyond age? |
| M10 | PCA-16 vs supervised 16D vs 32D | Does compact supervision improve held-out forecasts? |
| M11 | Frozen observation vs S7a vs S7b | Are representations and state use stable after tuning? |
| M12 | M3 filter benchmark, countdown, clock, monotonicity | Is jitter lower at comparable accuracy and lead time? |
| M13 | Risk objective, asymmetric loss, quantile policy, calibration | Are late-life cost and probability quality better? |
| M14 | QIT-CEMC, dataset holdout, LoRA and few-shot | Is the gain transferable and affordable? |

The label M3 for the user's existing filter is independent of the M3 research milestone above. Give the filter a distinct run ID such as `filter_existing_m3`.

**Additional controls.** Force only, image only, text only where defensible, force plus image, force plus image plus logs, structured descriptors, simple concatenation, F0, attention alone, ordinary modality dropout, quality-aware fusion, no HMM, GRU or causal TCN, single head with the same history, posterior-feature head and four experts. Add a discrete hazard model when censoring is relevant. Test state-count sensitivity with 3, 4 and 5 transient states, always one separate absorbing state. Record total and transient count explicitly. Compare one, two and four queries only after demonstrating real interaction availability. Defer CT-HSMM, Time2Vec, stronger domain adversaries, causal discovery, full encoder tuning and meta-learning unless a specific failure justifies them.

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

For context, 5%, 10% and 15% improvements over 824 s correspond to 782.8, 741.6 and 700.4 s. These are arithmetic targets for that development cohort only. No target is an observed MDRUL result. For MATWI establish positive skill over both exposure and constant controls on the chosen endpoint. A method that improves an inferior neural parent while losing to simple controls has limited evidence of value.

Use a capped development budget. Freeze the final candidate and the equivalent control before opening new outer scores. Register every architecture inspected, including failed runs, reused folds, manual corrections and parallel VLT-HMM access. If an outer result motivates a change, label the later claim exploratory or obtain a new untouched cohort.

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

Begin with rank 4, scaling parameter 8, dropout 0.05, selected query and value projections, one zero-initialized factor and frozen original weights. Compare rank 8 only after a positive result. Select step count and regularization with simulated support/query episodes within source tools. Never stop using target query labels. After updating adapters replay the eligible support prefix to rebuild memory and the posterior. Never reuse a hidden state computed by a different parameter set without a consistency check. Report adapted parameter count, labels, compute and change in the original domains.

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

**First executable milestone.** Reproduce the registered A1 pipeline on a prepared inner role. Produce one table of eligible query IDs, physical sources, ages, interactions, state weights, expert means and exposure controls. Then add only the protected descriptor pathway and repeat the same role. This creates a falsifiable starting comparison before the rest of the model is built.
