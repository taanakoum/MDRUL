# MDRUL V3 decisions and deviations

Append-only. `HB` is `docs/guide/MDRUL_V3_Implementation_Handbook.md`. A row marked **Deviation** differs from its words; every other row fills in
something it leaves open. The last column says how the choice was checked, or that only a trained run can check it. No V3 model has been trained
yet, so nothing here rests on a V3 result. The decisions of the frozen reference are in `V21_DECISIONS.md` and still hold for it.

## The three decisions the preface asks for

| Question | Nonastreda | MATWI |
|---|---|---|
| Which endpoint is physically observed? | None. `nonastreda-wear-v1` is the time at which a power law fitted to measured wear reaches 110 µm. It is a modelled wear limit, not a failure, and it can lie outside the recording. | `released`: the end of the recording, a proxy and never called a failure. `wear200`: the first reading of at least 200 µm, known as an interval between two readings, or as not reached. Only `wear200` is a physical limit. |
| Which observations are independent of its construction? | Force, tool photo and chip photo. Wear readings are not: they made the endpoint. Published classes follow the wear reading in 487 of 512 passes, so they are no second opinion. Workpiece images are excluded (D-006). | Force and photos are independent of `released`. For `wear200` the wear readings are again the endpoint itself. |
| What is known when a forecast is asked for? | Everything delivered up to that moment: force and reports at the end of a pass, photos after their inspection. Measured wear, fitted crossings and the length of the recording are not known. | The same, with recorded time in place of cutting time, and cutting speed, feed and depth where the publishers give them. |

What follows: survival up to now is not known on either dataset, so the wrapper for an endpoint that may lie behind is the default (HB 9.7). Structural
fusion is allowed only where the limit is declared by the source, which is `wear200`. Policies are evaluated on replayed recordings and stay simulations.

## Scope and approvals

| ID | Date | HB | Decision | Why, and how it was checked |
|---|---|---|---|---|
| V3-D01 | 2026-12-26 | Preface | V3 is a new package `v3/` beside the frozen `v21/`. It uses the V2.1 network as its reference part and changes no trained V2.1 file. | The V2.1 code hash `899c4194b98b` names its finished fits; a change would orphan them. `tests/test_v3_model.py`: the learned dynamics start as the reference's. |
| V3-D02 | 2026-12-26 | 4, 13 | The owner's V3 goal orders E1 and E2 (trained encoder parts), so it is read as the approval that `CLAUDE.md` requires for LoRA. QIT-CEMC protocols may be implemented for the same reason; its data are not here. | Reading of the goal's text. Every cluster submission still needs the owner's own approval, and none has been made. |
| V3-D03 | 2026-12-27 | 10 | No model is fitted on the laptop. All fits are cluster jobs of `docs/V3_RUCHE_RUNBOOK.md`; the laptop runs tests on made-up tools, plans and analyses. | Owner's instruction of 27 December. |
| V3-D04 | 2026-12-26 | 10.5 | Teachers with teachers of their own are the default. Arms ending in `@light` use teachers that route with equal weights and leave usefulness out. A light arm is compared only with the light parent. | One outer fold needs 119,390 stages in full and 40,190 in the light form. Which form waves 2 and 3 use is the owner's decision after the bench. |
| V3-D05 | 2026-12-26 | 10 | Finished stages are named by everything they depend on: code, tools, outcomes, seed, kind of device and the settings that have mattered so far. A change upstream renames everything after it. | `tests/test_v3_tasks.py`: every setting is named exactly once. |

## Encoders and fusion

| ID | Date | HB | Decision | Why, and how it was checked |
|---|---|---|---|---|
| V3-D06 | 2026-12-26 | 9 V3 | **Deviation.** Moments of the spline laws are integrated piece by piece between the knots, not by the 64-node Hermite rule alone. | Between uneven knots the rule can be some percent off, which doubling the nodes shows. The rule is kept as `hermite` for comparison. `tests/test_v3_distributions.py`. |
| V3-D07 | 2026-12-26 | 4 V3 | The text backbone stays frozen. | The handbook forbids training it without independent text, and there is none. |
| V3-D08 | 2026-12-26 | 4 V3 | The cache of the frozen encoder part is not keyed by fold. | Nothing in it is fitted. It is keyed by content, weights, transform and version. `tests/test_v3_encoders.py`. |
| V3-D09 | 2026-12-26 | 4 V3 | The encoder's last normalization is applied at each of the four mixed depths, and the input scales of the adapters are fitted once, on the starting mixture. | Hidden states before the norm have other scales than the pooled output on which the reference scales rest. |
| V3-D10 | 2026-12-26 | 4 V3 | The pooled vector passes the same stochastic adapter as the tokens. | One source of noise per capture. |
| V3-D11 | 2026-12-26 | 6 V3 | The graph for the task reads the latest and earlier captures. The graph for the observation reads new force and photos only, and adds to the first 32 of its 83 numbers. | A repeated or old capture must not enter the state twice, and reports never enter it. `tests/test_v3_model.py`. |
| V3-D12 | 2026-12-26 | 6 V3 | Hard rejection rebuilds the stream without the refused captures. Choices are renewed every epoch and around every look at the monitor tool; online they come from delivered packets only. | A refused capture then leaves no trace in clocks or memory. `tests/test_v3_audit.py`. |
| V3-D13 | 2026-12-26 | 6 V3 | A capture's usefulness is the gain in the log score of the published mixture, and the inputs of the estimator come from the teacher. | It answers what the capture did to the forecast that is issued. `u_student_inputs` and `u_three_gate` are the alternatives. |

## State, memory and wear

| ID | Date | HB | Decision | Why, and how it was checked |
|---|---|---|---|---|
| V3-D14 | 2026-12-26 | 7 V3 | Memory and context change only on accepted new captures. A repeat equals a question without evidence at the same moment, within 1e-8. | The reading after an accepted packet sees the memory that this packet changed, so in an untrained network a repeat moves the forecast by about 0.1%, exactly as the clock-only question does. The movement is reported as a stress measure and not hidden. `tests/test_v3_deployment.py`. |
| V3-D15 | 2026-12-26 | 7 V3 | The state is anchored at the last news and carried to now in one step. | The answer cannot depend on how often one asks. `tests/test_v3_audit.py`. |
| V3-D16 | 2026-12-26 | 7 V3 | Diagonal Gaussian observations by default, full covariance as arm `d_full_gaussian`. The phase after the endpoint shares the last macro state's observation law. | Seven fit tools do not support a full covariance per state. |
| V3-D17 | 2026-12-26 | 7 V3 | The learned part of the rates starts at zero. Its mean effect is moved into the base rates at the end of an epoch, and the network's gain is rescaled after P5a. | Base rates and corrections would otherwise trade places without changing the forecast. `tests/test_v3_dynamics.py`. |
| V3-D18 | 2026-12-26 | 7 V3 | Sampled susceptibility: the proposal reads observations and recorded settings only, and particles are renewed when the prefix has doubled. | Proposal and target must not share outcomes. `tests/test_v3_dynamics.py`. |
| V3-D19 | 2026-12-26 | 7 V3 | Settings stay at their last recorded value in simulated wear. | What a tool will cut later is not known. |
| V3-D20 | 2026-12-26 | 10 V3 | Wear paths (P6a, P6b) branch off the main chain and join it in P9a, or in P7c where the structural branch reads them. Teachers that stop before that skip them. | They change no number of the stages in between. `tests/test_v3_tasks.py`, `tests/test_v3_structural.py`. |

## Forecast, branches and routing

| ID | Date | HB | Decision | Why, and how it was checked |
|---|---|---|---|---|
| V3-D21 | 2026-12-26 | 8, 9 V3 | The physical branch P is the lognormal of the cross-fitted ridge on cutting time and force. The 36-component head serves the reference only. | The handbook forbids multiplying the two densities. |
| V3-D22 | 2026-12-26 | 9 V3 | The primary error is that of the mean of the law given that the endpoint lies ahead, at the released eligible pass ends. | The released queries are positive by construction. Knowledge of an endpoint that lies behind is scored apart, over the whole recording. |
| V3-D23 | 2026-12-26 | 9.7 | A further pass is no evidence of survival. The tool's stream is kept whole after its endpoint in training and testing. | Cutting it there would tell the model when the endpoint came. The law on both sides of now: `tests/test_v3_model.py`, `tests/test_v3_objectives.py`. |
| V3-D24 | 2026-12-26 | 9 V3 | An endpoint known as an interval that contains now is learned as probability on both sides of now. | Dropping such rows would favour early or late endpoints. `tests/test_v3_objectives.py`. |
| V3-D25 | 2026-12-26 | 8 V3 | Routers and usefulness learn only from predictions of teachers that never saw the tool. A teacher learns from at least four tools; where fewer would remain, there is no teacher and the router keeps equal weights. | A router trained on in-sample branches would trust the one that memorizes. `tests/test_v3_late_stages.py`, `tests/test_v3_tasks.py`. |
| V3-D26 | 2026-12-26 | 8 V3 | The arm in which the router reads the trunk keeps two tools out of every stage. | The trunk's features are in-sample for every tool that trained it. |
| V3-D27 | 2026-12-27 | 8 V3, 8.10 | The structural branch S is the first crossing of simulated wear over the limit: 1,024 paths, 128 steps of 100 s, half a pseudo-count per bin. No gradient passes. All forecasts share their random numbers. Paths that are over the limit now are reported and not used. | It is allowed only where the source declares a physical limit, so not on Nonastreda, where the same quantity with 110 µm is stored as a diagnostic that no forecast reads. `tests/test_v3_structural.py`. |
| V3-D28 | 2026-12-26 | 10 V3 | GradNorm and PCGrad act only where shared parameters learn, which is P9b. | Elsewhere there is one loss per parameter group. |

## Comparison, deployment and adaptation

| ID | Date | HB | Decision | Why, and how it was checked |
|---|---|---|---|---|
| V3-D29 | 2026-12-26 | 10, 12 | Forecast files hold the laws of all branches and the weights. Integrated, neural-only, physical and "cutting time alone" are scored from the same file. | No second run can drift from the first. `tests/test_v3_records.py`. |
| V3-D30 | 2026-12-26 | 12 | The locked forecast of an arm is the ensemble over its seeds. | Choosing a seed by its score is forbidden. |
| V3-D31 | 2026-12-26 | 10 V3 | The calibration map is drawn to the identity with the weight of four tools, and there is one per outer fold, from inner validation forecasts. | Nine tools cannot carry a free map. `tests/test_v3_locked.py`. |
| V3-D32 | 2026-12-26 | 14 V3 | One action-value network per cost ratio and photo price. Arms with rejection, sampled susceptibility, free mixtures or a single law take no part in the policy study. | The replayed belief after a photo needs a state on the grid. The state's part of a late photo is reweighted by survival; the physical branch does not move. |
| V3-D33 | 2026-12-27 | 9, 17 | The online session keeps the state and the encoded captures. Arms with sampled speeds or refusals replay what was delivered. | Both give the ordinary forecast within 1e-8. `tests/test_v3_deployment.py`. |
| V3-D34 | 2026-12-27 | 13 V3 | Adaptation to a tool that still runs learns from its own readings only. That it still runs is no evidence. The number of updates is chosen on monitor tools of the source. The router never moves. | HB 9.7 and 13. Deleting every outcome of the target leaves the label-free levels bitwise the same. `tests/test_v3_adaptation.py`. |
| V3-D35 | 2026-12-27 | 13 V3 | Levels: zero, no speed, inputs, bias, speed, projection, adapters, reliability, attention (rank 4 and 8), foundation, encoder, encoder and decoder, whole. The speed's posterior uses the likelihood of the readings along each speed's wear path. Input scales move by the weight of one more tool. | The four arms of the V3 boundary and L0 to L5 are among them. |
| V3-D36 | 2026-12-27 | 13 | Adaptation is evaluation code and lies in `v3/evaluation`. | In `v3/training` it would rename every trained stage although it changes none. |
| V3-D37 | 2026-12-27 | 10 | Each kind of stage runs on processors or on cards, whichever the bench on Ruche shows to be cheaper. The kind of device is part of a stage's name. | Small sequential stages may be slower on a card. The choice is made from times, never from scores. |
| V3-D38 | 2026-12-27 | 2.3, 13 | MATWI's arms are in the same registry with a dataset of their own. Wave 1 there: `matwi`, `matwi_strict`, `matwi_e0`, `matwi_n0000`, `matwi_wear200`, `matwi_wear200_pn`. A comparison across datasets or endpoints is refused. | Two endpoints have no common scale. `tests/test_v3_matwi.py`. |
| V3-D39 | 2026-12-27 | 2.3, 9 | For the 200 µm endpoint the ridge learns the time to the middle of the interval in which the limit was passed, and nothing from tools that never reached it. The spread of its errors comes from the likelihood of intervals and open ends. Scores are likelihoods, Brier scores where the answer is known, and wear errors; no absolute error of life. | V21-X1 fixed the scoring before any run. A photo follows nearly every pass, so an interval is about one pass wide. |
| V3-D40 | 2026-12-27 | 8 V3, N9 | The neural branch answers wherever no other branch may: in an arm without it, before the wear paths are trained, and for a tool whose simulated paths are all over the limit. The file shows it in the weights. | A forecast is needed at every query. |
| V3-D41 | 2026-12-27 | N9 | The combinations of branches with S are arms on `wear200` only. On Nonastreda they would repeat `full`, `b_neural` and `b_physical` under other names. | `registry expand` writes the reason beside every arm. |
| V3-D42 | 2026-12-27 | 9.7, 12, C02, C03 | Four copies of a tool are forecast before every release (`v3/evaluation/responses.py`): the clock alone, the release as it came, damaged, and delivered twice. A shock is a release in the top tenth of surprise of its tool. A sustained response is a median shift, against the clock copy, of at least 10 s over the three forecasts that follow. The delay is the time to half of that shift. Warning levels are risks of 0.1, 0.3 and 0.5 within 300 s. | The handbook names these quantities and leaves their numbers open. They were fixed before any V3 result existed. |
| V3-D43 | 2026-12-27 | 12, N1 | "Linear" in the contribution audit means the same network with every bend taken out and the same starting weights. In the exchange of content, a capture may change places only with one of the same third of the recording, the same cutting position and the same mask. "Put back" restores the weights of P0; scales computed from the fit tools stay. | On Nonastreda speed, feed and depth are unknown, and the measured stand-ins are continuous, so an exact match of the regime leaves nothing to exchange. |
| V3-D44 | 2026-12-27 | 13.1 | Dataset holdout with the two datasets that are here, each held out once. Shared endpoint: the first reading of at least 110 µm, an interval or open. Features are frozen. The first input is force and tool images; report sentences are an arm. Order of results: wear in µm, order of the states, and last the endpoint. | The released countdowns end at different events. The clocks differ too: cutting time on Nonastreda, recorded time on MATWI. So no claim rests on the endpoint alone. |
| V3-D45 | 2026-12-27 | 13.1 | With several source datasets, "domain" draws the dataset first and then the tool, in training and in pretraining. The epochs are chosen by one fifth of the tools of every source. A tool whose first reading is over 110 µm has no usable endpoint and is left out (one tool of MATWI). | The rotation of three datasets waits for QIT-CEMC: six arms are registered, the queue refuses them, and `tests/test_v3_domains.py` runs the protocol on three made-up datasets. |
| V3-D46 | 2026-12-27 | 8.10 | The weak agreement with simulated wear acts in P8b only. Three nested sets of horizons are arms: 100, 300 and 600 s; 300 and 600 s; 600 s. `v3.evaluation.disagreement` finds the horizons with a positive Brier skill against cutting time alone; only the arm with exactly those is eligible. | The handbook asks for the arm on supported horizons only, and for the report also where none is supported. |
