# Requirements matrix, MDRUL V3

Source: `docs/guide/MDRUL_V3_Implementation_Handbook.md`, 2,226 lines, sha256
`4b51c834b922b0aaeeffeb9f40ae4252b70d5433a66a941c7967c932426a0684`, received 2026-12-26 at commit `92902ba` (clean tree apart from this file).

**Coverage.** The V3 file is the audited V2.1 handbook word for word (only its title line differs) plus 13 inserts and a new preface.
The embedded V2.1 text is covered by the 105 rows of `docs/V21_REQUIREMENTS_MATRIX.md`, which are part of this matrix (cite them as
`V21-A01` and so on). The rows below cover the preface and the inserts. `tests/test_v3_matrix.py` checks the hash, that every insert has
rows, and that every code symbol and test named by a row beyond NOT_STARTED exists.

**Kind:** D part of the default `v3.full`; A alternative that must be a separate selectable arm; R rule; T test.
**Status:** NOT_STARTED, IN_PROGRESS, IMPLEMENTED, UNIT_TESTED, INTEGRATION_TESTED, EXPERIMENTALLY_EVALUATED, VALIDATED, FAILED_EXPERIMENT,
BLOCKED, NOT_APPLICABLE_WITH_JUSTIFICATION. Code that exists is never VALIDATED for that reason. The evidence column names a commit or run.

| ID | Section | Kind | Requirement | Code | Config | Test | Experiment | Status | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| G01 | Preface | R | Reference V2.1, V3, legacy and strict neural-only configurations all replayable from one API |  | `configs/v3.full.yaml` |  | N0 | NOT_STARTED |  |
| G02 | Preface | R | The tilted 36-component density and the neural density are never multiplied; alternatives are separate runs |  | `decoder` |  | F3, F7 | NOT_STARTED |  |
| G03 | Preface | R | Report the standalone neural forecast beside the integrated one at every query |  |  |  | N9 | NOT_STARTED |  |
| G04 | Preface | R | Three decisions recorded before development: observed endpoint, independent observations, information at query time | `docs/V3_DECISIONS.md` |  |  |  | NOT_STARTED |  |
| T01 | 4 V3 | R | Batch-first tensors, padded events leave state, clocks, random counters and likelihood unchanged; event without fresh source advances the clock |  |  |  |  | NOT_STARTED |  |
| T02 | 4 V3 | D | Widths X 29x64, Z 29x64 (32/16/16), V 3x64, A 8x64, q 8, z/r/b/c 16/32/16/16, f/h 32/96, log W 9x8, x 128, 5 quantiles, 64x32x2 paths |  |  |  |  | NOT_STARTED |  |
| T03 | 4 V3 | D | Pre-norm residual blocks, SiLU, dropout 0.10 after hidden activations, linear final, Xavier, zero bias; no dropout inside likelihood transforms and reversible conditioners |  |  |  |  | NOT_STARTED |  |
| E01 | 4 V3 | A | E0: frozen cache reproduced |  | `encoder: E0` |  | N1 | NOT_STARTED |  |
| E02 | 4 V3 | D | Last four hidden blocks before pooling, same bins, grid and masks at each depth; learned softmax mixture from tanh scores, W to 32, layer bias 32 |  | `layers: mixed` |  | N1 | NOT_STARTED |  |
| E03 | 4 V3 | D | E1: LoRA on Q and V of the last two blocks, alpha 2r, A Kaiming uniform, B zero, input dropout 0.05, ranks 8/8/4; fused QKV touches only the named rows |  | `encoder: E1` |  | N1 | NOT_STARTED |  |
| E04 | 4 V3 | A | High-rank challenger 16/8/8 |  | `encoder: E1high` |  | N1 | NOT_STARTED |  |
| E05 | 4 V3 | A | E2: unfreeze the final block after 10 P1 epochs, the one before after 20 if the monitor improved over epoch 10 |  | `encoder: E2` |  | N1 | NOT_STARTED |  |
| E06 | 4 V3 | R | No text backbone training without independent admissible text |  |  |  | N1 | NOT_STARTED |  |
| E07 | 4 V3 | R | Actual module names and layer IDs logged; a missing layer is an error; only the frozen prefix is cached, keyed by fold, revision, transform, release, weights |  |  |  |  | NOT_STARTED |  |
| S01 | 4 V3 | D | Residual adapter v = X + W2 SiLU(W1 LN X), three 64-128-2d heads, means take slices of v, sd 0.01+0.49 sigmoid, masked after sampling |  | `adapter: stochastic_mean` |  | N2 | NOT_STARTED |  |
| S02 | 4 V3 | D | KL to a standard normal, mean over valid coordinates, weight 0 to 0.001 in ten epochs; decomposition losses on means, reconstruction on samples |  |  |  | N2 | NOT_STARTED |  |
| S03 | 4 V3 | A | Deterministic residual; private part stochastic; all stochastic |  | `adapter` |  | N2 | NOT_STARTED |  |
| S04 | 4 V3 | D | 16 adapter realizations per prefix for uncertainty, a release keeps its draw across queries, CDFs averaged |  |  |  | N11 | NOT_STARTED |  |
| P01 | 5 V3 | D | Leave-family-out decoder 56-128-64 from other shared summaries, context, gap code; smooth L1; whole ancestry of the target masked; no pair, no term |  | `cross` |  | N2 | NOT_STARTED |  |
| P02 | 5 V3 | D | Gap code: sine and cosine of 2 pi log(1+gap/100)/p, p 1, 2, 4, 8 |  | `gap_code: fixed` |  | N2 | NOT_STARTED |  |
| P03 | 5 V3 | A | Learned affine coordinate plus seven learned sines |  | `gap_code: learned` |  | N2 | NOT_STARTED |  |
| P04 | 5 V3 | D | Joint 96-vector forecast at horizons 1, 2, 4 from memory 64, context 16, gap 8 through 88-128-576; low-rank covariance rank 4; score per observed coordinate by Cholesky, jitter 1e-6 |  | `predictive: joint` |  | N2 | NOT_STARTED |  |
| P05 | 5 V3 | A | Diagonal covariance and persistence as comparators; log NLL, cosine, covariance rank, residual correlation across horizons |  | `predictive: diagonal` |  | N2 | NOT_STARTED |  |
| P06 | 5 V3 | R | Targets and trends stopped; no realized future gaps, final length or availability as input; decoders discarded at inference |  |  |  |  | NOT_STARTED |  |
| F01 | 6 V3 | D | Graph: eight 64-wide queries, cross-attention start with 4 heads, two layers of 4x16 heads with learned 4x8x8 bias and the listed edges, node 1 from recorded controls, 64-128-64 residual |  | `graph: dynamic` |  | N3 | NOT_STARTED |  |
| F02 | 6 V3 | D | Separate fresh and task passes with shared weights; output added to the existing mixer output behind a sigmoid gate that starts at bias -2; the task graph never enters the emission |  |  |  | N3 | NOT_STARTED |  |
| F03 | 6 V3 | A | No graph; static; fully connected; randomized admissible edges; each role query removed |  | `graph` |  | N3 | NOT_STARTED |  |
| F04 | 6 V3 | D | Utility as Student t (5 df) from a 224-vector through 64-32-2; score with 0.2 Brier term for the sign; differentiable CDF by 32-node quadrature |  | `utility: student` |  | N4 | NOT_STARTED |  |
| F05 | 6 V3 | A | Point value; separate sign logit; 19 ordered quantiles with pinball loss |  | `utility` |  | N4 | NOT_STARTED |  |
| F06 | 6 V3 | D | Interaction head 128-32-1 on sum and absolute difference; subset replay of an excluded teacher with recomputed descendants; at most eight legal subsets, ties to fewer roots |  | `interactions` |  | N4 | NOT_STARTED |  |
| F07 | 6 V3 | A | Soft gate, hard selection with a fully recomputed accepted path, all valid, blind withholding that never sees the candidate |  | `selection` |  | N4 | NOT_STARTED |  |
| F08 | 6 V3 | A | Usefulness over the next three opportunities, weights 1, 0.9, 0.81, own output pair |  | `opportunities: 3` |  | N4 | NOT_STARTED |  |
| I01 | 6 V3 | D | Fast 32 decays with wall hours, slow 96 with cutting 100 s; rates start at 0.1 and 0.01; missing wall gap is identity with a flag |  |  |  | N10 | NOT_STARTED |  |
| I02 | 6 V3 | D | Predict fresh z from prior memory 112-64-32, innovation clipped at 8 for the update only, likelihood loss on genuine new events against detached z |  |  |  | N10 | NOT_STARTED |  |
| I03 | 6 V3 | D | GRU(24,32) then GRU(92,96) after the filter update; learned vector gain 124-64-96; identity without accepted information; prior memory drives the interval |  | `gain: vector` |  | N10 | NOT_STARTED |  |
| I04 | 6 V3 | A | Gain 1; learned scalar; M3 outside |  | `gain` |  | N10 | NOT_STARTED |  |
| D01 | 7 V3 | D | Rate adjustment 118-96-64-4 inside the Softplus, zero start, minus its mean on fixed fit prefixes; left-end covariates; float64 |  | `generator: neural_adjacent` |  | N5 | NOT_STARTED |  |
| D02 | 7 V3 | A | Fixed; tied; state-specific; adjacent plus skip (0.1 x rate x sigmoid, logit from -4), diagonal minus every outgoing rate, skip share reported |  | `generator` |  | N5 | NOT_STARTED |  |
| D03 | 7 V3 | D | Personalization map 96-4 on prior memory added in P5c, minus its training mean, compared with g alone |  |  |  | N5 | NOT_STARTED |  |
| L01 | 7 V3 | D | Emission: Gaussian by Cholesky factor, then two alternating 8+8 affine couplings conditioned on prior memory, known context, macro code, pattern code (132-64-32-16), zero start; exact log density |  | `emission: affine_coupling` |  | N5 | NOT_STARTED |  |
| L02 | 7 V3 | R | No current z in the conditioner besides the untouched half; constant unknown pattern code when the pattern is not known before release; covariance inputs exogenous |  |  |  |  | NOT_STARTED |  |
| L03 | 7 V3 | A | Content-dependent covariance as a discriminative control; separate endpoint density only with status supervision |  | `emission` |  | N5 | NOT_STARTED |  |
| W01 | 7 V3 | D | Filter over 9 nodes and 8 phases in log space, endpoint kept in the prospective arm, masked with its normalizer in the survival arm; no-news step keeps total mass |  | `endpoint` |  | N5 | NOT_STARTED |  |
| W02 | 7 V3 | D | Transient mass pooled conditionally for four-way prognosis, crossed probability reported apart, flagged one-hot fallback below 1e-10, abstention |  |  |  |  | NOT_STARTED |  |
| Z01 | 7 V3 | A | Learned prior of width 1, 2, 4, 8 by two couplings (64 wide) or a scalar spline; 32 particles in training, 256 in evaluation; one draw per tool |  | `susceptibility` |  | N6 | NOT_STARTED |  |
| Z02 | 7 V3 | A | Proposal from a fixed observed-prefix encoder, prefix replayed from its start with each fixed draw, importance-weighted bound, no double use of prefix weights |  | `proposal` |  | N6 | NOT_STARTED |  |
| Z03 | 7 V3 | A | ESS, seed and dimension sensitivity; 512 particles if median ESS is under 20%; collapse marked; prior sampling as control |  |  |  | N6 | NOT_STARTED |  |
| J01 | 7 V3 | D | Wear process: latent 16 prior 114-64-32, training posterior 116-64-32, 37-96-64-36 dynamics, 32 steps of 100 s, drift, diffusion, jumps, persistent node |  | `trajectory: jump_diffusion` |  | N7 | NOT_STARTED |  |
| J02 | 7 V3 | D | Phase simulated with the learned generator and frozen prefix memory; absorption recorded apart; readings from 33-32-2 with block offsets; damage and noisy reading apart |  |  |  | N7 | NOT_STARTED |  |
| J03 | 7 V3 | D | Energy score with disjoint pairing, mixture reading likelihood, KL, increment term, auxiliary posterior term; score-function gradient for discrete draws |  |  |  | N7 | NOT_STARTED |  |
| J04 | 7 V3 | A | Deterministic; diffusion only; jumps only; with and without location supervision |  | `trajectory` |  | N7 | NOT_STARTED |  |
| J05 | 7 V3 | A | Autoregressive sampler GRU(35,64) with spline increments; flow matching with four 128 blocks, 32 midpoint steps, 64 as check; reported as distillation |  | `trajectory: ar, flow` |  | N7 | NOT_STARTED |  |
| X01 | 8 V3 | D | Direct trunk 160-128 with two residual 128-256-128 blocks, no physical anchor in its inputs |  |  |  | N9 | NOT_STARTED |  |
| X02 | 8 V3 | D | Four independent experts 145-128-128, two stacked 16-bin rational quadratic splines each, shared over nodes, 36 laws |  | `decoder: spline16x2` |  | N8, F4 | NOT_STARTED |  |
| X03 | 8 V3 | D | Spline on [-5,5], floors 0.001, identity start, linear tails, stable inverse with 60-step bisection oracle, exact density, survival, moments by 64-node quadrature |  |  |  | F4 | NOT_STARTED |  |
| X04 | 8 V3 | A | K 8, 16, 32 and depth 2, 4; Student t5 base only with a softplus output for means |  | `decoder` |  | F4 | NOT_STARTED |  |
| X05 | 8 V3 | A | Continuous hazard decoder, 32-node quadrature per 100 s |  | `decoder: hazard` |  | F5 | NOT_STARTED |  |
| X06 | 8 V3 | A | Decoder shared with state input; shared without; independent; legacy repeated heads labelled shared-head-with-features |  | `experts` |  | N8 | NOT_STARTED |  |
| X07 | 8 V3 | A | Strict neural-only: no anchor input, loss, teacher or checkpoint anywhere upstream; then without time, without descriptors |  | `strict` |  | N0 | NOT_STARTED |  |
| R01 | 8 V3 | D | Posterior-corrected state routing 128-64-4 from zero, KL 0.01, zero mass stays zero, diagnosis keeps the posterior |  | `state_routing` |  | N8 | NOT_STARTED |  |
| R02 | 8 V3 | A | Posterior only; free per node 129-64-4 with prior node measure; node-free softmax |  | `state_routing` |  | N8 | NOT_STARTED |  |
| R03 | 8 V3 | D | Branches P (excluded-tool physical law), N, S; router 145-64-3 on a stable 15-128 projection, summaries stopped, missing branches at minus infinity |  | `branch_routing` |  | N9 | NOT_STARTED |  |
| R04 | 8 V3 | D | Structural law: first crossing histogram, 128 bins of 100 s, pseudocount 0.5, exponential tail; eligible only with a compatible endpoint; crossed mass apart |  | `structural` |  | N9, F6 | NOT_STARTED |  |
| R05 | 8 V3 | R | Router trained only on excluded predictions; rows keyed by tool, query, exclusion, branch version |  |  |  | N9 | NOT_STARTED |  |
| R06 | 8 V3 | A | P, N, S alone, pairs, equal weights, residual anchor, constant convex weights |  | `branch_routing` |  | N9 | NOT_STARTED |  |
| A01 | 8 V3, 9.7 | D | Positive law wrapped once by past mass and a beta density; crossing status scored also where no positive life exists |  | `endpoint: prospective_absolute` |  | N0 | NOT_STARTED |  |
| C01 | 9 V3 | D | Conditional moment penalty with a four-feature basis at fixed absolute deadlines, summed over complete fit tools |  |  |  | N10 | NOT_STARTED |  |
| C02 | 9 V3 | D | Four copies before each release: clock only, clean, corrupted, duplicate; duplicate loss zero by construction |  |  |  | N10 | NOT_STARTED |  |
| C03 | 9 V3 | R | Revision p90, gain after a shock, delay to half of the sustained response, false alarms, near-end overprediction, unfiltered and M3 series |  |  |  | N10 | NOT_STARTED |  |
| C04 | 9 V3 | D | Variance split by model, adapter, branch, node, state in that order on the final law; monotone calibration with positive slopes |  |  |  | N11 | NOT_STARTED |  |
| K01 | 10 V3 | D | Stages P0 to P12 with the listed parameters, rates, ceilings, objectives, monitors; optimizer state new per row |  |  |  |  | NOT_STARTED |  |
| K02 | 10 V3 | D | L_N, L_mix, L_new, L_joint with the listed coefficients; two-pass gradient ownership; P without optimizer; S never through hard crossing counts |  |  |  |  | NOT_STARTED |  |
| K03 | 10 V3 | R | Exclusion closure: every learned ancestor of a held-out prediction is trained without the tool; caches by sorted exclusion set; empty support uses a logged uniform gate |  |  |  |  | NOT_STARTED |  |
| K04 | 10 V3 | A | GradNorm on four groups (exponent 1.5, rate 1e-3) and PCGrad, compared separately |  | `balance` |  | N12 | NOT_STARTED |  |
| K05 | 10 V3 | R | Artifacts reused only with equal inputs, fold, objective, optimizer, random state, frozen ancestors and code; descendants invalidated |  |  |  |  | NOT_STARTED |  |
| Q01 | 11 V3 | D | One streaming step with the listed order; state changes independent of how often forecasts are asked for |  |  |  |  | NOT_STARTED |  |
| Q02 | 11 V3 | D | `experiments.registry` with validate, expand, run, audit; unknown keys rejected; atomic writes; resume |  | `configs/v3.full.yaml` |  |  | NOT_STARTED |  |
| Q03 | 11 V3 | R | Run manifest: command, lock, commit, dirty diff, versions, input hashes, splits, device, seeds, selection reasons; checkpoints carry optimizer, schedule, random states, cursor |  |  |  |  | NOT_STARTED |  |
| N00 | 12 V3 | R | N0 to N14, F0 to F7, separate 16-cell factorial, scaling panel, each setting its own run, one axis at a time |  | `experiments/registry.py` |  | all | NOT_STARTED |  |
| N01 | 12 V3 | R | Contribution audit per module: size, movement, gradient by objective, rank, output and score change; frozen, reset, linear substitute, removal retrained; matched permutations |  |  |  | all | NOT_STARTED |  |
| N02 | 12 V3 | R | Adjudication: 12.3 screens, mechanism score, Holm within confirmatory families, seeds apart from tools |  |  |  | all | NOT_STARTED |  |
| N03 | 12 V3 | R | Compute panel: parameters, equal updates, equal wall time, memory, p50 and p95 latency at batch one after 100 warm-ups, simulation apart |  |  |  | scaling | NOT_STARTED |  |
| Y01 | 13 V3 | A | Adaptation: susceptibility only, normalization and last projection, E1, E1 plus decoder; same source checkpoint; labels, steps and both scores recorded |  |  |  | N14 | NOT_STARTED |  |
| Y02 | 13 V3 | T | Unlabelled adaptation bitwise equal with target outcomes deleted; router frozen without excluded target forecasts |  |  |  | N14 | NOT_STARTED |  |
| M01 | 14 V3 | D | Value of inspection by nested simulation 128x128 with separate draws to choose and to judge, common scenarios, final coherent law; 512x512 for finalists; prior recovered on average |  |  |  | N13 | NOT_STARTED |  |
| M02 | 14 V3 | D | Learned value 155-128-64-1, targets in units of the median replacement cost, no-test at zero, ties to lower cost; regret and cost sensitivities |  |  |  | N13 | NOT_STARTED |  |
| V01 | 15 V3 | T | LoRA identity and cache; prefix causality; empty, duplicate and derivative-only packets |  |  |  |  | NOT_STARTED |  |
| V02 | 15 V3 | T | Generator, filter enumeration, coupling and spline round trips, flow posterior, jump mean over 100,000 draws |  |  |  |  | NOT_STARTED |  |
| V03 | 15 V3 | T | Expert separation, routing eligibility, absolute endpoint, calibration, decision, gradient audit |  |  |  |  | NOT_STARTED |  |
| H01 | 17 V3 | R | Trace with accepted and quarantined roots, memories, 9x8 mass, paths, four heads at nine nodes, branch bits, crossing mass, CDFs, gain, action values; repeated for duplicate, missing, delayed, mislabelled, damaged and zero-gap cases |  |  |  |  | NOT_STARTED |  |
| H02 | 17 V3 | R | Final report keeps code completion, numerical verification, empirical support and external confirmation apart |  |  |  |  | NOT_STARTED |  |
