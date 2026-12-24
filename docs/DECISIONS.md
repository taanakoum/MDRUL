# Decisions (append-only)

## D-001, 2026-12-22: repository layout

The repository root is the existing `MDRUL` folder; the project and future remote are named `p14-mdrul`. HMM-model is a
submodule at `07de0dc` with pushing disabled. The guide moved from the root to `docs/guide/`. The Python environment is
kept on `D:` so that OneDrive does not synchronise it.

## D-002, 2026-12-22: owner's instructions given after the original task

- Train on 9 tools and test on the unseen tenth.
- Reuse the HMM repository's synthetic text strategy.
- Learn from the mistakes recorded there.
- Use the same labels as the HMM repository unless a better strategy is found.

These replace the guide's 5-fold split and first-"dulled" endpoint for Nonastreda. How they are applied is in `PLAN.md`,
sections 2, 3, 5 and 6, and awaits approval.

## D-003, 2026-12-22: labels kept (proposed)

`nonastreda-wear-v1` at 110 µm stays the primary endpoint. An edge-aware power law moves the endpoint by 5.7 s on average
(17 s at most) and lowers its subsampling spread from 42 to 37 s, which does not justify losing comparability.
Reproduce with `scripts/check_labels.py`.

## D-004, 2026-12-22: files taken from a later commit (proposed)

Labels, folds, synthetic text and the existing filter do not exist at the pin. They are read from HMM-model commit
`d82e40c` with `git show` and checked by SHA-256 in `manifest.json`. The submodule stays at the pin.

## D-005, 2026-12-22: layout and plan approved

The owner approved both, and asked for the best data-supported answer to each open question, with a check of each answer.
D-003 and D-004 are therefore accepted. Two standing instructions were added: every step ends with a check against
`PLAN.md` and the guide, and commits stay local until the owner creates the remote.

## D-006, 2026-12-23: workpiece images are excluded from every input

They come in three types that follow the life stage in all ten tools and share a common picture across tools. Adding
the type to a pass-count predictor lowers the error on the unseen tool from 650 to 449 s; elapsed life gives 701 s. `maintenance-log-v1` is kept without its
workpiece sentence. This changes the owner's instruction to reuse the HMM-model text, so it needs the owner's
confirmation. Evidence: `scripts/audit_photos.py`, `docs/audit/step-01-counts.json`.

## D-007, 2026-12-23: inner rotations, descriptor input and extra arms

Four rotations for screening and nine for finalists; relative values only for the 12 joint descriptors; a wear-increment
arm at four passes; a chip-only numeric arm. Evidence is in `PLAN.md` section 1.

## D-008, 2026-12-23: MATWI handling

Five released folds, "recording end" as the endpoint name, Set17 in one group, a validity mask per channel for all 17
sets. A separate arm ends the force window at the last cutting block instead of the end of the recording. The original
window stays the comparison arm.

## D-009, 2026-12-23: no VLT-HMM results exist to account for

Searched after a fresh fetch: file names and commit messages on `origin/labels/nonastreda-wear-v1` (`d82e40c`) and
`origin/rca-loop` (`3810248`). Only the specification (`a3a4c90`), the paper (`939ffb3`) and commands were found. The
search cannot exclude runs kept only on the cluster.

## D-010, 2026-12-23: the owner confirmed D-006 and approved step 2

The workpiece sentence stays out of the synthetic text. New standing instruction: before heavy compute, check the
computer's resources and avoid conflicts with other processes. `training/resources.py` does this: a job starts only
after two readings in a row show enough free memory and idle cores, and it runs below normal priority.

## D-011, 2026-12-23: how parity is measured

No results of the pinned commit exist (0 fits), and the published A0 and A1 results use later labels, so they are not a
reference. The original is therefore run here: a second checkout of `07de0dc` outside this repository, with its own
commands and no remote. The wrapper imports the submodule and writes elsewhere. Both use the same feature files, processor
and thread count, so any difference would come from the wrapper.

## D-012, 2026-12-23: Mantis-8M checksum question closed

The HMM-model root-cause log (`3810248:RCA_LOG.md`, IT-007) traced the failures to a test that compared made-up digests with
the real files, because the cluster sets `HF_HUB_CACHE`. The checkpoint was never wrong. The pinned files were downloaded
here from the publisher and match `configs/encoders.json`.

## D-013, 2026-12-23: continue without stopping after each step

The owner wrote "react dynamically and finish the project and prepare for ruche". Read as: move from step to step without
waiting. Everything that needs explicit approval still stops: LoRA, encoder swaps, QIT-CEMC, a change of the primary
endpoint, runs of the pretraining stages S1 to S3, and every cluster submission.

**Consequence for the order of work.** Step 2's comparison on real data waits for a free computer, so code for later steps
was written meanwhile. No real result of a later step may be produced before that comparison passes.

## D-014, 2026-12-23: one trainer for controls and candidates

`training/trainer.py` with every option off gives the same weights, curves and forecasts as WP09 for A0, A1, A1r and A2 on
synthetic tools, bit for bit (`tests/test_training.py`). Controls and candidates therefore run through the same code. All
arms keep WP09's learning rates; the guide's state-model rate of 1e-4 is its own arm (`m11_rate`).

## D-015, 2026-12-23: chip photos are a source of the text

The log text has two parents, the force recording and the previous chip photo. Losing one leaves the text built from the
other. Because the chip photo is independent of the force recording, F1's interaction becomes active on force-and-text
events; arm `t_force` keeps the original single parent. **Limit:** the early-chip reference inside a text is not rewritten
when only an early chip photo is lost, which happens in some random training blocks at passes 1 to 4 and in no test view.

## D-016, 2026-12-23: the registered ladder and its order

`configs/experiments.yaml` holds 47 arms in 5 waves, each with one parent and one change; a test enforces this. Weights the
guide leaves open are starting settings: 300 s risk 0.1, rank 0.1, confidence 0.1. Wave 5 (pretraining) is marked for
approval and the planner refuses it. Later waves start only after the earlier one is read and recorded.

## D-017, 2026-12-23: test labels are joined once, after a committed freeze

Refit results contain no test label. `evaluation/report.py final` refuses to run until `docs/release/frozen.json`, which holds
arms, configurations, fitted post-processing and forecast hashes, is committed. It writes its line to
`docs/EXPOSURE.md` before it reads a label.

## D-018, 2026-12-23: the cluster runs on processors, not GPUs (proposed)

The model is small: HMM-model's runbook measured a laptop GPU 2.1 times slower than one processor thread, and expected CPU
nodes to be about as fast as an A100. The scripts request CPU nodes only. A GPU path is not provided. The first job is one
timed role; no wave is submitted before its cost is known and approved.

## D-019, 2026-12-23: every screen reports the noise between seeds

**Finding.** On the pinned WP09 cohort F1's interaction never fires: 0 times in all 88 test views, and 0 times in 627,900
packets of simulated training views (5 roles x 230 epochs x 8 tools of outer fold 0). HMM-model's own audit of run IT-000 says
the same (rate 0.0). A0 and A1 are therefore one model with different random starts. Their inner errors still differ by 14% on
outer fold 0 with one seed (847 and 968 s, four roles), and by 627 s on one tool. Over all folds of IT-000 the gap is only
about 1% (667 and 673 s). The tool bootstrap of a paired comparison does not contain this noise.

**Decision.** The registered screens (3%, 5%, flags) stay as they are. The common parent `wp09_A1` is repeated with seeds 1 and
2 on the same folds and roles (80 fits, `training.jobs plan --noise`). `evaluation/report.py screen` prints the largest change
between its seeds and marks each gain as above it or not. No finalist is chosen from a gain below it; finalists use three seeds.

**Consequence.** `wp09_A1` against `wp09_A0` on the WP09 cohort says nothing about interaction (guide section 3).

## D-020, 2026-12-23: reading of wave 1, and a prediction for wave 2

**Reading** (inner, 10 folds, seed 0, `docs/results/wave1.md`). No arm passes its screen. The bypass is 2.1% worse than its
parent; the seed noise is 6.7%. Ridge on elapsed use and force descriptors (551 s) beats every neural arm (683 to 758 s). With
the same filter it is 462 s against 562 to 627 s, so the filter's gain is not a gain of the neural model.

**Failure record (guide 15.2).** Cohort: Nonastreda wear110. Layer: readout. Parent: `m1_physical`. Diagnostic: ridge needs both inputs
(force only 769 s, elapsed only 731 s, both 551 s), and the experts receive elapsed use only through the state model.

**H1, written before wave 2 starts:** the forecast lacks elapsed use at the readout. `m3_location` supplies it (experts predict
the change from the age-only forecast). Expected: a gain over `m1_physical` above the seed noise. Stopping condition: if it does
not pass, `m11_compact` (elapsed use as a readout input) is the second and last test of H1.

**Parents stay as registered**, although the bypass failed. Changing them after seeing scores would make the ladder
depend on the result, and the difference between the two possible parents is inside the noise. The bypass itself is not promoted.

## D-021, 2026-12-23: the attention over earlier deliveries is repaired in a new arm

**Two different problems carry the name "attention".**

1. WP09's own F1 needs two fresh, physically different sources at once. That never happens on the WP09 cohort (D-019). On the
   main cohort it happens 15 to 34 times per tool, only because the text also draws on the previous chip photo. F1 is a
   control and stays as it is.
2. `m4_attention`, our attention over earlier deliveries, has enough to read (36 to 80 forecasts per tool). Its code had
   three faults, found by checking it line by line against guide 6.2 while wave 2 was training:

| Fault | Evidence | Repair |
|---|---|---|
| Four queries act as one ("queries identical", guide 15.2) | At the start each query has length 0.11, the term all four share 3.3. Over 20 random starts the four results are 99.95% alike | Orthogonal queries of length 5.7. Their results are less than 60% alike in the same test |
| No mark for a report written from a recording that is also present (guide 6.2 asks for provenance) | Code | An embedding marks it |
| Such a report is counted as one more independent source | Code | Only independent sources are counted |

**Decision.** `m4_attention` stays registered and is reported as it ran. `m4_repaired` (parent `m4_attention`) holds the three
repairs together, because each corrects the code toward the registered description and none is a new idea. The robustness arms
M5 build on "the arm that uses history", so their first parent becomes `m4_repaired`. Both changes were made before any fit of
wave 3 and before any score of an M4 arm was read.

**Failure record (guide 15.3).** Cohort: Nonastreda wear110. Layer: history attention. Parent: `m4_attention`. Diagnostic: likeness of the
four queries, `evaluation/attention.py`. Change: the three repairs. Expected: likeness of trained queries clearly lower. An
accuracy gain is **not** predicted with confidence: WP05's own history summary already hands the newest photo to the forecast.
Stopping condition: if `m4_repaired` is not better than `m4_zero` by more than the seed noise, attention over history is
reported as having no shown value on this cohort and is not tuned further.

## D-022, 2026-12-23: pretraining stages checked against guide 5 and 10.1

Stages S1 to S3 still need the owner's approval before an arm is trained with them. The owner asked for their setup to be verified.
Corrected in the code, with a test for each:

| Stage | Guide | Code before | Now |
|---|---|---|---|
| S3 | Best epoch: next-pass loss **against persistence** | Raw loss. It is zero when every pass gets the same features, so collapse would have looked perfect | Ratio to repeating the current pass; features that never change score 1 |
| S2 | Best epoch: alignment | Alignment plus the first stage's losses and the overlap penalty | Alignment alone |
| S3 | Temporary predictor at 1e-4 | 3e-4 | 1e-4 |
| S3 | | After stopping, the checks used the teacher of the last epoch with the student of the best one | Both from the best epoch |
| All | Wear probe on a held-out tool, wear ranking, blocked tool-ID probe | Missing | Before and after every stage (`training/probes.py`) |

Unchanged after review: block masks and hidden descriptors (S1a), variance and covariance terms (S1b), all passes of a tool as
candidates with row and column targets (S2), causal GRU, moving-average teacher and ordering margin (S3).

**The shared projection did not reach the forecast.** In `m6_shared` and `m6_split` the shared 32-wide summary was computed and then
used by nothing (gradient exactly 0). `m6_shared` would have repeated its parent with another random start, and every pretraining
arm, which builds on `m6_split`, would have thrown away what S2 and S3 put into that projection. The summary is now a readout
block in both arms. No fit of either arm existed. A new test requires every added part of every registered arm to reach the forecast.

**S1a started worse than its trivial answer.** Decoders with ordinary random weights begin with a loss above the training-mean guess;
in a five-epoch check it was still 0.99 against 0.78. They now begin at the training mean.

**The next-pass predictor of S3 could not reach the level of repeating the current pass.** It began at random, 2.65 times worse than
repeating. With 4 updates per epoch, 30 epochs and the guide's rate of 1e-4, a weight can move by about 0.012 in total. In a
five-epoch check the monitor score was best at epoch 2 (2.64) and then rose. The predictor now adds a learned change to the
current summary and starts at a ratio of 1. This keeps the guide's inputs, sizes, loss, teacher and rate; only the starting point
differs. The current summary is detached on this path, because its gradient would reward features that never change.

**A stage is worth using only if** its score beats the trivial answer on a tool it was not trained on (S1a: training mean; S2: a
guess that treats all passes alike; S3: repeating) and wear is not harder to read afterwards. Results of the full-length checks
are in `docs/audit/pretraining-check-*.json`. They cover one role, so they test the setup and say nothing about RUL.

## D-023, 2026-12-23: results survive a change of code only by proof

Every result carries a hash of the training code. After a change, `scripts/check_code_change.py` trains one finished role of each arm
again. Only if weights, loss history and forecasts are equal to the last bit does the arm enter
`docs/audit/code-equivalence.json`, and its earlier fits count. Any other arm is run again in full.

## D-024, 2026-12-23: S3 predicts from the slow copy's current pass, with a faster temporary predictor

Full-length checks (outer fold 0, inner0; seven fit tools, monitor tool T6) after D-022. No RUL label was read.

| Stage | Score on T6 | Trivial answer | Wear from force um | Wear from photo um | Tool identity, force / photo |
|---|---|---|---|---|---|
| Before any stage | | | 17.8 | 19.1 | 0.80 / 0.61 |
| S1a | 0.585 | 0.778 | 17.4 | 19.1 | 0.67 / 0.61 |
| S1b | 5.30, start 18.26 | | 17.8 | 19.3 | 0.80 / 0.46 |
| S2 | 3.628 (lowest possible 2.364) | 3.761 | 16.1 | 21.0 | 0.75 / 0.54 |
| S3, as in D-022 | 0.0655 | 0.0663 | 17.6 | 19.0 | 0.77 / 0.61 |
| S3, now | 0.0542 | 0.0644 | 14.8 | 19.8 | 0.76 / 0.67 |

Elapsed cutting time alone reads wear with an error of 22.4 um and ranks it with 0.96. Each stage starts from the untrained model.

**Why S3 failed as in D-022.** It was best after one epoch and 26% worse than repeating at the end. The trained encoder moved away
from its slow copy (distance 1% to 36% of one pass-to-pass change), and the prediction, which started from the trained encoder's
summary but was compared with the slow copy's, was charged for that. Starting from the slow copy's own summary removes it.
At the guide's rate of 1e-4 the predictor then gained only 0.5%, while on fixed features a faster one gained 12%. The temporary
GRU and predictor therefore use 1e-3. The encoder keeps 1e-4.

**New control.** Guessing the mean of all passes so far beats repeating by 3 to 26% per tool on untrained features, because much of
the difference between two passes is noise. S3 has to beat this mean as well. Now: 0.0542 against 0.0595.

**Watch.** S3 lowers the effective rank of the features from about 7 to 3.5. Below 2 the run warns. S2 makes wear harder to read
from the photo, which guide 5 calls a failure if it repeats over roles.

These are one role and one start. They show that the stages do what they are meant to do, not that they help RUL. Whether they do is
the question of wave 5, which still needs the owner's approval.

## D-025, 2026-12-24: reading of wave 2, and what is expected of wave 3

**Reading** (inner, 10 folds, seed 0, `docs/results/wave2.md`; recomputed independently, largest difference 4e-16). Nothing is promoted.

| Question | Comparison | Mean over tools | Reading |
|---|---|---|---|
| Does the newest photo help? | `m4_latest` - `m4_zero` | -17 s (-2.4%) [-41, 9], better on 6 of 10 | Not shown |
| Does attention over history help? | `m4_attention` - `m4_zero` | +16 s (+2.3%) [-30, 64], better on 4 of 10 | Not shown |
| Does attention beat the newest photo? | `m4_attention` - `m4_latest` | +32 s (+4.7%) [-19, 84], better on 3 of 10 | Not shown |
| H1: is elapsed use missing at the readout? | `m3_location` - `m1_physical` | +70 s (+9.6%) [-108, 266], better on 6 of 10 | First test failed |
| Do wear targets help? | `m2_wear`, `m2_increment` - `m1_physical` | -7 s, -17 s | Inside the noise |
| Do relative descriptors help? | `m1_relative` - `m1_physical` | -18 s | Inside the noise |

`m4_latest` meets the 3% gate against its registered parent, but so does `m4_zero`, which receives zeros. A gate against the parent
alone would have promoted noise. **From now on an arm that adds a block is promoted only if it also beats the control that gives
the same block zeros, where such a control exists.** This makes the rule stricter, never looser.

**H1.** `m3_location` is better on six tools (T2 356 against 659 s) and much worse on T3 (1,327 against 694 s) and T5 (1,495 against
910 s), where the age-only forecast itself is far off. The model does not correct a poor starting point. The second and last test
of H1 stays `m11_compact` in wave 4, as registered in D-020.

**Attention.** In the trained `m4_attention` (10 folds, inner0, `docs/audit/attention-m4_attention.json`) the four queries are 0.999 alike and
the weights are spread almost evenly (99% of the largest possible entropy). It acts on 72% of forecasts, gives 71% of its weight to
earlier readings, but 90% of its result is the current evidence; without history the forecast moves by 97 of 1,645 s. It is close to
a plain average, as D-021 predicted from the code.

**The main gap is unchanged.** Ridge on elapsed use and absolute force descriptors has 551 s raw and 462 s filtered; the best neural
arm has 682 and 574 s. No MDRUL module has shown value yet (rule: beating the neural parent alone is not enough).

**Expected of wave 3, written before its first fit:**

- `m4_repaired`: queries clearly less alike than 0.999. No accuracy gain is predicted. The stopping rule of D-021 holds.
- `m5_*`: these target forecasts with missing or damaged sources, where every arm loses about 100 s. They are judged by the robustness
  screen. A gain on undamaged data is not expected.
- `m6_shared`, `m6_split`, `m6_redundancy`: no gain is predicted. They are needed as parents of the pretraining arms.
- If no arm of wave 3 passes, that is reported as it is, and wave 4 goes on with `m11_compact` first.

## D-026, 2026-12-24: reading of wave 3, and the rule for the damage test

**Reading** (inner, 10 folds, seed 0, 320 fits, none failed; `docs/results/wave3.md`, `docs/results/wave3-pairs.md`; recomputed
independently, largest difference 5e-16). Largest change of the common parent between seeds: 6.7% raw, 11.9% after the filter.
Nothing is promoted.

| Question | Comparison | Raw | Same filter | Reading |
|---|---|---|---|---|
| Does attention over history help? | `m4_repaired` - `m4_zero` | -32 s (-4.5%) [-67, 3], 8 of 10 | -63 s (-10.9%) [-117, -7], 7 of 10 | Best neural arm so far, but inside the seed noise both ways |
| Does training on damage help? | `m5_damage` - `m4_repaired` | +16 s (+2.4%) | +20 s (+3.9%) | No |
| Does source-aware trust help? | `m5_quality` - `m5_damage` | +10 s (+1.5%) | +36 s (+6.8%) | No |
| Do the ranking and width penalties help? | `m5_rank`, `m5_confidence` - `m5_quality` | +25 s, +12 s | +28 s, +5 s | No |
| Do shared and private features help? | `m6_split` - `m1_physical` | +25 s (+3.4%) | -39 s (-6.7%) | No |
| Does the overlap penalty help? | `m6_redundancy` - `m6_split` | +14 s (+1.9%) | +17 s (+3.0%) | No |

**Attention.** The stopping rule of D-021 asked for a gain over `m4_zero` larger than the seed noise. It was not reached (4.5% against
6.7% raw, 10.9% against 11.9% filtered). So attention over history has no shown value on this cohort, is not tuned further, and does not
enter the combined candidate. This is "not shown", not "shown to be useless": eight of ten tools improve. Repeating both arms with
seeds 1 and 2 (160 fits) could settle it. The rule did not foresee a repeat, so that is the owner's decision, not mine.

**Robustness.** The error rises by 128 s without a source in `m4_repaired`, 135 in `m5_damage`, 141 in `m5_quality`, 129 in `m5_rank`,
139 in `m5_confidence`. `m5_rank` meets the 5% screen against `m5_quality`, but only returns to the level of `m4_repaired`, and is flagged twice
(natural error +3.6%, late-life overestimates +12%). With sources missing no arm is better than `m4_repaired` (743 and 806 s) or
`m4_latest` (718 and 762 s).

**Shared and private features.** `m6_split` meets the 5% outage screen against `m6_shared` (86 against 96 s) with two flags (natural error
+4.8%, late-life overestimates +6.6%). It stays the registered parent of the pretraining arms. Because it is 3.4% worse than
`m1_physical` raw, a pretraining arm must also beat `m1_physical` before it counts as a gain.

**The main gap is unchanged.** Ridge on elapsed use and force descriptors: 551 s raw, 462 s filtered. Best neural arm: 667 and 512 s.

**Damage test, rule written before any of its results was read.** The outage screen covers missing sources. The M5 arms were also
trained on damaged ones, and guide 12.1 asks whether error falls under both. `evaluation.stress` applies 11 kinds of damage at two
levels from pass 5 on, two kinds of which are never used in training, to the saved models of `m4_zero`, `m4_repaired` and the four M5 arms.

- It cannot promote an arm: the registered outage screen has already decided that.
- Expected: `m5_damage` loses less than `m4_repaired` under familiar damage. Not predicted for unfamiliar damage.
- Expected: trust in force readings falls under damage in `m5_quality`, and further in `m5_rank`. If it does not fall, the reliability
  module does not do what it was built for, and that is reported as the reason why M5 shows no value.

## D-027, 2026-12-24: the M5 arms ran with a scaling fault and are repeated; H1 is closed

**Damage test** (`docs/results/wave3-damage.md`; 11 kinds of damage, two levels, from pass 5 on; saved models, inner roles). Rise of the error:

| | Undamaged | Force, severe | Photos, severe | Unfamiliar kinds, severe | Trust in damaged force |
|---|---|---|---|---|---|
| `m4_repaired` | 667 s | +198 | +202 | +147 | +0.03 |
| `m5_damage` | 683 s | +144 | +79 | +45 | +0.01 |
| `m5_quality` | 693 s | +174 | +109 | +66 | **+0.23** |
| `m5_rank` | 718 s | +90 | +139 | +88 | **+0.23** |
| `m5_confidence` | 705 s | +117 | +116 | +48 | **+0.23** |

The first expectation of D-026 held: training on damage lowers the loss under damage. The second failed: trust rises when force is damaged.

**Failure record (guide 15.3).**
- Cohort: Nonastreda wear110. Layer: scaling of the quality numbers. Parents: all four M5 arms.
- Diagnostic: the quality numbers are shares between 0 and 1. In clean recordings the shares of missing samples and dead axes are always 0,
  so their spread was WP05's floor of 0.0001. A dead axis entered as 6,667 standard deviations, a blurred photo as 900. All other
  inputs stay below 27. The trust output stuck at 1 with no gradient, so neither training nor the ranking penalty could move it: the
  trust change is the same in the three arms. The same numbers feed the state model, whose loss exceeded 1,000 in 25% to 27% of its epochs.
- The fault is in this project: WP05's scale was made for clean recordings and I applied it to damaged ones. WP09 and every arm
  without damage in training are unaffected on their own data. The damage test of `m4_zero` and `m4_repaired` is affected.
- One change: a spread of at least 0.1 for quality numbers, so that no share lies more than 10 from its mean (`quality: share`). The value
  was chosen for that bound, not from a score, and is not tuned.
- First sign on one role: loss above 1,000 in 0% of the state-model epochs instead of 45%; no input above 27.
- A test shows that the ranking penalty teaches distrust of a dead axis with the new scale and cannot with the old one. Every fit now
  warns when an input lies more than 100 standard deviations out.

**The M5 arms are kept as they ran** and repeated as `m5_scale` (parent `m4_repaired`, only the scale), `m5b_damage`, `m5b_quality`, `m5b_rank`,
`m5b_confidence`: 200 fits. Written before the first of them:
- Judged by the registered outage screen and flags, as before. The damage test stands beside it.
- Expected: trust in damaged force falls in `m5b_rank`. If it does not, source-aware trust is reported as not working here and is not
  changed again. A gain on undamaged data is not expected.
- If no arm passes, M5 has no shown value on this cohort and is closed.

**H1 is closed.** `m11_compact`, its second and last test: -15 s (-2.1%) [-41, 12] raw, 7 of 10; +33 s (+5.6%) [-7, 77] filtered, 4 of 10
(`docs/results/wave4-first.md`, `wave4-first-pairs.md`, config `fa5f5555eab9`). Giving the experts elapsed use directly does not close the
gap to ridge, so the missing input is not the reason for it.

## D-028, 2026-12-24: wave 4 waits (owner)

The owner is travelling with this computer and will switch it off. Wave 4 is not started until the owner says so. Of its arms only
`m11_compact` has run. The repeat of the wave 3 robustness arms (D-027) runs alone, as job plan `wave3-repeat`, for as long as the computer is on.

After a shutdown nothing finished is lost: each fit is written whole when it ends. To go on, with no other run active:

```bash
python -B -m training.jobs unlock
python -B scripts/run_local.py wave3-repeat --workers 4 --leftover
```

**Correction to D-028, same day.** The repeat of the robustness arms is not running either. Its five arms (`m5_scale`, `m5b_*`) are registered under
wave 4, so the owner's instruction covers them. Five of its 200 fits (`m5_scale`, folds 0 and 1) had finished before the instruction and are kept;
their scores were not read. The job plan `wave3-repeat` exists but has not been started. It waits for the owner like the rest of wave 4.
