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
