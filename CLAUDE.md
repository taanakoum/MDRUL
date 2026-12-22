# p14-mdrul: working rules

MDRUL (Project 14) is built step by step beside the unchanged WP09 pipeline. The design source is
`docs/guide/Project14_MDRUL_Implementation_Guide.md` ("the guide"); `PLAN.md` says how it is applied here and lists
the owner's later decisions, which win over the guide. Every number in the guide is a starting setting, not a result.

## Repository
- `vendor/hmm_model` is a read-only submodule at `07de0dc`. Never edit, commit to or push to it, and never let a run
  write inside it. Extend behaviour with new code here. `wp09/score.py` and `wp09/recompute.py` are used unchanged.
- Labels, folds, synthetic text and the existing filter come from HMM-model commit `d82e40c`, read with `git show` and
  checked against `manifest.json`.
- Datasets, weights and caches stay outside git; their locations are in the ignored `paths.local.yaml`.
- One branch per build step (`step-01-audit`), small commits, plain messages, no AI attribution. No force-push, no
  history rewrites.

## Order of work
- Follow guide §11.3, steps 1 to 12. At the end of a step: run all tests, check the work line by line against `PLAN.md` and
  the guide and record that check in `docs/progress/step-XX.md`, commit locally, stop and wait for the owner. The owner
  creates the remote and pushes.
- Never move on with a failing test or an open integrity issue.
- When the guide is ambiguous or disagrees with the code, report what the code does and ask.

## Needs the owner's approval first
LoRA on encoder attention, any encoder swap, QIT-CEMC, any change of the primary endpoint, any change of step order,
pretraining stages S1 to S3, and every cluster submission (show the script and GPU-hours).

## Data and leakage
- The tool is the statistical unit. Crops, windows, copied reports and outage views are never extra tools. A tool ID is
  never a feature.
- Scalers, PCA, reference fallbacks, calibration and augmentation are fitted on the fit tools of the current role.
- No future samples. An inspection never changes a forecast already issued.
- Loaders return inputs and eligibility only. Targets are joined by separate functions. No forward call sees outcomes,
  final lengths, fold labels or anything derived from a target.
- Measured wear is a training target for fit tools, never an input.
- Nonastreda workpiece images (`work/`) never enter any input: their type marks the life stage (D-006).
- Synthetic text uses allowlisted, already-available facts, and each clause carries its own source.

## Training and evaluation
- Nonastreda: train on 9 tools, test on the 10th, ten times. Selection uses inner out-of-fold results only, never outer
  scores, best seed or best outage.
- One named parent per arm and one change per arm. Report every arm raw and with `filter_existing_m3`.
- Per-tool MAE first, then the mean over tools; datasets are never pooled. Always show constant and elapsed-life
  controls, the worst tool, coverage with width, and the slope of per-tool bias against true life.
- Forecasts are written before labels are joined. Refit logs never print test-tool errors.
- A module that beats its neural parent but not the simple controls has not shown value.

## Tests and honesty
- All §15.1 tests pass before expensive compute. Float64 algebra uses tolerances near 1e-8; a tolerance is not loosened
  until the difference is explained.
- Each bug fix adds a test that fails before it and passes after it. Tests only get stronger.
- Never invent or extrapolate a number. Each claim cites run ID, config hash and commit. Failed runs are kept.
- After a failure: record cohort, layer, parent, diagnostic, one change, expected effect and stopping condition; reproduce
  it on a fixture first.
- `docs/DECISIONS.md`, `docs/EXPERIMENTS.md` and `docs/EXPOSURE.md` are append-only. Every look at labels or scores gets
  a line in `docs/EXPOSURE.md`.

## Commands
```bash
PY=/d/Project14/envs/p14-mdrul-cpu/Scripts/python
$PY -B scripts/build_manifest.py --check
$PY -B -m unittest discover -s tests
```
