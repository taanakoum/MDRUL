# Exposure ledger (append-only)

Every look at labels or scores, here or in a related project, that could influence MDRUL. New entries go at the end.

**Consequence.** All ten Nonastreda tools have been outer-test tools whose scores were read. No untouched Nonastreda tool
exists, so every MDRUL result on this dataset is exploratory. Confirmation needs new tools.

## Inherited from HMM-model

Commit `07de0dc` is the pin. Later entries come from `d82e40c` (branch `labels/nonastreda-wear-v1`).

| Date | What was examined | Tools | Source |
|---|---|---|---|
| to 2026-11-26 | Development on outer fold 0's training tools: features, model selection, repeated scoring | Nonastreda T1, T2, T4, T6-T10; 13 MATWI sets | `DECISIONS.md` WP02-WP07, `RESULTS.md` at the pin |
| to 2026-11-26 | Kept out of that development | Nonastreda T3, T5; MATWI Set02, Set07, Set08, Set14 | `DECISIONS.md` WP02 at the pin |
| 2026-11-26 | Registered WP09 run: 0 fits, 0 outer scores read | none | `status/WP09.json` at the pin |
| 2026-12-07 | Wear-threshold labels: threshold and smoothing chosen on fold 0's training tools; labels then built for all tools | Nonastreda, all 10 | `DECISIONS.md` IT-000 |
| 2026-12-08 | Unintended: three refit test errors seen in log warnings (folds 0 and 2) | Nonastreda test tools of those folds | `RCA_LOG.md`, 08:54 entry |
| 2026-12-08 | Outer read 1 (M-001): all arms of `IT-000-full-62330da-1208-074802` | Nonastreda, all 10 | `DECISIONS.md` |
| 2026-12-09 | Outer read 2 (M-002): per-event outer forecasts of the same run, for the A1rw report | Nonastreda, all 10 | `DECISIONS.md`, `docs/a1rw/` |
| 2026-12-09 | Label-only root-cause study using wear and endpoints of every tool | Nonastreda, all 10 | `docs/final/ROOT_CAUSE.md` |
| 2026-12-09 | Outer read 3: IT-003 candidates | Nonastreda, all 10 | `DECISIONS.md` |
| 2026-12-11 | Outer read 4: A1rwWF, leave one tool out | Nonastreda, all 10 | `docs/v8/V8_A1RWWF_REPORT.md` |

**Not audited:** MATWI exposure in the older repositories (`RUL Model`, `Multimodal AI for Predictive Maintenance`,
`OmniFuser`), and VLT-HMM runs, if any. `hcdg-fp` uses the same Nonastreda tools and labels in parallel.

## This repository

| Date | What was examined | Tools | Effect |
|---|---|---|---|
| 2026-12-22 | Published results in HMM-model, including the per-tool outer table of A1rwWF and the root-cause report | Nonastreda, all 10 | Informed the lessons in `PLAN.md` |
| 2026-12-22 | `hcdg-fp/PLAN.md`, including its label-based findings about blocks B1-B4 | Nonastreda, all 10 | Prompted the block check below |
| 2026-12-22 | Wear readings and 110 µm endpoints: three endpoint estimators, block structure, edge-aware endpoint. No forecast or model involved | Nonastreda, all 10 | Existing labels kept (`docs/DECISIONS.md` D-003) |
| 2026-12-23 | Wear at the first "dulled" pass; per-tool validity of queries and endpoints, for the count audit | Nonastreda, all 10 | Guide figures confirmed |
| 2026-12-23 | Expert wear readings: last, highest, falls, 200 µm crossings | MATWI, all 17, including fold 0's test sets 02, 07, 08, 14 | Guide figures confirmed; Set17 unusable as one wear curve |
| 2026-12-23 | A1rwWF **inner** forecasts and published inner errors, to compare 4 with 9 rotations | Nonastreda, all 10 | Q2 |
| 2026-12-23 | Class labels and 110 µm times against workpiece image type; leave-one-tool-out error of a predictor using pass count, with and without the type (650, 449 s) | Nonastreda, all 10 | Workpiece images excluded (D-006) |
| 2026-12-23 | Leave-one-tool-out ridge on time, chip and workpiece statistics (694, 635, 590, 545 s) | Nonastreda, all 10 | Q5: chip-only arm |
| 2026-12-23 | Wear increments by distance in passes | Nonastreda, all 10 | Q5: increments at four passes |
| 2026-12-23 | Newest HMM-model lab logs (`hdp_lab` l1-l5), inner results | Nonastreda, all 10 | Lesson L19 |
| 2026-12-23 | HMM-model run IT-000, **inner** errors of A0 (667 s), A1 (673 s) and elapsed life (714 s), read while planning run times | Nonastreda, all 10 | None on design |
| 2026-12-23 | Record format of the label files (first record of T1) | Nonastreda T1 | None |
| 2026-12-23 | Step 2, outer fold 0: WP09's scorer computed **outer** scores of T3 and T5 on both sides. They were compared for equality only; no value was printed or read | Nonastreda T3, T5 | None |
| 2026-12-23 | Step 2, **inner** errors of A0 and A1, constant and elapsed life on outer fold 0, per role and tool | Nonastreda T1, T2, T4, T6, T7, T8, T9, T10 | Seed noise is measured in every screen (D-019) |
| 2026-12-23 | First real MDRUL role: **inner** scores of three arms and six controls on validation tool T10 (outer fold 0, inner0); training errors of its fit tools | Nonastreda T1 to T8, T10 | None; wave 1 was registered before |
| 2026-12-23 | Wave 1: **inner** scores of five arms, two seed repeats and six controls, raw and filtered | Nonastreda, all 10 | D-020 |
| 2026-12-23 | Ridge with force only, elapsed use only and both, inner roles (`docs/audit/exposure-check.json`) | Nonastreda, all 10 | Hypothesis H1 of D-020 |
| 2026-12-23 | Setup checks of the pretraining stages: linear read-out of measured wear from the features, outer fold 0, inner0. No RUL label was read | Nonastreda T1 to T8 | Starting point of the S3 predictor chosen from its loss, not from wear (D-022) |
| 2026-12-24 | Wave 2: **inner** scores of nine arms and six controls, raw and filtered, and per tool | Nonastreda, all 10 | D-025 |
| 2026-12-24 | Wave 3: **inner** scores of eight new arms beside five earlier ones and six controls, raw and filtered, per tool and with missing sources | Nonastreda, all 10 | D-026 |
| 2026-12-24 | Damage test of six wave 3 arms on saved models: **inner** errors, widths and trust | Nonastreda, all 10 | D-027 |
| 2026-12-24 | `m11_compact`: **inner** scores beside three earlier arms and six controls | Nonastreda, all 10 | D-027 |
