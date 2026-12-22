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
