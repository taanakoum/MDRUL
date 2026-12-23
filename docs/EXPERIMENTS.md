# Experiment log (append-only)

One row per run, including failed runs. Forecast files and full configurations are stored under the run ID.

| Run ID | Date | Commit | Config hash | Arm (parent) | Dataset, folds, roles | Seeds | Parameters (trainable / total / temporary) | Time, device | Result | Status |
|---|---|---|---|---|---|---|---|---|---|---|

No model has been trained yet.

## Audits (no model trained)

| Run ID | Date | Config hash | What | Result file |
|---|---|---|---|---|
| step01-audit-b4a37f0a | 2026-12-23 | b4a37f0a9e96 | Counts, raw checks, photo types, text and descriptor checks | `docs/audit/step-01-counts.json` (names its commit) |

## Step 2: unmodified WP09 through the wrapper (parity, 2026-12-23)

Each run has a twin made by the original code; all 10 pairs have identical weights and forecasts
(`docs/audit/step-02-parity.json`). WP09 pinned at `07de0dc`, freeze `cc11cf7ecc2c`, 5-fold split, outer fold 0, seed 0, CPU, 2 threads.

| Run ID | Date | Commit | Config hash | Arm (parent) | Role | Parameters | Time | Result | Status |
|---|---|---|---|---|---|---|---|---|---|
| step02-nonastreda-fold0-A0-seed0-inner0-f7ddb9b1 | 2026-12-23 | 5ab645a | f7ddb9b11ef0 | A0 | inner0 | 314,579 | 75 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A0-seed0-inner1-865780b6 | 2026-12-23 | 5ab645a | 865780b62b02 | A0 | inner1 | 314,579 | 62 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A0-seed0-inner2-e532fc14 | 2026-12-23 | 5ab645a | e532fc14864b | A0 | inner2 | 314,579 | 95 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A0-seed0-inner3-9665f851 | 2026-12-23 | 5ab645a | 9665f8517083 | A0 | inner3 | 314,579 | 114 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A0-seed0-refit-75e932ee | 2026-12-23 | 5ab645a | 75e932ee9ad6 | A0 | refit | 314,579 | 85 s | outer scores not read | equal to its twin |
| step02-nonastreda-fold0-A1-seed0-inner0-76057fbb | 2026-12-23 | 5ab645a | 76057fbba63b | A1 | inner0 | 348,564 | 78 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A1-seed0-inner1-4bf1234f | 2026-12-23 | 5ab645a | 4bf1234fea95 | A1 | inner1 | 348,564 | 78 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A1-seed0-inner2-c1d37fc7 | 2026-12-23 | 5ab645a | c1d37fc7b8fb | A1 | inner2 | 348,564 | 115 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A1-seed0-inner3-9f3d5158 | 2026-12-23 | 5ab645a | 9f3d5158600d | A1 | inner3 | 348,564 | 211 s | inner errors in `step-02-milestone.json` | equal to its twin |
| step02-nonastreda-fold0-A1-seed0-refit-6ebf62f2 | 2026-12-23 | 5ab645a | 6ebf62f277ef | A1 | refit | 348,564 | 64 s | outer scores not read | equal to its twin |

## Wave 1 and seed repeats (inner roles, 2026-12-23)

10 outer folds x 4 inner roles, CPU, 2 threads, commit `0a3d49e` (3 fits of the milestone: `e45eade`). Run IDs are
`ARM-fFOLD-ROLE-sSEED-r4-HASH`. Scores: `docs/results/wave1.json`. No refit was made, no test tool was forecast.

| Arm (parent) | Seed | Fits | Config hash | Parameters | Median fit | Inner MAE, raw | Gate |
|---|---|---|---|---|---|---|---|
| wp09_A0 (wp09) | 0 | 40 | f3da1cff9aae | 309,350 | 131 s | 683.1 s | control |
| wp09_A1 (wp09_A0) | 0 | 40 | cdd7dbeff525 | 343,335 | 125 s | 708.3 s | control |
| t_none (wp09_A1) | 0 | 40 | 9cf36cb0cd97 | 343,335 | 81 s | 757.5 s | fails |
| m1_zero (wp09_A1) | 0 | 40 | 7a7cdbe903c0 | 351,703 | 121 s | 694.9 s | fails |
| m1_physical (wp09_A1) | 0 | 40 | 372bf4b588e0 | 351,703 | 124 s | 722.8 s | fails |
| wp09_A1 (repeat) | 1 | 40 | 793b5971f3a5 | 343,335 | | 660.6 s | noise measurement |
| wp09_A1 (repeat) | 2 | 40 | 25afddf4dbbe | 343,335 | | 669.0 s | noise measurement |

Trials of 2 epochs per stage on fold 0, inner0, to test the path only: all 7 arms of wave 2, none failed.
