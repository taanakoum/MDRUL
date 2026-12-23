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
