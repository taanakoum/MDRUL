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

## Wave 2 (inner roles, 2026-12-23 to 2026-12-24)

10 outer folds x 4 inner roles, seed 0, CPU, 2 threads, commits `5415e55`, `b8da86e`, `4250745` (the last two change the local runner
only; the code hash is the same). Scores: `docs/results/wave2.json`. No refit was made, no test tool was forecast. None of 280 failed.

| Arm (parent) | Seed | Fits | Config hash | Parameters | Median fit | Inner MAE, raw | Reading |
|---|---|---|---|---|---|---|---|
| m1_relative (m1_physical) | 0 | 40 | f6e185a5fabb | 351,703 | 126 s | 705.0 s | fails |
| m2_wear (m1_physical) | 0 | 40 | 887d189418cf | 353,976 | 130 s | 715.6 s | fails |
| m2_increment (m2_wear) | 0 | 40 | b8d4e00e56a7 | 354,009 | 250 s | 705.5 s | fails |
| m3_location (m1_physical) | 0 | 40 | 492e72dd484f | 351,703 | 231 s | 792.4 s | fails, first test of H1 |
| m4_zero (m1_physical) | 0 | 40 | dc59597e0bda | 366,551 | 235 s | 698.9 s | control; 3.3% better than its parent, inside the seed noise |
| m4_latest (m1_physical) | 0 | 40 | fffd353366d3 | 366,551 | 185 s | 682.3 s | 3% gate met against the parent, not above the seed noise, not better than `m4_zero` |
| m4_attention (m1_physical) | 0 | 40 | 50e3eecf9e35 | 372,185 | 186 s | 714.7 s | fails |

Fit times are longer than in wave 1 because other programs shared the processor.

## Wave 3 and the first arm of wave 4 (inner roles, 2026-12-24)

10 outer folds x 4 inner roles, seed 0, CPU, 2 threads, commits `53ee77f`, `86b81d6`, `61529a8`, `06b841f` (they differ in documents and evaluation only;
the code hash is the same). Scores: `docs/results/wave3.json`, `wave3-pairs.json`, `wave3-damage.json`, `wave4-first.json`. No refit was made,
no test tool was forecast. None of 360 failed.

| Arm (parent) | Seed | Fits | Config hash | Parameters | Median fit | Inner MAE, raw | Same filter | Reading |
|---|---|---|---|---|---|---|---|---|
| m4_repaired (m4_attention) | 0 | 40 | ab63177864eb | 372,249 | 156 s | 667.1 s | 511.8 s | best neural arm; gain over `m4_zero` inside the seed noise |
| m5_damage (m4_repaired) | 0 | 40 | 5895773b5ad7 | 372,249 | 176 s | 683.1 s | 531.6 s | fails; scaling fault (D-027) |
| m5_quality (m5_damage) | 0 | 40 | 152ed6b0df01 | 372,909 | 166 s | 693.0 s | 567.9 s | fails; scaling fault (D-027) |
| m5_rank (m5_quality) | 0 | 40 | 4be093fbec3e | 372,909 | 159 s | 718.1 s | 596.2 s | outage screen met against its parent only, two flags; scaling fault (D-027) |
| m5_confidence (m5_quality) | 0 | 40 | 1ac21332bfaf | 372,909 | 156 s | 705.3 s | 572.8 s | fails; scaling fault (D-027) |
| m6_shared (m1_physical) | 0 | 40 | 19781b97f08a | 362,231 | 137 s | 712.9 s | 595.5 s | fails |
| m6_split (m6_shared) | 0 | 40 | fc7d27e8ac88 | 371,495 | 141 s | 747.4 s | 545.1 s | fails; outage screen met, two flags |
| m6_redundancy (m6_split) | 0 | 40 | 6db1cc9de52c | 371,495 | 136 s | 761.8 s | 561.6 s | fails |
| m11_compact (m1_physical) | 0 | 40 | fa5f5555eab9 | 360,471 | 161 s | 707.6 s | 617.1 s | fails, last test of H1 |
