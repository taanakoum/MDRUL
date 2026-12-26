# V2.1 progress

| Date | Milestone | Commit | Evidence |
|---|---|---|---|
| 2026-12-26 | Data spine: ledger, clauses, damage bank, replay | see `git log` to `7751afc` | `test_v21_data`, `test_v21_streams` |
| 2026-12-26 | Kernels, filter, lifetime distribution, network | same | `test_v21_kernels`, `test_v21_lifetime`, `test_v21_network` |
| 2026-12-26 | Cross-fitted physical forecasts, losses, P1 to P9, usefulness teachers | `5775b18`, `e99b0af`, `db23322` | `test_v21_training`, `test_v21_pretrain`, `test_v21_course` |
| 2026-12-26 | V21-B0: start of the forecast chosen by a registered rule | `f923d07` | `results/v21/B0.json` |
| 2026-12-26 | All registered arms, resumable runner, refits, last training variants | `ad62002` | `test_v21_runs` |
| 2026-12-26 | Frozen features complete: damage bank, focus, 2,149 clauses in two wordings | none (cache) | `v21-extract.log` |
| 2026-12-26 | Pilot V21-F0 started | `5e814d6` | `runs-v21/logs/pilot.log` |
| 2026-12-26 | K1 controls | see `git log` | `test_v21_controls` |
| 2026-12-26 | All 116 registered arms run through every stage on synthetic tools after the fixes P10 to P13 | `b608fc8` | 116 of 116, one epoch per stage; `test_v21_*` pass |
| 2026-12-26 | Evaluation code for F1, N1 to N7, Q1, Q2; pilot restarted on code `899c4194b98b` | see `git log` | `test_v21_analysis`, `_interventions`, `_progression`, `_decisions`, `_power`, `_exchange`, `_positive_control` |
