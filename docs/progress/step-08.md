# Step 8: shared and private features, pretraining setup (runs of S1 to S3 wait for approval)

Reference: guide 4.3, 5, 6.3, 10.1, 11.3 step 8; `PLAN.md` step 8; D-022, D-024, D-026.

## Shared and private features (wave 3)

Inner MAE in seconds, 10 tools, seed 0 (`docs/results/wave3.md`, `wave3-pairs.md`, commit `06b841f`).

| Arm (parent) | Config | Raw | Same filter | Against its parent, raw | Error rise without a source |
|---|---|---|---|---|---|
| `m1_physical` | 372bf4b588e0 | 723 | 584 | | 101 |
| `m6_shared` (`m1_physical`) | 19781b97f08a | 713 | 596 | -10 s [-52, 34], better on 6 of 10 | 96 |
| `m6_split` (`m6_shared`) | fc7d27e8ac88 | 747 | 545 | +34 s [-28, 134], 5 of 10 | 86 |
| `m6_redundancy` (`m6_split`) | 6db1cc9de52c | 762 | 562 | +14 s [-0, 33], 3 of 10 | 94 |

None passes. `m6_split` loses less when a source is missing, but its natural error is 4.8% higher and it overestimates late life 6.6%
more, so both flags of guide 12.3 are raised. The overlap penalty helps nowhere.

## What this means for pretraining

`m6_split` stays the registered parent of the pretraining arms. It starts 3.4% behind `m1_physical`, so a pretraining arm counts as a gain
only if it also beats `m1_physical` (D-026).

The objectives themselves are checked at full length on one role (`docs/audit/pretraining-check-*.json`): S1a, S1b and S3 beat their
trivial controls, S2 barely learns (retrieval 2 of 43 against 1 of 43 by chance). That shows a correct setup, not a gain in remaining life.

## Open

- S1 to S3 (wave 5, 320 fits) need the owner's approval.
- Watch in those runs: S2 made the wear read-out from photos worse, S3 halved the effective rank of the features.
