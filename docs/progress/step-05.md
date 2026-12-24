# Step 5: minimal model (wave 2 read; H1 has one test left)

Reference: guide 11.3 step 5 and "first executable milestone", `PLAN.md` step 5.

## Milestone, second half: only the protected descriptor path added

Main cohort (10 folds, 110 um), outer fold 0, role inner0: 7 fit tools, monitor T6, validation tool T10 (43 eligible forecasts),
seed 0, commit `e45eade`. Mean absolute error in seconds on T10; `m1_zero` has the same size as `m1_physical` but receives zeros.

| Run ID | T10 | 90% interval coverage | Fit time |
|---|---|---|---|
| `wp09_A1-f0-inner0-s0-r4-cdd7dbef` | 1,006 | 0.35 | 154 s |
| `m1_zero-f0-inner0-s0-r4-7a7cdbe9` | 1,005 | 0.67 | 116 s |
| `m1_physical-f0-inner0-s0-r4-372bf4b5` | 948 | 0.47 | 146 s |
| Controls: constant, elapsed life, age only | 1,444, 1,544, 1,322 | | |
| Controls: ridge on context, absolute, relative descriptors | 1,488, 1,215, 1,293 | | |

- One tool and one seed decide nothing. Wave 1 repeats this over 10 folds and 4 roles.
- The models overfit: errors on the 7 fit tools are 125 to 375 s, on T10 about 1,000 s. Intervals are far too narrow.
- F1's interaction is active on this cohort (15 to 34 events per tool), because the text also draws on the chip photo (D-015).

## Wave 1: no arm passes

280 fits, none failed. Full table: `docs/results/wave1.md`; recomputed independently with a difference of 3e-16. Inner
out-of-fold MAE in seconds, mean over 10 tools:

| | Raw | Same filter |
|---|---|---|
| Ridge, elapsed use and absolute descriptors | **551** | **462** |
| Ridge, relative descriptors | 624 | 488 |
| `wp09_A0` | 683 | 627 |
| `m1_zero` | 695 | 574 |
| `wp09_A1` (seeds 0, 1, 2) | 708, 661, 669 | 587, 524, 517 |
| `m1_physical` | 723 | 584 |
| Age only | 725 | 743 |
| Elapsed life | 748 | 748 |
| `t_none` | 758 | 562 |
| Constant | 991 | 1,067 |

- **The protected bypass does not help:** +2.1% against its parent and worse than its zero-input control.
- **Text:** without it the raw error is 7% higher, at the edge of the seed noise (6.7%), and lower after filtering. Undecided.
- **Seed noise is 6.7%**, twice the 3% gate. Seed 0 happens to be the worst of the parent's three seeds.
- **Next:** wave 2 tests whether missing elapsed use explains the gap to ridge (D-020, H1).

## Wave 2: wear targets, relative descriptors and the age-only starting point

280 fits, none failed. Full table: `docs/results/wave2.md`; reading: D-025. Inner MAE in seconds, mean over 10 tools:

| | Raw | Same filter |
|---|---|---|
| Ridge, elapsed use and absolute descriptors | **551** | **462** |
| `m1_relative` | 705 | 597 |
| `m2_increment` | 705 | 587 |
| `m2_wear` | 716 | 628 |
| `m1_physical` (parent) | 723 | 584 |
| `m3_location` | 792 | 836 |

- **No arm passes.** Wear targets and relative descriptors change the error by less than the seed noise (6.7%).
- **H1 failed its first test.** The age-only starting point helps six tools and ruins T3 and T5. `m11_compact` is the last test.
