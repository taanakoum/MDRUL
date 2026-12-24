# Step 6: attention over earlier inspections (finished)

Reference: guide 6.2, 11.3 step 6, 15.2; `PLAN.md` step 6; D-019, D-021, D-025, D-026.

## Wave 2: earlier inspections show no value yet

Inner MAE in seconds, mean over 10 tools, seed 0. `m4_zero` has the same size as the others and receives zeros.

| Arm | Raw | Same filter | Against `m4_zero` |
|---|---|---|---|
| `m4_latest`: newest delivered photo and its age | 682 | 576 | -17 s [-41, 9], better on 6 of 10 |
| `m4_zero` | 699 | 574 | |
| `m4_attention`: attention over all delivered photos | 715 | 603 | +16 s [-30, 64], better on 4 of 10 |

## What the trained attention does

Ten folds, inner0, two seen tools and the unseen one each (`docs/audit/attention-m4_attention.json`). No label is read.

| | Photos on time | Photos 5 passes late |
|---|---|---|
| Forecasts on which it acts | 72% | 72% |
| Weight on earlier readings | 71% | 83% |
| Likeness of the four queries (1 = copies) | 0.999 | 0.999 |
| Spread of the weights (1 = plain average) | 0.99 | 0.98 |
| Share of the result that is current evidence | 90% | 90% |
| Change of the forecast without history | 97 of 1,645 s | 87 of 1,748 s |

It has data to work with and it acts, but it averages. The cause and the repair are in D-021; `m4_repaired` tests it in wave 3.

## The repaired attention (wave 3)

Same measurement on `m4_repaired`, 10 folds, inner0 (`docs/audit/attention-m4_repaired.json`).

| | `m4_attention` | `m4_repaired` |
|---|---|---|
| Likeness of the four queries, photos on time | 0.999 | 0.363 |
| Spread of the weights | 0.99 | 0.92 |
| Weight on earlier readings | 71% | 69% |
| Share of the result that is current evidence | 90% | 90% |
| Change of the forecast without history | 97 of 1,645 s | 69 of 1,657 s |

- **The repair works as code:** the queries now differ, as predicted in D-021.
- **The 90% is the guide's starting value** (bias +2.2, weights near zero). In all 80 fits of both arms it ends between 0.900 and 0.901,
  because a fit has too few updates to move it. The attention can therefore correct the evidence only slightly. `m4_latest` has no such
  limit and shows no gain over `m4_zero` either, so this alone does not explain the missing value. Not tuned further (D-021).

## Wave 3: is the repaired attention better than its control?

Inner MAE, 10 tools, seed 0 (`docs/results/wave3-pairs.md`, commit `06b841f`; config `ab63177864eb` against `dc59597e0bda`).

| `m4_repaired` minus | Raw | Same filter |
|---|---|---|
| `m4_zero` (same size, zeros) | -32 s (-4.5%) [-67, 3], better on 8 of 10 | -63 s (-10.9%) [-117, -7], 7 of 10 |
| `m4_attention` (before the repair) | -48 s (-6.7%) [-98, -3], 7 of 10 | -91 s (-15.1%) [-188, -26], 8 of 10 |
| `m4_latest` (newest photo only) | -15 s (-2.2%) [-58, 24], 4 of 10 | -64 s (-11.1%) [-125, -9], 7 of 10 |

A change of seed alone moves the common parent by up to 6.7% raw and 11.9% filtered. The gain over `m4_zero` is smaller than that both
ways, so by the rule fixed in D-021 attention over history has **no shown value** and does not enter the combined candidate. It is the
best neural arm so far (667 s raw, 512 s filtered) and still behind ridge (551 and 462 s).

## Pretraining stages

Setup checked and corrected (D-022, D-024). Runs wait for the owner's approval (wave 5).

## Open

- Repeating `m4_repaired` and `m4_zero` with seeds 1 and 2 (160 fits) would tell a small real gain from a lucky start. The stopping rule
  did not foresee it, so it needs the owner's agreement.
