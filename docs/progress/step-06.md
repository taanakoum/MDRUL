# Step 6: attention over earlier inspections (repaired arm runs in wave 3)

Reference: guide 6.2, 11.3 step 6, 15.2; `PLAN.md` step 6; D-019, D-021, D-025.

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

## Pretraining stages

Setup checked and corrected (D-022, D-024). Runs wait for the owner's approval (wave 5).

## Open

- `m4_repaired` against `m4_zero`: last test of attention over history on this cohort.
