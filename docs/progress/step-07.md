# Step 7: missing and damaged sources (repeated arms wait for the owner)

Reference: guide 6.1, 6.4, 12.1 (M5), 12.3, 15.2, 15.3; `PLAN.md` step 7; D-021, D-025 to D-027.

## What was built

Physical outage and feed loss (16 and 88 views), 11 kinds of simulated damage at two levels applied to the raw recording or photo
before anything is computed from it, a training mix of 50% untouched, 30% outages and 20% damage, source-aware trust, the ranking and the
width penalty, the outage screen, and a damage test on saved models (`evaluation.stress`).

## First run (wave 3): fails, and had a fault

| Arm (parent) | Config | Raw | Same filter | Error rise without a source | Screen |
|---|---|---|---|---|---|
| `m4_repaired` | ab63177864eb | 667 s | 512 s | 128 s | |
| `m5_damage` (`m4_repaired`) | 5895773b5ad7 | 683 s | 532 s | 135 s | fails |
| `m5_quality` (`m5_damage`) | 152ed6b0df01 | 693 s | 568 s | 141 s | fails |
| `m5_rank` (`m5_quality`) | 4be093fbec3e | 718 s | 596 s | 129 s | met against its parent, two flags |
| `m5_confidence` (`m5_quality`) | 1ac21332bfaf | 705 s | 573 s | 139 s | fails |

The damage test showed trust rising by 0.23 when force is damaged. Cause: a dead axis entered as 6,667 standard deviations, because the
share of missing samples never varies in clean recordings. Trust was stuck and could not learn, and the state model's loss jumped. Full
record in D-027.

## Repair

Quality numbers keep a spread of at least 0.1. One role, before and after: loss above 1,000 in 45% and 0% of the state-model epochs; largest
quality input 6,667 and 9.8. The change leaves all 23 finished configurations equal to the last bit (`docs/audit/code-equivalence.json`,
commit `01e6af5`), so their 920 fits stay valid. All 148 tests in 46 classes pass.

## Second run

`m5_scale`, `m5b_damage`, `m5b_quality`, `m5b_rank`, `m5b_confidence`, 200 fits, job plan `wave3-repeat`. Five fits exist, the rest waits for the owner. Expectations and stopping rule: D-027; how to go on after a shutdown: D-028.

## Open

- Result of the second run, then its damage test.
