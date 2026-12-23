# Steps 3 to 12: code written ahead of real runs

Written while step 2 waits for the computer (D-013). **These steps are not finished:** no model has been trained on real data,
so no screen of guide 12.3 has been read. Each step gets its own report when its real runs are done.

## Check against the guide's build sequence

| Step | Code | Still open |
|---|---|---|
| 3 Fixture | Three tools with zero-time photos, a copied force input, a late photo, a missing axis, a censored end | Nothing |
| 4 Outcomes | Exact, censored and interval likelihoods; exact-only equals the source objective | Nothing |
| 5 Minimal model | Bypass, wear, increments, chip numbers, age-only location, scalar blend; arms `m1_*`, `m2_*`, `m3_*` | Runs; a wear-only network as independent task |
| 6 Interaction | Memory, latest photo, causal attention, eligibility counter; arms `m4_*` | Runs |
| 7 Robustness | Damage bank, 50/30/20 mix, two kinds of damage kept unseen, trust output, damage curves; arms `m5_*` | Runs |
| 8 Representation | Shared and private parts; S1a, S1b, S2, S3 with their controls; heads are gone after training; arms `m6_*` to `m9_*` | Runs; **approval for S1 to S3**; downstream probes and tool-ID probe |
| 9 Temporal model | Supervised 16 and 32 wide observation, state model refitted each time; arms `m10_*` | Runs |
| 10 Readouts | State-to-label map, S7a, S7b, expert controls, revisions, calibration; arms `m11_*` to `m13_*` | Runs |
| 11 Selection | Freeze, sealed refits, one join of test labels | Candidates |
| 12 External | Wear adaptation L0 to L4 for one tool at a time | **QIT-CEMC approval**; MATWI arms; multi-domain training; EVSI (no inspection response model exists) |

## Required tests (guide 15.1)

| Guide test | Test in this repository |
|---|---|
| Split integrity | `test_split_integrity` |
| Future mutation | `test_model.Feeding`, `test_provenance` |
| Report-label isolation | `test_baseline.Wrapper`, `test_training.Separation` |
| Duplicate source | `test_sources.Sources` (copied recording counts once) |
| Dependency outage | `test_sources.Sources`, `test_features.ChipText` |
| Unknown quality, one source | `test_sources.Sources` |
| Empty event, streaming parity, padding | `test_model.Feeding`, `Streaming*` |
| Reference | `test_sources.Sources` (operation four) |
| Attention mask | `test_sources.Attention` |
| Masked reconstruction | `test_pretraining.Masking` |
| Gradient path | `test_training.Gradients` |
| CTMC analytic, four stages, mixture, censoring, interval | `test_outcomes.Algebra` |
| State labels | `test_sources.HealthClasses`, `test_training.ArmsA` |
| Calibration | `test_evaluation.Calibration` |
| Revision, filter | `test_evaluation.Stability` |
| Reproducibility | `test_runs.Runner` (exact reload), `test_baseline.Wrapper`. Processor against GPU is not tested, because no GPU is used |
