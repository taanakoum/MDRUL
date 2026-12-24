# Problems and solutions (append-only)

| # | Step | Problem | Cause | Solution | Guarded by |
|---|---|---|---|---|---|
| P1 | 0 | Release checksums fail with LF files | Hashes were made from CRLF bytes | Submodule checked out with `core.autocrlf=true` | `test_manifest` |
| P2 | 2 | Extraction cannot start | Other programs use all cores and most memory | The job waits for two free readings in a row and runs below normal priority | `test_resources` |
| P3 | 3 | NaN gradients with padded events | Extreme values at padding reached layers whose output was masked only afterwards | Settings are masked before every layer | `test_model` padding test |
| P4 | 3 | NaN in the compact readout | Negative time step at the first padded event | Time step set to 0 on padding | same |
| P5 | 3 | Forecast mean differed from WP09 in the last digit | Different order of the same operations | Same order as WP06 | `test_model.Parity` |
| P6 | 4 | Narrow-interval likelihood wrong by 6e-5 | Difference of nearly equal logarithms | Width through `log1p`; test tolerance tightened to 1e-8 | `test_outcomes` |
| P7 | 8 | Stage S2 lacked the guide's 0.2 L_S1 term | Overlooked when first written | Added, with the missing M8 and M9 controls | `test_pretraining` |
| P8 | 2 | Forecasts of a reloaded checkpoint differed by about 1e-8 in 10 of 88 views | PyTorch chooses its attention routine by whether parameters are frozen; the two round differently | Frozen flags are saved and restored; the test still asks for exact equality | `test_runs.Runner` |
| P9 | Ruche | The data package on the cluster has no chip photos | The original pipeline does not use them | `scripts/pack_for_ruche.py` packs forces, tool photos and chip photos (1,026 files), without workpiece photos | refusal in the script |
| P10 | 3 | Padding test failed by 1.2e-8 (limit 1e-8) on a full run | float32 rounding: another sequence length uses other vector steps. In float64 the gap is 1e-16, and two different paddings give identical bits | Test made stricter: exact equality of two paddings, and 1e-12 in float64 for outputs and gradients (before: 1e-8 and 1e-5) | `test_model.Feeding` |
| P11 | all | A failing suite was reported with exit code 0 | The output was piped through another program | Suite results are read from the printed list; pipes use `pipefail` | none |
| P12 | 2 | `requirements.in` had an empty matplotlib version | A failed `grep -P` produced an empty string; the lock file was right | Pin written, compared with the installed version | none |
| P13 | 2 | One seed on one fold cannot show a 3% gain: two identical models differ by 14% there | Random start; 5 to 6 training tools per fit | Repeats of the parent measure the noise, printed beside every gate (D-019) | `test_report` |
| P14 | 5 | Every neural arm loses to ridge on elapsed use and force descriptors | Hypothesis H1: elapsed use does not reach the readout | Tested by `m3_location` in wave 2 (D-020) | open |
| P15 | 5 | The filter was applied to the arms but not to the controls, which made the arms look better | Left out of `control_scores` | Controls get the same filter with the same gain rule | `test_report` |
| P16 | 6 | The four queries of the history attention act as one | Their start values are 30 times smaller than a term they share | Orthogonal queries of comparable length, in a new arm `m4_repaired` (D-021) | `test_sources.Attention` |
| P17 | 6 | A report written from a recording in the same delivery counts as a second source | No provenance mark in the attention | Marked and not counted, in `m4_repaired` | `test_sources.Attention` |
| P18 | 8 | S3 would have chosen collapsed features as its best epoch | The raw next-pass loss is zero when nothing changes | Judged against repeating the current pass (D-022) | `test_pretraining.Stages` |
| P19 | 8 | S2 chose its epoch by other losses as well; no wear or identity probe existed | Overlooked against guide 5 and 10.1 | Alignment alone; probes before and after each stage | `test_pretraining` |
| P20 | all | Any change of the training code would have thrown away 560 finished fits | Results are tied to a hash of the code | Bit-for-bit proof per arm (D-023) | `test_runs.Runner` |
| P21 | 8 | `m6_shared` and `m6_split` ignored their shared features, so M6, S2 and S3 could not have worked as intended | The summary was never added to the readout block | Added as its own block (D-022) | `test_runs.Reach` |
| P22 | 8 | The next-pass predictor of S3 stays 2.6 times worse than repeating the current pass | Random start, and too few small steps to correct it | Predicts the change from the current pass (D-022) | `test_pretraining.Losses` |
| P23 | 5 | Wave 2 stood still from 15:45 to 18:17 | Fits waited for 2.5 free cores; other programs left about 2 | `run_local.py --leftover`: lowest priority, start at one free core | `test_resources` |
| P24 | 8 | S3 got worse with training | The encoder moved away from its slow copy and the prediction was charged for it; the predictor's rate was too small | Starts from the slow copy's current pass; predictor at 1e-3; mean of earlier passes as control (D-024) | `test_pretraining.Losses` |
| P25 | 7 | The damage test could not be started, then refused its own models | It loaded WP09 code before the path to it was set, and ran with 4 threads where the fits used 2 (differences up to 6e-7) | Path first; thread count taken from the fit; every command is now started by a test | `test_resources.Commands`, `test_report.Tables` |
| P26 | 7 | Trust rose when force was damaged; the state model's loss jumped above 1,000 | Shares that are always 0 in clean data had a spread of 0.0001, so damage entered as thousands of standard deviations | Spread of at least 0.1 in new arms; warning above 100 (D-027) | `test_sources.Parts` |

## Open

- **Independently trained wear network (M2):** only ridge and constant wear controls exist, no separate wear-only network.
- **WP09's bag control (M0)** exists only in the original code.
- **MATWI:** its loader path exists, but no MATWI arm is registered yet, so M1's question about MATWI is open.
- **Additional controls of guide 12.1** without an arm: GRU or causal TCN, no HMM, 3 and 5 stages, plain modality dropout,
  discrete hazard. They are optional controls around a winning model and are to be registered after wave 4.
