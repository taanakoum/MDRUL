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

## Open

- **Independently trained wear network (M2):** only ridge and constant wear controls exist, no separate wear-only network.
- **WP09's bag control (M0)** exists only in the original code.
- **MATWI:** its loader path exists, but no MATWI arm is registered yet, so M1's question about MATWI is open.
- **Additional controls of guide 12.1** without an arm: GRU or causal TCN, no HMM, 3 and 5 stages, plain modality dropout,
  discrete hazard. They are optional controls around a winning model and are to be registered after wave 4.
