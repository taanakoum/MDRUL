# MDRUL V3: audit findings and problems found since

Two lists. The first answers the external audit of commit `94df102` (27 December 2026). The second holds every further fault found in V3 code, with the
way it was found and the test that failed before the correction. No V3 model has been trained, so no result had to be withdrawn.

## 1. The audit of 94df102

"Answered" means that the behaviour was reproduced or its cause read in the code, corrected, and is now covered by the named test. It does not mean that a
trained model has shown the part to be useful.

| # | Finding | Correction | Test | State |
|---|---|---|---|---|
| 1 | Training stopped before its first stage: some saved entries are not tensors | Entries of any kind are copied and compared by value (`keys.same`) | whole courses in `test_v3_tasks`, `test_v3_device`, `test_v3_matwi` | Answered, `09cf2db` |
| 2 | Joint training cut the path from the task through the posterior to the observation | Two passes: the task through a differentiable filter, the likelihood on detached observations | `test_v3_audit.Gradients` | Answered, `09cf2db` |
| 3 | An extra display request changed later states | The state rests at the last news; a request is a temporary step from there | `test_v3_audit.DisplayRequests` | Answered, `09cf2db` |
| 4 | Refused evidence still reached the forecast | The stream is rebuilt without the refused captures and everything made from them | `test_v3_audit.Refused` | Answered, `09cf2db` |
| 5 | Padding and missing captures counted in the adapter's divergence | Only captures that arrived count | `test_v3_audit.Divergence` | Answered, `09cf2db` |
| 6 | Learned susceptibility was not used in forecasts | Its draws take the place of the nine grid nodes in every pass and replay | `test_v3_audit.Sampled` | Answered, `09cf2db` |
| 7 | `hazard`, `ar` and `flow` could not be selected | They are settings of the course and arms of the registry | `test_v3_wear_process.Samplers`, `test_v3_model` (all arms run and learn) | Answered; whole courses with each of them are still to be run |
| 8 | The judgement of three forecasts never answered; the quantile gate averaged raw numbers | Setting `judged_by`; the gate reads decoded quantiles. Arm `u_three_gate` added on 27 December | `test_v3_audit.Usefulnesses` | Answered |
| 9 | Recorded cutting conditions were not connected | They reach context, rates, graph and population law; arms `matwi_settings`, `matwi_cut_settings` | `test_v3_audit.Conditions` | Answered |
| 10 | Splines did not start at the identity; trunk blocks lacked the norm; the prefix cache was named too weakly | Zero last layers; pre-norm blocks; names hold checksums of content and weights | `test_v3_audit.Starts`, `test_v3_encoders` | Answered, `09cf2db` |

| Missing deliverable | Now | Still open |
|---|---|---|
| One runner and configuration | `experiments/registry.py`, `configs/v3.full.yaml`, `configs/v3_arms.yaml` | The legacy pipeline and V2.1 keep their own runners; the registry names them |
| P10 | `v3/uncertainty/calibrate.py`, `v3/evaluation/locked.py` | Results need finished runs |
| P11 | `v3/decisions/` | Same |
| P12 | `experiments/registry.py lock`, `v3/evaluation/locked.py`, `deployment.py` | Same |
| Structural branch where it is eligible | `v3/dynamics/structural.py`; ten arms on MATWI's 200 µm limit | Same |
| V3 programme | 186 distinct arms, one graph of stages, `docs/V3_RUCHE_RUNBOOK.md` | Every run |
| Transfer and adaptation | `v3/evaluation/adaptation.py`, with the test that deletes the target's outcomes; `v3/training/domains.py` and `v3/evaluation/transfer.py` hold one dataset out | Every run; the rotation of three datasets waits for QIT-CEMC, which is not here |
| Handover trace | `v3/evaluation/trace.py` | A trace of a trained model |
| Requirements matrix with evidence | - | Open |
| Obligations of the reference | - | Open, listed in `V21_REQUIREMENTS_MATRIX.md` |

Limits of the evidence that no code can remove: the QIT-CEMC data are not here; the published classes follow the wear reading; no untouched tools exist for a
confirmation. The code paths for these cases are tested on made-up data, and nothing is reported as a result.

## 2. Problems found since

| ID | What happened | Why | Correction | Test |
|---|---|---|---|---|
| V3-P01 | A test script wrote a 72-byte lock file into the read-only submodule | A folder was taken from `sys.path[0]`, which is the submodule after `import data.source` | File removed, submodule clean at `07de0dc`, owner told; results folders inside the submodule are refused (`keys.Disk`) | `test_v3_device` |
| V3-P02 | On a card, code that names `torch.Generator` as a class would have failed | It was replaced by a function | It stays a class | `test_v3_device.Card` |
| V3-P03 | A pretraining that was interrupted came back on the wrong device | Its side file kept the device of the writer | Entries go to the device of the reader | `test_v3_device.Training` |
| V3-P04 | On Windows an archive could name a file outside the results folder | `Path.is_absolute` accepts "/x" there | Such names are refused | `test_v3_registry.Travel` |
| V3-P05 | A copy of a network failed after a pass | Some parts keep tensors of their last pass | Copies start without a pass (`adaptation.twin`) | `test_v3_adaptation.Levels` |
| V3-P06 | One structural forecast took 12 s | Every path was followed to the end, and the diagnostic simulated twice | A path is dropped once it has crossed, one simulation answers for both horizons: about 0.5 s in a short profile on the busy laptop | `test_v3_structural.Crossings` (same crossings as the full simulation) |
| V3-P07 | **Every arm with trained encoders, `full` included, would have stopped at its first report on real data** | The cache looked for a sentence by its address, but a sentence is copied into its report. The stand-in caches of the tests looked by content | Sentences are recognized by content | `test_v3_encoders.Released`, on the real files |
| V3-P08 | On MATWI the life scales would have kept their defaults | Forecasts of a tool were found by the first letters of their names; the tool Set02 has events T02... | They are found through the tool's own passes. The frozen reference has the same line; it is corrected in `v21/matwi` (V21 P16) | `test_v3_matwi.Endpoint` |
| V3-P09 | For MATWI's 200 µm limit the physical forecast would have learned the time to the end of the recording | The released countdown belongs to the other endpoint | It learns the middle of the interval; the released seconds are not handed out (V21 P17) | `test_v3_matwi.Endpoint` |
| V3-P10 | The encoder cache had room for 48 pieces of a recording; MATWI has 78 | Its rate is 1.6 kHz | Room for 81, and too many are refused | `test_v3_matwi.Captures` |
| V3-P11 | In an arm with the neural and the structural branch the weights would never have been trained | Only P and N were counted | Every branch that may answer is counted (`structural.answering`) | `test_v3_matwi.Endpoint`, `Training` |
| V3-P12 | "Put back to the start" in the contribution audit also put back input scales that P0 has not fitted yet, and stopped | It restored whole states | Only weights go back; scales from the fit tools stay | `test_v3_contribution.Audit` |
| V3-P13 | The trace gave "which branch may answer" as 0.0 and 1.0 | The column went through the converter for numbers | It stays a yes or no | `test_v3_deployment.Whole` |
| V3-P14 | The agreement term of handbook 8.10 together with GradNorm or the projection would have stopped a run | The term was in no group | It belongs to the prognosis group; a test asks every term for exactly one group | `test_v3_course.Balance` |
| V3-P15 | The record of a run lacked command line, package lock, uncommitted changes, library versions and input hashes (handbook 11) | Only commit and code hash were kept | `tasks.provenance` is part of every `done.json` | `test_v3_course.Provenance` |
| V3-P16 | `v3/training/loop.py` promised a test against the audited loop that did not exist | - | Written: same weights, same history, same best epoch | `test_v3_course.Interrupted` |
