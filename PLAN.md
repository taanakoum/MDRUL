# MDRUL build plan

**Status (2026-12-24):** steps 1 and 2 are done: the wrapper reproduces WP09 exactly on real data (`docs/progress/step-02.md`).
Code and tests for steps 3 to 11 and for wear adaptation (step 12) are written. Waves 1 to 3 and `m11_compact` (steps 5 to 8, 920 fits)
are read: no MDRUL module has shown value yet, and ridge on elapsed use and force descriptors leads every neural arm (D-020, D-025 to
D-027). The robustness arms had a scaling fault; their repeat and the rest of wave 4 wait for the owner (D-028).

**Question:** does source-aware use of new evidence and earlier inspections improve remaining-life and wear prediction on
a tool the model has never seen, beyond simple exposure and descriptor controls?

## 1. Decisions

The owner asked for the best data-supported answer to each question, checked before it is adopted. Each check can be
rerun with the script named in the last column. HMM-model evidence is from its latest commit, `d82e40c` (2026-12-20).

| # | Question | Answer | Evidence | Check |
|---|---|---|---|---|
| Q1 | Primary labels | Time to 110 µm flank wear (`nonastreda-wear-v1`) | No alternative was steadier by a useful amount (section 2). The first "dulled" photo comes at 65-121 µm | `check_labels.py`, `audit_counts.py` |
| Q2 | Inner rotations | 4 to screen, all 9 for finalists | Large effects rank the same with 4. A 5% gain can look like a loss in up to 26% of 4-tool screens. The fitted filter gain ranges over 0.05-1.00 with 4 tools, 0.25-0.50 with 9 | `check_questions.py rotations` |
| Q3 | Synthetic text | `maintenance-log-v1` **without its workpiece sentence** | Workpiece images mark the life stage (section 5). The rest passes: 0 of 378 texts depend on later data, and all 1,774 text changes trace to a listed source | `audit_text.py`, `audit_photos.py` |
| Q4 | 180-wide descriptor input | Keep the width; add relative values only for the 12 joint descriptors | The extra subtraction repeats existing values exactly (difference 0) or shifts them by a constant per tool (1e-15) | `audit_text.py checks` |
| Q5 | Two extra arms | Wear increments: yes, same block, four passes apart. Photo numbers: **chips only** | Increments fall in 0.2% of cases, against 37.8% for consecutive passes. Chips: 694 to 635 s in a simple ridge, better on 5 of 10 tools, so a weak prior | `check_questions.py increments`, `photos` |
| Q6 | MATWI | Second, on its 5 released folds, reported as "recording end". Set17 stays one group. Channel masks are required, and one arm moves the force window to the end of cutting | Final wear is 45-450 µm. In 97% of passes less than half of the last 8 s is cutting | `audit_counts.py`, `audit_raw.py` |
| Q7 | Cost ratios | 2, 5, 10, 20, shown as a sensitivity range | **Assumption.** No cost data exist in either dataset or repository, so data cannot settle it | none |
| Q8 | GitHub repository | The owner creates it and pushes later; commits stay local | Owner's instruction | none |
| Q9 | VLT-HMM runs | None found | Every remote branch at `d82e40c` and `3810248` holds only its specification, paper and commands | search logged in `docs/DECISIONS.md` D-009 |

## 2. Labels

**Kept:** the HMM-model labels, unchanged. Remaining life is the cutting time until a power law fitted to the tool's wear
readings reaches 110 µm. Inputs run past the old "dulled" photo (1,024 events, 512 passes).

I looked for a better labelling and did not find one that justifies a change:

| Alternative | Finding | Decision |
|---|---|---|
| First "dulled" photo (the guide) | Declared at 65 and 76 µm on T8 and T6, against 109-121 µm on the other eight | Parity check only |
| Isotonic curve | Less bias at the crossing, but its endpoint moves 2.6 times more when readings are dropped | Sensitivity check |
| Power law with an offset per block B1-B4 | Endpoint moves 5.7 s on average, 17 s at most; spread falls from 42 to 37 s | Not worth breaking comparability |
| First block to reach 110 µm | A different question: blocks of one tool cross up to 1,900 s apart (T3) | Reported separately, if wanted |

**One finding is useful.** Detrended wear correlates with the reading four passes earlier (0.59) but not with the three in
between (-0.12 on average). B1-B4 therefore behave like four fixed places on the tool, probably its cutting edges. Part of
what looked like reading noise is a stable difference between places. Wear targets and wear increments will compare the
same block, four passes apart.

Label uncertainty is 26-57 s per tool, against about 97 s per pass. Differences below that size are not meaningful.

## 3. Split: train on 9, test on 1

- **Outer:** the 10 registered leave-one-tool-out folds (`nonastreda-loto-v1`). Each tool is tested once, by a model that
  never saw it.
- **Inner, screening:** the 4 registered rotations. Each has 7 fit tools, 1 monitor for early stopping and 1 validation tool.
  This pairs each arm with the published A1rwWF inner results.
- **Inner, finalists:** all 9 rotations, so each training tool is validated once. Calibration and the blend weight then
  rest on 9 tools instead of 4. The cost is 100 fits per arm instead of 50.
- **Refit:** all 9 tools, for the median inner best epoch, with no monitor. One forecast of the tenth tool.
- **Comparators:** WP09 A0 and A1 run under the same folds, labels and queries as MDRUL.

The step 2 parity check keeps the pinned 5-fold split and labels, because it must match the original.

**Limit:** outer scores of all 10 tools have already been read four times (`docs/EXPOSURE.md`). Results on Nonastreda are
exploratory whatever the split. Only new tools can confirm them.

## 4. Build steps

Order as in guide §11.3. Every step ends with all tests run, `docs/progress/step-XX.md`, and a stop for your go-ahead.

| Step | Builds | Main files | Tests (§15.1) | Must pass before the next step |
|---|---|---|---|---|
| 0 | Layout, pinned submodule, manifest, rules, ledgers, environment | `manifest.json`, `scripts/` | Manifest, folds | Your approval of this plan |
| 1 | Audit of every §2 count, for the release and for the extended inputs; source graph; text audit | `data/release.py`, `data/provenance.py`, `configs/datasets.yaml` | Split integrity | Every mismatch with the guide listed |
| 2 | Unmodified A0 and A1 through a wrapper | `data/events.py`, `training/wp09_fit.py`, `evaluation/baseline.py` | Reproducibility, report-label isolation | Match within the source tolerance (1e-9 relative for scores) |
| 3 | Three synthetic tools; batch, event-by-event and resumed streaming | `models/memory.py`, `tests/fixtures/` | Streaming, empty event, padding, duplicate source, unknown quality, reference, future mutation | All modes agree near 1e-8 |
| 4 | Exact, right-censored and interval outcomes, end to end | `data/endpoints.py`, `data/censoring.py`, `objectives/survival.py` | CTMC, four stages, mixture, censoring, interval | Exact-only mode equals the source objective |
| 5 | Minimal model, then one at a time: descriptor bypass, wear target, wear increments, photo statistics, baseline blend | `models/{adapters,physical,observation,wear,prognostics}.py` | Gradient path, calibration scope | M1-M3 screens against parent and controls |
| 6 | Memory taken before each delivery, latest-image concatenation, then attention over history | `models/{memory,fusion}.py` | Attention mask, one source | Interaction actually happens; count reported before training |
| 7 | Physical outage versus feed loss, corruption, 16 and 88 views | `models/reliability.py`, `objectives/robustness.py` | Dependency outage | M5 screen |
| 8 | Shared/private split, then S1, S2, S3 in separate runs | `models/decomposition.py`, `objectives/{masked_features,vicreg,contrastive,temporal}.py` | Masked reconstruction | Your approval for each stage; inference identical without decoders |
| 9 | PCA-16 against supervised 16D and 32D; HMM refitted each time | `models/observation.py` | Absorbing tail | State occupancy checked before experts |
| 10 | Label mapping, S7a and S7b, expert and revision diagnostics, calibration | `models/state_mapping.py`, `objectives/trajectory.py`, `evaluation/{calibration,stability}.py` | State labels, revision, filter, S7b gradients | M11-M13 screens |
| 11 | Freeze candidates and thresholds, refit, sealed forecasts, then scores | `training/refit.py` | All | Independent recomputation agrees |
| 12 | External test, then adaptation, then reports | `evaluation/{transfer,decisions,robustness}.py` | All | Guide §17 checklist |

The §15.1 tests are all in place before any expensive compute, even where the table lists them with a later step.

**Screens** (§12.3) are locked before final comparisons: 3% lower equal-tool MAE for accuracy, 5% less outage
degradation for robustness. Flags: natural error more than 2% worse, near-end positive error more than 5% worse. With 10
tools, differences below roughly 5% are likely to be inconclusive, so confidence intervals are always shown.

**Step 12 conflict.** The external test in §13.1 needs QIT-CEMC, which is deferred. Without your approval for it, step 12
can only cover Nonastreda to MATWI wear transfer, or stays open.

## 5. Synthetic text

**Default:** `maintenance-log-v1` from HMM-model (`numbers` style), embedded with the pinned Qwen3 model, **without the
workpiece sentence**. The generator is unchanged; it simply receives no workpiece values.

**Why that sentence is removed.** In all ten tools the workpiece images come in the same three types, in the same order,
and change only between runs. Images of one type share a common picture across different tools (correlation 0.74 and 0.61
for types 2 and 3; chips 0.01). The third type starts at 0.85-1.13 of the 110 µm time. Adding the image type
to a pass-count predictor, with no sensor, lowers the error on the unseen tool from 650 to 449 s. Elapsed life gives 701 s
and A1rwWF 503 s. The publisher does not explain this. Until it is explained, these images are treated as leakage.

| Clause | Source | Consequence |
|---|---|---|
| Force level sentence | This pass's force recording | Not new evidence next to force; removed when force is lost |
| Pass count and cutting time | Clock | Exposure only; survives sensor loss |
| Chip changes | Previous pass's chip photo and the first four operations' chip photos | The only independent evidence in the text; dated at that pass |
| Workpiece changes | Workpiece images | **Removed.** Kept only in a labelled comparison, to measure how much of the HMM-model text gain it explains |

**Controls:** original force-only report, no force clause, graded words, shuffled across tools, empty text, and the second
generator (`reference/maintenance_logs.py`).

**Stop signal:** if clock-only text clearly beats elapsed life, that suggests leakage and work stops for an audit. Results
are labelled as simulated text derived from sensors and photos, not as real operator notes.

## 6. Lessons from the HMM repository

| # | What went wrong there | What MDRUL does |
|---|---|---|
| L1 | Forecasts treat every tool as average: error against true life correlates at -0.97 (A1rw, outer) | Wear-increment arm; the slope of bias against life is reported for every arm |
| L2 | Wear readout errs by 18-26 µm on training tools; about 10 µm of noise already removes the benefit | Same-block increments and accumulation over passes |
| L3 | Cross-modal attention never fired (0 of 521 events) | Eligible events are counted before training; no count, no training |
| L4 | Photos arrive after the pass forecast, so they were never fresh when needed | Memory of earlier deliveries (step 6) |
| L5 | First-passage forecast was 2-3 times worse than the mixture | Secondary output only |
| L6 | Extra weight on late life made early life worse | Conservative quantile for decisions, not a biased mean |
| L7 | The learned filter did not beat the simple post-hoc filter | Every arm is scored raw and with `filter_existing_m3` |
| L8 | Six changes were introduced in one arm (A1rwW) | One change per arm |
| L9 | Comparator refits were cancelled, so no paired outer comparison exists | Controls and candidate are refitted together |
| L10 | Photo statistics helped as numbers (763 to 554 s), but that test included the leaking workpiece images | Chip-only numeric arm beside the text arm |
| L11 | Removing outage training made robustness worse with no clear natural gain | Outage curriculum stays on |
| L12 | Test-tool errors appeared in refit logs | Refit logs never print them; forecasts are sealed first |
| L13 | NaN gradients from padded batches | Padding test covers gradients |
| L14 | Release checksums failed on Linux because of line endings | Documented checkout setting and a check in `build_manifest.py` |
| L15 | Causality check flagged tiny differences, never explained | Check runs in float64 |
| L16 | A Mantis-8M checksum test failed on Ruche since the first run. The cause was the test, not the file (HMM-model IT-007) | Weights verified against the pin before extraction |
| L17 | Workpiece images entered the model through the text without a check of what they show | Every new source is viewed and tested for stage markers before use (`audit_photos.py`) |
| L18 | On MATWI the encoders read the last 8.192 s, mostly after the cut | Window-at-end-of-cutting arm; per-channel masks |
| L19 | Newest lab results (`d82e40c`, `hdp_lab`): MLP wear heads overfit (81 µm error for force, 50 for photos) where ridge gave 42 and 34; tool identity stayed 80-88% decodable after contrastive training; its wear-increment correlation stayed near zero | Small heads with a ridge control; identity probe and increment correlation reported for S2 |

**Reference point:** A1rwWF reached 526 s inner and 503 s outer, against 748 and 701 s for elapsed life. Its text contains
the workpiece sentence, so these figures are probably optimistic; the comparators are rerun without it. It lost to elapsed
life on T2, T4 and T9, and a constant-gain filter closes most of its gain over A1rw. A label-free gamma-process model in
the same repository did not beat elapsed life. A negative MDRUL result is therefore possible and would be reported.

## 7. Where the guide and the code disagree

| # | Guide | What the code does | Proposed handling |
|---|---|---|---|
| C1 | 60 absolute descriptors, then relative ones (§4.4) | The 60 are 24 absolute, 24 already relative to early life, and 12 joint (`wp02/features.py`) | Q4 |
| C2 | Existing M3 filter to be located (§9.2) | Absent at the pin. At `d82e40c` it is a post-hoc filter in `rca_analysis/a1rw_posthoc.py`, gain 0.05-0.2 fitted on inner forecasts | Use that version |
| C3 | M3 and the countdown filter are two treatments (§9.2) | Same recursion. Only the way the gain is fitted differs | One filter, two fitting rules |
| C4 | WP09 has 0 fits and no outer scores (§1) | True at the pin only; four outer reads since | Exposure ledger |
| C5 | F1 needs two independent sources (§1) | Confirmed | Step 6 |
| C6 | Encoding path uses `torch.no_grad()` (§1) | Confirmed in `wp06/model.py`; fusion is also frozen after its phase | Separate gradient path for S7b |
| C7 | `load_outer` accepts exact endpoints only (§1) | Confirmed. The HMM tail already supports censoring; the expert loss does not | New code in step 4 |
| C8 | Report failure if no calibration scale reaches 90% (§9.4) | WP09 uses 3.0 and sets a flag | Unchanged for controls; explicit failure for MDRUL |
| C9 | HMM learning rate 1e-4 in joint training (§10.1) | WP09 uses 1e-3 in both phases | Guide value for MDRUL, original for controls |
| C10 | Five fit tools, three updates per epoch (§10.1) | Seven fit tools with the new split, so four updates | Follows from the split |
| C11 | Scorer used unchanged | It reads its settings from, and writes into, the submodule folder | Wrapper redirects paths in memory; the files stay untouched |
| C12 | 1,024 events and new folds are not in the guide | The pinned loader does not know them | Wrapper supplies them, checked against `manifest.json` |

Added by the step 1 audit (`docs/progress/step-01.md`):

| # | Guide | What the data show | Handling |
|---|---|---|---|
| C13 | Photo delay p90 is 48.98 s (§3) | 46.16 s with the usual definition; 48.98 s with the (n+1) definition | Both stated |
| C14 | Fx problems in Sets 12 and 16 (§2.3) | Also Set14 (120 of 158 passes) and Set17 (54 of 75) | Masks for all 17 sets |
| C15 | Valid fractions 0.98, 1.00, 0.75, 0.90, 0.59 (§2.3) | Correct for 12 development sets; 0.99, 1.00, 0.73, 0.93, 0.71 over all 17 | Population always named |
| C16 | MATWI exposure is cutting seconds (§3) | It is recording time; about 67% of it is cutting | Named "recorded time" |
| C17 | Chip and workpiece images are possible extra views (§2.2) | Workpiece images mark the life stage | Excluded |

## 8. Guide sections mapped to steps

| Guide | Step | Files | Gate |
|---|---|---|---|
| §1 baseline | 0, 2 | `manifest.json`, `evaluation/baseline.py` | Parity |
| §2 data and endpoints | 1, 4 | `data/{release,endpoints,censoring}.py` | Audit report |
| §3 replay and leakage | 1, 3 | `data/{events,provenance}.py` | Fixture |
| §4 architecture | 5, 8 | `models/{adapters,physical,decomposition}.py` | M1, M6 |
| §5 pretraining | 8 | `objectives/` | M7-M9, your approval |
| §6 fusion and robustness | 6, 7 | `models/{memory,fusion,reliability}.py` | M4, M5 |
| §7 state model | 9, 10 | `models/{observation,state_mapping,wear}.py` | M10, M11 |
| §8 prognosis | 4, 5, 10 | `models/prognostics.py`, `objectives/survival.py` | M3, M11 |
| §9 stability, uncertainty | 10 | `evaluation/{stability,calibration}.py` | M12, M13 |
| §10 training | 2, 5-11 | `training/` | Protocol tests |
| §11 runbook | all | `slurm/`, `configs/` | Submission approval |
| §12 experiments | 5-11 | `configs/experiments.yaml` | §12.3 screens |
| §13 transfer | 12 | `evaluation/transfer.py` | External test first |
| §14 decisions | 12 | `evaluation/decisions.py` | Q7 |
| §15 tests | 1-10 | `tests/` | All before compute |
| §16 literature | 12 | `docs/` | Claims checked |
| §17 checklist | 12 | `docs/release/` | Every item ticked or explained |

## 9. Data and compute

| Item | State |
|---|---|
| Nonastreda raw | `D:/Project14/data/raw/nonastreda`, with chip and workpiece photos. All 3,069 files match the publisher checksums |
| MATWI raw | `D:/Project14/data/extracted/matwi`, Set1-Set17. All 1,700 recordings and 1,680 photos match the release |
| QIT-CEMC | Not found; deferred |
| DINOv2-S, Qwen3-Embedding | Pinned revisions present in the local cache; every file matches its checksum |
| Mantis-8M | Downloaded on 2026-12-23 at the pinned revision; both files match their checksums |
| Data on Ruche | Runbook path is `$WORKDIR/p14_data`. I cannot see the cluster, so please confirm it is still there |
| Local environment | Python 3.11, torch 2.14.1 for CPU, hashed lock file, outside OneDrive |
| Licences | Nonastreda: CC BY 4.0. Mantis-8M, DINOv2-S, Qwen3-Embedding: Apache-2.0. MATWI: not confirmed, its page needs a login. HMM-model has no licence file: fine as your own private submodule, to settle before publishing |

**Fits per arm on Nonastreda:** 50 for screening, 100 for a finalist, per seed. GPU-hours are not estimated yet: one
complete role is benchmarked first, and you see that figure and the script before any submission.
