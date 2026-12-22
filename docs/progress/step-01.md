# Step 1: data audit

**Result:** the release is intact and the guide's counts hold: 31 of 33 comparisons match. The audit also found one
problem that changes the plan: **Nonastreda workpiece images reveal the life stage**, and the HMM-model text uses them.

Run `step01-audit-b4a37f0a`; its commit and configuration hash are in `docs/audit/step-01-counts.json`. The table for
every tool and set is `docs/audit/step-01-groups.md`.

## 1. Workpiece images leak the life stage

| Check | Result |
|---|---|
| Image types | Three, in the same order in all 10 tools; no run mixes two types |
| Similarity between different tools, same type | 0.74 (type 2) and 0.61 (type 3); chip photos 0.01 |
| Third type starts at | 0.85-1.13 of the 110 µm time |
| Class labels | Type 1: 179 of 192 "sharp". Type 2: 129 of 168 "used". Type 3: 133 of 152 "dulled" |
| Error on the unseen tool, no sensor | Pass count 650 s; pass count and image type **449 s** |
| For comparison | Elapsed life 701 s; A1rwWF, the published HMM-model arm, 503 s |

The publisher does not say how these images were made, so I cannot tell whether the cause is the data set's construction
or a real effect. Either way, a model could learn the image type instead of wear.

**Consequence.** The workpiece sentence appears in 369 of 378 HMM-model reports. Part of its reported text gain
(674 to 526 s, inner) probably comes from it. MDRUL uses the same text without that sentence (D-006). Chip photos show no
such pattern and stay.

## 2. Differences from the guide

| Guide | Found | Reason |
|---|---|---|
| §3: photo delay p90 48.98 s | 46.16 s | Different percentile definition; the (n+1) one gives 48.98. The value sits on a jump from 36 to 49 s |
| §2.3: Fx problems in Sets 12 and 16 | Also Sets 14 and 17 (120 of 158 and 54 of 75 passes) | The earlier study left out Set14 (test set) and Set17 |

The guide is right but incomplete on these points:

| Topic | What the data show |
|---|---|
| Valid fractions (0.98, 1.00, 0.75, 0.90, 0.59) | Only for 12 development sets. Over all 17: 0.99, 1.00, 0.73, 0.93, 0.71 |
| MATWI force window | The last 8.192 s is mostly after the cut: under half of it is cutting in 97% of passes, under a tenth in 31% |
| MATWI clock | Counts recorded time. About 67% of it is cutting |
| MATWI photo pairing | The release attaches 190 of 1,663 photos to the pass after the one the publisher pairs them with; 101 have no publisher pair |
| Nonastreda Fz | Fails the validity rule in 111 of 512 windows, nearly always because it barely exceeds the sensor resolution. Not mentioned in the guide |
| Nonastreda clock | 16 of T4's 56 passes and 4 of T2's 60 have estimated durations; every tool has 10-17 durations taken from copied recordings |

The 239,559.52 s delay is a weekend: Set01's pass ended Friday 9 September 2022 at 14:15 and the photo was taken Monday at
08:48. It is not an inspection delay.

**Set17** has two inserts and usually two photos per pass, with no insert ID. Its wear readings fall 73 times in time
order, and 7 times when split into alternating photos. It stays one group and gives no single wear curve.

## 3. Cohorts

| | Tools | Pass ends | Inspections | Valid queries | Without force | Endpoint |
|---|---:|---:|---:|---:|---:|---|
| Nonastreda, release | 10 | 313 | 303 | 303 | 79 (76 valid) | First "dulled" photo; parity check only |
| Nonastreda, 110 µm (primary) | 10 | 512 | 512 | 357 | 134 (88 valid) | 110 µm flank wear, exact for all 10 |
| MATWI, release | 17 | 1,700 | 1,663 | 1,683 | 0 | End of recording, exact for all 17 |

**Raw files:** all 3,069 Nonastreda files, 1,700 MATWI recordings and 1,680 MATWI photos match their checksums. Force
hashes, clocks and trimmed durations reproduce. No recording or photo is shared between tools or datasets.

## 4. Synthetic text (without the workpiece sentence)

378 reports checked in both styles: none changes when later events are removed, none contains a forbidden word or tool ID,
and all 1,774 changes caused by altering a chip photo occur in reports that list that photo as a source.

## 5. Tests

23 tests pass: manifest 4, split integrity 6, verified reads 6, source graph and text 7. Planted failures (a shared tool,
an alias, a copied recording, an outcome among the inputs, changed bytes) are all caught.

## 6. Check against PLAN.md and the guide

| Requirement | State |
|---|---|
| Guide §11.3.1: recompute every §2 count | Done, both cohorts |
| Guide §11.3.1: table of coverage, delays, missing axes, labels, endpoint kind | `docs/audit/step-01-groups.md` |
| Guide §11.3.1: no duplicate hash crosses groups | Confirmed, also between datasets |
| Guide §2.3: recheck channel validity on raw data, investigate Set17 | Done |
| Guide §3: audit the extreme delay | Done |
| Guide §4.3: look for overlays that expose the truth | No overlay in 12 sampled photos; this check led to the workpiece finding. Only the 12 were viewed for overlays |
| Guide §15.1: split integrity, with aliases and insert IDs | Done |
| PLAN step 1: source graph, text audit, licences | Done, except the MATWI licence |
| PLAN section 1: validated answers | Done; Q7 is an assumption that no data can settle |

## 7. Open issues

1. **Your confirmation:** text without the workpiece sentence (D-006).
2. **MATWI licence:** its page requires a login.
3. **Mantis-8M weights** are not on this laptop. Needed before new force features, not for step 2's design.
4. **Step 2 parity needs the original feature caches or their re-extraction.** The run plan comes before any compute.
5. `hcdg-fp` also reads the workpiece images. I did not change that project.
