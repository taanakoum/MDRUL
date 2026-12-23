# Step 2: parity with the original

**Result: the wrapper reproduces WP09 exactly.** On real data, inputs, weights, state posteriors, expert parameters, forecasts
and scores are equal to the last bit. Scope of the fits: outer fold 0, seed 0, arms A0 and A1, CPU. Inputs: all 5 folds.

| Requirement (guide 11.3 step 2, `PLAN.md` step 2) | Result | Evidence |
|---|---|---|
| Unmodified A0 and A1 through the wrapper | 10 fits, each with a twin made by the original code | `docs/EXPERIMENTS.md` |
| Same event IDs, masks, clocks and values | 4,400 packed batches (5 folds, 88 views), 313 forecasts, 0 differences | `docs/audit/step-02-parity.json` |
| Same posterior, experts, forecasts | 10 of 10 pairs have equal weight hashes, 0 differences | same |
| Same metrics | Inner scores, outer scores and recomputation: 0 differences; recomputation against scorer 2e-16 | same |
| The comparison can fail | A relative change of 1e-7 in one stored number is found | checked by hand, `differences` in `tests/test_baseline.py` |
| Report-label isolation, reproducibility | Pass | `tests/test_baseline.py` |
| MDRUL trainer with every option off equals WP09 | Identical on synthetic tools (A0, A1, A1r, A2) | `tests/test_training.py` |

Freeze `cc11cf7ecc2c`, WP09 `07de0dc`, wrapper commit `5ab645a`. One fit took 54 to 210 s on two threads.

## First executable milestone (guide 11.3)

`scripts/milestone.py` writes one row per forecast of A1, role inner0 (`step02-nonastreda-fold0-A1-seed0-inner0-76057fbb`):
event ID, fresh sources, ages, interaction, state weights, expert means, controls and truth
(`docs/audit/step-02-milestone.csv`, 87 forecasts, 85 eligible). The script checks that weights times expert means give the
stored forecast. Mean absolute error of this one role, in seconds:

| Validation tool | A1 | Constant | Elapsed life |
|---|---|---|---|
| T2 | 1,356 | 999 | 529 |
| T7 | 948 | 1,146 | 816 |

A1 loses to elapsed life on both tools. This is one role of one seed, not a result about the model.

**Still open in the milestone:** the same role with only the protected descriptor path added (`m1_physical` against its parent and
`m1_zero`). It needs the main cohort's features.

## What was learned

- **F1's interaction never fires** on the WP09 cohort: 0 times in 88 views and in 627,900 simulated training packets. A0 and A1
  differ only in their random start.
- **Their inner errors still differ by 14% on this fold** (847 and 968 s over four roles). Over all folds of HMM-model's run
  IT-000 the gap is about 1%. The gates of 3% and 5% stay, and every screen now shows the noise between seeds (D-019).

## Checks at the end of the step

- Full test suite: 42 of 42 classes, 129 tests, passed (2026-12-23).
- Submodule clean at `07de0dc`; nothing written inside it.
- Test tools: WP09's scorer computed outer scores of T3 and T5 on both sides. They were compared, not read (`docs/EXPOSURE.md`).

## Limits

- Fits were compared for one outer fold and one seed. The other folds share the code, and all their inputs were compared.
- Parity on Linux is untested; `docs/RUCHE.md` job 1 runs the tests there first.
