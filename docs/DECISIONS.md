# Decisions (append-only)

## D-001, 2026-12-22: repository layout

The repository root is the existing `MDRUL` folder; the project and future remote are named `p14-mdrul`. HMM-model is a
submodule at `07de0dc` with pushing disabled. The guide moved from the root to `docs/guide/`. The Python environment is
kept on `D:` so that OneDrive does not synchronise it.

## D-002, 2026-12-22: owner's instructions given after the original task

- Train on 9 tools and test on the unseen tenth.
- Reuse the HMM repository's synthetic text strategy.
- Learn from the mistakes recorded there.
- Use the same labels as the HMM repository unless a better strategy is found.

These replace the guide's 5-fold split and first-"dulled" endpoint for Nonastreda. How they are applied is in `PLAN.md`,
sections 2, 3, 5 and 6, and awaits approval.

## D-003, 2026-12-22: labels kept (proposed)

`nonastreda-wear-v1` at 110 µm stays the primary endpoint. An edge-aware power law moves the endpoint by 5.7 s on average
(17 s at most) and lowers its subsampling spread from 42 to 37 s, which does not justify losing comparability.
Reproduce with `scripts/check_labels.py`.

## D-004, 2026-12-22: files taken from a later commit (proposed)

Labels, folds, synthetic text and the existing filter do not exist at the pin. They are read from HMM-model commit
`d82e40c` with `git show` and checked by SHA-256 in `manifest.json`. The submodule stays at the pin.
