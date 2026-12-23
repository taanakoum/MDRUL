# Release checklist (guide 17)

State on 2026-12-23. A box is ticked only when the evidence exists.

- [x] Pin code, data, encoder and scoring hashes; record examined tools. `manifest.json`, `docs/EXPOSURE.md`
- [x] Document clocks, source graph, label availability, endpoint semantics, censoring and excluded rows. `docs/progress/step-01.md`, `configs/datasets.yaml`
- [ ] Reproduce the baseline semantics and validate replay, time scaling and controls. *Synthetic tools only; the real comparison waits*
- [x] Run analytic fixtures and causal future-mutation tests before expensive compute. `tests/`
- [ ] Freeze comparison matrix, arm names, losses, thresholds, stopping criteria and compute budget. *Ladder and screens are registered; the budget needs the timed role*
- [ ] Save fit, monitor, support, validation and query IDs; refit all stages. *Implemented, no real run*
- [ ] Log failed runs, epochs, parameters, timing, cache sizes and diagnostics. *Implemented, no real run*
- [ ] Produce predictions before attaching test outcomes; verify scores independently. *Sealing and a second, separate computation (`evaluation/recompute.py`) implemented; no real scores*
- [ ] Publish per-tool, natural and outage results with denominators and uncertainty
- [ ] Report unsuccessful and successful adaptations; separate target-exposed analyses
- [ ] Verify checkpoint replay, licences, clean checkout and reproduction instructions. *Replay tested; MATWI licence and Linux checkout open*
- [ ] State which hypotheses the evidence supports. *None yet: no model has been trained on real data*
