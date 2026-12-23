# Step 2: parity with the original (open)

**State: not finished.** The wrapper and the comparison are written and pass on synthetic tools. The comparison on real data
has not run, because extraction has waited for free processors since 2026-12-23 02:38. No later step may produce a real
result before it passes.

| Requirement (guide 11.3 step 2, `PLAN.md` step 2) | State | Where |
|---|---|---|
| Unmodified A0 and A1 through the wrapper | Written | `evaluation/baseline.py`, `training/wp09_fit.py` |
| Same event IDs, masks, posterior, expert parameters, forecasts, metrics | Comparison written, **real run open** | `scripts/run_parity.py` |
| Report-label isolation, reproducibility | Pass on synthetic tools | `tests/test_baseline.py` |
| MDRUL trainer with every option off equals WP09 (A0, A1, A1r, A2) | Identical weights, curves and forecasts on synthetic tools | `tests/test_training.py` |
| First executable milestone: A1 on one real inner role with its table | **Open** | needs the features |

**Next, once cores are free:** `prepare` (waiting now), `inputs`, `fits` for fold 0 (20 fits), `scores`, `compare`, then
the features of the main cohort and their check against the original caches.
