# Step 2: parity with the original (open)

**State: not finished.** The wrapper and the comparison are written and pass on synthetic tools. The comparison on real data
is half done: the features were extracted with the original commands (3.5 minutes, freeze `cc11cf7ecc2c`), and all 4,400
packed inputs of 5 folds and 88 views are byte-identical on both sides. The 20 fits wait for free processors. No later step
may produce a real result before they agree. The same comparison can run on Ruche (`docs/RUCHE.md`, job 2).

| Requirement (guide 11.3 step 2, `PLAN.md` step 2) | State | Where |
|---|---|---|
| Unmodified A0 and A1 through the wrapper | Written | `evaluation/baseline.py`, `training/wp09_fit.py` |
| Same event IDs, masks, posterior, expert parameters, forecasts, metrics | Inputs identical (4,400 batches, 313 forecasts); **fits open** | `scripts/run_parity.py` |
| Report-label isolation, reproducibility | Pass on synthetic tools | `tests/test_baseline.py` |
| MDRUL trainer with every option off equals WP09 (A0, A1, A1r, A2) | Identical weights, curves and forecasts on synthetic tools | `tests/test_training.py` |
| First executable milestone: A1 on one real inner role with its table | **Open** | follows the fits |

**Next, once cores are free:** `fits` for fold 0 (20 fits, waiting now), `scores`, `compare`, then
the features of the main cohort and their check against the original caches.
