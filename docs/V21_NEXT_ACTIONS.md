# V2.1 next actions

Everything below runs from the repository root. All runs continue where they stopped; the laptop may be switched off.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPYCACHEPREFIX=D:/Project14/mdrul-cache/pycache
PY=/d/Project14/envs/p14-mdrul-cpu/Scripts/python
$PY -m v21.training.runs status
$PY -m v21.training.runs work full --folds 0                       # V21-F0
$PY -m v21.training.runs work --wave 1                             # reference and factorial corners
$PY -m v21.training.runs work --wave 2                             # all 16 cells
$PY -m v21.controls.runs                                           # V21-K1
touch D:/Project14/mdrul-cache/runs-v21/stop                       # stops all of them after the current job
```

1. Read the pilot's training records, write the trace of handbook 17, then start wave 1.
2. Evaluation still to build: stack, scale calibration, conformal, revision events, N1 to N7, maintenance and inspection.
3. MATWI pipeline; adaptation levels L0 to L4.

Waiting for the owner: Ruche hours for waves 2 to 4, QIT-CEMC data, LoRA on encoder attention, encoder swaps, use of MATWI
under its licence, and whether the paused old wave 4 should ever run.
