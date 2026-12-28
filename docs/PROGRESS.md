# Progress of MDRUL V3

Binding text: `docs/guide/MDRUL_V3_Implementation_Handbook.md`, sha256 `4b51c834b922b0aaeeffeb9f40ae4252b70d5433a66a941c7967c932426a0684`.
Four things are kept apart here: code that exists, numbers checked by tests, support from experiments, confirmation on new data.

| | State on 2026-12-28 |
|---|---|
| Code | All stages P1 to P12, 186 arms, analyses, cluster jobs |
| Checked by tests | Laws, filters, gradients, exclusion of teachers, resumption, streaming, both datasets, the holdout of a dataset. On made-up data; the encoders also with their real weights |
| Experiments | None for V3. No V3 network has been trained on real data. The V2.1 numbers in `docs/V21_*` are preliminary |
| New data | None. No untouched tools exist, and QIT-CEMC is not here |

## Next, in this order

`RUCHE_RUNBOOK.md` explains every step. Without `--go` a step only prints its command and its largest cost.

1. Push `research/mdrul-v3`. Follow part A of the runbook (sections 1 to 7).
2. On Ruche: `bash slurm/v3_submit.sh check --go`. Go on when its log ends with `ready`.
3. `bash slurm/v3_submit.sh prefix --go`, then the three `bench` steps, then `choose`.
4. Commit the measured `configs/placement.yaml`. Until then `train` refuses to start.
5. `bash slurm/v3_submit.sh plan --wave 1 --go`: its hours are the number to approve before `train 8 24 --wave 1`.
6. When wave 1 is finished: `audit`, `score --wave 1`, `collect`.

## To resume work on the code

```bash
PY=/d/Project14/envs/p14-mdrul-cpu/Scripts/python
$PY -B -m experiments.registry validate          # the hash of the code and the number of arms
$PY scripts/run_tests.py test_v3 --jobs 3        # every V3 test
```

## Open

- `docs/REQUIREMENTS_MATRIX.md`: its 91 rows still say NOT_STARTED although most have code and tests. They have to be filled from the code, and
  `tests/test_v3_matrix.py`, which the file names, has to be written. The V2.1 matrix needs the same for transfer (I01, X3) and disagreement (D11).
- `docs/EXPERIMENT_REGISTRY.md` as a readable form of `experiments/jobs.csv`.
- MATWI: pack its force windows and photos on the laptop (`python -B -m v21.matwi.features windows squares`), then section 16 of the runbook.
- The V2.1 reference: 116 arms and its studies, `docs/V21_RUCHE.md`.
- Decisions of the owner: full or light teachers for waves 2 and 3 (after the bench), QIT-CEMC data, MATWI's licence, the paused fourth wave of the first version.
