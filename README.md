# p14-mdrul

Source-aware multimodal degradation learning for tool diagnosis and remaining-life prediction (Project 14). It is
developed beside the existing WP09 pipeline, which is included unchanged as a read-only submodule.

- Plan, decisions and open questions: [PLAN.md](PLAN.md)
- Working rules: [CLAUDE.md](CLAUDE.md)
- Design source: [docs/guide/](docs/guide/)
- Step reports: [docs/progress/](docs/progress/)
- What has already been looked at: [docs/EXPOSURE.md](docs/EXPOSURE.md)

No MDRUL model has been trained yet.

## Set up

```bash
git clone <repository-url> p14-mdrul && cd p14-mdrul
git -c core.autocrlf=true submodule update --init
git -C vendor/hmm_model config core.autocrlf true
git -C vendor/hmm_model config remote.origin.pushurl DISABLED-read-only-submodule
uv venv --python 3.11 <env-folder>
uv pip sync --python <env-folder> requirements.lock
cp paths.example.yaml paths.local.yaml      # then edit
python -B scripts/build_manifest.py --check
python -B scripts/run_tests.py --jobs 3       # same tests as `unittest discover -s tests`, in parallel processes
```

## Run

| Task | Command |
|---|---|
| Step 2: compare with the original on real data | `python -B scripts/run_parity.py prepare`, then `inputs`, `fits`, `scores`, `compare` |
| Features of the main cohort | `python -B -m data.features force`, then `image`, `text`, `check` |
| One role of one arm | `python -B -m training.refit wp09_A1 0 inner0` |
| Many fits | `python -B -m training.jobs plan --wave 1 --elements 10 --name wave1`, then `run`, `status` |
| The same plans on this computer, only while cores are free | `python -B scripts/run_local.py wave1 --workers 3` |
| Inner comparison | `python -B -m evaluation.report screen --arms wp09_A1 m1_zero m1_physical` |
| Final comparison | `evaluation.report freeze`, commit, `evaluation.report final` |
| Damage curves from a saved fit | `python -B -m evaluation.stress run ARM`, then `table ARM` |

Arms are in [configs/experiments.yaml](configs/experiments.yaml), the shared protocol in [configs/training.yaml](configs/training.yaml).
Cluster: [RUCHE_RUNBOOK.md](RUCHE_RUNBOOK.md) for V3, [docs/RUCHE.md](docs/RUCHE.md) for the first version. Problems and their solutions: [docs/PROBLEMS.md](docs/PROBLEMS.md).

### Repeat the data audit

```bash
for job in matwi images nonastreda pictures; do python -B scripts/audit_raw.py $job; done   # about 10 minutes
python -B scripts/audit_raw.py cutting && python -B scripts/audit_text.py features && python -B scripts/audit_photos.py cache
python -B scripts/audit_text.py checks && python -B scripts/audit_photos.py && python -B scripts/audit_counts.py
```

### Line endings

The checksums of the WP01 release at the pinned commit are those of CRLF files, while git stores LF. The submodule must
therefore be checked out with `core.autocrlf=true`, also on Linux. With LF, 0 of 22 release files verify; with CRLF, all
22 do. Python and shell files keep LF either way. The Linux checkout has not been tried yet.

The environment is for CPU development only. Never install it into the cluster's `p14` environment.
