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
python -B -m unittest discover -s tests
```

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
