# Running MDRUL on Ruche

**Nothing here has been run on the cluster yet.** Every `--go` needs the owner's approval first. Without `--go` a script only
prints its command and the most it can cost. MDRUL uses the existing `p14` environment and never installs into it.

## 1. On the laptop, once

1. Create the private repository, push it, and make sure HMM-model stays reachable from Ruche (it is a submodule).
2. Build and send the data, 1,026 files, 1.1 GB (built 2026-12-23, sha256 in the file beside it). It includes the chip photos, which the earlier upload lacks:

```powershell
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B scripts\pack_for_ruche.py
scp D:\Project14\transfer\mdrul-data.tar.gz* "${Ruche}:/workdir/$RucheLogin/"
```

## 2. On the login node, once (no computing here)

```bash
cd "$WORKDIR" && sha256sum -c mdrul-data.tar.gz.sha256 && mkdir -p mdrul_data && tar -xzf mdrul-data.tar.gz -C mdrul_data
git clone <repository-url> p14-mdrul && cd p14-mdrul
git -c core.autocrlf=true submodule update --init
git -C vendor/hmm_model config core.autocrlf true
git -C vendor/hmm_model config remote.origin.pushurl DISABLED-read-only-submodule
printf 'raw_root: %s/mdrul_data\nhf_home: %s/hf_cache\ncache_root: %s/mdrul-cache\n' "$WORKDIR" "$WORKDIR" "$WORKDIR" > paths.local.yaml
# a second, untouched checkout of the pinned commit: it runs the original commands in step 2
git -c core.autocrlf=true clone vendor/hmm_model "$WORKDIR/mdrul-cache/wp09-07de0dc"
git -C "$WORKDIR/mdrul-cache/wp09-07de0dc" config core.autocrlf true
git -C "$WORKDIR/mdrul-cache/wp09-07de0dc" checkout -q --detach 07de0dcc3abff3b0c3a0c353fd43a8be20f299fc
git -C "$WORKDIR/mdrul-cache/wp09-07de0dc" remote remove origin
source slurm/env.sh
python -B scripts/build_manifest.py --check
```

The three encoders must already be in `$WORKDIR/hf_cache` (HMM-model runbook, section 7). Extraction verifies every file.

## 3. Jobs, in this order

| # | Command | What it does | Cost limit | Go on only if |
|---|---|---|---|---|
| 1 | `bash slurm/submit.sh check` | Manifest and all tests | 8 core-hours | Every test passes; tests that need the laptop's WP09 caches are listed, not ignored |
| 2 | `bash slurm/submit.sh parity` (optional: it passed on the laptop, 2026-12-23) | Step 2: A0 and A1 on fold 0, original against wrapper, 20 fits | 32 core-hours | It prints `pass = True`; commit `docs/audit/step-02-parity.json` |
| 3 | `bash slurm/submit.sh extract` | Force, photo and text features with damaged versions | 16 core-hours | `force`, `image`, `text` files exist |
| 4 | `bash slurm/submit.sh bench` | One complete inner role of `wp09_A1` | 8 core-hours | Its time is recorded and the cost of wave 1 is approved |
| 5 | `python -B -m training.jobs plan --wave 1 --elements 10 --name wave1`, then `bash slurm/submit.sh plan wave1 10` | 5 arms x 10 folds x 4 roles = 200 fits, 4 at a time per element | 320 core-hours; the real estimate comes from job 4 | All 200 finished |
| 6 | `python -B -m training.jobs plan --noise --elements 4 --name noise`, then `bash slurm/submit.sh plan noise 4` | The common parent with seeds 1 and 2: 80 fits (D-019) | 128 core-hours | Finished before a gain of wave 1 is judged |

No job uses a GPU: **0 GPU-hours**. Planning is a file operation and may run on the login node.

**Waves:** 1 = 200 fits, 2 = 280, 3 = 280, 4 = 800, 5 = 320 (pretraining, needs its own approval). Finalists use 9 rotations and
3 seeds with refits: 300 fits per arm (`--final --refit`).

## 4. Watch, resume, collect

```bash
squeue -u $USER
python -B -m training.jobs status --name wave1
python -B -m training.jobs unlock        # only when no mdrul job is running; then submit the same plan again
```

Finished fits are skipped on resubmission. A failed fit keeps its log in `$WORKDIR/mdrul-cache/runs/main/jobs/logs`. Copy
`$WORKDIR/mdrul-cache/runs/main` to the same place under the laptop's cache, then:

```bash
python -B -m evaluation.report screen --arms wp09_A0 wp09_A1 t_none m1_zero m1_physical --name wave1
```

Fits check code and features, not only settings. After any change of code, older results count only for arms that
`scripts/check_code_change.py` has shown to be unchanged to the last bit on the same computer (D-023).
The one exception is a file under `evaluation/`, which trains nothing.
