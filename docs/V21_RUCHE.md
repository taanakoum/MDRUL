# V2.1 on Ruche

**Nothing here has been submitted.** Every `--go` needs the owner's approval first; without it a script only prints its command
and the most it can cost. No GPU is used. Nothing is installed into the `p14` environment.

## Why

The laptop leaves about two processor cores for this project while its other programs run. A role of the reference arm takes
20 to 30 minutes there. Waves 2 to 4 are 110 arms x 40 roles, which would take weeks.

## Expected cost

Measured on the laptop: a complete role takes about 13 to 15 minutes of processor time (17 roles of `full`, seed 0). Arms that share their first
stages do them once per fold and rotation, so the figures below, which ignore that, are upper estimates.

| Command | Jobs | Expected | Hard limit |
|---|---|---:|---:|
| `v21-check` | tests, inputs, one short training | 2 core-hours | 8 |
| `v21-bench` | `full`, fold 0, rotation 0 | 1 core-hour | 8 |
| `v21-wave 2` | 16 cells x 40 roles | 160 core-hours | 1,280 |
| `v21-wave 4` | all 116 arms x 40 roles, wave 2 included | 1,150 core-hours | 1,280 per submission |
| `v21-arms "ARMS" "0 1 2" 9` | 3 finalists x 3 seeds x 90 roles | 200 core-hours | 2,880 |
| `v21-refit "ARMS" "0 1 2"` | 3 finalists x 3 seeds x 10 folds | 25 core-hours | 320 |

Wave 4 may need a second submission of the same command: elements stop at 4 hours and continue where they stopped.
All arms of a comparison are trained on the cluster, `full` included, because two kinds of processor round differently.

## Once, from the laptop

```powershell
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B scripts\pack_v21.py     # built 2026-12-26: 64 files, 217 MB
scp D:\Project14\transfer\mdrul-v21-features.tar* "${Ruche}:/workdir/$RucheLogin/"
```

## Once, on the login node (no computing)

Clone the repository and its submodule as in `RUCHE.md` section 2, on branch `research/mdrul-v21`, then:

```bash
cd "$WORKDIR" && sha256sum -c mdrul-v21-features.tar.sha256 && mkdir -p mdrul-v21 && tar -xf mdrul-v21-features.tar -C mdrul-v21
cd p14-mdrul
printf 'raw_root: %s/mdrul-v21/data\nhf_home: %s/hf_cache\ncache_root: %s/mdrul-v21/cache\n' "$WORKDIR" "$WORKDIR" "$WORKDIR" > paths.local.yaml
```

## Jobs, in this order

1. `bash slurm/submit.sh v21-check`: every test passes and the code hash equals the laptop's (`runs status` prints it).
2. `bash slurm/submit.sh v21-bench`: compare its minutes with the table above before anything larger is submitted.
3. `bash slurm/submit.sh v21-wave 2`, then `v21-wave 4`.
4. Finalists by the rule of V21-F1: `v21-arms`, then `v21-refit`. The refit is a look at the test tools.

## Collect

```bash
python -B -m v21.training.runs status
tar -C "$WORKDIR/mdrul-v21/cache/runs-v21" -cf "$WORKDIR/v21-arms.tar" arms      # forecasts and training records; stages stay there
```

Unpack it under `runs-v21-ruche/` of the laptop's cache. A failed job leaves `failed.txt` in its folder; it is kept, and the job runs again
only after that file is moved away.
