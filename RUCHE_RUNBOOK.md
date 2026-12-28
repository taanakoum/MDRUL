# Project 14 MDRUL on Ruche: runbook (V3, Nonastreda first, then MATWI, GPU)

This runbook goes from the laptop to finished tables of results. It covers the full V3 programme: preparation, training, every ablation, the second dataset, the analyses, the way home and the locked look.

- **Part A** sets up Ruche once.
- **Part B** prepares the training and measures how fast the machines are.
- **Part C** trains: the waves, all ablations, MATWI, one dataset held out, the V2.1 reference.
- **Part D** covers watching, resuming, problems and how the GPUs stay busy.
- **Part E** covers scores, analyses, download and the locked look.
- **Part F** lists every cost, the rules and what nobody knows before the first jobs.

Blocks marked `bash` are typed **on Ruche** (SSH session). Blocks marked `powershell` are typed **on the laptop**, in the project folder.

> **Nothing here has been submitted.** `slurm/v3_submit.sh` only prints its command and the most it can cost. It submits when `--go` is added at the end, and every `--go` needs the owner's approval first.

---

## Overview

### What this run does

| | |
|---|---|
| Datasets | **Nonastreda** (10 tools) is the main one. **MATWI** (17 tools) is trained and scored apart. QIT-CEMC is not available |
| Inputs | Force recordings, tool photos, report sentences, measured quality and process facts. Three encoders: Mantis-8M, DINOv2-small, Qwen3-Embedding-0.6B |
| Split | Outer: 9 tools train, the 10th is tested, ten times. Inner: four rotations inside the nine. All choices use inner results only |
| Arms | **186** different ones: 151 on Nonastreda, 21 on MATWI, 14 with a dataset held out (6 of these wait for QIT-CEMC) |
| Runs | **6,516** with seed 0 (`experiments/jobs.csv`). One run is a chain of stages P1 to P9c plus teachers that never saw the tool they judge |
| Device | V100 (`gpu`, at most 8 at once) or A100 (`gpua100`, at most 4 at once), many processes per GPU. Stages that are faster on processors go to `cpu_med`. A measurement decides, not a guess |
| Results | Forecasts are written before labels are joined. Refits print no error of a test tool. The locked look comes last |

### The path at a glance

```text
laptop:  push the branch -> send two archives (1.4 GB)
Ruche, once:   connect -> check the env p14 -> clone the code -> unpack the data -> check the encoders
Ruche, before: check -> prefix -> bench v100 + a100 + cores -> choose -> commit configs/placement.yaml
Ruche, train:  plan -> approve its hours -> train (submit again until finished) -> wave 1, 2, 3 -> MATWI -> held-out datasets
Ruche, after:  audit -> score -> deploy, adapt, study, responses, contribution, disagreement, panel -> collect
laptop:  download -> unpack -> compare -> choose finalists -> locked runs -> lock -> the locked look
```

### Lessons from the earlier projects, and where they are applied

| Lesson | Applied in |
|---|---|
| `conda init` / `conda activate` edit `~/.bashrc`, which Ruche forbids | `slurm/env.sh`: `module load` and `source activate` |
| `--export=NONE` jobs start without the `module` command | `env.sh` reads `/etc/profile` |
| Compute nodes are offline; a missing checkpoint fails hours later | §7 downloads on the login node, the check job compares with the pinned files, jobs run with `HF_HUB_OFFLINE=1` |
| A job whose log folder is missing dies without a log | `v3_submit.sh` makes `artifacts/slurm` before it submits |
| One small network leaves a GPU mostly idle | 4 to 10 processes share one GPU, and every job reports how busy it was |
| Fixed lists of work leave a GPU idle when its list ends early | One queue of stages for all arms and all jobs; the stage with the longest work behind it goes first |
| Several arms repeat the same first stages | Each stage is named by its contents and computed once |
| A GPU node can be broken | Every job tests its GPU first and ends with `BAD GPU NODE`; the others take over its work |
| Results that are compared must come from the same kind of device | `configs/placement.yaml` fixes one kind of device per stage for all arms |
| A resume must check the code, not only the settings | Results are named by a hash of the training code. A run never mixes two versions |
| Interrupted work must resume, not restart | Ten minutes before the limit a stage writes its last epoch; the same command goes on from there |
| CRLF breaks bash, Explorer zips mangle names | `.gitattributes` sets LF, only `tar` is used |
| Nothing on Ruche is backed up | §22 collects results with a checksum for each file |

---

# Part A: Set up Ruche (once)

## 1. Concepts in one minute

- **Login node**: where you connect, download and submit. Never compute there.
- **Job**: a script and its resources, handed to SLURM with `sbatch`. It waits in a queue, runs, and writes a log.
- **Partition**: a group of nodes with its own limits.
- **Array job**: one script run as N numbered elements. Here one element is one GPU, or 8 processors.
- **Arm**: one variant of the model, for example `full` or `g_none`. **Run**: one arm on one outer fold, one rotation and one seed. **Stage**: one step of the training chain, such as P5a.
- **Wave**: a group of arms by importance. `--wave 2` means all arms of waves 1 and 2.
- **Light**: the teachers inside teachers get equal weights in place of trained ones. It is far cheaper, and it is a different experiment (§13).

| Partition | Used for | Limits |
|---|---|---|
| `gpu` | Training on V100 (32 GB) | 24 h, 8 GPUs per user, 10 processors per GPU here |
| `gpua100` | Training on A100 (40 GB) | 24 h, 4 GPUs per user, 8 processors per GPU here |
| `gpu_test` | Check, timing | 1 h |
| `cpu_short` | Plans, tables, archives | 1 h |
| `cpu_med` | Encoder caches, scores, analyses, stages that suit processors | 4 h, 1,000 processors per user |

These limits were read in the Ruche documentation on 2026-12-26. Compare them with `sinfo -s` before the first large job.

## 2. Laptop: push and check the archives

```powershell
cd "C:\Users\ali_a\OneDrive\Desktop\MDRUL"
git status                                  # must be clean
git push origin research/mdrul-v3
git log -1 --format=%h                      # note it: Ruche must show the same commit
```

Two archives exist already. Build them again only if they are missing.

| File in `D:\Project14\transfer` | Bytes | Contents | Built by |
|---|---:|---|---|
| `mdrul-v21-features.tar` | 227,502,080 | Frozen features and the label table, with a checksum for each file | `scripts/pack_v21.py` |
| `mdrul-data.tar.gz` | 1,176,962,644 | Raw Nonastreda recordings, tool and chip photos, for the encoders that are adapted | `scripts/pack_for_ruche.py` |

Neither contains a workpiece photo (`work/`), because their type gives away the life stage (decision D-006).

## 3. Connect and send

```powershell
$RucheLogin = "your-ruche-login"
$Ruche = "$RucheLogin@ruche.mesocentre.universite-paris-saclay.fr"
$T = "D:\Project14\transfer"
scp "$T\mdrul-v21-features.tar" "$T\mdrul-v21-features.tar.sha256" "$T\mdrul-data.tar.gz" "$T\mdrul-data.tar.gz.sha256" "${Ruche}:/workdir/$RucheLogin/"
ssh $Ruche
```

Define the variables again in every new PowerShell window.

## 4. Storage

| Path on Ruche | Holds |
|---|---|
| `$WORKDIR/p14-mdrul` | The code (a git clone). Logs in `artifacts/slurm/` |
| `$WORKDIR/mdrul-v21/data/raw/nonastreda` | Raw recordings, tool and chip photos |
| `$WORKDIR/mdrul-v21/cache/features` | Frozen features and labels |
| `$WORKDIR/mdrul-v21/cache/runs-v3` | Everything V3 computes: `stages` (networks), `arms` (forecasts and records), `plans`, `bench`, `scores`, `failed`, `packs` |
| `$WORKDIR/hf_cache` | Weights of the three encoders (about 1.3 GB) |
| `~/.conda/envs/p14` | The Python environment |

`$WORKDIR` is `/workdir/<login>`, with 500 GB and about 400,000 files. `$HOME` has 50 GB and holds configuration only.

```bash
ruche-quota 2>/dev/null || quota -s   # your own quotas; df shows the whole shared disk
```

| Needs | Space | Files |
|---|---|---|
| Both archives and their contents | under 5 GB | about 1,100 |
| Encoder caches of Nonastreda | about 6 GB | 17 |
| Encoder caches of MATWI | about 75 GB | 24 |
| Waves 2 and 3 | not known before wave 1; look with `du -sh` | more than 400,000 if nothing is removed (§14) |

## 5. Python environment: `p14`

MDRUL uses the environment of the HMM-model runs **as it is. Nothing is installed into it.** Check it:

```bash
module load anaconda3/2023.09-0/none-none     # the name may differ: module avail anaconda
source activate p14                           # never conda init or conda activate
python -V                                     # Python 3.11
python -c "import torch, transformers, mantis, scipy, pandas, sklearn, yaml; print(torch.__version__, torch.version.cuda, transformers.__version__, sklearn.__version__)"
```

- It must begin with `2.14.1+cu126 12.6 5.20.2`, followed by a scikit-learn version from 1.2 up. On the login node `torch.cuda.is_available()` may be `False`; that is normal there.
- `matplotlib` is not needed on Ruche. Figures are drawn on the laptop.
- Python must be 3.11 as on the laptop. The hash of the code depends on it.

Only if the environment does not exist, create it once, after §6 (the list of packages comes with the code):

```bash
module load anaconda3/2023.09-0/none-none
conda create -n p14 python=3.11 -y && source activate p14
python -m pip install --no-cache-dir torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --no-cache-dir -r "$WORKDIR/p14-mdrul/vendor/hmm_model/requirements-ruche.txt"
```

| Message | Fix |
|---|---|
| `No module named 'sklearn'` | The packages were installed without their dependencies. Do not repair a shared environment by hand: tell the owner, because other runs use it |
| `Disk quota exceeded` | The home folder is full. While no job runs: `mv ~/.conda "$WORKDIR/.conda" && ln -s "$WORKDIR/.conda" ~/.conda` |
| pip wants to replace torch | Stop. The CUDA build must stay `cu126`: it runs on V100 and on A100 |

`slurm/env.sh` names the module and the environment. Jobs start with a clean shell (`--export=NONE`), so a variable set at login does not reach them. If the module name differs, change it in that file on the laptop, commit, and pull.

## 6. Code and data

```bash
cd "$WORKDIR"
sha256sum -c mdrul-v21-features.tar.sha256 mdrul-data.tar.gz.sha256      # two lines, both OK
mkdir -p mdrul-v21/data
tar -xf mdrul-v21-features.tar -C mdrul-v21
tar -xzf mdrul-data.tar.gz -C mdrul-v21/data
ls mdrul-v21/cache/features/nonastreda-wear110-v1 | wc -l                # 63
ls mdrul-v21/data/raw/nonastreda                                         # forces_xyz_raw.mat, tool, ...

git clone https://github.com/taanakoum/MDRUL.git p14-mdrul               # needs no login
cd p14-mdrul && git checkout research/mdrul-v3
git log -1 --format=%h                                                   # the same commit as on the laptop
git -c core.autocrlf=true submodule update --init
git -C vendor/hmm_model config core.autocrlf true
git -C vendor/hmm_model config remote.origin.pushurl DISABLED-read-only-submodule
git -C vendor/hmm_model rev-parse --short HEAD                           # 07de0dc
git -C vendor/hmm_model cat-file -t d82e40c                              # commit: labels and folds are read from it
printf 'raw_root: %s/mdrul-v21/data\nhf_home: %s/hf_cache\ncache_root: %s/mdrul-v21/cache\n' "$WORKDIR" "$WORKDIR" "$WORKDIR" > paths.local.yaml
cat paths.local.yaml
git status --short                                                       # prints nothing
```

- `core.autocrlf true` is on purpose, and only in the submodule. The checksums in `manifest.json` were taken from its files as they are on the laptop.
- `vendor/hmm_model` is read-only. No job writes into it.
- The code on Ruche is never edited. Change it on the laptop, push, then `git pull --ff-only`. The submit script refuses while a tracked file is changed.

## 7. The encoders (login node; the only download)

```bash
cd "$WORKDIR/p14-mdrul" && source slurm/env.sh
PYTHONPATH=vendor/hmm_model python -B -m wp09.prefetch
```

It ends with `all encoders present and verified`. If the HMM-model runs left the weights in `$WORKDIR/hf_cache`, it only verifies them. If a checksum differs, stop: do not go on with other weights.

---

# Part B: Before any training

## 8. Start of every session

```bash
cd "$WORKDIR/p14-mdrul" && source slurm/env.sh
git pull --ff-only && git status --short       # up to date, nothing changed here
squeue -u $USER
```

## 9. How a step is submitted

```bash
bash slurm/v3_submit.sh check                  # prints the cost and the command, submits nothing
bash slurm/v3_submit.sh check --go             # submits; only after the owner approved this step
```

A second copy of the same step is refused while the first is queued or running.

## 10. Four preparation steps

| # | Command | What it does | Go on only if |
|---|---|---|---|
| 1 | `bash slurm/v3_submit.sh check` | Checksums of the data, weights of the encoders, manifest, registry, all V3 tests, and a made-up course twice on a real GPU | The log ends with `ready` |
| 2 | `bash slurm/v3_submit.sh prefix` | The frozen parts of the encoders for every recording, photo and sentence: 17 files | The check below names nothing missing |
| 3 | `bash slurm/v3_submit.sh bench v100`, `bash slurm/v3_submit.sh bench a100`, `bash slurm/v3_submit.sh bench cores` | Every stage timed with 1, 4 and 10 (V100) or 8 (A100) processes, with and without sharing the GPU at the same time; the same on processors | All three have finished, or were cut after measuring |
| 4 | `bash slurm/v3_submit.sh choose` | The table of measurements and the proposed placement | You have seen the table |

Start step 2 when step 1 says `ready`, step 3 when step 2 has finished, step 4 when step 3 has finished. The three benchmarks can run at the same time.

```bash
tail -n 5 artifacts/slurm/mdrul3-check-*.out                 # ready
python -B -m v3.encoders.releases --check                    # 17 of 17 caches of the encoders are there
grep -h "code " artifacts/slurm/mdrul3-check-*.out           # the hash after "code" must equal the laptop's
```

The laptop's hash comes from the same program:

```powershell
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B -m experiments.registry validate
```

## 11. The placement: which stage runs where

`choose` compares, stage by stage, how many processors one GPU replaces. A GPU comes with 8 or 10 processors, so it gets a stage only if it replaces more than that. The result is a file:

```bash
cat "$WORKDIR/mdrul-v21/cache/runs-v3/bench/placement.yaml"
```

| Part of the file | Meaning |
|---|---|
| `places` | For every stage `v100`, `a100` or `cpu`. `train` serves the GPU stages, `train-cores` the others |
| `workers` | Processes per GPU that finished the most work per hour |
| `mps` | Whether the processes compute at the same time (NVIDIA's sharing service) or take turns |
| `seconds` | Measured time per stage; `plan` turns it into hours |

Bring it into git, so that every later run uses the same placement:

```powershell
scp "${Ruche}:/workdir/$RucheLogin/mdrul-v21/cache/runs-v3/bench/placement.yaml" configs\placement.yaml
git add configs/placement.yaml
git commit -m "Placement of the stages, measured on Ruche"
git push origin research/mdrul-v3
```

Then `git pull --ff-only` on Ruche. Do not change the placement during a wave: arms that are compared would come from different hardware.

---

# Part C: Train

## 12. One wave from start to end

```bash
bash slurm/v3_submit.sh plan --wave 1                  # add --go; its log ends with the stages and hours
tail -n 12 artifacts/slurm/mdrul3-plan-*.out           # approve this number, not the one in this file
bash slurm/v3_submit.sh train 8 24 --wave 1            # 8 GPUs, at most 24 h each
bash slurm/v3_submit.sh train-cores 20 4 --wave 1      # only if the placement gives stages to processors
```

- `train` takes the number of GPUs, the hours, and then the same arguments as `plan`.
- With A100 in the placement, the most is `train 4 24`.
- `train` and `train-cores` may run at the same time. They take stages from one queue.
- When a job ends and `status` still shows unfinished runs, submit the same command again. Finished stages are skipped.
- A worker ends when nothing can follow any more. It waits while others still compute something that it may need. So near the end of a wave, when `status` shows few unfinished runs, submit fewer GPUs, for example `train 1 24`.

| Argument | Meaning |
|---|---|
| `--wave 2` | All arms of waves 1 and 2 |
| `--arms full strict g_none` | These arms only |
| `--dataset matwi` | Whose arms `--wave` means: `nonastreda` (default), `matwi`, `to_matwi`, `to_nonastreda` |
| `--folds 0 1` | Only these outer folds |
| `--seeds 0 1 2` | Default is 0. More seeds only for finalists |
| `--light` | Light teachers (§13) |
| `--protocol locked` | Nine rotations and refits, for frozen finalists only (§24) |

### The waves of Nonastreda

| Wave | New arms | New runs (10 folds x 4 rotations, seed 0) | Stages, full teachers | Stages, light teachers |
|---|---:|---:|---:|---:|
| 1 | 8 | 320 | about 78,000 | about 26,000 |
| 2 | 101 | 4,040 | about 850,000 | about 285,000 |
| 3 | 42 | 1,680 | about 260,000 | about 90,000 |

The stages were counted for outer fold 0 on 2026-12-27 and multiplied by ten, so they are estimates. Ten arms were added after the count: `u_three_gate`, the six `q_*` of wave 3 and the three `s_agreement*`. `plan` gives the exact number.

Hours of GPU = stages x seconds per stage / processes per GPU / 3600. The seconds come from the benchmark. **No hours are given here, because none have been measured.** One submission of `train 8 24` can use at most 192 GPU-hours.

## 13. A decision for the owner: full or light teachers

The handbook trains, for every fit tool, a teacher that never saw it, and these teachers have teachers of their own. That is nearly all of the work. `--light` replaces the innermost teachers' trained branch weights by equal ones. A light arm is only ever compared with the light parent.

1. **Every arm with full teachers.** This is what the handbook asks for.
2. **Wave 1, the finalists and every main result with full teachers; waves 2 and 3 with `--light`.** About a third of the stages in those waves.

The second changes the handbook for the mechanism studies, so it needs the owner's approval. Decide after wave 1 is planned: `plan` prints the hours of both.

```bash
bash slurm/v3_submit.sh plan --wave 3
bash slurm/v3_submit.sh plan --wave 3 --light
```

## 14. Waves 2 and 3 in groups of folds

Their files would exceed the limit of about 400,000. So train two folds at a time and remove teachers that nothing waits for any more:

```bash
bash slurm/v3_submit.sh train 8 24 --wave 3 --folds 0 1
bash slurm/v3_submit.sh sweep --wave 3 --folds 0 1     # when all runs of these folds are finished
bash slurm/v3_submit.sh train 8 24 --wave 3 --folds 2 3
```

- Give `sweep` the **largest** set you still want. Teachers that a later wave shares would otherwise be computed again.
- `sweep` keeps the training record of everything it removes, and all forecasts.
- Count files with `find "$WORKDIR/mdrul-v21/cache/runs-v3" -type f | wc -l`.

## 15. Every ablation on Nonastreda

151 arms. Names in braces stand for every combination, so `t_{ar,flow}_{on,off}` is four arms. One arm serves several studies where the variants are the same network: `full` is also `d_state_coupled`, `t_full_on`, `x_four_corrected`, `c_vector_0.0_0.1` and `f4_16x2_normal`; `f1_lognormal` is `n1101`; `d_fixed_gaussian` is `n1011`; `c_unit_0.0_0.1` is `n1110`.

| Question | Arms | Wave |
|---|---|---:|
| The model, without physical forecasts, with frozen features | `full` `strict` `e0` | 1 |
| Factorial of four factors, corners: graph and usefulness, neural dynamics, spline decoder, innovation gain (digit 1 = on) | `n0000` `n0111` | 1 |
| The same, the other cells | `n0001` `n0010` `n0011` `n0100` `n0101` `n0110` `n1000` `n1001` `n1010` `n1100` | 2 |
| What age and hand-made force descriptors give away | `strict_no_time` `strict_no_descriptors` | 2 |
| How far the encoders are adapted | `e1_last` `e1_high` `e2` `e1_no_force` `e1_no_image` | 2 |
| Residual state: random or fixed, shared or private | `s_deterministic` `s_private` | 2 |
| Residual state: the audited linear factors | `s_linear` | 3 |
| Agreement with simulated wear | `s_agreement` `s_agreement_300` `s_agreement_600` | 3 |
| Predictive pretraining | `p_no_cross` `p_diagonal` `p_learned_gap` `k_no_pretraining` | 2 |
| Pretraining without joint futures | `p_no_joint` | 3 |
| Concept graph: none | `g_none` | 1 |
| Concept graph: its edges | `g_static` `g_full` `g_random` | 2 |
| Concept graph without a way into the observation | `g_task_only` | 3 |
| Usefulness of a source | `u_none` `u_point` `u_sign` `u_quantile` `u_no_interactions` `u_one` `u_three_gate` `u_hard` `u_blind` | 2 |
| Usefulness from the network's own inputs | `u_student_inputs` | 3 |
| The four queries, one left out | `q_shared` `q_complementary` `q_change` `q_conflict` | 2 |
| State-space model: generator and emission | `d_{fixed,tied}_{gaussian,coupled}` `d_state_gaussian` `d_skip_{gaussian,coupled}` | 2 |
| Full covariance in the emission | `d_full_gaussian` | 3 |
| Susceptibility: law, number of speed nodes, proposal | `z_fixed` `z_{gaussian,flow}_{1,2,4,8}_{learned,prior}` | 2 |
| Paths of wear | `t_{deterministic,diffusion,jumps,ar,flow}_{on,off}` `t_full_off` | 2 |
| Experts per state and their weights | `x_{shared,shared_state}_{posterior,corrected,free}` `x_four_{posterior,free}` `x_free_nodes` `x_features` | 2 |
| Innovation gain, revision and moment terms | `c_{unit,scalar}_{0.0_0.0,0.1_0.0,0.0_0.1}` `c_vector_{0.0_0.0,0.1_0.0}` | 2 |
| Stronger moment term | `c_no_moments_strong` | 3 |
| Branches: neural alone | `b_neural` | 1 |
| Branches: physical alone, simple weights | `b_physical` `b_equal` `b_constant` | 2 |
| Branches: what the router reads | `b_latent` `b_uniform_teachers` | 3 |
| Conflicting gradients | `w_gradnorm` `w_project` | 2 |
| Law of the remaining time: mixture of lognormals | `f1_lognormal` | 1 |
| Law of the remaining time: other families | `f0_single` `f2_mdn` `f5_hazard` | 2 |
| Law of the remaining time: spline settings | `f4_8x{2,4}_{normal,t5}` `f4_16x2_t5` `f4_16x4_{normal,t5}` `f4_32x{2,4}_{normal,t5}` | 3 |
| Survival up to now taken as verified | `a_verified` | 2 |
| Size of the trunk, same number of weights, wrong memories | `m_64` `m_128_3` `m_256_4` `m_linear` `m_mlp` `m_shuffled` | 3 |
| A part that never learns | `k_adapters` `k_graph` `k_memory` `k_adjust` `k_emission` `k_trunk` `k_routing` `k_utility` | 3 |
| A part replaced by a linear one | `q_graph` `q_memory` `q_adjust` `q_emission` `q_routing` `q_utility` | 3 |

`configs/v3_arms.yaml` holds the exact settings, `experiments/jobs.csv` every run with its parent, its one change and its hypotheses.

## 16. MATWI, the second dataset

21 arms, five outer folds with four rotations: 420 runs. The licence of MATWI is not confirmed, so its files may go to the owner's own account and nowhere else.

| Endpoint | Arms | Wave |
|---|---|---:|
| End of the recording (called so, it is not a failure) | `matwi` `matwi_strict` `matwi_e0` `matwi_n0000` | 1 |
| The same | `matwi_n0111` `matwi_n1011` `matwi_n1101` `matwi_n1110` `matwi_cut` `matwi_settings` | 2 |
| The same | `matwi_cut_settings` | 3 |
| Wear limit of 200 µm | `matwi_wear200` `matwi_wear200_pn` | 1 |
| The same | `matwi_wear200_{ns,ps,p,n,s,equal}` | 2 |
| The same | `matwi_wear200_constant` `matwi_wear200_deterministic` | 3 |

Only the second endpoint is a limit that the source declares, so only there may the structural branch answer. `compare` refuses to put arms of the two endpoints side by side.

First on the laptop. The first command reads the 18 GB release once and can be stopped and started again; the second writes `mdrul-matwi.tar` and its checksum.

```powershell
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B -m v21.matwi.features windows squares
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B scripts/pack_matwi.py
scp "$T\mdrul-matwi.tar" "$T\mdrul-matwi.tar.sha256" "${Ruche}:/workdir/$RucheLogin/"
```

Then on Ruche, in this order. Each step reads what the one before it wrote.

```bash
cd "$WORKDIR" && sha256sum -c mdrul-matwi.tar.sha256 && tar -xf mdrul-matwi.tar -C mdrul-v21 && cd p14-mdrul
bash slurm/submit.sh matwi-encode                              # frozen features, one element per tool
bash slurm/submit.sh matwi-text                                # sentences; needs matwi-encode
bash slurm/v3_submit.sh prefix matwi                           # 24 files, about 75 GB; needs matwi-text
python -B -m v3.encoders.matwi --check                         # nothing missing
bash slurm/v3_submit.sh plan --dataset matwi --wave 1
bash slurm/v3_submit.sh train 8 24 --dataset matwi --wave 1
bash slurm/v3_submit.sh score --dataset matwi --wave 1
```

## 17. One dataset held out as a whole

These arms train on one dataset and are tested on every tool of the other. They read frozen features only: they need `matwi-encode` and `matwi-text`, not `prefix matwi`. One fold, four rotations.

| Direction | Arms | Wave |
|---|---|---:|
| Nonastreda to MATWI | `to_matwi` `to_matwi_n0000` | 1 |
| The same | `to_matwi_strict` `to_matwi_reports` | 2 |
| MATWI to Nonastreda | `to_nonastreda` `to_nonastreda_n0000` | 1 |
| The same | `to_nonastreda_strict` `to_nonastreda_reports` | 2 |
| Three datasets; the queue refuses them until QIT-CEMC is here | `to_qit` `to_qit_tools` `to_matwi_of3` `to_matwi_of3_tools` `to_nonastreda_of3` `to_nonastreda_of3_tools` | 1 |

```bash
bash slurm/v3_submit.sh plan --dataset to_matwi --wave 2
bash slurm/v3_submit.sh train 1 24 --dataset to_matwi --wave 2
bash slurm/v3_submit.sh transfer to_matwi to_matwi_n0000 to_matwi_strict to_matwi_reports
bash slurm/v3_submit.sh plan --dataset to_nonastreda --wave 2
bash slurm/v3_submit.sh train 1 24 --dataset to_nonastreda --wave 2
bash slurm/v3_submit.sh transfer to_nonastreda to_nonastreda_n0000 to_nonastreda_strict to_nonastreda_reports
```

`transfer` is the only program that reads outcomes of the held-out dataset. It writes wear error in µm against two controls, the order of the states, the likelihood of the first reading of at least 110 µm, and what 5, 10 and 20 readings add.

## 18. The V2.1 reference

116 arms of the audited V2.1 model on processors, in the same data folder. `docs/V21_RUCHE.md` explains them. They do not touch V3's results and can run beside it.

```bash
bash slurm/submit.sh v21-check
bash slurm/submit.sh v21-bench
bash slurm/submit.sh v21-wave 2
bash slurm/submit.sh v21-wave 4
```

---

# Part D: Watch, resume, repair

## 19. Watch

```bash
squeue -u $USER                                        # PD waiting, R running
tail -n 3 artifacts/slurm/mdrul3-train-*.out           # what the workers do now
python -B -m experiments.registry status               # finished runs per arm, failures; light enough for the login node
tail -n 5 artifacts/slurm/card-*.csv                   # time, GPU use, memory, power, every 30 s
sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS     # after a job; put its number in place of JOBID
```

To stop gently, make a stop file: every worker ends after its stage. Remove the file before the next submission. `scancel` also loses nothing that is finished.

```bash
touch "$WORKDIR/mdrul-v21/cache/runs-v3/stop"
rm "$WORKDIR/mdrul-v21/cache/runs-v3/stop"
```

## 20. Problems

| You see | Meaning | Do |
|---|---|---|
| `tracked files were changed here` | The code on Ruche differs from git | `git diff`; make the change on the laptop, push, pull |
| `gives no stage to a card (or is missing)` | No placement yet | §10 and §11 |
| `a job mdrul3-... is already queued or running` | The step was submitted before | Wait, or `scancel` it |
| `BAD GPU NODE` | The GPU of that node does not work | Nothing: the other elements take over its work |
| `MPS cannot be started here` | The sharing service is not available on that node | Nothing: the processes take turns. The benchmark measured both ways |
| `the card is full` | More memory was needed than there is; the stage starts again later | Nothing. If it appears often, lower `workers` in `configs/placement.yaml` on the laptop |
| `failed` in `status` | A stage raised an error; the record is in `runs-v3/failed` | Read it. After a correction, or if the node was to blame: `python -B -m experiments.registry retry`, then submit again |
| `held by` or `Busy` | A process was killed and its stage is still reserved | Nothing: others take it over after 15 minutes |
| `the plan was made for code ...` | The code changed after the plan | `plan` again. Results of the two versions are never mixed |
| `refits wait for their rotations` | The locked refits need all nine rotations first | Submit the same command again when they are finished |
| State `TIMEOUT` | The time limit | Submit the same command again |
| State `OUT_OF_MEMORY` | The processes needed more than 4 GB of main memory per processor | Lower `workers` on the laptop, commit, pull. The column `RAM GB` of `choose` is the memory of all processes together |
| `QOSMaxGRESPerUser` in `squeue` | You already use as many GPUs as you may | Wait |
| `NOT ready` at the end of the check | It lists what is missing or wrong | Correct that first. Submit nothing else |
| `Disk quota exceeded` | Space or number of files | `ruche-quota`, then `sweep` (§14) |

After a change of the training code every result gets a new name, and earlier results are not used again. So correct errors before a wave, not in the middle of it.

## 21. How the GPUs stay busy

One network of this size cannot fill a GPU: a batch holds four or five tools, and much of a stage is a chain of small steps in time.

- **Many processes per GPU.** Each works on its own stage. NVIDIA's MPS lets them compute at the same time.
- **One queue.** Every process of every job takes the ready stage with the longest work behind it. No GPU waits for a list of its own to end.
- **Nothing twice.** Arms that share their first stages, and teachers that several runs need, compute them once.
- **The right machine.** Stages of many small steps can be as fast on processors. The placement sends them there, and GPUs are paid only for work that suits them.
- **Encoders once.** The frozen layers are computed once by `prefix`. Training starts at the first layer that changes.

The log of each training job ends with `the card was busy ... % of the time`. Look at it after the first job of a wave. If it is low while many stages are ready, stop, and run `bench` again with that finding in mind, instead of submitting more.

---

# Part E: Results

## 22. After the training

First the audit. It must pass before any score is computed.

| # | Command | What it does |
|---|---|---|
| 1 | `bash slurm/v3_submit.sh audit` | Reads every stored result: no teacher holds the tool it judges, no run holds a tool it is scored on |
| 2 | `bash slurm/v3_submit.sh score --wave 1` | Tables of scores of the finished arms. They are written, not shown |
| 3 | `bash slurm/v3_submit.sh deploy full` | Packet by packet as beside a machine: agreement with the ordinary pass, time, memory, and `trace.md`, one unseen tool through every part of the model |
| 4 | `bash slurm/v3_submit.sh deploy-card v100 full` | The same times on a GPU that does nothing else |
| 5 | `bash slurm/v3_submit.sh adapt 10 full` | What 5, 10 and 20 wear readings of a new tool are worth |
| 6 | `bash slurm/v3_submit.sh study 10 full strict` | Worth of a photo, inspection policies, random draws |
| 7 | `bash slurm/v3_submit.sh responses 10 full strict` | What news is worth, what damaged data cost, how long an answer takes |
| 8 | `bash slurm/v3_submit.sh contribution 10 full` | What each part has learned and what is lost without it |
| 9 | `bash slurm/v3_submit.sh disagreement full` | Whether simulated wear has skill, and so which `s_agreement*` arm is eligible (perhaps none) |
| 10 | `bash slurm/v3_submit.sh panel full m_64 m_128_3 m_256_4 m_linear m_mlp m_shuffled` | Size, hours and memory against scores, at equal updates and equal time |
| 11 | `bash slurm/v3_submit.sh collect` | One archive of everything new, with a checksum for each file |

Steps 2 to 10 can run at the same time, step 11 after them. Steps 2, 5, 7, 8 and 9 are looks at outcomes: each writes a line into `runs-v3/exposure.md` first. The arms in step 10 belong to wave 3. The number 10 in steps 5 to 8 is the number of outer folds; MATWI has 5. An analysis that reaches its time limit goes on when the same command is submitted again.

## 23. Bring the results home

```powershell
scp "${Ruche}:/workdir/$RucheLogin/mdrul-v21/cache/runs-v3/packs/mdrul-v3-*.tar*" D:\Project14\transfer\
$py = "D:\Project14\envs\p14-mdrul-cpu\Scripts\python"
Get-ChildItem D:\Project14\transfer\mdrul-v3-*.tar | ForEach-Object { & $py -B -m experiments.registry unpack $_.FullName }
& $py -B -m experiments.registry status
& $py -B -m v3.evaluation.compare full strict e0
git add docs/V3_DATA_EXPOSURE.md
git commit -m "Exposure: scores of wave 1"
```

- `unpack` checks every file and never replaces a result that is there with other contents. It adds the cluster's lines to `docs/V3_DATA_EXPOSURE.md`.
- `collect` packs only what is new since the last archive, so keep every archive.
- The networks stay on Ruche. Nothing there is backed up; a removed network can be computed again from its record.

Read in this order:

1. The simple controls first: constant and elapsed life. A part that beats its parent but not these controls has not shown value.
2. Error per tool, then the mean over tools. The two datasets are never pooled.
3. The worst tool, the coverage together with the width of the intervals, and the slope of the error against the true life.
4. Raw forecasts and those with the existing filter, side by side.
5. Only then differences between arms, tool by tool.

## 24. Finalists and the locked look

1. Choose at most three arms from inner results by rule 12.3 of the handbook. Write the reason into `docs/V3_DECISIONS.md` and commit it.
2. Train them with nine rotations and three seeds. The refits on nine tools start once their rotations are finished and the same command is submitted again. The names below are examples.

```bash
bash slurm/v3_submit.sh plan --protocol locked --arms full strict --seeds 0 1 2
bash slurm/v3_submit.sh train 8 24 --protocol locked --arms full strict --seeds 0 1 2
bash slurm/v3_submit.sh study 10 full strict --rotations 9 --seeds 0 1 2      # photo policies; needs the networks, so it runs here
bash slurm/v3_submit.sh audit
bash slurm/v3_submit.sh collect
```

3. On the laptop, after `unpack`: corrections (P10), costs of the photo policies (P11b), the lock, its commit, and only then the look (P12).

```powershell
& $py -B -m experiments.registry run --stage P10 --protocol locked --arms full strict
& $py -B -m experiments.registry run --stage P11b --protocol locked --arms full strict
& $py -B -m experiments.registry lock --protocol locked --arms full strict --reason "why these, from inner results only"
git add experiments/locked.json
git commit -m "Finalists locked"
& $py -B -m experiments.registry run --stage P12 --protocol locked
```

The seeds 0, 1 and 2 are the default of `--protocol locked`. P10 and P11b read inner validation tools only. P12 refuses without the lock, or when anything named in the lock has changed. The ten tools have been used for development since WP05. So the locked result is still exploratory: it only shows that no choice was made from it.

---

# Part F: Costs, rules, open points

## 25. The most each command can cost

These are the limits that the submit scripts print, not estimates. A step usually ends earlier.

| Command | At most |
|---|---|
| `bash slurm/v3_submit.sh check` | 1 GPU-hour |
| `bash slurm/v3_submit.sh prefix` | 136 core-hours |
| `bash slurm/v3_submit.sh bench v100` | 6 GPU-hours |
| `bash slurm/v3_submit.sh bench a100` | 6 GPU-hours |
| `bash slurm/v3_submit.sh bench cores` | 32 core-hours |
| `bash slurm/v3_submit.sh choose` | 1 core-hour |
| **All preparation together** | **13 GPU-hours and 169 core-hours** |
| `bash slurm/v3_submit.sh plan --wave 1` | 2 core-hours |
| `bash slurm/v3_submit.sh train 8 24 --wave 1` | 192 GPU-hours |
| `bash slurm/v3_submit.sh train-cores 20 4 --wave 1` | 640 core-hours |
| `bash slurm/v3_submit.sh sweep --wave 3 --folds 0 1` | 1 core-hour |
| `bash slurm/v3_submit.sh audit` | 4 core-hours |
| `bash slurm/v3_submit.sh score --wave 1` | 32 core-hours |
| `bash slurm/v3_submit.sh deploy full` | 4 core-hours |
| `bash slurm/v3_submit.sh deploy-card v100 full` | 1 GPU-hour |
| `bash slurm/v3_submit.sh adapt 10 full` | 160 core-hours |
| `bash slurm/v3_submit.sh study 10 full strict` | 160 core-hours |
| `bash slurm/v3_submit.sh responses 10 full strict` | 160 core-hours |
| `bash slurm/v3_submit.sh contribution 10 full` | 160 core-hours |
| `bash slurm/v3_submit.sh disagreement full` | 2 core-hours |
| `bash slurm/v3_submit.sh transfer to_matwi` | 2 core-hours |
| `bash slurm/v3_submit.sh panel full m_64` | 1 core-hour |
| `bash slurm/v3_submit.sh collect` | 1 core-hour |
| `bash slurm/submit.sh matwi-encode` | 68 core-hours |
| `bash slurm/submit.sh matwi-text` | 4 core-hours |
| `bash slurm/v3_submit.sh prefix matwi` | 192 core-hours |
| `bash slurm/submit.sh v21-check` | 8 core-hours |
| `bash slurm/submit.sh v21-bench` | 8 core-hours |
| `bash slurm/submit.sh v21-wave 4` | 1280 core-hours |

## 26. Cluster rules

- Never compute on the login node. Downloading, unpacking, submitting, `status` and the two `--check` commands are fine.
- `gpu_test` and `cpu_short` only for jobs under one hour. Ask only for what is used.
- Never edit `~/.bashrc`, never run `conda init`, never install into `p14`.
- Help: <ruche.support@universite-paris-saclay.fr>, with the login, the job number, the log and the command.

## 27. Not known before the first jobs

| Open point | Answered by |
|---|---|
| Whether MPS may be started on Ruche's nodes | `bench v100`, `bench a100` |
| Seconds per stage, processes per GPU, V100 or A100, GPU or processors | `choose` |
| GPU-hours of each wave, with full and with light teachers | `plan` |
| Whether 4 GB of main memory per processor is enough for one process each | `bench`, column `RAM GB` |
| Space and files per finished fold | wave 1 |
| Behaviour of the last stages (P8c, P9a, P9c) on real recordings over their full length. On the laptop they ran on made-up data only | `bench` |

## 28. Checklist

- [ ] The branch is pushed; laptop and Ruche show the same commit
- [ ] Both archives print `OK`; `wp09.prefetch` ends with `all encoders present and verified`
- [ ] `check` ends with `ready`; the hash of the code equals the laptop's
- [ ] 17 of 17 encoder caches are there
- [ ] Three benchmarks finished, the table was read, `configs/placement.yaml` is committed and pulled
- [ ] Full or light teachers: decided and written into `docs/V3_DECISIONS.md`
- [ ] Wave 1: hours approved, trained, `audit` passed, scored, collected, unpacked
- [ ] Waves 2 and 3, in groups of folds, with `sweep` in between
- [ ] MATWI and the held-out datasets
- [ ] Finalists, locked runs, lock committed, the locked look
