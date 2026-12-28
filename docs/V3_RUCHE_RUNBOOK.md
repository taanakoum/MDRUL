# V3 on Ruche: runbook

**Nothing here has been submitted.** Every `--go` needs the owner's approval first. Without it, `slurm/v3_submit.sh` only prints its command
and the most it can cost. No model is trained on the laptop. Nothing is computed on the login node, and nothing is installed into the
`p14` environment.

Limits used here were read in the Ruche documentation on 2026-12-26: 8 V100 (`gpu`, 24 h, 10 cores each) or 4 A100 (`gpua100`, 24 h, 8 cores
each) per user, `gpu_test` for one hour, `cpu_med` for 4 hours, 500 GB and about 400,000 files in `$WORKDIR`. Check them with
`sinfo -s` and `ruche-quota` before the first large job.

## 1. How the cards are kept busy

One network of this size cannot fill a card: a batch holds four or five tools, and much of a stage is a chain of small steps in time. So:

- **Many processes share one card.** Each works on its own stage, and the card's sharing service (MPS) lets them compute at the same time. Where
  MPS cannot be started they take turns. The log of every job ends with how busy the card was.
- **One queue for all runs.** All arms, folds, rotations and teachers are one graph of stages. A stage that several arms share is computed once.
  Every process takes the ready stage with the longest work behind it, so no card waits for a list of its own to end.
- **A stage runs where it is faster.** Some stages may be faster on processors than on a card. The benchmark measures every stage on both, and
  `configs/placement.yaml` fixes one kind of device per stage for all arms, so no comparison ever mixes hardware.
- **Nothing is lost at the time limit.** Ten minutes before the end a running stage writes down its last epoch. The same command
  submitted again goes on from there, with the same numbers.

## 2. Once, on the laptop

Push the branch `research/mdrul-v3`, then send the two archives that exist already (217 MB and 1.1 GB). `$Ruche` is your login and host.

```powershell
scp D:\Project14\transfer\mdrul-v21-features.tar* "${Ruche}:/workdir/$RucheLogin/"
scp D:\Project14\transfer\mdrul-data.tar.gz* "${Ruche}:/workdir/$RucheLogin/"
```

The first holds the frozen features and the label table, the second the raw recordings and tool photos that the adaptive encoders need.
Neither contains a workpiece photo.

## 3. Once, on the login node

```bash
cd "$WORKDIR" && sha256sum -c mdrul-v21-features.tar.sha256 mdrul-data.tar.gz.sha256
mkdir -p mdrul-v21/data && tar -xf mdrul-v21-features.tar -C mdrul-v21 && tar -xzf mdrul-data.tar.gz -C mdrul-v21/data
git clone <repository-url> p14-mdrul && cd p14-mdrul && git checkout research/mdrul-v3
git -c core.autocrlf=true submodule update --init
git -C vendor/hmm_model config core.autocrlf true
git -C vendor/hmm_model config remote.origin.pushurl DISABLED-read-only-submodule
printf 'raw_root: %s/mdrul-v21/data\nhf_home: %s/hf_cache\ncache_root: %s/mdrul-v21/cache\n' "$WORKDIR" "$WORKDIR" "$WORKDIR" > paths.local.yaml
```

The weights of the three encoders must be in `$WORKDIR/hf_cache`. If the HMM-model runs did not leave them there:
`source slurm/env.sh && PYTHONPATH=vendor/hmm_model python -B -m wp09.prefetch` (a download, no computing).

## 4. Before any training

| # | Command | What it does | Most it can cost | Go on only if |
|---|---|---|---:|---|
| 1 | `bash slurm/v3_submit.sh check` | Checksums, weights, all V3 tests, a made-up course twice on a real card | 1 GPU-hour | The log ends with `ready` |
| 2 | `bash slurm/v3_submit.sh prefix` | The frozen parts of the encoders: 17 files, about 6 GB | 136 core-hours | `python -B -m v3.encoders.releases --check` names nothing missing |
| 3 | `bash slurm/v3_submit.sh bench v100` and `bench a100` and `bench cores` | Every stage with 1, 4 and 10 (or 8) processes, with and without MPS | 12 GPU-hours, 32 core-hours | All three have finished |
| 4 | `bash slurm/v3_submit.sh choose` | Table of the measurements and the proposed placement | 1 core-hour | You have seen the table |

Then copy `$WORKDIR/mdrul-v21/cache/runs-v3/bench/placement.yaml` to the laptop as `configs/placement.yaml`, commit, push, and `git pull` on Ruche. If the
benchmark says that processors are faster for most stages, the runs belong there, and the runbook's `train-cores` is the main command.

## 5. Training

These commands are about the main dataset; section 9 is about MATWI.

First the plan, which prints its cost in hours of a card. Approve that number, then submit the same arguments with `train`.

```bash
bash slurm/v3_submit.sh plan --wave 1
bash slurm/v3_submit.sh train 8 24 --wave 1          # 8 cards, at most 24 h each
bash slurm/v3_submit.sh train-cores 20 4 --wave 1    # only if the placement gives stages to processors
```

Both kinds of job may run at the same time: they take stages from the same queue. Submit again until `status` shows every run finished.

| Wave | New arms | Runs (10 folds x 4 rotations, seed 0) | Stages with full teachers | Stages with light teachers |
|---|---:|---:|---:|---:|
| 1 | 8 | 320 | about 78,000 | about 26,000 |
| 2 | 101 | 4,040 | about 850,000 for the 100 arms counted | about 285,000 for them |
| 3 | 42 | 1,680 | about 260,000 for the 33 arms counted | about 90,000 for them |

The numbers of stages were counted for outer fold 0 on 2026-12-27 and multiplied by ten, so they are upper estimates. The
arms `u_three_gate`, `q_*` and `s_agreement*` were added after the count; `plan` gives the exact number.

**A decision for the owner.** The handbook trains, for every fit tool, a teacher that never saw it, and these teachers have teachers of their own. That is
nearly all of the work. The variant `--light` gives the teachers inside teachers equal branch weights instead; a light arm is only ever compared
with the light parent. Two ways are prepared:

1. Every arm with full teachers.
2. Wave 1, the finalists and everything reported as a main result with full teachers, waves 2 and 3 with `--light`.

The second changes what the handbook asks for in the mechanism studies, so it needs approval. The plan prints the hours of both.

**Files.** Waves 2 and 3 would exceed 400,000 files. Run them in groups of folds and remove finished teachers in between. Their
training records are kept, and any of them can be computed again:

```bash
bash slurm/v3_submit.sh train 8 24 --wave 2 --folds 0 1
bash slurm/v3_submit.sh sweep --wave 3 --folds 0 1   # the largest set still wanted, or shared teachers are lost
```

## 6. Watch, resume, repair

```bash
squeue -u $USER
tail -n 3 artifacts/slurm/mdrul3-train-*.out
python -B -m experiments.registry status             # light enough for the login node
```

| What the log says | What it means | What to do |
|---|---|---|
| `BAD GPU NODE` | The card of that computer does not work | Nothing: the other elements take over its work |
| `the card is full` | Processes needed more memory than there is; the stage starts again later | Nothing. If it appears often, lower `workers` in the placement |
| `failed` | A stage raised an error; its record is in `runs-v3/failed` | Read it. After a correction, or if the computer was to blame: `python -B -m experiments.registry retry`, then submit again |
| `held by` or `Busy` | A process was killed without a word and its stage is still reserved | Nothing: others take it over after 15 minutes |
| `the plan was made for code ...` | The code changed since the plan | Nothing is mixed: the new code has new names for everything |

`touch $WORKDIR/mdrul-v21/cache/runs-v3/stop` makes every worker end after its stage; remove the file to go on.

## 7. After the training

| Command | What it does | Most it can cost |
|---|---|---:|
| `bash slurm/v3_submit.sh audit` | Reads every stored result: no teacher holds the tool it judges, no run holds a tool it is scored on | 4 core-hours |
| `bash slurm/v3_submit.sh score --wave 1` | Tables of scores of the finished arms, written, not shown. The look is entered in the ledger | 32 core-hours |
| `bash slurm/v3_submit.sh deploy full`, then `deploy-card v100 full` | Packet-by-packet agreement with the ordinary pass, time and memory per packet, and `trace.md`: one unseen tool through every part of the model, also with repeated, missing, late, mislabelled and damaged evidence | 4 core-hours, 1 GPU-hour |
| `bash slurm/v3_submit.sh adapt 10 full` | What 5, 10 and 20 wear readings of a new tool are worth, for every level of adaptation | 160 core-hours |
| `bash slurm/v3_submit.sh study 10 full strict` | Worth of a photo, inspection policies, forecasts under random draws | 160 core-hours |
| `bash slurm/v3_submit.sh responses 10 full strict` | Four copies of every tool before each release: what news is worth, what damage costs, how long an answer takes, how often a warning is early | 160 core-hours |
| `bash slurm/v3_submit.sh contribution 10 full` | How far each part moved, which objective pulls on it, and the forecasts with the part put back to its start or a source's content exchanged | 160 core-hours |
| `bash slurm/v3_submit.sh disagreement full` | Whether simulated wear has skill at 100, 300 and 600 s, which of the arms `s_agreement*` is therefore eligible (perhaps none), and whether disagreement foretells far-off forecasts | 2 core-hours |
| `bash slurm/v3_submit.sh panel full m_64 m_128_3 m_256_4 m_linear m_mlp m_shuffled` | Weights, hours and card memory of the scaling arms, and their monitored scores at equal updates and equal time | 1 core-hour |
| `bash slurm/v3_submit.sh collect` | One archive of everything new, with checksums | 1 core-hour |

On the laptop:

```powershell
scp "${Ruche}:/workdir/$RucheLogin/mdrul-v21/cache/runs-v3/packs/mdrul-v3-*.tar*" D:\Project14\transfer\
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B -m experiments.registry unpack D:\Project14\transfer\mdrul-v3-<time>.tar
D:\Project14\envs\p14-mdrul-cpu\Scripts\python -B -m v3.evaluation.compare full strict e0
```

`unpack` checks every file, never replaces a result, and adds the cluster's lines to `docs/V3_DATA_EXPOSURE.md`. The networks stay on Ruche.

## 8. Finalists and the locked look

1. Choose at most three arms from inner results by the rule of the handbook (12.3) and record the reason in `docs/V3_DECISIONS.md`.
2. `plan` and `train` with `--protocol locked --arms A B --seeds 0 1 2`: nine rotations and three seeds; the refits on nine tools start by themselves once their
   rotations are finished and the same command is submitted again.
3. Collect. Then, on the laptop, `run --stage P10 --protocol locked --arms A B` and `lock --protocol locked --arms A B --reason "..."`, and commit `experiments/locked.json`.
4. Only then `run --stage P12 --protocol locked`. It refuses without the lock, or when anything named in the lock has changed.

The ten tools have been used for development since WP05. The locked result is therefore still exploratory; it only shows that no choice was
made from it.

## 9. MATWI, the second dataset

MATWI is trained and scored apart. Its arms are in the same registry and the same queue of stages; `--dataset matwi` chooses them. There are 21:
11 on the end of the recording (called by that name, it is no failure) and 10 on the wear limit of 200 µm. Only the second endpoint is a limit
that the source declares, so only there may the structural branch answer. Runs: five released outer folds with four rotations each.

Its licence is not confirmed. The packed files may go to the owner's own account and nowhere else.

| # | Where | Command | What it does | Most it can cost |
|---|---|---|---|---:|
| 1 | Laptop | `python -B -m v21.matwi.features windows squares` | Reads the 18 GB release once and keeps the force windows and photo squares; send `cache/features/matwi-ns-v1` | - |
| 2 | Ruche | `bash slurm/submit.sh matwi-encode`, then `matwi-text` | Frozen features of the reference, which every arm reads | 72 core-hours |
| 3 | Ruche | `bash slurm/v3_submit.sh prefix matwi` | Frozen parts of the encoders: 24 files, about 75 GB, because a recording has 1.6 times as many chunks, there are three times as many of them, and two windows | 192 core-hours |
| 4 | Ruche | `bash slurm/v3_submit.sh plan --dataset matwi --wave 1`, then `train` with the same arguments | Wave 1: `matwi`, `matwi_strict`, `matwi_e0`, `matwi_n0000`, `matwi_wear200`, `matwi_wear200_pn` | as the plan says |
| 5 | Ruche | `bash slurm/v3_submit.sh score --dataset matwi --wave 1` | Tables of scores | 32 core-hours |

`compare` refuses to put arms of two endpoints side by side. The 200 µm endpoint is known only as an interval between two readings, or as not reached: it
is scored by likelihood, and P10 to P12 refuse it.

### One dataset held out as a whole

These arms train on one dataset and are tested on every tool of the other (handbook 13.1). They read frozen features only, so they need steps 1 and 2
above and nothing else. One fold, four rotations: which source tools choose the epochs. Outcomes of the held-out dataset are read by `transfer` alone.

| # | Command | What it does | Most it can cost |
|---|---|---|---:|
| 1 | `bash slurm/v3_submit.sh plan --dataset to_matwi --wave 2`, then `train` or `train-cores` with the same arguments | Nonastreda to MATWI: `to_matwi`, all factors off, neural only, with report sentences | as the plan says |
| 2 | the same with `--dataset to_nonastreda` | MATWI to Nonastreda, the same four arms | as the plan says |
| 3 | `bash slurm/v3_submit.sh transfer to_matwi to_matwi_n0000 to_matwi_strict to_matwi_reports`, then the arms `to_nonastreda*` | Wear error in µm against two controls from the source tools, order of the states, likelihood of the first reading of at least 110 µm, linear probes with 5, 10 and 20 readings | 2 core-hours each |

The arms `to_qit`, `to_matwi_of3` and `to_nonastreda_of3` are the rotation of three datasets. The queue refuses them until QIT-CEMC is here.

## 10. The rest of the plan

| What | Where | State |
|---|---|---|
| Audited V2.1 reference: 116 arms, finalists | `docs/V21_RUCHE.md`, processors only; same data folder | Ready, not submitted |
| MATWI under V2.1 | `slurm/submit.sh matwi-encode`, `matwi-text`, `matwi-train` | Ready; its licence is unconfirmed, so the data may go only to the owner's own account |
| QIT-CEMC | - | The data are not on the laptop, and the owner's approval is needed |
