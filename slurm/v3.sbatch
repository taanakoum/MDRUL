#!/bin/bash
# One computer of V3 work; submitted by slurm/v3_submit.sh, which says what it costs. The first word is the kind of work:
#   card N mps|plain ARGS   N workers share one graphics card. All elements of all arrays share one queue, so none of them has a list of its own.
#   cores N ARGS            N workers on N processors, for the stages that configs/placement.yaml gives to processors
#   each N CMD ...          CMD N times side by side, with --part i N
#   one CMD ...             CMD once
#   bench-card "N ..."      scripts/v3_bench.py with these numbers of processes, with and without the sharing service of the card
#   bench-cores "N ..."     the same on processors
# Submitting the same command again goes on where it stopped: finished stages are skipped, a stage that was running goes on after its last epoch.
#SBATCH --output=artifacts/slurm/%x-%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --mem-per-cpu=4G
#SBATCH --export=NONE
#SBATCH --propagate=NONE
#SBATCH --signal=B:USR1@600
if [ -z "${SLURM_JOB_ID:-}" ] || [ "$#" -lt 2 ]; then echo "use slurm/v3_submit.sh" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh || exit 2
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 P14_DEVICE=cpu
P14_LEDGER="$(python -B -c 'import experiments.registry, v3.training.tasks as t; t.home().mkdir(parents=True, exist_ok=True); p = t.home() / "exposure.md"; p.touch(); print(p)')" || exit 2
export P14_LEDGER
kind=$1; shift
echo "$kind $* on $(hostname), job $SLURM_JOB_ID element ${SLURM_ARRAY_TASK_ID:-none}, started $(date), commit $(git rev-parse HEAD)"

pids=(); mps=0; watch=""
tell() { for p in "${pids[@]}"; do kill -USR1 "$p" 2>/dev/null; done; }   # ten minutes before the end: write down the running epoch and stop
trap 'echo "the time is nearly over, $(date)"; tell' USR1
finish() { bad=0
  for p in "${pids[@]}"; do
    while :; do wait "$p"; code=$?; if [ "$code" -gt 128 ] && kill -0 "$p" 2>/dev/null; then continue; fi; break; done   # `wait` also returns when the signal arrives
    [ "$code" = 0 ] || bad=1
  done; pids=(); }
start_mps() {
  export CUDA_MPS_PIPE_DIRECTORY="/tmp/mps-$SLURM_JOB_ID" CUDA_MPS_LOG_DIRECTORY="/tmp/mps-log-$SLURM_JOB_ID"
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if nvidia-cuda-mps-control -d; then mps=1; echo "the processes share the card at the same time (MPS)"
  else unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; echo "MPS cannot be started here: the processes take turns on the card"; return 1; fi; }
stop_mps() { if [ "$mps" = 1 ]; then echo quit | nvidia-cuda-mps-control; mps=0; unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY; fi; }
trap 'stop_mps; [ -z "$watch" ] || kill "$watch" 2>/dev/null' EXIT
card() {
  python -B -c 'import torch, sys
if not torch.cuda.is_available(): sys.exit(1)
print("card:", torch.cuda.get_device_name(0), "torch", torch.__version__, float(torch.ones(8, device="cuda").sum()))' || { echo "BAD GPU NODE: $(hostname) has no card that works; the other elements take over its work" >&2; exit 9; }
  nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used,power.draw --format=csv,noheader -l 30 > "artifacts/slurm/card-$SLURM_JOB_ID.csv" & watch=$!
  export P14_DEVICE=cuda; }

case "$kind" in
card)
  n=$1; sharing=$2; shift 2; card
  if [ "$sharing" = mps ]; then start_mps; fi
  for ((i = 0; i < n; i++)); do python -B -W ignore -m experiments.registry run --from P1 --through P9c --device cuda "$@" & pids+=($!); sleep 1; done
  finish
  awk -F', ' '{gsub(/ %/, "", $2); s += $2; k++} END {if (k) printf "the card was busy %.0f %% of the time\n", s / k}' "artifacts/slurm/card-$SLURM_JOB_ID.csv" ;;
cores)
  n=$1; shift
  for ((i = 0; i < n; i++)); do python -B -W ignore -m experiments.registry run --from P1 --through P9c --device cpu "$@" & pids+=($!); done
  finish ;;
each)
  n=$1; shift
  for ((i = 0; i < n; i++)); do "$@" --part "$i" "$n" & pids+=($!); done
  finish ;;
one)
  "$@" & pids+=($!); finish ;;
bench-card)
  numbers=$1; shift; card
  for n in $numbers; do timeout 45m python -B -W ignore scripts/v3_bench.py crowd --device cuda --workers "$n" --label plain "$@" & pids+=($!); finish; done
  if start_mps; then
    for n in $numbers; do [ "$n" = 1 ] || { timeout 45m python -B -W ignore scripts/v3_bench.py crowd --device cuda --workers "$n" --label mps "$@" & pids+=($!); finish; }; done
  fi ;;
bench-cores)
  numbers=$1; shift
  for n in $numbers; do timeout 90m python -B -W ignore scripts/v3_bench.py crowd --device cpu --workers "$n" --label plain "$@" & pids+=($!); finish; done ;;
*) echo "unknown work $kind" >&2; exit 2 ;;
esac
echo "ended $(date), $([ "${bad:-0}" = 0 ] && echo without a failure || echo 'with failures: python -m experiments.registry status')"
exit "${bad:-0}"
