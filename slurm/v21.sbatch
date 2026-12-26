#!/bin/bash
# One array element of V2.1: all jobs of one fold and one rotation, on one computer, eight at a time with one thread each.
# Arms that share their first stages then share the work, and the locks that see to it hold on one computer only.
# Finished stages are skipped, so submitting the same command again continues where it stopped.
#   sbatch --array=... slurm/v21.sbatch ROTATIONS "SEEDS" WAVE [ARM ...]      ROTATIONS: 4, 9 or refit; WAVE 0: only the named arms
#SBATCH --job-name=mdrul-v21
#SBATCH --output=artifacts/slurm/%x-%A_%a.out
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -lt 3 ]; then echo "use slurm/submit.sh" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
rotations=$1; seeds=$2; wave=$3; shift 3
if [ "$rotations" = refit ]; then
  what=(--folds "$SLURM_ARRAY_TASK_ID" --rotations 9 --refit)
else
  what=(--folds "$((SLURM_ARRAY_TASK_ID / rotations))" --only "$((SLURM_ARRAY_TASK_ID % rotations))" --rotations "$rotations")
fi
if [ "$wave" != 0 ]; then what+=(--wave "$wave"); fi
echo "element $SLURM_ARRAY_TASK_ID on $(hostname), started $(date), commit $(git rev-parse HEAD): $* ${what[*]} seeds $seeds"
pids=()
for i in 1 2 3 4 5 6 7 8; do
  python -B -W ignore -m v21.training.runs work "$@" --seeds $seeds "${what[@]}" --free-gb 1 &
  pids+=($!)
done
bad=0
for p in "${pids[@]}"; do wait "$p" || bad=1; done
echo "finished $(date), $([ $bad = 0 ] && echo all jobs done || echo some jobs failed, see failed.txt in their folders)"
exit $bad
