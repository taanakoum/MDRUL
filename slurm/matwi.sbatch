#!/bin/bash
# MATWI under V2.1. encode: one tool per element. train ARM ...: one fold and rotation per element, eight jobs side by side.
# Finished files are skipped, so submitting the same command again continues. Submitted by slurm/submit.sh only.
#SBATCH --job-name=mdrul-matwi
#SBATCH --output=artifacts/slurm/%x-%A_%a.out
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -lt 1 ]; then echo "use slurm/submit.sh" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
what=$1; shift; i=$SLURM_ARRAY_TASK_ID
echo "$what $i on $(hostname), started $(date), commit $(git rev-parse HEAD): $*"
if [ "$what" = encode ]; then
  exec python -B -W ignore -m v21.matwi.features force damage image --tools "$(printf 'Set%02d' "$i")"
fi
pids=(); bad=0
for _ in 1 2 3 4 5 6 7 8; do
  python -B -W ignore -m v21.matwi.runs work "$@" --folds "$((i / 4))" --only "$((i % 4))" --free-gb 1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || bad=1; done
echo "finished $(date), $([ $bad = 0 ] && echo all jobs done || echo some jobs failed, see failed.txt in their folders)"
exit $bad
