#!/bin/bash
# One array element: 4 fits side by side with 2 threads each. Finished fits are skipped, so resubmitting resumes.
#SBATCH --job-name=mdrul-fits
#SBATCH --output=artifacts/slurm/%x-%A_%a.out
#SBATCH --partition=cpu_med
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=04:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
if [ -z "${SLURM_ARRAY_TASK_ID:-}" ] || [ "$#" -ne 1 ]; then echo "use slurm/submit.sh" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
echo "element $SLURM_ARRAY_TASK_ID of plan $1 on $(hostname), started $(date), commit $(git rev-parse HEAD)"
python -B -m training.jobs run --name "$1" --element "$SLURM_ARRAY_TASK_ID" --workers 4
echo "finished $(date)"
