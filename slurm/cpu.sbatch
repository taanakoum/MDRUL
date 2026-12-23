#!/bin/bash
# One command on a CPU node. Submitted by slurm/submit.sh only.
#SBATCH --job-name=mdrul-cpu
#SBATCH --output=artifacts/slurm/%x-%j.out
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=4G
#SBATCH --time=01:00:00
#SBATCH --export=NONE
#SBATCH --propagate=NONE
if [ -z "${SLURM_JOB_ID:-}" ] || [ "$#" -eq 0 ]; then echo "use slurm/submit.sh" >&2; exit 2; fi
cd "$SLURM_SUBMIT_DIR" || exit 2
source slurm/env.sh
set -eo pipefail
echo "job $SLURM_JOB_ID ($SLURM_JOB_NAME) on $(hostname), started $(date), commit $(git rev-parse HEAD)"
echo "command: $*"
"$@"
echo "finished $(date)"
