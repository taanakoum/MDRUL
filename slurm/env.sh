# Loads the existing p14 environment on Ruche for MDRUL. Nothing is ever installed into it.
#   source slurm/env.sh
if ! type module >/dev/null 2>&1; then source /etc/profile; fi
module purge
module load "${CONDA_MODULE:-anaconda3/2023.09-0/none-none}"
source activate "${CONDA_ENV:-p14}"
if [ -z "${WORKDIR:-}" ]; then echo "WORKDIR is not set (Ruche defines it at login)." >&2; return 1 2>/dev/null || exit 1; fi
export HF_HOME="$WORKDIR/hf_cache" HF_HUB_CACHE="$WORKDIR/hf_cache/hub"
if [ -n "${SLURM_JOB_ID:-}" ]; then export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1; fi  # compute nodes have no internet
export PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 P14_DEVICE="${P14_DEVICE:-cpu}"
export P14_THREADS="${P14_THREADS:-2}"
export OMP_NUM_THREADS="$P14_THREADS" MKL_NUM_THREADS="$P14_THREADS" OPENBLAS_NUM_THREADS="$P14_THREADS"
