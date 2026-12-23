#!/bin/bash
# Prints what a step would submit and what it costs. Submits only with --go, which needs the owner's approval each time.
#   bash slurm/submit.sh check                 all tests, manifest and environment      (8 cores, at most 1 h)
#   bash slurm/submit.sh parity                step 2: original against wrapper, 20 fits (8 cores, at most 4 h)
#   bash slurm/submit.sh extract               features of the main cohort              (4 cores, at most 4 h)
#   bash slurm/submit.sh bench                 one complete role of wp09_A1, timed      (8 cores, at most 1 h)
#   bash slurm/submit.sh plan NAME ELEMENTS    an existing plan of training.jobs        (8 cores x ELEMENTS, at most 4 h each)
cd "$(dirname "$0")/.." || exit 2
go=0; args=()
for a in "$@"; do if [ "$a" = --go ]; then go=1; else args+=("$a"); fi; done
set -- "${args[@]}"
if [ -n "$(git status --porcelain -uno)" ]; then echo "tracked files were changed here; commit on the laptop and pull" >&2; exit 3; fi
case "${1:-}" in
check)   what="at most 8 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-check slurm/cpu.sbatch bash -c 'python -B scripts/build_manifest.py --check && python -B scripts/run_tests.py --jobs 4') ;;
parity)  what="at most 32 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-parity --partition=cpu_med --time=04:00:00 slurm/cpu.sbatch bash -c
              'for s in prepare inputs "fits --workers 3" scores compare; do python -B scripts/run_parity.py $s || exit 1; done') ;;
extract) what="at most 16 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-extract --partition=cpu_med --time=04:00:00 --cpus-per-task=4 --mem-per-cpu=8G slurm/cpu.sbatch bash -c
              'for part in force image text; do python -B -m data.features $part --threads 4; done') ;;
bench)   what="at most 8 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-bench slurm/cpu.sbatch python -B -m training.refit wp09_A1 0 inner0) ;;
plan)    name=${2:?plan name}; n=${3:?number of elements}
         what="at most $((n * 32)) core-hours, 0 GPU-hours (limit of 4 h x 8 cores x $n elements)"
         cmd=(sbatch --job-name="mdrul-$name" --array="0-$((n - 1))%30" slurm/fits.sbatch "$name") ;;
*)       sed -n 2,8p "$0"; exit 2 ;;
esac
echo "cost: $what"
printf 'command:'; printf ' %q' "${cmd[@]}"; echo
if [ "$go" = 0 ]; then echo "nothing was submitted; add --go after the owner approved this step"; exit 0; fi
if squeue -u "$USER" -h -o %j | grep -q "^mdrul-"; then echo "an mdrul job is already queued or running" >&2; exit 3; fi
mkdir -p artifacts/slurm   # a job whose log folder is missing dies without a log
"${cmd[@]}"
