#!/bin/bash
# Prints what a step would submit and what it costs. Submits only with --go, which needs the owner's approval each time.
#   bash slurm/submit.sh check                 all tests, manifest and environment      (8 cores, at most 1 h)
#   bash slurm/submit.sh parity                step 2: original against wrapper, 20 fits (8 cores, at most 4 h)
#   bash slurm/submit.sh extract               features of the main cohort              (4 cores, at most 4 h)
#   bash slurm/submit.sh bench                 one complete role of wp09_A1, timed      (8 cores, at most 1 h)
#   bash slurm/submit.sh plan NAME ELEMENTS    an existing plan of training.jobs        (8 cores x ELEMENTS, at most 4 h each)
#   bash slurm/submit.sh v21-check             V2.1: tests, inputs and one short training  (8 cores, at most 1 h)
#   bash slurm/submit.sh v21-bench             V2.1: the reference arm on one role, timed   (8 cores, at most 1 h)
#   bash slurm/submit.sh v21-wave W            V2.1: every arm up to wave W, 10 folds x 4 rotations (40 x 8 cores, at most 4 h each)
#   bash slurm/submit.sh v21-arms "A B" "0 1 2" 9   V2.1 finalists: arms, seeds, nine rotations (90 x 8 cores, at most 4 h each)
#   bash slurm/submit.sh v21-refit "A B" "0 1 2"    V2.1 finalists: refits on nine tools, a look at the test tools (10 x 8 cores)
#   bash slurm/submit.sh matwi-encode          MATWI: frozen encoders on the packed windows and photos (17 x 1 core, at most 4 h each)
#   bash slurm/submit.sh matwi-text            MATWI: report sentences, after matwi-encode      (4 cores, at most 1 h)
#   bash slurm/submit.sh matwi-train "A B"     MATWI: arms on 5 folds x 4 rotations             (20 x 8 cores, at most 4 h each)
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
v21-check) what="at most 8 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-v21-check slurm/cpu.sbatch bash -c 'export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1; python -B scripts/build_manifest.py --check && python -B scripts/v21_ready.py --train && python -B scripts/run_tests.py v21 --jobs 8') ;;
v21-bench) what="at most 8 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-v21-bench --array=0-0 --time=01:00:00 --partition=cpu_short slurm/v21.sbatch 4 0 0 full) ;;
v21-wave) w=${2:?wave}; what="at most 1280 core-hours, 0 GPU-hours (limit of 4 h x 8 cores x 40 elements); docs/V21_RUCHE.md has the expected cost"
         cmd=(sbatch --job-name="mdrul-v21-wave$w" --array=0-39 slurm/v21.sbatch 4 0 "$w") ;;
v21-arms) what="at most 2880 core-hours, 0 GPU-hours (limit of 4 h x 8 cores x 90 elements)"
         cmd=(sbatch --job-name=mdrul-v21-final --array=0-89%45 slurm/v21.sbatch "${4:-9}" "${3:?seeds}" 0 ${2:?arms}) ;;
v21-refit) what="at most 320 core-hours, 0 GPU-hours (limit of 4 h x 8 cores x 10 elements). This is a look at the test tools"
         cmd=(sbatch --job-name=mdrul-v21-refit --array=0-9 slurm/v21.sbatch refit "${3:?seeds}" 0 ${2:?arms}) ;;
matwi-encode) what="at most 68 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-matwi-encode --array=1-17 --cpus-per-task=1 --mem-per-cpu=8G --partition=cpu_med --time=04:00:00 slurm/matwi.sbatch encode) ;;
matwi-text) what="at most 4 core-hours, 0 GPU-hours"
         cmd=(sbatch --job-name=mdrul-matwi-text --cpus-per-task=4 --mem-per-cpu=8G slurm/cpu.sbatch python -B -m v21.matwi.features text) ;;
matwi-train) what="at most 640 core-hours, 0 GPU-hours (limit of 4 h x 8 cores x 20 elements)"
         cmd=(sbatch --job-name=mdrul-matwi-train --array=0-19 slurm/matwi.sbatch train ${2:?arms}) ;;
*)       sed -n 2,16p "$0"; exit 2 ;;
esac
echo "cost: $what"
printf 'command:'; printf ' %q' "${cmd[@]}"; echo
if [ "$go" = 0 ]; then echo "nothing was submitted; add --go after the owner approved this step"; exit 0; fi
if squeue -u "$USER" -h -o %j | grep -q "^mdrul-"; then echo "an mdrul job is already queued or running" >&2; exit 3; fi
mkdir -p artifacts/slurm   # a job whose log folder is missing dies without a log
"${cmd[@]}"
