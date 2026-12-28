#!/bin/bash
# Prints what a step of V3 would submit and the most it can cost. Submits only with --go, which needs the owner's approval each time.
# docs/V3_RUCHE_RUNBOOK.md explains the order. ARGS are those of `python -m experiments.registry plan`: --wave 1, --dataset matwi, --arms A B, --light, --seeds 0, --folds 0 1.
#   check                         tests, inputs, weights of the encoders, a made-up course on a real card      (1 card, at most 1 h)
#   prefix [matwi]                frozen parts of the encoders for every recording, photo and clause          (17 or 24 x 2 cores, at most 4 h)
#   bench v100|a100|cores         every stage timed, alone and side by side; decides the placement            (1 card or 8 cores, at most 6 h)
#   choose                        table of the measurements and the proposed configs/placement.yaml           (1 core, at most 1 h)
#   plan ARGS                     the graph of stages and its cost in card-hours                              (2 cores, at most 1 h)
#   train E H ARGS                the stages that belong on cards: E cards for at most H hours each
#   train-cores E H ARGS          the stages that belong on processors: E x 8 cores for at most H hours each
#   score ARGS                    tables of scores of every finished arm, not shown                           (8 cores, at most 4 h)
#   study F ARMS                  worth of a photo and the policies for F folds (0-9) of these arms           (F x 4 cores, at most 4 h)
#   deploy ARM                    packet by packet: agreement, time and memory, and the trace of one tool     (4 cores, at most 1 h)
#   deploy-card v100|a100 ARM     the same times on a card that does nothing else                            (1 card, at most 1 h)
#   adapt F ARMS                  few labels of a new tool, every level, for F folds (0-9) of these arms      (F x 4 cores, at most 4 h)
#   responses F ARMS              four copies before every release: worth of news, harm of damage, delay       (F x 4 cores, at most 4 h)
#   contribution F ARMS           what each part has learned and what is lost without it                      (F x 4 cores, at most 4 h)
#   disagreement ARMS             where simulated wear disagrees with the forecast: which agreement arm is eligible  (2 cores, at most 1 h)
#   transfer ARMS                 wear, states, endpoint and probes on a held-out dataset (arms to_matwi, ...)       (2 cores, at most 1 h)
#   panel ARMS                    size, time and memory of finished arms, and their scores at equal time      (1 core, at most 1 h)
#   sweep ARGS                    removes teachers that no run of these ARGS waits for; use the largest set you still want   (1 core, at most 1 h)
#   audit                         reads every stored result: did anything learn from a tool it is judged on?  (1 core, at most 4 h)
#   collect                       one archive of everything new for the laptop                                (1 core, at most 1 h)
cd "$(dirname "$0")/.." || exit 2
go=0; args=()
for a in "$@"; do if [ "$a" = --go ]; then go=1; else args+=("$a"); fi; done
set -- "${args[@]}"
usage() { sed -n 2,23p "$0"; exit 2; }
[ -n "$(git status --porcelain -uno)" ] && { echo "tracked files were changed here; commit on the laptop and pull" >&2; exit 3; }

# value KEY SECTION reads "  KEY: value" below "SECTION:" of the placement file; the login node needs no python for it
place=configs/placement.yaml
value() { [ -f "$place" ] && awk -v s="$2:" -v k="$1:" '/^[^ ]/ {on = ($1 == s)} on && $1 == k {print $2}' "$place"; }
kind_of_card() { [ -f "$place" ] && awk '/^[^ ]/ {on = ($1 == "places:")} on && NF == 2 && $2 != "cpu" {print $2; exit}' "$place"; }
whole() { case "$1" in ''|*[!0-9]*) echo "a whole number is needed, not '$1'" >&2; exit 2 ;; esac; }
card_job() { case "$1" in   # partition, processors and at most so many cards at once
  v100) partition=gpu; cpus=10; most=8 ;;
  a100) partition=gpua100; cpus=8; most=4 ;;
  *) echo "unknown card '$1'" >&2; exit 2 ;; esac; }

step=${1:-}; [ -n "$step" ] || usage; shift
name="mdrul3-$step"
case "$step" in
check)  what="at most 1 GPU-hour"
        cmd=(sbatch --partition=gpu_test --gres=gpu:1 --cpus-per-task=8 --time=01:00:00 slurm/v3.sbatch one python -B scripts/v3_ready.py --card --tests 6) ;;
prefix) case "${1:-}" in
        '')    n=17; module=releases ;;
        matwi) n=24; module=matwi; name="$name-matwi" ;;
        *) usage ;; esac
        what="at most $((8 * n)) core-hours, 0 GPU-hours"
        cmd=(sbatch --partition=cpu_med --array="0-$((n - 1))" --cpus-per-task=2 --mem-per-cpu=8G --time=04:00:00 slurm/v3.sbatch one bash -c 'OMP_NUM_THREADS=2 exec python -B -m "v3.encoders.$1" --part "$SLURM_ARRAY_TASK_ID" "$2"' prefix "$module" "$n") ;;
bench)  hours=6
        case "${1:-}" in
        v100|a100) card_job "$1"; what="at most $hours GPU-hours"; name="$name-$1"
                   cmd=(sbatch --partition="$partition" --gres=gpu:1 --cpus-per-task="$cpus" --time="0$hours:00:00" slurm/v3.sbatch bench-card "1 4 $cpus") ;;
        cores)     what="at most $((8 * 4)) core-hours, 0 GPU-hours"; name="$name-cores"
                   cmd=(sbatch --partition=cpu_med --cpus-per-task=8 --time=04:00:00 slurm/v3.sbatch bench-cores "8 1") ;;
        *) usage ;; esac ;;
choose) what="at most 1 core-hour"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=1 --time=01:00:00 slurm/v3.sbatch one python -B scripts/v3_bench.py choose) ;;
plan)   what="at most 2 core-hours"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=2 --time=01:00:00 slurm/v3.sbatch one python -B -m experiments.registry plan "$@") ;;
train)  whole "${1:-}"; whole "${2:-}"; e=$1; h=$2; shift 2
        card=$(kind_of_card); [ -n "$card" ] || { echo "$place gives no stage to a card (or is missing): run bench and choose first" >&2; exit 3; }
        card_job "$card"
        { [ "$e" -ge 1 ] && [ "$e" -le "$most" ]; } || { echo "at most $most cards of this kind at once" >&2; exit 2; }
        { [ "$h" -ge 1 ] && [ "$h" -le 24 ]; } || { echo "between 1 and 24 hours" >&2; exit 2; }
        n=$(value "$card" workers); [ "$(value "$card" mps)" = true ] && sharing=mps || sharing=plain
        what="at most $((e * h)) GPU-hours ($e x $card, $n workers each, $sharing)"
        cmd=(sbatch --partition="$partition" --array="0-$((e - 1))" --gres=gpu:1 --cpus-per-task="$cpus" --time="$h:00:00" slurm/v3.sbatch card "$n" "$sharing" "$@") ;;
train-cores) whole "${1:-}"; whole "${2:-}"; e=$1; h=$2; shift 2
        [ -f "$place" ] || { echo "$place is missing: run bench and choose first" >&2; exit 3; }
        { [ "$e" -ge 1 ] && [ "$e" -le 125 ]; } || { echo "at most 125 elements of 8 cores" >&2; exit 2; }
        { [ "$h" -ge 1 ] && [ "$h" -le 4 ]; } || { echo "between 1 and 4 hours on cpu_med" >&2; exit 2; }
        what="at most $((8 * e * h)) core-hours, 0 GPU-hours"
        cmd=(sbatch --partition=cpu_med --array="0-$((e - 1))" --cpus-per-task=8 --time="0$h:00:00" slurm/v3.sbatch cores 8 "$@") ;;
score)  what="at most 32 core-hours, 0 GPU-hours. This is a look at inner scores; the ledger beside the results records it"
        cmd=(sbatch --partition=cpu_med --cpus-per-task=8 --time=04:00:00 slurm/v3.sbatch each 8 python -B -W ignore -m experiments.registry score "$@") ;;
study)  whole "${1:-}"; f=$1; shift; [ "$#" -ge 1 ] || usage
        what="at most $((16 * f)) core-hours, 0 GPU-hours"
        cmd=(sbatch --partition=cpu_med --array="0-$((f - 1))" --cpus-per-task=4 --time=04:00:00 slurm/v3.sbatch each 4 python -B -W ignore -m v3.decisions.study "$@" --element) ;;
deploy) [ "$#" -eq 1 ] || usage
        what="at most 4 core-hours, 0 GPU-hours"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=4 --time=01:00:00 slurm/v3.sbatch one bash -c 'python -B -W ignore -m v3.evaluation.deployment "$1" --device cpu && exec python -B -W ignore -m v3.evaluation.trace "$1"' deploy "$1") ;;
deploy-card) [ "$#" -eq 2 ] || usage; card_job "$1"; [ "$1" = v100 ] && partition=gpu_test
        what="at most 1 GPU-hour"
        cmd=(sbatch --partition="$partition" --gres=gpu:1 --cpus-per-task="$cpus" --time=01:00:00 slurm/v3.sbatch one python -B -W ignore -m v3.evaluation.deployment "$2" --device cuda) ;;
adapt)  whole "${1:-}"; f=$1; shift; [ "$#" -ge 1 ] || usage
        what="at most $((16 * f)) core-hours, 0 GPU-hours. This is a look at wear readings of the support tools; the ledger beside the results records it"
        cmd=(sbatch --partition=cpu_med --array="0-$((f - 1))" --cpus-per-task=4 --time=04:00:00 slurm/v3.sbatch each 4 python -B -W ignore -m v3.evaluation.adaptation "$@" --element) ;;
responses|contribution) whole "${1:-}"; f=$1; shift; [ "$#" -ge 1 ] || usage
        what="at most $((16 * f)) core-hours, 0 GPU-hours. This is a look at inner scores; the ledger beside the results records it"
        cmd=(sbatch --partition=cpu_med --array="0-$((f - 1))" --cpus-per-task=4 --time=04:00:00 slurm/v3.sbatch each 4 python -B -W ignore -m "v3.evaluation.$step" "$@" --element) ;;
disagreement|transfer) [ "$#" -ge 1 ] || usage
        what="at most 2 core-hours. This is a look at outcomes; the ledger beside the results records it"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=2 --time=01:00:00 slurm/v3.sbatch one python -B -W ignore -m "v3.evaluation.$step" "$@") ;;
panel)  [ "$#" -ge 1 ] || usage
        what="at most 1 core-hour"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=1 --time=01:00:00 slurm/v3.sbatch one python -B -W ignore -m v3.evaluation.panel "$@") ;;
sweep)  what="at most 1 core-hour"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=1 --mem-per-cpu=8G --time=01:00:00 slurm/v3.sbatch one python -B -m experiments.registry sweep "$@") ;;
audit)  what="at most 4 core-hours"
        cmd=(sbatch --partition=cpu_med --cpus-per-task=1 --mem-per-cpu=8G --time=04:00:00 slurm/v3.sbatch one python -B -m experiments.registry audit --require-exclusion-closure) ;;
collect) what="at most 1 core-hour"
        cmd=(sbatch --partition=cpu_short --cpus-per-task=1 --time=01:00:00 slurm/v3.sbatch one python -B -m experiments.registry collect) ;;
*)      usage ;;
esac
cmd=("${cmd[0]}" --job-name="$name" "${cmd[@]:1}")
echo "cost: $what"
printf 'command:'; printf ' %q' "${cmd[@]}"; echo
if [ "$go" = 0 ]; then echo "nothing was submitted; add --go after the owner approved this step"; exit 0; fi
if squeue -u "$USER" -h -o %j | grep -qx "$name"; then echo "a job $name is already queued or running" >&2; exit 3; fi
mkdir -p artifacts/slurm   # a job whose log folder is missing dies without a log
"${cmd[@]}"
