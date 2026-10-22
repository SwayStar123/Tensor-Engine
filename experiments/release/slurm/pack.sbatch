#!/bin/bash
#SBATCH --gres=gpu:4
#SBATCH --signal=B:USR1@600
#SBATCH --time=12:00:00
set -uo pipefail

list=$1
per_node=${2:-4}
repo=$(git rev-parse --show-toplevel)
source "$repo/experiments/release/slurm/env.sh"
name=$(basename "$list")
name=${name%.*}
logdir=${RELEASE_ROOT:?}/logs/$name
mkdir -p "$logdir"

mapfile -t selected < <(python - "$list" "${SLURM_ARRAY_TASK_ID:-0}" "$per_node" <<'PY'
import sys
from experiments.release.pack import commands
for number, command in commands(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])):
    print(f"{number}\t{command}")
PY
)

pids=()
numbers=()
forward() {
    for pid in "${pids[@]}"; do kill -USR1 "$pid" 2>/dev/null || true; done
}
trap forward USR1

for slot in "${!selected[@]}"; do
    number=${selected[$slot]%%$'\t'*}
    command=${selected[$slot]#*$'\t'}
    # JSC allocates whole nodes; plain children preserve one stable GPU each, unlike nested srun/NCCL steps.
    (cd "$repo" && CUDA_VISIBLE_DEVICES=$slot bash -lc "$command") >"$logdir/$number.log" 2>&1 &
    pids+=("$!")
    numbers+=("$number")
done

codes=()
for pid in "${pids[@]}"; do
    wait "$pid"
    codes+=("$?")
done
decision=$(python - "${codes[@]}" <<'PY'
import sys
from experiments.release.pack import outcome
print(outcome([int(value) for value in sys.argv[1:]]))
PY
)
if [[ $decision == failed ]]; then
    for i in "${!codes[@]}"; do
        if (( codes[i] != 0 && codes[i] != 3 )); then
            echo "${numbers[$i]} exit ${codes[$i]}" >>"$logdir/failed.txt"
        fi
    done
    exit 1
fi
if [[ $decision == requeue ]]; then
    scontrol requeue "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
fi
