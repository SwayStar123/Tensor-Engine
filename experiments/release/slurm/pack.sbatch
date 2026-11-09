#!/bin/bash
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
# the whole node: 4 x 72 Grace cores (assumed; check_env reports the mask)
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --signal=B:USR1@600
#SBATCH --time=12:00:00
#SBATCH --requeue
set -uo pipefail

wait_for_child() {
    local child=$1 status
    while true; do
        wait "$child"
        status=$?
        if ! kill -0 "$child" 2>/dev/null; then
            return "$status"
        fi
    done
}

source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh" || exit 1
source "$SLURM_SUBMIT_DIR/experiments/release/slurm/requeue.sh"
# each element checks its node's install and GPUs (no release data needed) before starting tasks, and never requeues
"${release_python[@]}" -m experiments.release.check_env --preflight env --gpu || {
    echo "environment preflight failed on $(hostname): no task started" >&2
    exit 1
}
list=${1:?usage: pack.sbatch LIST [TASKS_PER_NODE [OFFSET]]}
[[ -f $list ]] || { echo "task list not found: $list" >&2; exit 1; }
per_node=${2:-4}
element=$((${3:-0} + ${SLURM_ARRAY_TASK_ID:-0}))    # OFFSET: this array's first element, a list split within MaxArraySize
name=$(basename "$list")
name=${name%.*}
logdir=${RELEASE_ROOT:?}/logs/$name
mkdir -p "$logdir"

mapfile -t selected < <("${release_python[@]}" - "$list" "$element" "$per_node" <<'PY'
import sys
from experiments.release.pack import commands
for number, command in commands(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])):
    print(f"{number}\t{command}")
PY
)

[[ ${#selected[@]} -gt 0 ]] || { echo "no tasks for element $element in $list" >&2; exit 1; }

pids=()
numbers=()
forward() {
    for pid in "${pids[@]}"; do
        kill -USR1 -- "-$pid" 2>/dev/null || true
    done
}
trap forward USR1

for slot in "${!selected[@]}"; do
    number=${selected[$slot]%%$'\t'*}
    command=${selected[$slot]#*$'\t'}
    (cd "$REPO" && export CUDA_VISIBLE_DEVICES=$slot && exec setsid bash -c "exec $command") >"$logdir/$number.log" 2>&1 &
    pids+=("$!")
    numbers+=("$number")
done

codes=()
for pid in "${pids[@]}"; do
    wait_for_child "$pid"
    codes+=("$?")
done
decision=$("${release_python[@]}" - "${codes[@]}" <<'PY'
import sys
from experiments.release.pack import outcome
print(outcome([int(value) for value in sys.argv[1:]]))
PY
)
for i in "${!codes[@]}"; do
    if (( codes[i] != 0 && codes[i] != 3 )); then
        echo "${numbers[$i]} exit ${codes[$i]}" >>"$logdir/failed.txt"
    fi
done
if [[ $decision == failed ]]; then
    exit 1
fi
if [[ $decision == requeue ]]; then
    if [[ -n ${SLURM_ARRAY_JOB_ID:-} ]]; then
        target=${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}
    else
        target=$SLURM_JOB_ID
    fi
    request_requeue "$target" || exit 1
fi
