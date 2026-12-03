#!/bin/bash
#SBATCH --partition=booster
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
# the whole node: 4 x 72 Grace cores (assumed; check_env reports the mask)
#SBATCH --cpus-per-task=288
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
set -uo pipefail

requeue_target() {
    if [[ -n ${SLURM_ARRAY_JOB_ID:-} ]]; then
        printf '%s_%s\n' "$SLURM_ARRAY_JOB_ID" "${SLURM_ARRAY_TASK_ID:?array task id missing}"
    else
        printf '%s\n' "${SLURM_JOB_ID:?job id missing}"
    fi
}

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

# torchrun exits 1 when a worker exits 3, so the trainer's REQUEUE marker, not the exit code, asks for a requeue.
finish() {
    local run=$1 code=$2
    if [[ -f $run/REQUEUE ]]; then
        rm -f "$run/REQUEUE"
        request_requeue "$(requeue_target)"
        return
    fi
    return "$code"
}

main() {
    source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh" || return 1
    source "$SLURM_SUBMIT_DIR/experiments/release/slurm/requeue.sh"
    local list=${1:?usage: run.sbatch LIST [OFFSET]} config fields run name ranks pid code index
    [[ -f $list ]] || { echo "task list not found: $list (stage1b.sh / advance.sh write it)" >&2; return 1; }
    index=$((${2:-0} + ${SLURM_ARRAY_TASK_ID:-0}))    # OFFSET: this array's first line, a list split within MaxArraySize
    config=$(sed -n "$((index + 1))p" "$list")
    [[ -n $config ]] || { echo "no config for array index $index in $list" >&2; return 1; }
    # before any side effect: torch's import creates the inductor cache, so authorization runs without the release's
    env -u TORCHINDUCTOR_CACHE_DIR -u TRITON_HOME -u HF_HOME \
        "${release_python[@]}" -m experiments.release.gates --authorize "$config" --root "$RELEASE_ROOT" || return 1
    fields=$("${release_python[@]}" -c 'import sys
from experiments.release.config import RunConfig
c = RunConfig.load(sys.argv[1])
print(c.name, c.ranks_per_node)' "$config") || return 1    # torchrun starts the ranks the config names
    read -r name ranks <<<"$fields"
    run=$RELEASE_ROOT/runs/$name
    if [[ -f $run/final.json ]]; then    # a kill while the trainer pruned leaves ckpt/: the trainer alone prunes it and exits before any collective
        "${release_python[@]}" -m experiments.release.train "$config"
        return
    fi
    mkdir -p "$run"
    rm -f "$run/REQUEUE"
    trap 'touch "$run/STOP"' USR1
    srun env -u CUDA_VISIBLE_DEVICES "${release_python[@]}" -m torch.distributed.run \
        --nproc_per_node="$ranks" --nnodes="$SLURM_JOB_NUM_NODES" --rdzv_id="$SLURM_JOB_ID" \
        --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" \
        -m experiments.release.train "$config" &
    pid=$!
    wait_for_child "$pid"
    code=$?
    finish "$run" "$code"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
    main "$@"
fi
