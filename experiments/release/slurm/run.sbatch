#!/bin/bash
#SBATCH --partition=booster
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
set -uo pipefail
source "$(dirname "$0")/env.sh"
list=$1
config=$(sed -n "$((SLURM_ARRAY_TASK_ID+1))p" "$list")
run=$RELEASE_ROOT/runs/$("${python_cmd[@]}" -c 'import json,sys; print(json.load(open(sys.argv[1]))["name"])' "$config")
[[ -f $run/final.json ]] && exit 0
trap 'mkdir -p "$run"; touch "$run/STOP"' USR1
runner=("${python_cmd[@]}")
[[ -n ${RELEASE_CONTAINER:-} ]] && runner=(apptainer exec --nv "$RELEASE_CONTAINER" "$RELEASE_VENV/bin/python")
srun env -u CUDA_VISIBLE_DEVICES "${runner[@]}" -m torch.distributed.run --nproc_per_node=gpu --nnodes="$SLURM_JOB_NUM_NODES" --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" -m experiments.release.train "$config" &
pid=$!; wait $pid; code=$?
if [[ $code == 3 ]]; then
  scontrol requeue "${SLURM_ARRAY_JOB_ID:+${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}}${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}"
  exit 0
fi
exit "$code"
