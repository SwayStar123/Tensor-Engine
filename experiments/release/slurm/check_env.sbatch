#!/bin/bash
#SBATCH --partition=develbooster
#SBATCH --nodes=2
#SBATCH --gres=gpu:4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=72
#SBATCH --time=00:30:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"
srun env -u CUDA_VISIBLE_DEVICES "${release_python[@]}" -m torch.distributed.run \
    --nproc_per_node=gpu --nnodes=2 --rdzv_id="$SLURM_JOB_ID" --rdzv_backend=c10d \
    --rdzv_endpoint="$MASTER_ADDR:$MASTER_PORT" -m experiments.release.check_env
