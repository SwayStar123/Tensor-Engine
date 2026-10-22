#!/bin/bash
module --force purge
module load Stages/2026 GCC OpenMPI PyTorch
: "${RELEASE_ROOT:?set RELEASE_ROOT}"
: "${RELEASE_VENV:?set RELEASE_VENV on SCRATCH}"
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
export MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}" | head -1)
case ${SYSTEMNAME:-} in juwelsbooster|juwels|jurecadc|jusuf) MASTER_ADDR=${MASTER_ADDR}i;; esac
export MASTER_PORT=${MASTER_PORT:-29500} NCCL_SOCKET_IFNAME=ib0 GLOO_SOCKET_IFNAME=ib0
export HF_HOME=$RELEASE_ROOT/cache/hf TORCHINDUCTOR_CACHE_DIR=$RELEASE_ROOT/cache/inductor TRITON_HOME=$RELEASE_ROOT/cache/triton
export PYTHONPATH=$REPO
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
  python_cmd=(apptainer exec --nv "$RELEASE_CONTAINER" "$RELEASE_VENV/bin/python")
else
  python_cmd=("$RELEASE_VENV/bin/python")
fi
