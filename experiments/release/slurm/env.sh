#!/bin/bash
module --force purge
module load Stages/2026 GCC OpenMPI PyTorch
: "${RELEASE_ROOT:?set RELEASE_ROOT}"
: "${RELEASE_VENV:?set RELEASE_VENV on SCRATCH}"
if [[ -n ${SLURM_JOB_ID:-} ]]; then
    : "${SLURM_SUBMIT_DIR:?Slurm did not set SLURM_SUBMIT_DIR}"
    REPO=$(cd "$SLURM_SUBMIT_DIR" && git rev-parse --show-toplevel) || {
        echo "SLURM_SUBMIT_DIR is not inside the Tensor-Engine repository: $SLURM_SUBMIT_DIR" >&2
        return 1 2>/dev/null || exit 1
    }
else
    REPO=$(git rev-parse --show-toplevel) || {
        echo "run this command from the Tensor-Engine repository" >&2
        return 1 2>/dev/null || exit 1
    }
fi
[[ -f $REPO/experiments/release/PROTOCOL.md ]] || {
    echo "repository root does not contain experiments/release/PROTOCOL.md: $REPO" >&2
    return 1 2>/dev/null || exit 1
}
export MASTER_ADDR
MASTER_ADDR=$(scontrol show hostnames "${SLURM_JOB_NODELIST:-$(hostname)}" | head -1)
case ${SYSTEMNAME:-} in
    juwelsbooster|juwels|jurecadc|jusuf) MASTER_ADDR=${MASTER_ADDR}i ;;
esac
export MASTER_PORT=${MASTER_PORT:-29500}
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export HF_HOME=$RELEASE_ROOT/cache/hf
export TORCHINDUCTOR_CACHE_DIR=$RELEASE_ROOT/cache/inductor
export TRITON_HOME=$RELEASE_ROOT/cache/triton
export PYTHONPATH=$REPO
export PATH=$RELEASE_VENV/bin:$PATH
mkdir -p "$HF_HOME" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_HOME"
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
    release_python=(apptainer exec --nv "$RELEASE_CONTAINER" "$RELEASE_VENV/bin/python")
else
    release_python=("$RELEASE_VENV/bin/python")
fi
