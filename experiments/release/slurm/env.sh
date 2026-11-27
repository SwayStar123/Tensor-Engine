#!/bin/bash
# Sets the release environment and writes nothing (run.sbatch sources it before `gates --authorize`); the caches below
# are created by the libraries that use them (torch's import creates the inductor one).
nounset=false
[[ $- == *u* ]] && nounset=true
set +u    # the JSC module scripts read unset variables
module --force purge
if [[ -n ${RELEASE_CONTAINER:-} ]]; then    # the container brings its own torch: the host module's must not reach it through the inherited env
    unset PYTHONPATH
    export PYTHONNOUSERSITE=1    # Apptainer mounts $HOME, so a ~/.local torch would otherwise shadow the image's
else
    module load Stages/2026 GCC OpenMPI PyTorch
fi
$nounset && set -u
for variable in RELEASE_ROOT RELEASE_VENV; do
    [[ -n ${!variable:-} ]] || {
        echo "$variable is not set: export $variable=<a directory on \$SCRATCH>" >&2
        return 1 2>/dev/null || exit 1
    }
done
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
[[ -n ${SLURM_CPUS_PER_TASK:-} ]] && export SRUN_CPUS_PER_TASK=$SLURM_CPUS_PER_TASK    # srun no longer inherits it (Slurm >= 22.05)
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
if [[ -n ${SLURM_JOB_ID:-} ]]; then    # compute nodes have no internet; only the login-node download uses the Hub
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
export HF_HOME=$RELEASE_ROOT/cache/hf
export TE_DATA=$RELEASE_ROOT/p06/data TE_BASES=$RELEASE_ROOT/p06/bases    # P0.6 inputs, apart from the release tokens in data/
export TORCHINDUCTOR_CACHE_DIR=$RELEASE_ROOT/cache/inductor
export TRITON_HOME=$RELEASE_ROOT/cache/triton
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export PATH=$RELEASE_VENV/bin:$PATH
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
    release_python=(apptainer exec --nv "$RELEASE_CONTAINER" "$RELEASE_VENV/bin/python")
else
    release_python=("$RELEASE_VENV/bin/python")
fi
printf -v python_command '%q ' "${release_python[@]}"
python_command=${python_command% }    # the interpreter as one shell-quoted prefix of a task line
