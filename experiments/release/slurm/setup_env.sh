#!/bin/bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run setup_env.sh from the repository" >&2; exit 1; }
source "$repo/experiments/release/slurm/env.sh"
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
    apptainer exec "$RELEASE_CONTAINER" python -m venv --system-site-packages "$RELEASE_VENV"
else
    python -m venv --system-site-packages "$RELEASE_VENV"
fi
"${release_python[@]}" -m pip install numpy scipy highspy matplotlib pyarrow tokenizers huggingface_hub safetensors
"${release_python[@]}" -m pip install -e "$REPO" --no-deps
