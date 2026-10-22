#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
  apptainer exec "$RELEASE_CONTAINER" python -m venv --system-site-packages "$RELEASE_VENV"
else
  python -m venv --system-site-packages "$RELEASE_VENV"
fi
"${python_cmd[@]}" -m pip install numpy scipy highspy matplotlib pyarrow tokenizers huggingface_hub safetensors
"${python_cmd[@]}" -m pip install -e "$REPO" --no-deps
