#!/bin/bash
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run setup_env.sh from the repository" >&2; exit 1; }
source "$repo/experiments/release/slurm/env.sh"
build_isolation=()
if [[ -n ${RELEASE_CONTAINER:-} ]]; then
    apptainer exec "$RELEASE_CONTAINER" python -m venv --clear --system-site-packages "$RELEASE_VENV"
    build_isolation=(--no-build-isolation)    # the image's PIP_CONSTRAINT would apply to an isolated build env; release.def checked setuptools
else
    python -m venv --clear --system-site-packages "$RELEASE_VENV"
fi
# pip may not replace the module's torch or numpy (a CPU or x86 wheel would shadow them); a conflict fails here instead
constraints=$(mktemp)
trap 'rm -f "$constraints"' EXIT
"${release_python[@]}" -c 'import numpy, torch; print(f"torch=={torch.__version__}\nnumpy=={numpy.__version__}")' > "$constraints"
# -c adds to the image's PIP_CONSTRAINT, which inside the container would override one exported here
"${release_python[@]}" -m pip install --only-binary :all: -c "$constraints" -r "$repo/experiments/release/slurm/requirements.txt"
"${release_python[@]}" -m pip install -e "$repo" --no-deps "${build_isolation[@]}"
