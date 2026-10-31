#!/bin/bash
# Login node only (compute nodes have no internet): stage CIFAR-10 under $HDIT_ROOT/data.
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run stage_data.sh from the repository" >&2; exit 1; }
source "$repo/experiments/hdit_jupiter/slurm/env.sh"
cd "$repo"
"${release_python[@]}" -m experiments.hdit_jupiter.data --out "$(dirname "$HDIT_DATA")"
