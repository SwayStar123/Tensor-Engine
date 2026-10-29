#!/bin/bash
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"
"${release_python[@]}" -m experiments.release.analyze --root "$RELEASE_ROOT" --variant "${1:?usage: reference.sbatch VARIANT}" \
    --reference-gpt2 "$RELEASE_ROOT/source" --data "$RELEASE_ROOT/data"
