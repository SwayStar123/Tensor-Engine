#!/bin/bash
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
# the whole node: 4 x 72 Grace cores (assumed; check_env reports the mask)
#SBATCH --cpus-per-task=288
#SBATCH --time=04:00:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1    # one thread per worker
"${release_python[@]}" -m experiments.release.preprocess tokenize --src "$RELEASE_ROOT/source" --out "$RELEASE_ROOT/data" --tokenizer gpt2 --workers "$(nproc)"
"${release_python[@]}" -m experiments.release.preprocess verify --data "$RELEASE_ROOT/data"
