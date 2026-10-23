#!/bin/bash
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --cpus-per-task=72
#SBATCH --time=04:00:00
set -euo pipefail
source "${SLURM_SUBMIT_DIR:?}/experiments/release/slurm/env.sh"
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1    # one thread per worker, not 72 threads in each of 72 workers
"${release_python[@]}" -m experiments.release.preprocess tokenize --src "$RELEASE_ROOT/source" --out "$RELEASE_ROOT/data" --tokenizer gpt2 --workers 72
"${release_python[@]}" -m experiments.release.preprocess verify --data "$RELEASE_ROOT/data"
