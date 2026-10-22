#!/bin/bash
set -euo pipefail
dry=false
[[ ${1:-} == --dry-run ]] && dry=true
root=${RELEASE_ROOT:-$(git rev-parse --show-toplevel)/results/release}
export RELEASE_ROOT=$root
python -m experiments.release.sweep --variant small --stage W --phase bench
mapfile -t lists < <(find "$root/configs/small" -name 'W-bench-n*.list' -print)
if $dry; then
    count=$(cat "${lists[@]}" | awk 'NF' | wc -l)
    echo "stage1b bench: $count tasks; environment and requeue: 2 jobs"
else
    env_job=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=develbooster --nodes=2 \
        experiments/release/slurm/check_env.sbatch)
    echo "environment: $env_job"
    for list in "${lists[@]}"; do
        count=$(awk 'NF' "$list" | wc -l)
        job=$(sbatch --parsable --account="$ACCOUNT" --array="0-$((count - 1))" \
            experiments/release/slurm/pack.sbatch "$list" 1)
        echo "bench: $job"
    done
fi
echo "collect: python -m experiments.release.collect --stage 1b --root $root"
