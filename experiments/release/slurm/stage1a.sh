#!/bin/bash
set -euo pipefail
dry=false
[[ ${1:-} == --dry-run ]] && dry=true
root=${RELEASE_ROOT:-$(git rev-parse --show-toplevel)/results/release}
export RELEASE_ROOT=$root
python -m experiments.release.sweep --variant small --stage smoke --phase tiny
python -m experiments.release.sweep --variant small --stage smoke --phase gpuresume
list=$root/configs/small/stage1a.tasks
: >"$list"
for config in "$root"/configs/small/smoke/*.json; do
    echo "python -m experiments.release.train $config" >>"$list"
done
for arch in llama deepseek; do
    echo "python -m experiments.release.coord --arch $arch --out $root/coord/$arch.json" >>"$list"
done
count=$(awk 'NF && $1 !~ /^#/' "$list" | wc -l)
elements=$(( (count + 3) / 4 ))
if $dry; then
    echo "stage1a: $count tasks in $elements array elements"
else
    job=$(sbatch --parsable --account="${ACCOUNT:?}" --array="0-$((elements - 1))" \
        experiments/release/slurm/pack.sbatch "$list" 4)
    echo "submitted $job"
fi
echo "collect: python -m experiments.release.collect --stage 1a --root $root"
