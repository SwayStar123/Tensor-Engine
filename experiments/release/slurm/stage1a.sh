#!/bin/bash
set -euo pipefail
dry=false
[[ ${1:-} == --dry-run ]] && dry=true
repo=$(git rev-parse --show-toplevel) || { echo "run stage1a.sh from the repository root" >&2; exit 1; }
cd "$repo"    # the sbatch paths below are relative to the repository root
source "$repo/experiments/release/slurm/env.sh"
source "$repo/experiments/release/slurm/preflight.sh"
"${release_python[@]}" -m experiments.release.sweep --variant small --stage smoke --phase tiny
"${release_python[@]}" -m experiments.release.sweep --variant small --stage smoke --phase gpuresume
list=$RELEASE_ROOT/configs/small/stage1a.tasks
mkdir -p "$(dirname "$list")"
: >"$list"
for generated in \
    "$RELEASE_ROOT/configs/small/smoke-tiny-n1.list" \
    "$RELEASE_ROOT/configs/small/smoke-gpuresume-n1.list"; do
    [[ -f $generated ]] || { echo "sweep did not write $generated" >&2; exit 1; }
    while IFS= read -r config; do
        [[ -n $config ]] && printf '%s -m experiments.release.train %q\n' "$python_command" "$config" >>"$list"
    done <"$generated"
done
for arch in llama deepseek; do    # gate 1a.1: the registered looks (coord_chain.sh)
    printf 'bash experiments/release/slurm/coord_chain.sh %q %q %s\n' \
        "$arch" "$RELEASE_ROOT/coord" "$python_command" >>"$list"
done
count=$(awk 'NF && $1 !~ /^#/' "$list" | wc -l)
elements=$(( (count + 3) / 4 ))
premises=$(premise_jobs small smoke)    # the base and reference builds' runs the engine runs read first
after_premises=()
[[ -z $premises ]] || after_premises=(--dependency=afterany:"$premises")
if $dry; then
    echo "stage1a: $count tasks in $elements array elements"
else
    arrays=$(array_jobs "1:$elements")
    readarray -t arrays <<<"$arrays"
    for array in "${arrays[@]}"; do
        read -r _ _ offset size throttle <<<"$array"
        job=$(sbatch --parsable --account="${ACCOUNT:?}" "${after_premises[@]}" --array="0-$((size - 1))$throttle" \
            experiments/release/slurm/pack.sbatch "$list" 4 "$offset")
        echo "stage1a: $job"
    done
fi
echo "collect: ${release_python[*]} -m experiments.release.collect --stage 1a --root $RELEASE_ROOT"
