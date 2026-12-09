#!/bin/bash
set -euo pipefail
dry=false
[[ ${1:-} == --dry-run ]] && dry=true
repo=$(git rev-parse --show-toplevel) || { echo "run stage1b.sh from the repository root" >&2; exit 1; }
cd "$repo"    # the sbatch paths below are relative to the repository root
source "$repo/experiments/release/slurm/env.sh"
source "$repo/experiments/release/slurm/preflight.sh"
for variant in small medium; do    # one submission calibrates the pilot's and MEDIUM's shapes
    "${release_python[@]}" -m experiments.release.sweep --variant "$variant" --stage W --phase bench
done
"${release_python[@]}" -m experiments.release.sweep --variant small --stage smoke --phase requeue
# one list per node count over both variants; shapes shared by the variants have the same run name (the config's
# basename) and are listed once, so no run directory is trained twice
bench_dir=$RELEASE_ROOT/configs/stage1b
mkdir -p "$bench_dir"
rm -f "$bench_dir"/W-bench-n*.list
for generated in $(find "$RELEASE_ROOT/configs/small" "$RELEASE_ROOT/configs/medium" -maxdepth 1         -name 'W-bench-n*.list' -print | sort); do
    cat "$generated" >>"$bench_dir/$(basename "$generated")"
done
for list in "$bench_dir"/W-bench-n*.list; do
    awk -F/ 'NF && !seen[$NF]++' "$list" >"$list.unique"
    mv "$list.unique" "$list"
done
mapfile -t lists < <(find "$bench_dir" -maxdepth 1 -name 'W-bench-n*.list' -print | sort)
[[ ${#lists[@]} -gt 0 ]] || { echo "bench sweep wrote no node-count lists" >&2; exit 1; }
requeue_list=$RELEASE_ROOT/configs/small/smoke-requeue-n2.list
[[ -f $requeue_list ]] || { echo "requeue sweep did not write $requeue_list" >&2; exit 1; }
if $dry; then
    echo "environment: 1 two-node job"
    for list in "${lists[@]}"; do
        nodes=${list##*-n}
        nodes=${nodes%.list}
        count=$(awk 'NF' "$list" | wc -l)
        echo "bench n$nodes: $count array tasks"
    done
    echo "requeue: 1 two-node 20-minute job after the bench"
    premise_jobs small "" bench requeue
else
    env_job=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=develbooster --nodes=2 \
        experiments/release/slurm/check_env.sbatch)
    env_job=${env_job%%;*}
    echo "environment: $env_job"
    premise_jobs small "afterok:$env_job" bench requeue    # the base and reference builds' runs read first
    # no GPU-hours before the environment passes (a failed one cancels them), nor before the premise runs end
    after_env=(--dependency=afterok:"$env_job${premise_ids:+,afterany:$premise_ids}" --kill-on-invalid-dep=yes)
    pairs=()
    for list in "${lists[@]}"; do
        nodes=${list##*-n}
        pairs+=("${nodes%.list}:$(awk 'NF { n++ } END { print n+0 }' "$list")")
    done
    arrays=$(array_jobs "${pairs[@]}")    # the bench arrays run at once
    readarray -t arrays <<<"$arrays"
    bench_jobs=()
    for array in "${arrays[@]}"; do
        read -r i nodes offset size throttle <<<"$array"
        job=$(sbatch --parsable --account="$ACCOUNT" --nodes="$nodes" "${after_env[@]}" \
            --array="0-$((size - 1))$throttle" experiments/release/slurm/run.sbatch "${lists[i]}" "$offset")
        echo "bench n$nodes: $job"
        bench_jobs+=("${job%%;*}")
    done
    # after the bench arrays: alongside them its 2 nodes would exceed MAX_NODES
    requeue_job=$(sbatch --parsable --account="$ACCOUNT" --nodes=2 --time=00:20:00 \
        --dependency="afterok:$env_job,afterany:$(IFS=:; echo "${bench_jobs[*]}")" --kill-on-invalid-dep=yes \
        --signal=B:USR1@300 experiments/release/slurm/run.sbatch "$requeue_list")
    echo "requeue: $requeue_job"
fi
echo "collect: ${release_python[*]} -m experiments.release.collect --stage 1b --root $RELEASE_ROOT"
