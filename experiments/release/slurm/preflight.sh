#!/bin/bash
# Login-node checks for the stage scripts (source after env.sh, with $dry set): fail before sbatch, naming the fix.
# Also holds array_jobs, which every script that submits arrays uses.
[[ -x $RELEASE_VENV/bin/python ]] || { echo "no Python in RELEASE_VENV=$RELEASE_VENV: run bash experiments/release/slurm/setup_env.sh" >&2; exit 1; }
[[ -f $RELEASE_ROOT/data/manifest.json ]] || { echo "no tokenized data in $RELEASE_ROOT/data: run preprocess download, then sbatch preprocess.sbatch (PROTOCOL.md, Running on JUPITER)" >&2; exit 1; }
$dry || [[ -n ${ACCOUNT:-} ]] || { echo "ACCOUNT is not set: export ACCOUNT=<compute project>" >&2; exit 1; }
# The arrays of "nodes:elements" lists that run at once, each within MaxArraySize (sweep.array_jobs): one line
# "list-index nodes offset count %K" per array.
array_jobs() {
    "${release_python[@]}" -c '
import sys
from experiments.release.sweep import array_jobs
try:
    arrays = array_jobs([tuple(map(int, pair.split(":"))) for pair in sys.argv[1:]])
except ValueError as error:
    sys.exit(f"array_jobs: {error}")
print("\n".join(f"{i} {nodes} {offset} {count} %{throttle}" for i, nodes, offset, count, throttle in arrays))' "$@"
}
# Submit the premise runs (sweep.premise_runs) that the runs variant $1 registers now for stages $2... need and that
# have not finished, as one-node arrays; print their job ids colon-separated (none: nothing). The runs needing them are
# submitted after these end (--dependency=afterany), so each reads their records at its step 0.
premise_jobs() {
    local variant=$1 stage list config count i nodes offset size throttle job
    shift
    local pending=$RELEASE_ROOT/configs/$variant/premises-pending.list jobs=()
    mkdir -p "$(dirname "$pending")"
    : >"$pending"
    for stage in "$@"; do
        list=$RELEASE_ROOT/configs/$variant/$stage-premises-n1.list
        rm -f "$list"    # the sweep writes no list for a stage registering none
        "${release_python[@]}" -m experiments.release.sweep --variant "$variant" --stage "$stage" --phase premises >&2
        [[ -f $list ]] || continue
        while IFS= read -r config; do
            [[ -z $config || -f $RELEASE_ROOT/runs/$(basename "$config" .json)/final.json ]] || echo "$config"
        done <"$list" >>"$pending"
    done
    awk '!seen[$0]++' "$pending" >"$pending.unique"
    mv "$pending.unique" "$pending"
    count=$(awk 'NF { n++ } END { print n+0 }' "$pending")
    ((count)) || return 0
    if $dry; then
        echo "premises: $count one-step premise runs first" >&2
        return 0
    fi
    while read -r i nodes offset size throttle; do
        job=$(sbatch --parsable --account="${ACCOUNT:?}" --nodes=1 --array="0-$((size - 1))$throttle" \
            experiments/release/slurm/run.sbatch "$pending" "$offset")
        jobs+=("${job%%;*}")
    done <<<"$(array_jobs "1:$count")"
    (IFS=:; echo "${jobs[*]}")
}
