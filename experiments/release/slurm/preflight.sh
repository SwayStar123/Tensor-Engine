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
# Submit the premise runs (sweep.premise_runs) that the runs variant $1 registers now for stages $3... need and that
# have not finished at this code (premises.pending), as arrays on their node counts after the dependency $2 (none: ""),
# one node count after another (each within MAX_NODES); set premise_ids to their job ids, colon-separated (none: empty).
# The runs needing them go after these end (afterany).
premise_jobs() {
    local variant=$1 after=$2 stage list count i k nodes offset size throttle job arrays group lists=() pairs=()
    shift 2
    local configs=$RELEASE_ROOT/configs/$variant jobs=() dependency=()
    local pending=$configs/premises-pending.$$.list
    [[ -z $after ]] || dependency=(--dependency="$after" --kill-on-invalid-dep=yes)
    premise_ids=
    mkdir -p "$configs"
    : >"$pending"
    for stage in "$@"; do
        rm -f "$configs/$stage"-premises-n*.list    # the sweep writes no list for a stage registering none
        "${release_python[@]}" -m experiments.release.sweep --variant "$variant" --stage "$stage" --phase premises
        for list in "$configs/$stage"-premises-n*.list; do
            [[ -f $list ]] || continue
            nodes=${list##*-n}
            nodes=${nodes%.list}
            "${release_python[@]}" -m experiments.release.premises "$RELEASE_ROOT" "$list" $($dry && echo --dry) |
                sed "s|^|$nodes |" >>"$pending"
        done
    done
    awk -F/ 'NF && !seen[$NF]++' "$pending" >"$pending.unique"    # one run, whichever stage lists it
    mv "$pending.unique" "$pending"
    count=$(awk 'END { print NR }' "$pending")
    if ((count == 0)) || $dry; then
        ((count == 0)) || echo "premises: $count one-step premise runs first"
        rm -f "$pending"
        return 0
    fi
    for nodes in $(cut -d' ' -f1 "$pending" | sort -nu); do
        awk -v nodes="$nodes" '$1 == nodes { sub(/^[0-9]+ /, ""); print }' "$pending" >"$pending.n$nodes"
        # named by its content: an array's elements read its list by index when they start, so none is ever rewritten
        list=$configs/premises-$(sha256sum <"$pending.n$nodes" | cut -c1-16)-n$nodes.list
        if [[ -f $list ]]; then rm -f "$pending.n$nodes"; else mv "$pending.n$nodes" "$list"; fi
        lists+=("$list")
        pairs+=("$nodes:$(awk 'END { print NR }' "$list")")
    done
    rm -f "$pending"
    for k in "${!lists[@]}"; do
        arrays=$(array_jobs "${pairs[k]}")
        readarray -t arrays <<<"$arrays"
        group=()
        for array in "${arrays[@]}"; do
            read -r i nodes offset size throttle <<<"$array"
            job=$(sbatch --parsable --account="${ACCOUNT:?}" --nodes="$nodes" "${dependency[@]}" \
                --array="0-$((size - 1))$throttle" experiments/release/slurm/run.sbatch "${lists[k]}" "$offset")
            group+=("${job%%;*}")
        done
        jobs+=("${group[@]}")
        dependency=(--dependency="${after:+$after,}afterany:$(IFS=:; echo "${group[*]}")" --kill-on-invalid-dep=yes)
    done
    premise_ids=$(IFS=:; echo "${jobs[*]}")
    echo "premises: $premise_ids"
}
