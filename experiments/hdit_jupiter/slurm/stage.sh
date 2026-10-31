#!/bin/bash
# Submit the next round of runs the schedule asks for, then a follow-up job that runs this script again when the round
# ends. Re-run by hand after a stop. `--init` first writes the protocol, pin, budget and engine report (login node).
set -euo pipefail
init=false dry=false max_nodes=8
while (($#)); do
    case $1 in
        --init) init=true; shift ;;
        --dry-run) dry=true; shift ;;
        --max-nodes) max_nodes=${2:?missing node count}; shift 2 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
repo=$(git rev-parse --show-toplevel) || { echo "run stage.sh from the repository" >&2; exit 1; }
source "$repo/experiments/hdit_jupiter/slurm/env.sh"
cd "$repo"    # the sbatch paths below are relative to the repository root
stage=$HDIT_OUT/stage
mkdir -p "$stage"
if $init; then
    "${release_python[@]}" -m experiments.hdit_jupiter.stage init --out "$HDIT_OUT" --data "$HDIT_DATA"
fi
if [[ -f $stage/STOPPED ]]; then
    cat "$stage/STOPPED" >&2
    exit 1
fi
if [[ -f $stage/last_job ]] && [[ -n $(squeue -h -j "$(<"$stage/last_job")" 2>/dev/null) ]]; then
    echo "round job $(<"$stage/last_job") is still running"
    exit 0
fi
args=(--out "$HDIT_OUT" --data "$HDIT_DATA" --python "$python_command" --max-nodes "$max_nodes")
$dry && args+=(--dry-run)
plan=$("${release_python[@]}" -m experiments.hdit_jupiter.stage next "${args[@]}")
readarray -t fields < <("${release_python[@]}" -c 'import json,sys; p=json.load(sys.stdin); print(p["state"]); print(p.get("tasks", "")); print(p.get("elements", "")); print(p.get("time", "")); print(p["reason"])' <<<"$plan")
state=${fields[0]} tasks=${fields[1]} elements=${fields[2]} limit=${fields[3]} reason=${fields[4]}
echo "$reason"
case $state in
    done) touch "$stage/DONE"; echo "analyze: bash experiments/hdit_jupiter/slurm/analyze.sh"; exit 0 ;;
    failed) printf '%s\n' "$reason" >"$stage/STOPPED"; exit 1 ;;
esac
$dry && { echo "would submit: $tasks as $elements nodes, time $limit"; exit 0; }
job=$(sbatch --parsable --account="${ACCOUNT:?}" --array="0-$((elements - 1))" --time="$limit" \
    experiments/release/slurm/pack.sbatch "$tasks" 4)
job=${job%%;*}
echo "$job" >"$stage/last_job"
follow=$(sbatch --parsable --account="$ACCOUNT" --partition=booster --nodes=1 --time=00:10:00 \
    --dependency="afterany:$job" \
    --wrap="cd $(printf %q "$repo") && bash experiments/hdit_jupiter/slurm/stage.sh --max-nodes $max_nodes")
echo "round job $job; follow-up ${follow%%;*}"
