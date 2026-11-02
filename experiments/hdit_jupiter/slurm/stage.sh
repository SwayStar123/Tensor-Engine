#!/bin/bash
# Submit the next round of runs the schedule asks for, then a follow-up job that runs this script again when the round
# ends. Re-run by hand after a stop. `--init` first pins the sweep (login node; needs the smoke report), `--reset`
# clears a stop after a fix (the round log is kept; attempts count from the reset).
set -euo pipefail
init=false dry=false reset=false max_nodes=8
while (($#)); do
    case $1 in
        --init) init=true; shift ;;
        --reset) reset=true; shift ;;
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
stage_py=("${release_python[@]}" -m experiments.hdit_jupiter.stage)
if $init; then
    "${stage_py[@]}" init --out "$HDIT_OUT" --smoke "$HDIT_SMOKE"
fi
if $reset; then
    rm -f "$stage/STOPPED" "$stage/ALERT"
    "${stage_py[@]}" reset --out "$HDIT_OUT"
fi
for marker in STOPPED ALERT; do
    if [[ -f $stage/$marker ]]; then
        cat "$stage/$marker" >&2
        exit 1
    fi
done
if [[ -f $stage/last_job ]]; then
    mine=$(squeue -h -u "${USER:?}" -o %A) || {
        echo "squeue failed: cannot tell whether a round is running" >&2
        exit 1
    }
    if grep -qx "$(<"$stage/last_job")" <<<"$mine"; then
        echo "round job $(<"$stage/last_job") is still running"
        exit 0
    fi
fi
args=(--out "$HDIT_OUT" --data "$HDIT_DATA" --python "$python_command" --max-nodes "$max_nodes")
$dry && args+=(--dry-run)
plan=$("${stage_py[@]}" next "${args[@]}")
readarray -t fields < <("${release_python[@]}" -c '
import json, sys
p = json.load(sys.stdin)
for key in ("state", "tasks", "elements", "time"):
    print(p.get(key, ""))
print(p["reason"])
' <<<"$plan")
state=${fields[0]} tasks=${fields[1]} elements=${fields[2]} limit=${fields[3]} reason=${fields[4]}
echo "$reason"
case $state in
    done) touch "$stage/DONE"; echo "analyze: bash experiments/hdit_jupiter/slurm/analyze.sh"; exit 0 ;;
    failed) printf '%s\n' "$reason" >"$stage/STOPPED"; exit 1 ;;
esac
$dry && { echo "would submit: $tasks as $elements nodes, time $limit"; exit 0; }
# a failed submission aborts here, before the round is entered into the log
job=$(sbatch --parsable --account="${ACCOUNT:?}" --array="0-$((elements - 1))" --time="$limit" \
    experiments/release/slurm/pack.sbatch "$tasks" 4)
job=${job%%;*}
"${stage_py[@]}" commit --out "$HDIT_OUT" --job "$job"
echo "$job" >"$stage/last_job"
follow_command="cd $(printf %q "$repo") && bash experiments/hdit_jupiter/slurm/stage.sh --max-nodes $max_nodes"
follow_command+=" || echo \"follow-up job \$SLURM_JOB_ID failed: see $stage/follow-\$SLURM_JOB_ID.log\""
follow_command+=" >>$(printf %q "$stage")/ALERT"
if ! follow=$(sbatch --parsable --account="$ACCOUNT" --partition=develbooster --nodes=1 --time=00:10:00 \
        --dependency="afterany:$job" --output="$stage/follow-%j.log" --wrap="$follow_command"); then
    echo "round job $job is submitted but its follow-up is not: re-run stage.sh after the round ends" >&2
    exit 1
fi
echo "round job $job; follow-up ${follow%%;*}"
