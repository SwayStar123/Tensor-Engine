#!/bin/bash
set -Eeuo pipefail
variant=
dry=false
retry=false
while (($#)); do
    case $1 in
        --variant) variant=${2:?missing variant}; shift 2 ;;
        --dry-run) dry=true; shift ;;
        --retry) retry=true; shift ;;    # after STOPPED: clear it and resubmit the phase's missing runs
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ $variant == small || $variant == medium ]] || { echo "--variant must be small or medium" >&2; exit 2; }
repo=$(git rev-parse --show-toplevel) || { echo "run advance.sh from the repository root" >&2; exit 1; }
cd "$repo"    # the sbatch paths below are relative to the repository root
: "${RELEASE_ROOT:?RELEASE_ROOT is not set: export RELEASE_ROOT=<path on SCRATCH>}"
if [[ -n ${SLURM_JOB_ID:-} ]]; then    # inside the follow-up nobody watches the output: any failure leaves STOPPED (PROTOCOL.md)
    mkdir -p "$RELEASE_ROOT/advance"
    errors=$RELEASE_ROOT/advance/follow-up-$variant.err
    exec 3>&2 2>"$errors"
    on_exit() {
        local status=$? command=$BASH_COMMAND
        cat "$errors" >&3    # the Slurm log keeps the messages too
        local detail
        detail=$(tail -n 1 "$errors")
        ((status == 0)) || [[ -f $RELEASE_ROOT/advance/STOPPED ]] ||
            echo "advance follow-up $SLURM_JOB_ID exited with status $status: ${detail:-$command}" >"$RELEASE_ROOT/advance/STOPPED"
    }
    trap on_exit EXIT
fi
if [[ $variant == medium ]]; then
    summary=$RELEASE_ROOT/collect/2/summary.md
    [[ -f $summary ]] || { echo "Stage 3 requires $summary" >&2; exit 1; }
    row=$(grep '^| 2\.4 ' "$summary" || true)
    accept="grep '^| 2\\.4 ' \"$summary\" > \"$RELEASE_ROOT/ACCEPT_2.4\""
    accepted=0
    [[ -f $RELEASE_ROOT/ACCEPT_2.4 && $(<"$RELEASE_ROOT/ACCEPT_2.4") == "$row" ]] && accepted=1    # the user reviewed this very 2.4 row
    if awk -v accepted=$accepted '/^\| 2\./ { seen=1; if ($0 !~ /\*\*PASS\*\*/ && !(accepted && $0 ~ /^\| 2\.4 / && $0 ~ /\*\*FLAG\*\*/)) bad=1 } END { exit (seen && !bad) ? 1 : 0 }' "$summary"; then
        echo "Stage 3 requires every Stage 2 gate to PASS (a 2.4 FLAG: review it, then accept this summary's row with: $accept)" >&2
        exit 1
    fi
    [[ -f $RELEASE_ROOT/GO_MEDIUM ]] || { echo "Stage 3 requires explicit approval: touch $RELEASE_ROOT/GO_MEDIUM" >&2; exit 1; }
fi
source "$repo/experiments/release/slurm/env.sh"
source "$repo/experiments/release/slurm/preflight.sh"
"${release_python[@]}" -m experiments.release.collect --step-pending || exit 1    # gate 2.1 cannot be read yet: no launch
[[ -f $RELEASE_ROOT/calibration/micro.json ]] || { echo "no $RELEASE_ROOT/calibration/micro.json: run bash experiments/release/slurm/stage1b.sh, then collect --stage 1b" >&2; exit 1; }
log=$RELEASE_ROOT/advance/log.jsonl
mkdir -p "$RELEASE_ROOT/advance"
active=()
if [[ -f $log ]]; then    # every job of the user but this follow-up itself
    command -v squeue >/dev/null || { echo "squeue is not on PATH: cannot tell which jobs are active" >&2; exit 1; }
    # %F: the array base id the log stores (%A is per element, gone from the queue once the base record leaves it)
    listed=false
    for attempt in 1 2 3; do    # a transient slurmctld error is the likeliest failure of a follow-up
        if queue=$(squeue -h -u "${USER:?}" -o '%F'); then
            listed=true
            break
        fi
        ((attempt == 3)) || sleep 30
    done
    $listed || { echo "squeue failed 3 times: cannot tell which jobs are active" >&2; exit 1; }
    while IFS= read -r id; do
        [[ -z $id || $id == "${SLURM_JOB_ID:-}" ]] || active+=(--active-job "$id")
    done < <(sort -u <<<"$queue")
fi
retry_flag=()
$retry && retry_flag=(--retry)
plan=$("${release_python[@]}" -m experiments.release.advance --variant "$variant" --root "$RELEASE_ROOT" "${active[@]}" "${retry_flag[@]}")
readarray -t fields < <("${release_python[@]}" -c 'import json,sys; p=json.load(sys.stdin); print(p["state"]); print(p["phase"] or ""); print(p["sweep_phase"] or ""); print(" ".join(p["stages"])); print(":".join(p["jobs"])); print(p["reason"])' <<<"$plan")
state=${fields[0]} phase=${fields[1]} sweep_phase=${fields[2]} stages=${fields[3]} waiting_on=${fields[4]} reason=${fields[5]}
echo "$reason"
$retry && ! $dry && rm -f "$RELEASE_ROOT/advance/STOPPED"
if [[ $state == failed ]]; then
    $dry || printf '%s\n' "$reason" >"$RELEASE_ROOT/advance/STOPPED"
    exit 1
fi

# a 30-minute job (decide re-reads every run's final.json on GPFS) that reruns this script once the jobs $1 (colon-separated ids) have ended
follow_up() {
    local follow
    follow=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=booster --nodes=1 --time=00:30:00 --dependency="afterany:$1" --wrap="cd $(printf %q "$repo") && bash experiments/release/slurm/advance.sh --variant $variant")
    printf '{"kind":"followup","variant":"%s","phase":"%s","jobs":["%s"]}\n' "$variant" "$phase" "${follow%%;*}" >>"$log"
    echo "follow-up ${follow%%;*} after $1"
}

if [[ $state == waiting ]]; then    # no ids to wait on: a follow-up is already queued
    [[ -z $waiting_on ]] || $dry || follow_up "$waiting_on"
    exit 0
fi
[[ $state == submit ]] || exit 0
if $dry; then
    echo "generate: ${release_python[*]} -m experiments.release.sweep --variant $variant --stage $stages --phase $sweep_phase"
    echo "submit phase: $phase"
    exit 0
fi
"${release_python[@]}" -m experiments.release.sweep --variant "$variant" --stage $stages --phase "$sweep_phase"
# one list per node count over the phase's stages, of the runs without a final.json (sweep names configs after runs)
configs=$RELEASE_ROOT/configs/$variant
rm -f "$configs/$phase"-n*.list
for stage in $stages; do
    for list in "$configs/$stage-$sweep_phase"-n*.list; do
        [[ -f $list ]] || continue
        nodes=${list##*-n}
        nodes=${nodes%.list}
        while IFS= read -r config; do
            [[ -z $config || -f $RELEASE_ROOT/runs/$(basename "$config" .json)/final.json ]] || echo "$config"
        done <"$list" >>"$configs/$phase-n$nodes.list"
    done
done
lists=()
pairs=()
for list in "$configs/$phase"-n*.list; do
    [[ -f $list ]] || continue
    count=$(awk 'NF { n++ } END { print n+0 }' "$list")
    ((count)) || continue
    nodes=${list##*-n}
    nodes=${nodes%.list}
    lists+=("$list")
    pairs+=("$nodes:$count")
done
((${#lists[@]})) || { echo "phase $phase generated no work"; exit 1; }
arrays=$(array_jobs "${pairs[@]}")    # the phase's arrays run at once: together within MAX_NODES
readarray -t arrays <<<"$arrays"
jobs=()
for array in "${arrays[@]}"; do
    read -r i nodes offset size throttle <<<"$array"
    job=$(sbatch --parsable --account="${ACCOUNT:?}" --nodes="$nodes" --array="0-$((size - 1))$throttle" experiments/release/slurm/run.sbatch "${lists[i]}" "$offset")
    jobs+=("${job%%;*}")
    # after every sbatch (the latest record wins): a failure on a later one must not leave the earlier arrays unrecorded
    printf '{"kind":"phase","variant":"%s","phase":"%s","jobs":[%s]}\n' "$variant" "$phase" "$(printf '"%s",' "${jobs[@]}" | sed 's/,$//')" >>"$log"
done
echo "$phase: ${jobs[*]}"
follow_up "$(IFS=:; echo "${jobs[*]}")"
