#!/bin/bash
set -euo pipefail
variant=
dry=false
while (($#)); do
    case $1 in
        --variant) variant=${2:?missing variant}; shift 2 ;;
        --dry-run) dry=true; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done
[[ $variant == small || $variant == medium ]] || { echo "--variant must be small or medium" >&2; exit 2; }
repo=$(git rev-parse --show-toplevel) || { echo "run advance.sh from the repository root" >&2; exit 1; }
cd "$repo"    # the sbatch paths below are relative to the repository root
: "${RELEASE_ROOT:?RELEASE_ROOT is not set: export RELEASE_ROOT=<path on SCRATCH>}"
if [[ $variant == medium ]]; then
    summary=$RELEASE_ROOT/collect/2/summary.md
    [[ -f $summary ]] || { echo "Stage 3 requires $summary" >&2; exit 1; }
    if awk '/^\| 2\./ { seen=1; if ($0 !~ /\*\*PASS\*\*/) bad=1 } END { exit (seen && !bad) ? 1 : 0 }' "$summary"; then
        echo "Stage 3 requires every Stage 2 gate to PASS" >&2
        exit 1
    fi
    [[ -f $RELEASE_ROOT/GO_MEDIUM ]] || { echo "Stage 3 requires explicit approval: touch $RELEASE_ROOT/GO_MEDIUM" >&2; exit 1; }
fi
source "$repo/experiments/release/slurm/env.sh"
source "$repo/experiments/release/slurm/preflight.sh"
[[ -f $RELEASE_ROOT/calibration/micro.json ]] || { echo "no $RELEASE_ROOT/calibration/micro.json: run bash experiments/release/slurm/stage1b.sh, then collect --stage 1b" >&2; exit 1; }
mkdir -p "$RELEASE_ROOT/advance"
active=()
if [[ -f $RELEASE_ROOT/advance/log.jsonl ]] && command -v squeue >/dev/null; then
    while IFS= read -r id; do active+=(--active-job "$id"); done < <(squeue -h -u "${USER:?}" -o '%A' | sort -u)
fi
plan=$("${release_python[@]}" -m experiments.release.advance --variant "$variant" --root "$RELEASE_ROOT" "${active[@]}")
readarray -t fields < <("${release_python[@]}" -c 'import json,sys; p=json.load(sys.stdin); print(p["state"]); print(p["phase"] or ""); print(p["sweep_phase"] or ""); print(" ".join(p["stages"])); print(p["reason"])' <<<"$plan")
state=${fields[0]} phase=${fields[1]} sweep_phase=${fields[2]} stages=${fields[3]} reason=${fields[4]}
echo "$reason"
if [[ $state == failed ]]; then
    printf '%s\n' "$reason" >"$RELEASE_ROOT/advance/STOPPED"
    exit 1
fi
[[ $state == submit ]] || exit 0
if $dry; then
    for stage in $stages; do
        echo "generate: ${release_python[*]} -m experiments.release.sweep --variant $variant --stage $stage --phase $sweep_phase"
    done
    echo "submit phase: $phase"
    exit 0
fi
for stage in $stages; do
    "${release_python[@]}" -m experiments.release.sweep --variant "$variant" --stage "$stage" --phase "$sweep_phase"
done
jobs=()
for stage in $stages; do
    for list in "$RELEASE_ROOT/configs/$variant"/"$stage-$sweep_phase"-n*.list; do
        [[ -f $list ]] || continue
        nodes=${list##*-n}; nodes=${nodes%.list}
        count=$(awk 'NF { n++ } END { print n+0 }' "$list")
        ((count)) || continue
        throttle=$(array_throttle "$nodes")
        job=$(sbatch --parsable --account="${ACCOUNT:?}" --nodes="$nodes" --array="0-$((count - 1))$throttle" experiments/release/slurm/run.sbatch "$list")
        jobs+=("${job%%;*}")
    done
done
((${#jobs[@]})) || { echo "phase $phase generated no work"; exit 1; }
job_json=$(printf '%s\n' "${jobs[@]}" | "${release_python[@]}" -c 'import json,sys; print(json.dumps([x.strip() for x in sys.stdin if x.strip()]))')
printf '{"kind":"phase","variant":"%s","phase":"%s","jobs":%s}\n' "$variant" "$phase" "$job_json" >>"$RELEASE_ROOT/advance/log.jsonl"
dependency=$(IFS=:; echo "${jobs[*]}")
follow=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=booster --nodes=1 --time=00:10:00 --dependency="afterany:$dependency" --wrap="cd $(printf %q "$repo") && bash experiments/release/slurm/advance.sh --variant $variant")
printf '{"kind":"followup","variant":"%s","phase":"%s","jobs":["%s"]}\n' "$variant" "$phase" "${follow%%;*}" >>"$RELEASE_ROOT/advance/log.jsonl"
echo "$phase: ${jobs[*]}; follow-up ${follow%%;*}"
