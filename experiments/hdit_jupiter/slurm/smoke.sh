#!/bin/bash
# Stage S, before the sweep (PROTOCOL.md): memory and speed probes at the proxy and every target, the GPU-vs-CPU parity
# point, and a short-limit job that must be signalled and requeued. Two submissions on the development partition;
# when both have ended, `stage smoke-report` evaluates the gates. Delete $HDIT_SMOKE before repeating after a change.
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run smoke.sh from the repository" >&2; exit 1; }
source "$repo/experiments/hdit_jupiter/slurm/env.sh"
cd "$repo"
plan=$("${release_python[@]}" -m experiments.hdit_jupiter.stage smoke --root "$HDIT_SMOKE" --data "$HDIT_DATA" \
    --python "$python_command")
echo "$plan"
readarray -t fields < <("${release_python[@]}" -c '
import json, sys
p = json.load(sys.stdin)
for key in ("tasks", "elements", "requeue_tasks", "requeue_time"):
    print(p[key])
' <<<"$plan")
job=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=develbooster --array="0-$((fields[1] - 1))" \
    --time=00:30:00 \
    experiments/release/slurm/pack.sbatch "${fields[0]}" 4)
requeue=$(sbatch --parsable --account="$ACCOUNT" --partition=develbooster --array=0-0 --time="${fields[3]}" \
    experiments/release/slurm/pack.sbatch "${fields[2]}" 1)
echo "smoke jobs ${job%%;*} and ${requeue%%;*}; when both have ended:"
echo "  ${release_python[*]} -m experiments.hdit_jupiter.stage smoke-report --root $HDIT_SMOKE"
