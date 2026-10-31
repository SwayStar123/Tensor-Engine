#!/bin/bash
# Before the sweep: 30-step engine runs at the proxy and at every sweep's target, one batch of four GPUs on the
# development partition. Reads memory and speed from the logs (PROTOCOL.md, "Stage S").
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run smoke.sh from the repository" >&2; exit 1; }
source "$repo/experiments/hdit_jupiter/slurm/env.sh"
cd "$repo"
smoke=$HDIT_ROOT/smoke
plan=$("${release_python[@]}" -m experiments.hdit_jupiter.stage smoke --out "$smoke" --data "$HDIT_DATA" --python "$python_command")
echo "$plan"
tasks=$("${release_python[@]}" -c 'import json,sys; print(json.load(sys.stdin)["tasks"])' <<<"$plan")
job=$(sbatch --parsable --account="${ACCOUNT:?}" --partition=develbooster --array=0-0 --time=00:30:00 \
    experiments/release/slurm/pack.sbatch "$tasks" 4)
echo "smoke job ${job%%;*}; logs in $RELEASE_ROOT/logs/$(basename "${tasks%.*}")/ (peak GiB and seconds per run)"
