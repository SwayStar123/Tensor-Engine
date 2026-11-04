#!/bin/bash
# After stage.sh reports done: the CPU experiment's analysis and plots, on the login node (reads run files only).
set -euo pipefail
repo=$(git rev-parse --show-toplevel) || { echo "run analyze.sh from the repository" >&2; exit 1; }
source "$repo/experiments/hdit_jupiter/slurm/env.sh"
cd "$repo"
[[ -f $HDIT_OUT/stage/DONE ]] || echo "warning: the schedule is not done; the summary lists incomplete sweeps" >&2
"${release_python[@]}" -m experiments.hdit_transfer analyze --out "$HDIT_OUT" | tee "$HDIT_OUT/summary.md"
"${release_python[@]}" -m experiments.hdit_transfer plot --out "$HDIT_OUT"
