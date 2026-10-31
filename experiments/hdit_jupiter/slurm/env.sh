#!/bin/bash
# Sourced after `repo` is set to the repository root: the release environment plus this experiment's paths.
source "$repo/experiments/release/slurm/env.sh"
export HDIT_ROOT=$RELEASE_ROOT/hdit_jupiter
export HDIT_OUT=${HDIT_OUT:-$HDIT_ROOT/results}
export HDIT_DATA=${HDIT_DATA:-$HDIT_ROOT/data/cifar-10-batches-py}
printf -v python_command '%q ' "${release_python[@]}"
python_command=${python_command% }
