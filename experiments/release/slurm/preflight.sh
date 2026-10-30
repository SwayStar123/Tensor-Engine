#!/bin/bash
# Login-node checks for the stage scripts (source after env.sh, with $dry set): fail before sbatch, naming the fix.
# Also holds array_throttles, which every script that submits arrays uses.
[[ -x $RELEASE_VENV/bin/python ]] || { echo "no Python in RELEASE_VENV=$RELEASE_VENV: run bash experiments/release/slurm/setup_env.sh" >&2; exit 1; }
[[ -f $RELEASE_ROOT/data/manifest.json ]] || { echo "no tokenized data in $RELEASE_ROOT/data: run preprocess download, then sbatch preprocess.sbatch (PROTOCOL.md, Running on JUPITER)" >&2; exit 1; }
$dry || [[ -n ${ACCOUNT:-} ]] || { echo "ACCOUNT is not set: export ACCOUNT=<compute project>" >&2; exit 1; }
max_nodes=$("${release_python[@]}" -c 'from experiments.release.sweep import MAX_NODES; print(MAX_NODES)') || exit 1
# The --array throttles (%K, one line per "nodes:elements" argument) of the jobs one submission runs at once:
# every job gets K >= 1 and the total, the sum of K * nodes, stays within MAX_NODES.
# experiments/p06_jupiter.py `_throttles` is the one-node case in Python (a test checks that they agree).
array_throttles() {
    local pair i budget=$max_nodes grew=true
    local -a nodes=() elements=() throttles=()
    for pair in "$@"; do
        [[ $pair =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]] || { echo "array_throttles: bad nodes:elements '$pair'" >&2; return 1; }
        nodes+=("${pair%:*}")
        elements+=("${pair#*:}")
        throttles+=(1)
        budget=$((budget - ${pair%:*}))
    done
    ((budget >= 0)) || { echo "jobs of $* (nodes:elements) need more than MAX_NODES=$max_nodes nodes at once" >&2; return 1; }
    while $grew; do    # hand the remaining nodes out one element at a time, round robin
        grew=false
        for i in "${!nodes[@]}"; do
            if ((throttles[i] < elements[i] && nodes[i] <= budget)); then
                throttles[i]=$((throttles[i] + 1))
                budget=$((budget - nodes[i]))
                grew=true
            fi
        done
    done
    printf '%%%s\n' "${throttles[@]}"
}
