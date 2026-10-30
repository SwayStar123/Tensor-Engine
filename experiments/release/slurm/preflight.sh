#!/bin/bash
# Login-node checks for the stage scripts (source after env.sh, with $dry set): fail before sbatch, naming the fix.
[[ -x $RELEASE_VENV/bin/python ]] || { echo "no Python in RELEASE_VENV=$RELEASE_VENV: run bash experiments/release/slurm/setup_env.sh" >&2; exit 1; }
[[ -f $RELEASE_ROOT/data/manifest.json ]] || { echo "no tokenized data in $RELEASE_ROOT/data: run preprocess download, then sbatch preprocess.sbatch (PROTOCOL.md, Running on JUPITER)" >&2; exit 1; }
$dry || [[ -n ${ACCOUNT:-} ]] || { echo "ACCOUNT is not set: export ACCOUNT=<compute project>" >&2; exit 1; }
max_nodes=$("${release_python[@]}" -c 'from experiments.release.sweep import MAX_NODES; print(MAX_NODES)') || exit 1
# The --array throttle (%K) that keeps at most MAX_NODES nodes busy when each array element takes $1 nodes.
array_throttle() {
    (($1 >= 1 && $1 <= max_nodes)) || { echo "an array element of $1 nodes does not fit MAX_NODES=$max_nodes" >&2; return 1; }
    echo "%$((max_nodes / $1))"
}
