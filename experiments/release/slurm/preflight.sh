#!/bin/bash
# Login-node checks for the stage scripts (source after env.sh, with $dry set): fail before sbatch, naming the fix.
# Also holds array_jobs, which every script that submits arrays uses.
[[ -x $RELEASE_VENV/bin/python ]] || { echo "no Python in RELEASE_VENV=$RELEASE_VENV: run bash experiments/release/slurm/setup_env.sh" >&2; exit 1; }
[[ -f $RELEASE_ROOT/data/manifest.json ]] || { echo "no tokenized data in $RELEASE_ROOT/data: run preprocess download, then sbatch preprocess.sbatch (PROTOCOL.md, Running on JUPITER)" >&2; exit 1; }
$dry || [[ -n ${ACCOUNT:-} ]] || { echo "ACCOUNT is not set: export ACCOUNT=<compute project>" >&2; exit 1; }
# The arrays of "nodes:elements" lists that run at once, each within MaxArraySize (sweep.array_jobs): one line
# "list-index nodes offset count %K" per array.
array_jobs() {
    "${release_python[@]}" -c '
import sys
from experiments.release.sweep import array_jobs
try:
    arrays = array_jobs([tuple(map(int, pair.split(":"))) for pair in sys.argv[1:]])
except ValueError as error:
    sys.exit(f"array_jobs: {error}")
print("\n".join(f"{i} {nodes} {offset} {count} %{throttle}" for i, nodes, offset, count, throttle in arrays))' "$@"
}
