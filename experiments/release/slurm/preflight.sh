#!/bin/bash
# Login-node checks for the stage scripts (source after env.sh, with $dry set): fail before sbatch, naming the fix.
# Also holds array_throttles, which every script that submits arrays uses.
[[ -x $RELEASE_VENV/bin/python ]] || { echo "no Python in RELEASE_VENV=$RELEASE_VENV: run bash experiments/release/slurm/setup_env.sh" >&2; exit 1; }
[[ -f $RELEASE_ROOT/data/manifest.json ]] || { echo "no tokenized data in $RELEASE_ROOT/data: run preprocess download, then sbatch preprocess.sbatch (PROTOCOL.md, Running on JUPITER)" >&2; exit 1; }
$dry || [[ -n ${ACCOUNT:-} ]] || { echo "ACCOUNT is not set: export ACCOUNT=<compute project>" >&2; exit 1; }
# The --array throttles (%K, one line per "nodes:elements" argument) of jobs that run at once (sweep.array_throttles).
array_throttles() {
    "${release_python[@]}" -c '
import sys
from experiments.release.sweep import array_throttles
try:
    throttles = array_throttles([tuple(map(int, pair.split(":"))) for pair in sys.argv[1:]])
except ValueError as error:
    sys.exit(f"array_throttles: {error}")
print("\n".join(f"%{throttle}" for throttle in throttles))' "$@"
}
