#!/bin/bash
# Gate 1a.1 for one model (PROTOCOL 1a.1): `coord.py --gate`, the model's registered looks at its registered widths
# (`coord.LOOKS`, `coord.WIDTHS`), stopping at the first decision. Writes DIR/ARCH.json; a rerun skips it once it
# exists (after a code change, delete DIR/ARCH.json and DIR/ARCH.json.partial.jsonl first: a result or a checkpoint
# of another commit is refused). pack.sbatch's USR1 (time limit) exits 3: a requeue; a run killed mid-measurement
# resumes from its checkpoint.
set -euo pipefail
trap 'exit 3' USR1
usage="usage: coord_chain.sh ARCH DIR PYTHON..."
arch=${1:?$usage}
dir=${2:?$usage}
shift 2
(( $# )) || { echo "$usage" >&2; exit 2; }
"$@" -m experiments.release.coord --arch "$arch" --gate --out "$dir/$arch.json"
