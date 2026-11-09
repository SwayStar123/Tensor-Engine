#!/bin/bash
# Gate 1a.1 for one model (PROTOCOL 1a.1, power rule): its pilot (low-side rows and module_conformance), the seed
# counts the pilot derives (low side, module_conformance), then the gate at those counts, all at the model's
# registered widths (`coord.WIDTHS`).
# Writes DIR/ARCH.pilot.json, DIR/ARCH.count.json and DIR/ARCH.json; a rerun skips the coord runs whose output exists
# (after a code change, delete DIR/ARCH.*.json and DIR/ARCH.*.partial.jsonl first: a checkpoint of another commit is
# refused). Stops after the count when the pilot supports none. pack.sbatch's USR1 (time limit) exits 3: a requeue; a
# coord run killed mid-measurement resumes from its OUT.partial.jsonl checkpoint.
set -euo pipefail
trap 'exit 3' USR1
usage="usage: coord_chain.sh ARCH DIR PYTHON..."
arch=${1:?$usage}
dir=${2:?$usage}
shift 2
(( $# )) || { echo "$usage" >&2; exit 2; }
"$@" -m experiments.release.coord --arch "$arch" --pilot --out "$dir/$arch.pilot.json"
"$@" -m experiments.release.seeds "$dir/$arch.pilot.json" --out "$dir/$arch.count.json"
"$@" -m experiments.release.coord --arch "$arch" --count "$dir/$arch.count.json" --out "$dir/$arch.json"
