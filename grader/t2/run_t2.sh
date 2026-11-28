#!/usr/bin/env bash
# Usage: run_t2.sh <checkout> <label> [outroot]: every tests/test_tp_*.py with the kappa recorder (bit-exact return
# values per test of the kappa / compare / reference / cross_arch functions), -m "not lean", -n 2 loadfile
# (-n 4 OOMs a 15 GB VM: the big kappa files peak at 5-7 GB each).
set -u
CO=$(cd "$1" && pwd); L=$2; HERE=$(cd "$(dirname "$0")" && pwd); ROOT=${3:-$HERE}
OUT=$ROOT/rec_$L; rm -rf "$OUT"; mkdir -p "$OUT"
cd "$CO"
start=$(date +%s)
KAPPA_RECORD=$OUT PYTHONPATH=$HERE python -m pytest -p no:cacheprovider -p kappa_recorder -n 2 \
  --dist loadfile --basetemp=/tmp/bt_t2_$L -m "not lean" -rfE --durations=0 tests/test_tp_*.py > "$ROOT/pytest_$L.log" 2>&1
echo "pytest rc=$? seconds=$(( $(date +%s) - start ))" >> "$ROOT/pytest_$L.log"
tail -2 "$ROOT/pytest_$L.log"
