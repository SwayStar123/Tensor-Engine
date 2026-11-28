#!/usr/bin/env bash
# Usage: grader/t1/run_t1.sh <ref> <outdir>   (run from the repo root; <ref>: 6879f96 or origin/eval/t1-*)
# Same test set on every ref: the grader repros, the task's named suites, and every test file any t1 branch touches.
# Then the derivation goldens regenerated in the scratch worktree, and their git diff --stat.
set -u
REF=$1; OUT=$(realpath -m "$2"); REPO=$(pwd); WT=/tmp/t1wt_$(echo "$REF" | tr '/' '_')
mkdir -p "$OUT"; rm -rf "$WT"; git worktree add -f --detach "$WT" "$REF" >/dev/null 2>&1 || { echo "worktree failed"; exit 1; }
cp "$REPO/grader/t1/test_grader_repros.py" "$WT/tests/"
cd "$WT"
git rev-parse HEAD > "$OUT/head.txt"
FILES="tests/test_grader_repros.py $(ls tests/test_validate*.py) tests/test_conformance.py tests/test_copy_sum.py
 tests/test_plants.py tests/test_code_check.py tests/test_fuzz_ops.py tests/test_solve_lp.py tests/test_executor.py
 tests/test_provenance.py tests/test_violations.py tests/test_routing.py tests/test_bounds_rank.py tests/test_damped.py
 tests/test_depthmix.py tests/test_feature_softmax.py tests/test_first_step_reading.py tests/test_module_conformance.py
 tests/test_norm_eps_dominance.py"
echo "$FILES" > "$OUT/files.txt"
start=$(date +%s)
python -m pytest -p no:cacheprovider -n 4 --dist loadfile --basetemp=/tmp/bt_t1 -m "not lean" -rfE $FILES \
  > "$OUT/pytest.log" 2>&1
echo "pytest rc=$? seconds=$(( $(date +%s) - start ))" >> "$OUT/pytest.log"
grep -E "^(FAILED|ERROR) " "$OUT/pytest.log" | sed -E 's/^(FAILED|ERROR) ([^ ]+).*/\2/' | sort -u > "$OUT/failed_ids.txt"
tail -3 "$OUT/pytest.log"
# derivation goldens, regenerated here (scratch worktree), then the diff against the ref's own goldens
start=$(date +%s)
python tools/behaviour_dump.py derivation --update > "$OUT/derivation_update.log" 2>&1
echo "derivation rc=$? seconds=$(( $(date +%s) - start ))" >> "$OUT/derivation_update.log"
git diff --stat -- tests/golden > "$OUT/derivation_diffstat.txt"
git diff -- tests/golden > "$OUT/derivation_diff.patch"
tail -1 "$OUT/derivation_update.log"; tail -1 "$OUT/derivation_diffstat.txt"
cd "$REPO"; git worktree remove --force "$WT"
