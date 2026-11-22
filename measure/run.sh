#!/bin/bash
# Throwaway (branch cl-speed-measure, never merged): measured per-file times and peaks for the shard-weight refresh.
# usage (repo root, after tools/bootstrap.sh --lean and python tools/lean_cache.py build): measure/run.sh 03 08 13 18
# Each list is one complete whole-file run with --write-file-times; EXTRA="--expect-failure ID ..." for a rerun.
set -u
for L in "$@"; do
  out=measure/out_$L
  [ -f "$out/done" ] && continue
  mkdir -p "$out"
  git checkout -- tests/file_times.json tests/file_memory.json
  expect=()
  grep -qx tests/test_behaviour_dump_execution.py "measure/list_$L.txt" &&
    expect=(--expect-failure tests/test_behaviour_dump_execution.py::test_execution_behaviour_matches_golden)
  start=$(date +%s)
  PYTHONHASHSEED=0 TE_REQUIRE_LEAN=1 python -m pytest -n 4 --dist loadfile --basetemp="/tmp/bt_$L" --memory-budget 13 \
    --write-file-times "${expect[@]}" ${EXTRA:-} --junitxml="$out/junit.xml" $(cat "measure/list_$L.txt") \
    > "$out/log.txt" 2>&1
  echo "exit $? wall_s $(( $(date +%s) - start )) extra ${EXTRA:-none}" > "$out/status"
  cp tests/file_times.json tests/file_memory.json "$out/"
  git checkout -- tests/file_times.json tests/file_memory.json
  tail -n 40 "$out/log.txt" > "$out/tail.txt"
  rm -rf "/tmp/bt_$L"
  touch "$out/done"
  git add "$out" && git commit -qm "measure: list $L" && git push -q origin HEAD
done
