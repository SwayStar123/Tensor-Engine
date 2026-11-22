#!/bin/bash
# Throwaway (branch cl-speed-verify, never merged): before/after wall time, node ids and outcomes of a speed branch.
# usage (repo root, after tools/bootstrap.sh --lean and python tools/lean_cache.py build; copy this file to /tmp first):
#   /tmp/verify.sh NAME BEFORE_REF AFTER_REF "BEFORE FILES" "AFTER FILES"   (optional EXPECT_BEFORE / EXPECT_AFTER="--expect-failure ID ...")
set -u
name=$1 before=$2 after=$3 bfiles=$4 afiles=$5
out=$PWD/verify_out/$name
mkdir -p "$out"
for side in before after; do
  [ -f "$out/$side.done" ] && continue
  if [ $side = before ]; then ref=$before files=$bfiles; else ref=$after files=$afiles; fi
  git checkout -q --detach "$ref" || exit 1
  git rev-parse HEAD > "$out/$side.sha"
  python -m pytest --collect-only -q -p no:cacheprovider $files 2>&1 | grep "::" | sort > "$out/$side.collect.txt"
  start=$(date +%s)
  PYTHONHASHSEED=0 TE_REQUIRE_LEAN=1 python -m pytest -n 4 --dist loadfile --basetemp="/tmp/bt_${name}_$side" \
    --memory-budget 13 --write-file-times $([ $side = before ] && echo "${EXPECT_BEFORE:-}" || echo "${EXPECT_AFTER:-}") --durations=0 --junitxml="$out/$side.junit.xml" $files \
    > "$out/$side.log" 2>&1
  echo "exit $? wall_s $(( $(date +%s) - start ))" > "$out/$side.status"
  cp tests/file_times.json "$out/$side.file_times.json"
  cp tests/file_memory.json "$out/$side.file_memory.json"
  git checkout -q -- tests/file_times.json tests/file_memory.json
  rm -rf "/tmp/bt_${name}_$side"
  touch "$out/$side.done"
done
python - "$out" <<'PY' > "$out/compare.txt"
import sys, xml.etree.ElementTree as ET
from pathlib import Path
out = Path(sys.argv[1])
def outcomes(side):
    res = {}
    for case in ET.parse(out / f"{side}.junit.xml").iter("testcase"):
        file = case.get("file") or case.get("classname", "").replace(".", "/") + ".py"
        kids = {child.tag for child in case}
        kind = "failed" if kids & {"failure", "error"} else "skipped" if "skipped" in kids else "passed"
        res[(case.get("name"))] = res.get(case.get("name"), []) + [kind]
    return {name: sorted(kinds) for name, kinds in res.items()}
ids = {side: [line.split("::", 1)[1] for line in (out / f"{side}.collect.txt").read_text().splitlines()] for side in ("before", "after")}
print("node ids (without file) identical:", sorted(ids["before"]) == sorted(ids["after"]), len(ids["before"]), len(ids["after"]))
print("only before:", sorted(set(ids["before"]) - set(ids["after"]))[:50])
print("only after:", sorted(set(ids["after"]) - set(ids["before"]))[:50])
b, a = outcomes("before"), outcomes("after")
print("outcomes identical:", b == a)
print("differing:", sorted(k for k in set(b) | set(a) if b.get(k) != a.get(k))[:50])
for side in ("before", "after"):
    print(side, (out / f"{side}.status").read_text().strip(), "|", (out / f"{side}.log").read_text().strip().splitlines()[-1])
PY
cat "$out/compare.txt"
