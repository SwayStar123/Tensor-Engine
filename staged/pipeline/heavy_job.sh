#!/bin/bash
# Usage: heavy_job.sh <name> [full|leanonly] — run only by heavy_runner.sh. Lean build (if formal/ changed) + rulecheck + full suite
# for ../TE-<name>, appended to res_<name>.txt.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
N=$1; MODE=${2:-full}
OUT="$S/res_$N.txt"
export PYTHONUTF8=1
{
echo "=== LEAN + SUITE"
cd "/d/MyStuff/Programming/Python/AI/projects/TE-$N" || exit 1
if git diff --name-only "$(git merge-base HEAD master)" HEAD | grep -q '^formal/'; then
  # share the main checkout's prebuilt packages (Mathlib) through a junction; a real copy would rebuild Mathlib for hours
  if [ ! -L formal/.lake/packages ]; then
    [ -e formal/.lake/packages ] && { echo "formal/.lake/packages is a real directory: replace it with the junction first"; exit 0; }
    mkdir -p formal/.lake
    powershell -NoProfile -Command "New-Item -ItemType Junction -Path 'D:\MyStuff\Programming\Python\AI\projects\TE-$N\formal\.lake\packages' -Target 'D:\MyStuff\Programming\Python\AI\projects\Tensor Engine\formal\.lake\packages' | Out-Null"
  fi
  [ -d formal/.lake/build ] || robocopy "D:\\MyStuff\\Programming\\Python\\AI\\projects\\Tensor Engine\\formal\\.lake\\build" "D:\\MyStuff\\Programming\\Python\\AI\\projects\\TE-$N\\formal\\.lake\\build" //E //NFL //NDL //NJH //NJS //NP //MT:4 > /dev/null
  export ELAN_HOME='D:\Lean\elan' PATH="/d/Lean/locked:/d/Lean/elan/bin:$PATH"
  BUILD=$(cd formal && LEAN_NUM_THREADS=4 nice -n 15 lake build TensorEngine rulecheck 2>&1)
  echo "$BUILD" | grep -E "^error|Build completed|✖|sorry" | head -15
  if ! echo "$BUILD" | grep -q "Build completed"; then echo "LEAN FAILED: suite skipped"; exit 0; fi
  if git diff --name-only "$(git merge-base HEAD master)" HEAD | grep -q '^formal/TensorEngine/Rules/\|tests/test_rulecheck'; then
    $PY -m pytest tests/test_rulecheck.py tests/test_rulecheck_differential.py -q -p no:cacheprovider --basetemp="$S/pt_${N}_rc" 2>&1 | tail -1 | sed 's/^/rulecheck: /'
  fi
fi
[ "$MODE" = leanonly ] && { echo "suite skipped: review has MUST-FIX"; exit 0; }
nice -n 15 $PY -m pytest -m "not lean" -n 4 --dist loadfile -q --durations=25 -p no:cacheprovider --basetemp="$S/pt_$N" \
  --deselect tests/test_prodigy.py::test_matches_reference_prodigy_with_unit_scales --ignore tests/test_xarch_smoke.py 2>&1 \
  | tee "$S/suite_$N.log" | grep -E "passed|failed|^FAILED|^ERROR" | tail -40
} >> "$OUT" 2>&1
