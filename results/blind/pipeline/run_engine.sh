#!/usr/bin/env bash
# Freeze the engine's answers for the given cases, one at a time through the PC's expensive-run lock.
# [BLIND_P=P170 BLIND_BASE=D:/wt/base-blind4] run_engine.sh CASE..
cd "$(dirname "$0")"
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
OUT="D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers"
P=${BLIND_P:-P157}; BASE=${BLIND_BASE:-D:/wt/base-v41}
for c in "$@"; do
  PYTHONPATH="$BASE" bash D:/wt/run_expensive.sh $PY engine_answer.py "$c" > "$OUT/$P-$c-engine.txt" 2> "logs/engine-$P-$c.err"
  echo "engine $P $c exit $? $(date +%T)" >> logs/engine.done
done
