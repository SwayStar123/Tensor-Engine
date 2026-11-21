#!/usr/bin/env bash
# Copy finished blind answers and logs into results/pro_answers (refuses an empty answer).  [BLIND_P=P170] collect.sh CASE..
OUT="D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/results/pro_answers"
P=${BLIND_P:-P157}; p=$(echo "$P" | tr 'A-Z' 'a-z')
for case in "$@"; do for m in astra sol; do
  d=C:/blind/$p-$case-$m
  [ -s "$d/answer.md" ] || { echo "missing $d/answer.md"; continue; }
  cp "$d/answer.md" "$OUT/$P-$case-$m.txt"; cp "$d/log.txt" "$OUT/$P-$case-$m.log"; echo "collected $case-$m"
done; done
