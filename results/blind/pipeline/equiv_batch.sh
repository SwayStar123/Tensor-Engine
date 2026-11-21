#!/usr/bin/env bash
# Equivalence check of each case in its own interpreter (a failure does not stop the rest).  equiv_batch.sh CASE..
cd "$(dirname "$0")"
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
for c in "$@"; do
  echo "=== $c"; PYTHONPATH="${BLIND_BASE:-D:/wt/base-blind4}" $PY equiv.py "$c" 2>&1 | tail -3
done
