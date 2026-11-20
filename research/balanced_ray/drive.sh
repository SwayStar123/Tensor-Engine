#!/bin/bash
# Phase T rounds until no edge extensions remain, then phase E; 4 workers per round. Logs wall-clock.
set -e
cd "$(dirname "$0")"
export PYTHONPATH=$(cd ../.. && pwd)
round() {
  for w in 0 1 2 3; do python -W ignore run.py jobs/$1$w.json & done
  wait
}
echo "start $(date -u +%FT%TZ)"
while python jobs.py tune | grep -qv "tune 0 jobs"; do round tune; echo "tune round done $(date -u +%FT%TZ)"; done
python jobs.py eval
round eval
echo "eval done $(date -u +%FT%TZ)"
