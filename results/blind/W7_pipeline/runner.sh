#!/bin/bash
# The lead's runner (three copies of this loop run): engine jobs only go through it.
#   queue/<case>.req            -> freeze.py on W7_<case>      (log engine/freeze.log, marker engine/freeze.done)
#   queue/<case>@<script>.probe -> python W7_<case>/<script>.py (log engine/<script>.log, marker engine/<script>.done)
cd "$(dirname "$0")"
while true; do
  for job in queue/*.req queue/*.probe; do
    [ -e "$job" ] || continue
    name=$(basename "$job")
    mv "$job" "queue/$name.run.$$" 2>/dev/null || continue
    if [[ "$name" == *.req ]]; then
      case=${name%.req}
      stem=freeze
      command=(python freeze.py "../W7_$case")
    else
      case=${name%%@*}
      stem=${name#*@}
      stem=${stem%.probe}
      command=(python "$stem.py")
    fi
    out="$PWD/../W7_$case/engine"
    mkdir -p "$out"
    rm -f "$out/$stem.done"
    if [[ "$name" == *.req ]]; then
      ( ulimit -v 9000000; OMP_NUM_THREADS=2 timeout 1500 "${command[@]}" ) > "$out/$stem.log" 2>&1
    else
      ( cd "../W7_$case" && ulimit -v 9000000 && OMP_NUM_THREADS=2 timeout 900 "${command[@]}" ) > "$out/$stem.log" 2>&1
    fi
    echo "exit=$? $(date -u +%H:%M:%S)" > "$out/$stem.done"
    rm -f "queue/$name.run.$$"
  done
  sleep 2
done
