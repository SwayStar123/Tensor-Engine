#!/usr/bin/env bash
# Run blind jobs from a list file, K at a time; a run whose log shows a rate / usage limit is moved aside and retried
# after a back-off.  blind_queue.sh LIST K   (LIST lines: P tag prompt-file model effort)
cd "$(dirname "$0")"
one() {
  P=$1 tag=$2 prompt=$3 model=$4 effort=$5
  p=$(echo "$P" | tr 'A-Z' 'a-z')
  for attempt in 1 2 3 4 5 6; do
    BLIND_P=$P bash run_blind.sh "$tag" "$prompt" "$model" "$effort"
    d=C:/blind/$p-$tag
    if [ -s "$d/answer.md" ]; then echo "DONE $P $tag"; return; fi
    if grep -qi "rate.limit\|usage limit\|429\|too many requests" "$d/log.txt"; then
      mv "$d" "$d.ratelimited.$attempt"; echo "RATELIMIT $P $tag attempt $attempt"; sleep $((attempt * 600))
    else
      echo "FAILED $P $tag (see $d/log.txt)"; return
    fi
  done
}
export -f one
xargs -P "$2" -L 1 bash -c 'one "$@"' _ < "$1"
