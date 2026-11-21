#!/usr/bin/env bash
# Cases whose astra and sol answers are both done and whose briefs are not yet written.  ready.sh P
P=$1; p=$(echo "$P" | tr 'A-Z' 'a-z')
for d in C:/blind/$p-*-astra; do
  c=${d#C:/blind/$p-}; c=${c%-astra}
  [ -s "$d/answer.md" ] && [ -s "C:/blind/$p-$c-sol/answer.md" ] && [ ! -e "briefs/$P-$c-normaliser.md" ] && echo "$c"
done
