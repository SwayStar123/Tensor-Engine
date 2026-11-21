#!/usr/bin/env bash
# Exec attempts in each blind log: every shell/tool call line, and whether each was rejected by policy.
for f in "$@"; do
  calls=$(grep -c "exec_command\|tool_call\|^exec$\|apply_patch\|web_search" "$f")
  rejected=$(grep -c "rejected: blocked by policy" "$f")
  echo "$f: exec/tool lines=$calls rejected=$rejected"
done
