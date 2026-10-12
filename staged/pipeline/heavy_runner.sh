#!/bin/bash
# Runs queued heavy jobs (q/*.sh) one at a time; before each, waits until no suite or lake build is running anywhere.
S="C:/Users/ASUS/AppData/Local/Temp/claude/D--MyStuff-Programming-Python-AI-projects-Tensor-Engine/b27095f8-0c01-4177-b384-21e34a30292b/scratchpad"
busy() {
  powershell -NoProfile -Command "@(Get-CimInstance Win32_Process -Filter \"Name='python.exe' or Name='lake.exe'\" | Where-Object { \$_.Name -eq 'lake.exe' -or \$_.CommandLine -like '*-m pytest*-n *' }).Count" | tr -d '\r'
}
while true; do
  job=$(ls "$S/q"/*.sh 2>/dev/null | head -1)
  if [ -z "$job" ]; then idle=$((idle+1)); [ $idle -gt 180 ] && exit 0; sleep 60; continue; fi
  idle=0
  while [ "$(busy)" != "0" ]; do sleep 60; done
  echo "$(date +%H:%M) start $(basename "$job")"
  bash "$job"
  mv "$job" "$S/q/done/"
  echo "$(date +%H:%M) done $(basename "$job")"
done
