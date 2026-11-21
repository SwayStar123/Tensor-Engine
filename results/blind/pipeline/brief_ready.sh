#!/usr/bin/env bash
# Write briefs for every ready case of P (prim groups and wave-4 cases), print the case names.  brief_ready.sh P
cd "$(dirname "$0")"
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
P=$1
for c in $(bash ready.sh "$P"); do
  read -r file axes <<< "$($PY -c "import sys; from setups import SETUPS; s=SETUPS[sys.argv[1]]; print(s['file'], s['axes'])" "$c")"
  BLIND_P=$P bash after_blind.sh "$c" "$file" "$axes" "the engine's axis names (width, depth, batch, tokens, experts, granularity, rank)" > /dev/null
  echo "$c"
done
