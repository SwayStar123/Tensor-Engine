#!/usr/bin/env bash
# After both blind answers of a case: collect them, write the normaliser / referee briefs (fresh mapping) with the
# case-type notes.  BLIND_P=<P> after_blind.sh CASE FILE "AXES" "AXIS WORDS"
cd "$(dirname "$0")"
PY=C:/Users/ASUS/AppData/Local/Python/pythoncore-3.14-64/python.exe
bash collect.sh "$1"
$PY briefs.py "$1" "$2" "$3" "$4" > /dev/null
notes=w4_notes.md; [ "${2#prim_}" != "$2" ] && notes=prim_notes.md
cat "$notes" >> "briefs/$BLIND_P-$1-normaliser.md"
echo "briefs/$BLIND_P-$1-normaliser.md briefs/$BLIND_P-$1-referee.md"
