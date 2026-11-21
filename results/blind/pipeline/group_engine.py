"""Concatenate a probe group's per-network engine answers into <P>-<group>-engine.txt, one section per network.
python group_engine.py GROUP [GROUP ...]   (P from $BLIND_P, default P170)"""
import os
import sys
from pathlib import Path

import cases  # noqa: F401  (first: it registers cases_prim)
from cases_prim import CLASSES, GROUPS

OUT = Path(__file__).resolve().parents[2] / "pro_answers"
P = os.environ.get("BLIND_P", "P170")
for group in sys.argv[1:]:
    parts = []
    for case in GROUPS[group]:
        text = (OUT / f"{P}-{case}-engine.txt").read_text(encoding="utf-8")
        parts.append(f"########## network {CLASSES[case]} ##########\n{text}")
    (OUT / f"{P}-{group}-engine.txt").write_text("\n".join(parts), encoding="utf-8")
    print(group, len(parts))
