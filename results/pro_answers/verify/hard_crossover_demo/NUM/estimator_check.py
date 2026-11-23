"""Split-half 1/P_eff against the plug-in with law.inv_p's 1/n correction, per law and kind (median and range of
P_split / P_plugin-corrected over matrices, seeds and B)."""
import glob
import json
import numpy as np
from analyze_peff import kind, KINDS
from law import inv_p
rows = [r for p in sorted(glob.glob("rows/dense_*.json")) for r in json.load(open(p))]
for law in dict.fromkeys(r["law"] for r in rows):
    line = []
    for k in KINDS:
        q = [inv_p({"n": r["n"], "inv_p": r["inv_p_plugin"]}) / r["inv_p"] for r in rows if r["law"] == law and kind(r["name"]) == k]
        line.append(f"{k} {np.median(q):.2f} [{min(q):.2f},{max(q):.2f}]")
    print(f"{law:13s} " + " | ".join(line))
