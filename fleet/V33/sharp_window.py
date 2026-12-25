"""F200-V33 supplementary: the 2026-11-28 window, widths 32, 64, 128 (ratios 1, 2, 4), 12 seeds, the four arms.

    PYTHONPATH=. python fleet/V33/sharp_window.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure as m
from tensor_engine import ADAM

for oname, obj in (("ce", m.CROSS_ENTROPY), ("value", m.VALUE)):
    graph = m.router(obj)
    d, rules = m._trial(graph, ADAM, "width", **m.SETTINGS)
    for whole in (True, False):
        per = [np.polyfit(np.log((1, 2, 4)), np.log([m.one(graph, d, rules, r, k, whole)["F"] for r in (1, 2, 4)]), 1)[0]
               for k in range(12)]
        print(f"{oname:5s} {'whole' if whole else 'own':5s} {np.mean(per):+.3f} +- {np.std(per, ddof=1) / np.sqrt(12):.3f}",
              flush=True)

# dp = F rms(ds) / N, N fixed: the 2026-11-28 -0.49 is dp's slope; split it into F's and ds's.
graph = m.router(m.CROSS_ENTROPY)
d, rules = m._trial(graph, ADAM, "width", **m.SETTINGS)
for whole in (True, False):
    rows = [[m.one(graph, d, rules, r, k, whole) for r in (1, 2, 4)] for k in range(12)]
    for key in ("dp", "F", "ds", "s"):
        per = [np.polyfit(np.log((1, 2, 4)), np.log([x[key] for x in row]), 1)[0] for row in rows]
        print(f"ce {'whole' if whole else 'own':5s} slope of {key:2s} {np.mean(per):+.3f} +- {np.std(per, ddof=1) / np.sqrt(12):.3f}")
