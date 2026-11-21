"""`first_step.py` rows: the logits' change under all groups' joint first step, window by window.

    python logits.py ROWS.json [ROWS.json ...]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

rows = [r for path in sys.argv[1:] for r in json.load(open(path)) if r["name"] == "all"]
for model, tokens in sorted({(r["model"], r["batch"] * r["seq"]) for r in rows}):
    by = defaultdict(dict)
    for r in rows:
        if (r["model"], r["batch"] * r["seq"]) == (model, tokens):
            by[r["ratio"]][r["seed"]] = r["logits"]
    ratios = sorted(by)
    out = []
    for a, b in zip(ratios, ratios[1:]):
        seeds = sorted(set(by[a]) & set(by[b]))
        s = np.array([math.log(by[b][k] / by[a][k]) / math.log(b / a) for k in seeds])
        out.append(f"{32 * a}-{32 * b}: {s.mean():+.2f} ± {s.std(ddof=1) / math.sqrt(len(s)):.2f}")
    print(f"{model}, {tokens} tokens: " + ", ".join(out))
