"""The aligned first-order change -<dl, dZ>/|dl| = lr |G|_1 / |dl| has no crossover: lr sqrt(N |G|_F^2) per group
over widths (`net.py` rows; |G|_1 = c sqrt(N) |G|_F for Gaussian entries), against the RMS change."""
import json
import math
import sys
from collections import defaultdict

import numpy as np

cell = defaultdict(lambda: defaultdict(list))
for path in sys.argv[1:]:
    for r in json.load(open(path)):
        if r["group"] != "all":
            cell[r["group"]][r["n"]].append(r)
for g in ("out", "w2_1", "w2_0", "w1_1", "w3_0", "fd_0", "emb"):
    ws = sorted(cell[g])
    al = [np.mean([r["lr"] * math.sqrt(r["nnz"] * r["gnorm2"]) for r in cell[g][w]]) for w in ws]
    rm = [np.mean([r["meas"]["logits"] for r in cell[g][w]]) for w in ws]
    x = np.log(ws)
    sl = lambda v: float(np.polyfit(x, np.log(v), 1)[0])                           # noqa: E731
    print(f"{g}: lr sqrt(N |G|_F^2) " + " ".join(f"{v:.4g}" for v in al) + f" slope {sl(al):+.3f} | RMS change slope {sl(rm):+.3f}")
