"""`watch.py` rows: per group, its change of a tensor (default the logits) at each ratio and the slope over ratios.

    python groups.py ROWS.json [TENSOR_PART] [GROUP_PART]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

rows = json.load(open(sys.argv[1]))
part = sys.argv[2] if len(sys.argv) > 2 else None
group_part = sys.argv[3] if len(sys.argv) > 3 else ""
ratios = sorted({r["ratio"] for r in rows})
x = np.log(np.array(ratios, dtype=float))
w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
logits = next(iter(rows[0]["changes"]))
cell = defaultdict(lambda: defaultdict(dict))
for r in rows:
    for t, v in r["changes"].items():
        if (t == logits) if part is None else (part in t):
            cell[r["group"], t][r["ratio"]][r["seed"]] = v
out = []
for (group, t), by in cell.items():
    if group_part not in group or any(q not in by for q in ratios) or any(v == 0 for q in ratios for v in by[q].values()):
        continue
    per_seed = [sum(wi * math.log(by[q][s]) for wi, q in zip(w, ratios)) for s in sorted(set.intersection(*(set(by[q]) for q in ratios)))]
    means = [float(np.mean(list(by[q].values()))) for q in ratios]
    out.append((means[0], group, t, means, float(np.mean(per_seed)), float(np.std(per_seed, ddof=1) / math.sqrt(len(per_seed)))))
for _, group, t, means, slope, se in sorted(out, reverse=True):
    print(f"{group} -> {t}: " + " ".join(f"{m:.3g}" for m in means) + f" | slope {slope:+.3f} ± {se:.3f}")
