"""`first_step.py` rows by layer class: the measured slope against the law's, window by window.

    python summary.py ROWS.json [ROWS.json ...]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

from law import inv_p, meeting, predicted

CLASSES = (("head", ("out.weight",)), ("wo (delta-rule or attention output)", ("wo.weight",)),
           ("w2 (SwiGLU product)", ("w2.weight",)), ("f_up (fan 8)", ("f_up.weight",)), ("normed input", ("",)))


def of(name):
    return next(label for label, ends in CLASSES if name.endswith(ends))


def slope(by, window, value):
    seeds = sorted(set.intersection(*(set(by[q]) for q in window)))
    x = np.log(np.array(window, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    return np.array([sum(wi * math.log(value(by[q][s])) for wi, q in zip(w, window)) for s in seeds])


rows = [r for path in sys.argv[1:] for r in json.load(open(path))]
for model, tokens in sorted({(r["model"], r["batch"] * r["seq"]) for r in rows}):
    cell = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        if (r["model"], r["batch"] * r["seq"]) == (model, tokens) and r["name"] != "all":
            cell[r["name"]][r["ratio"]][r["seed"]] = r
    ratios = sorted({q for by in cell.values() for q in by})
    windows = ([(1, 4, 16)] if {1, 4, 16} <= set(ratios) else []) + list(zip(ratios, ratios[1:]))
    print(f"\n## {model}, {tokens} tokens, widths {[32 * q for q in ratios]}")
    groups = defaultdict(list)
    for name in cell:
        groups[of(name)].append(name)
    for label, names in groups.items():
        top = [np.mean([inv_p(r) for r in cell[n][ratios[-1]].values()]) for n in names]
        p = [1 / v for v in top if v > 0]
        print(f"{label}: {len(names)} matrices, P_eff {min(p):.0f} to {max(p):.0f}, "
              f"h {min(meeting(1 / x) for x in p):.0f} to {max(meeting(1 / x) for x in p):.0f}")
        logs = [math.log(r["change"] / predicted(r)) for n in names for q in ratios for r in cell[n][q].values()]
        print(f"  log(measured / law): {min(logs):+.3f} to {max(logs):+.3f} over every matrix, width and seed")
        for window in windows:
            measured = [slope(cell[n], window, lambda r: r["change"]) for n in names]
            law = [slope(cell[n], window, predicted) for n in names]
            gap = [abs(float((m - p).mean())) for m, p in zip(measured, law)]
            se = [float((m - p).std(ddof=1) / math.sqrt(len(m))) for m, p in zip(measured, law)]
            means = [float(m.mean()) for m in measured]
            laws = [float(p.mean()) for p in law]
            print(f"  widths {[32 * q for q in window]}: measured {min(means):+.3f} to {max(means):+.3f}, law "
                  f"{min(laws):+.3f} to {max(laws):+.3f}, largest |measured - law| {max(gap):.3f} "
                  f"(paired se up to {max(se):.3f}, {len(measured[0])} seeds)")
