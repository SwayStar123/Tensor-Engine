"""Tables of `first_step.py` rows: measured change against the law, P_eff, and window slopes.

    python analyze.py ROWS.json [ROWS.json ...]
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

from law import inv_p, meeting, predicted

rows = [r for path in sys.argv[1:] for r in json.load(open(path))]
models = sorted({(r["model"], r["batch"] * r["seq"]) for r in rows})


def stat(v):
    v = np.asarray(v, dtype=float)
    return v.mean(), v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else math.nan


def slopes(by_ratio, ratios, value):
    """The seeds' mean least-squares slope of log value over log ratio (`validate.fit`), on the seeds every ratio has."""
    seeds = sorted(set.intersection(*(set(by_ratio[q]) for q in ratios)))
    x = np.log(np.array(ratios, dtype=float))
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    per_seed = [sum(wi * math.log(value(by_ratio[q][s])) for wi, q in zip(w, ratios)) for s in seeds]
    return stat(per_seed)


for model, tokens in models:
    mine = [r for r in rows if (r["model"], r["batch"] * r["seq"]) == (model, tokens)]
    cell = defaultdict(lambda: defaultdict(dict))
    for r in mine:
        cell[r["name"]][r["ratio"]][r["seed"]] = r
    ratios = sorted({r["ratio"] for r in mine})
    print(f"\n## {model}, {tokens} tokens per step, width ratios {ratios} of 32")
    print("layer | P_eff (largest width) | h | log(measured/law) per ratio | slope 1,4,16 measured | law | "
          "last doubling measured | law")
    pooled = defaultdict(list)
    for name in cell:
        if name == "all":
            continue
        by = cell[name]
        top = by[ratios[-1]]
        inv = float(np.mean([inv_p(r) for r in top.values()]))
        logs = [stat([math.log(r["change"] / predicted(r)) for r in by[q].values()])[0] for q in ratios]
        for q, v in zip(ratios, logs):
            pooled[q].append(v)
        line = [name, f"{1 / inv:.1f}" if inv else "inf", f"{meeting(inv):.0f}",
                " ".join(f"{v:+.3f}" for v in logs)]
        windows = [w for w in ((1, 4, 16), tuple(ratios[-2:])) if all(q in ratios for q in w)]
        for w in windows:
            m, se = slopes(by, w, lambda r: r["change"])
            p, _ = slopes(by, w, predicted)
            line += [f"{m:+.3f} ± {se:.3f}", f"{p:+.3f}"]
        print(" | ".join(line))
    print("all layers, log(measured/law): " + ", ".join(
        f"ratio {q}: mean {np.mean(v):+.3f} min {np.min(v):+.3f} max {np.max(v):+.3f}" for q, v in pooled.items()))
    print("logits' change, slope over ratios", ratios[:1] + ratios[-1:] if len(ratios) < 3 else (1, 4, 16), ":")
    w = (1, 4, 16) if all(q in ratios for q in (1, 4, 16)) else tuple(ratios)
    for name in ("all", "out.weight"):
        m, se = slopes(cell[name], w, lambda r: r["logits"])
        print(f"  {name}: {m:+.3f} ± {se:.3f}")
