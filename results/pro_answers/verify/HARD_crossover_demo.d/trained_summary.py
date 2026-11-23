"""Compact three-seed table of trained.py's probes: each cell is seeds 1 / 2 / 3 (geometric mean over a kind's matrices)."""
import json
import math
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ref/out"
law = sys.argv[2] if len(sys.argv) > 2 else "real"
seeds = [int(s) for s in sys.argv[3].split(",")] if len(sys.argv) > 3 else [1, 2, 3]
TIMES = ("0", "2", "8", "32", "128", "256")
KINDS = ["b0." + k for k in ("wq", "wk", "wv", "wo", "w1", "w3", "w2")] + ["b1-3." + k for k in ("wq", "wk", "wv", "wo", "w1", "w3", "w2")] + ["head"]


def kind_of(name):
    if name == "out":
        return "head"
    return ("b0." if int(name.split(".")[1]) == 0 else "b1-3.") + name.split(".")[-1]


def gmean(values):
    values = [v for v in values if math.isfinite(v) and v > 0]
    return math.exp(np.mean(np.log(values))) if values else math.inf


runs = {s: json.load(open(f"{OUT}/trained_{law}_s{s}.json")) for s in seeds}
print(f"law {law}; probe loss per seed: " + "; ".join(f"t={t}: " + "/".join(f"{runs[s]['probes'][t]['loss']:.2f}" for s in seeds) for t in TIMES))
for column, title, fmt in (("in", "in-batch sign P_eff (probe 32 x 128)", "%.0f"), ("in_c", "the same, inputs' batch mean removed", "%.0f"),
                           ("fresh", "fresh sign P_eff", "%.0f"), ("pg", "population-gradient count", "%.0f"),
                           ("px", "unweighted input count", "%.0f"), ("top", "top eigen-share of the input second moment", "%.2f")):
    print(f"\n### {title}; seeds " + " / ".join(str(s) for s in seeds))
    print("| kind | " + " | ".join(f"t={t}" for t in TIMES) + " |")
    print("|---" * (len(TIMES) + 1) + "|")
    for kind in KINDS:
        cells = []
        for t in TIMES:
            values = [gmean([e[column] for n, e in runs[s]["probes"][t]["matrices"].items() if kind_of(n) == kind]) for s in seeds]
            cells.append(" / ".join(fmt % v if math.isfinite(v) else "inf" for v in values))
        print(f"| {kind} | " + " | ".join(cells) + " |")
print("\n### population-gradient correlation at lag d, median over the 29 matrices; seeds " + " / ".join(str(s) for s in seeds))
keys = sorted(runs[seeds[0]]["grad_dots"], key=lambda k: [int(x) for x in k.split("+")])
for key in keys:
    cells = []
    for s in seeds:
        values = [d[0] / math.sqrt(d[1] * d[2]) for d in runs[s]["grad_dots"][key].values() if d[1] > 0 and d[2] > 0]
        cells.append(f"{np.median(values):+.2f}")
    print(f"t = {key}: " + " / ".join(cells))
