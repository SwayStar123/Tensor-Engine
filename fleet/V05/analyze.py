"""Slopes and tables from measure.py's results (PREREG.md's statistic: slope of log seed-mean on log K)."""
import json
import sys
from collections import defaultdict

from measure import KS, N, slope

rows = json.load(open(sys.argv[1]))
cells = defaultdict(list)
for r in rows:
    if r["kind"] == "eps":
        cells["eps", r["power"], "fc2_move", r["K"]].append(r["fc2_move"])
        continue
    for when in ("init", "step30"):
        for stat in ("g_h", "g_W", "head_row"):
            cells[r["kind"], r["prior"], when, stat, r["K"]].append(r[when][stat])
mean = {k: sum(v) / len(v) for k, v in cells.items()}
spread = {k: max(v) / min(v) for k, v in cells.items()}
print("| cell | stat | " + " | ".join(f"K={k}" for k in KS) + " | slope | slope K>=512 | max seed ratio |")
print("|---|---|" + "---|" * (len(KS) + 3))
for kind, prior in (("ce", "uniform"), ("ce", "zipf"), ("plant", "uniform"), ("mse", "uniform")):
    for when in ("init", "step30"):
        for stat in ("g_h", "g_W", "head_row"):
            vals = [mean[kind, prior, when, stat, k] for k in KS]
            print(f"| {kind}/{prior}/{when} | {stat} | " + " | ".join(f"{v:.3g}" for v in vals)
                  + f" | {slope(KS, vals):+.3f} | {slope(KS[3:], vals[3:]):+.3f} | "
                  + f"{max(spread[kind, prior, when, stat, k] for k in KS):.2f} |")
closed = [(1 + N / k) ** 0.5 for k in KS]
measured = [mean["mse", "uniform", "init", "g_h", k] for k in KS]
print("\nmse init g_h over closed form sqrt(1 + n/K), normalised at the largest K:",
      " ".join(f"{m / c / (measured[-1] / closed[-1]):.3f}" for m, c in zip(measured, closed)))
print("\n| eps power | " + " | ".join(f"K={k}" for k in KS) + " | slope |")
print("|---|" + "---|" * (len(KS) + 1))
for power in (0.0, 0.5, 1.0):
    vals = [mean["eps", power, "fc2_move", k] for k in KS]
    print(f"| {power} | " + " | ".join(f"{v:.3g}" for v in vals) + f" | {slope(KS, vals):+.3f} |")
    print(f"| {power} predicted/measured ratio to K=64 | "
          + " | ".join(f"{2 / (1 + (k / 64) ** power):.3g}/{v / vals[0]:.3g}" for k, v in zip(KS, vals)) + " | |")
