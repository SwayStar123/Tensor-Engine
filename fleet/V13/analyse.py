"""Slopes in log2 T of measure.py's results, mean +- sd over seeds, against PREREG.md's bands."""
import json
import sys

import numpy as np

data = json.load(open(sys.argv[1]))
lengths = np.array(data["lengths"])


def slope(values, keep):
    return np.polyfit(np.log2(lengths[keep]), np.log2(np.array(values)[keep]), 1)[0]


def series(vocab, rope, name, key):
    """Per seed, the statistic over the lengths."""
    runs = [r for r in data["runs"] if r["vocab"] == vocab and r["rope"] == rope]
    return [[r["maps"][name][key] for r in runs if r["seed"] == seed] for seed in range(3)]


def fit(rows, keep):
    slopes = [slope(row, keep) for row in rows]
    return np.mean(slopes), np.std(slopes)


def cell(rows, keep):
    return "%+.2f+-%.2f" % fit(rows, keep)


full = lengths > 0
for vocab in (16, 64):
    low, high = lengths <= vocab, lengths >= 4 * vocab
    for rope in (False, True):
        names = list(next(r for r in data["runs"] if r["vocab"] == vocab and r["rope"] == rope)["maps"])
        print(f"\n## V = {vocab} (1/pi = {vocab}), {'RoPE' if rope else 'learned positions'}")
        print("| param | sign-step slope T<=1/pi | T>=4/pi | pass 1 | beta_x | beta_g | beta_joint | min(1,bx+bg) | pass 2a "
              "| N_part slope | grad-norm slope |")
        print("|" + "---|" * 11)
        for name in names:
            sign = series(vocab, rope, name, "sign_response")
            row = [name, cell(sign, low), cell(sign, high), "yes" if abs(fit(sign, high)[0]) <= 0.10 else "NO"]
            if name in ("emb", "pos"):
                row += ["-"] * 7
            else:
                bx, bg, bj = (fit(series(vocab, rope, name, key), full)[0] for key in ("P_x", "P_g", "P_joint"))
                predicted = min(1, bx + bg)
                row += ["%+.2f" % bx, "%+.2f" % bg, "%+.2f" % bj, "%+.2f" % predicted,
                        "yes" if abs(bj - predicted) <= 0.15 else "NO",
                        cell(series(vocab, rope, name, "N_part"), full), cell(series(vocab, rope, name, "grad_norm"), full)]
            print("| " + " | ".join(row) + " |")
        if not rope:
            print("positional table, RMS gradient per used row, slope:", cell(series(vocab, rope, "pos", "row_rms"), full))
    print(f"\n## V = {vocab}: prefix sum-pool slopes in N (T = 1024)")
    print("| tensor | N<=1/pi | N>=4/pi | all N |")
    print("|---|---|---|---|")
    pooled = [p["norms"] for p in data["pools"] if p["vocab"] == vocab]
    for name in pooled[0]:
        rows = [p[name] for p in pooled]
        print(f"| {name} | {cell(rows, low)} | {cell(rows, high)} | {cell(rows, full)} |")
