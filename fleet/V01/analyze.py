"""F200-V01 tables from `step_check.py`'s JSON: python fleet/V01/analyze.py CLEAN.json PLANT.json CONTROL.json"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

CLASSES = ("wq", "wk", "wv", "wo", "w1", "w3", "w2", "out")


def per_seed(rows, cls, step, value):
    """{seed: {n: mean over blocks of value(row)}} for a class and step, rows with a law only."""
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["cls"] == cls and r["step"] == step and r["a_pred"] is not None:
            cells[r["seed"]][r["n"]].append(value(r))
    return {seed: {n: float(np.mean(v)) for n, v in by.items()} for seed, by in cells.items()}


def slope(by_n):
    ns = sorted(by_n)
    return float(np.polyfit(np.log2(ns), [by_n[n] for n in ns], 1)[0]) if len(ns) >= 3 else math.nan


def stat(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return math.nan, math.nan
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values))) if len(values) > 1 else math.nan


def rho(r):
    return math.log2(r["a_meas"] / r["a_pred"])


def table(rows, title):
    print(f"\n## {title}\n")
    print("| class | step | level | resid slope b +- SE | meas slope | law slope | rho before | rho after | n(before/after) "
          "| refused | P_eff 64..512 | u max | log2 update RMS |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    out = {}
    for cls in CLASSES:
        for step in (1, 8, 32):
            mine = [r for r in rows if r["cls"] == cls and r["step"] == step]
            ok = [r for r in mine if r["a_pred"] is not None]
            if not ok:
                continue
            seeds = per_seed(rows, cls, step, rho)
            b, se = stat([slope(v) for v in seeds.values()])
            meas, _ = stat([slope(v) for v in per_seed(rows, cls, step, lambda r: math.log2(r["a_meas"])).values()])
            law, _ = stat([slope(v) for v in per_seed(rows, cls, step, lambda r: math.log2(r["a_pred"])).values()])
            before = [rho(r) for r in ok if r["n"] < r["meeting"]]
            after = [rho(r) for r in ok if r["n"] >= r["meeting"]]
            widths = sorted({r["width"] for r in ok})
            p = "/".join(f"{np.median([r['p_eff'] for r in ok if r['width'] == w]):.0f}" for w in widths)
            level = float(np.mean([rho(r) for r in ok]))
            rms = float(np.mean([math.log2(r["update_rms"]) for r in mine]))
            out[cls, step] = (level, b, se)
            print(f"| {cls} | {step} | {level:+.3f} | {b:+.3f} +- {se:.3f} | {meas:.3f} | {law:.3f} | "
                  f"{np.mean(before) if before else math.nan:+.3f} | {np.mean(after) if after else math.nan:+.3f} | "
                  f"{len(before)}/{len(after)} | {len(mine) - len(ok)}/{len(mine)} | {p} | "
                  f"{max(r['u'] for r in mine):.1e} | {rms:+.2f} |")
    return out


def control(rows):
    print("\n## Control (T = 64, meeting %.1f)\n" % rows[0]["meeting"])
    print("| inputs | law | b +- SE | rho at n = 64, 128, 256, 512 |")
    print("|---|---|---|---|")
    for kind in ("gaussian", "orthogonal"):
        for ref in ("a_population", "a_plug", "a_corrected", "a_gram_fixed"):
            slopes, levels = [], defaultdict(list)
            for seed in sorted({r["seed"] for r in rows}):
                mine = {r["n"]: math.log2(r["a_meas"] / r[ref]) for r in rows
                        if r["kind"] == kind and r["seed"] == seed and r[ref] is not None}
                for n, v in mine.items():
                    levels[n].append(v)
                slopes.append(slope(mine) if len(mine) == 4 else math.nan)
            b, se = stat(slopes)
            shown = ", ".join(f"{np.mean(levels[n]):+.3f}" if levels[n] else "refused" for n in (64, 128, 256, 512))
            print(f"| {kind} | {ref[2:]} | {b:+.4f} +- {se:.4f} | {shown} |")


if __name__ == "__main__":
    clean = table(json.load(open(sys.argv[1])), "Clean")
    plant = table(json.load(open(sys.argv[2])), "Plant: w1 lr exponent + 1/4")
    print("\n## Plant minus clean (residual slope b)\n")
    print("| class | step | delta b | clean SE | plant SE |")
    print("|---|---|---|---|---|")
    for key in clean:
        if key in plant:
            print(f"| {key[0]} | {key[1]} | {plant[key][1] - clean[key][1]:+.3f} | {clean[key][2]:.3f} | {plant[key][2]:.3f} |")
    control(json.load(open(sys.argv[3])))
