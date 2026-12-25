"""Tables and verdicts for PREREG.md from results/fleet_V12/runs.jsonl.

    python fleet/V12/analyze.py > fleet/V12/tables.md
"""
from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = [json.loads(line) for line in open(ROOT / "results" / "fleet_V12" / "runs.jsonl")]
ERRORS = [r for r in RUNS if "error" in r]
RUNS = [r for r in RUNS if "error" not in r]
LOG_VOCAB = math.log(32)


def plateau(xs):
    xs = np.asarray(xs, float)
    return float(np.nanmean(xs[-max(1, len(xs) // 5):]))


def t_eq(t, theta):
    """First checkpoint from which the 5-checkpoint running mean of theta stays within 10% of the plateau; None where
    the initial theta is already within 25% of it (no resolvable warmup)."""
    theta = np.asarray(theta, float)
    start = theta[np.isfinite(theta)][0]
    level = plateau(theta)
    if abs(start / level - 1) <= 0.25:
        return None
    smooth = np.array([np.nanmean(theta[max(0, i - 2):i + 3]) for i in range(len(theta))])
    outside = np.nonzero(~(np.abs(smooth / level - 1) <= 0.10))[0]
    return float(t[outside[-1] + 1]) if len(outside) and outside[-1] + 1 < len(t) else (float(t[0]) if not len(outside)
                                                                                         else math.nan)


def efold(t, overlap):
    overlap = np.asarray(overlap, float)
    below = np.nonzero(overlap < math.exp(-1))[0]
    return float(t[below[0]]) if len(below) else math.nan


def per_name(run):
    """name -> statistics, the median over the name's layer copies."""
    copies = defaultdict(list)
    for key, g in run["groups"].items():
        horizons = run["steps"] * g["lr"] * g["wd"]
        copies[key.rsplit("__", 1)[0]].append({
            "theta": plateau(g["theta"]), "theta0": next((x for x in g["theta"] if x == x), math.nan),
            "predicted": math.sqrt(2 * g["lr"] * g["wd"]), "lrwd": g["lr"] * g["wd"], "horizons": horizons,
            "F": g["norm"][-1] / g["norm0"] if g["norm0"] else math.nan,
            "Fdev": max(abs(n / g["norm0"] - 1) for n in g["norm"]) if g["norm0"] else math.nan,
            "A": g["share"] / g["share_random"] if g["share"] and g["share_random"] else math.nan,
            "t_eq": t_eq(run["t"], g["theta"]), "efold": efold(run["t"], g["overlap"]),
            "early": float(np.nanmean(g["theta"][:max(1, len(g["theta"]) // 5)])),
            "fan_in": g["shape"][-1]})
    out = {}
    for name, rows in copies.items():
        out[name] = {k: (float(np.nanmedian([r[k] for r in rows if r[k] is not None]))
                         if any(r[k] is not None for r in rows) else None) for k in rows[0]}
        out[name]["unresolved"] = sum(r["t_eq"] is None for r in rows)
    return out


STATS = [(r, per_name(r)) for r in RUNS]
NAMES = list(STATS[0][1])


def cell(arm, tag, stat, name, **where):
    """Per-seed values of ``stat`` for ``name`` in the runs matching ``where``."""
    return [s[name][stat] for r, s in STATS if r["arm"] == arm and r["tag"] == tag
            and all(r[k] == v for k, v in where.items()) and s[name][stat] is not None]


def slope(xs, ys):
    xs, ys = np.log(np.asarray(xs, float)), np.log(np.asarray(ys, float))
    keep = np.isfinite(ys)
    return float(np.polyfit(xs[keep], ys[keep], 1)[0]) if keep.sum() >= 2 else math.nan


def axis_slopes(arm, stat, axis, other, values, others, tag="main"):
    """name -> {other value: (slope of the seed-mean, per-seed slopes' std)}."""
    out = {}
    for name in NAMES:
        out[name] = {}
        for o in others:
            per_seed = np.array([cell(arm, tag, stat, name, **{axis: v, other: o}) for v in values], float)
            if per_seed.size == 0 or per_seed.shape[1] == 0:
                continue
            seeds = [slope(values, per_seed[:, i]) for i in range(per_seed.shape[1])]
            out[name][o] = (slope(values, np.nanmean(per_seed, 1)), float(np.nanstd(seeds)))
    return out


def table(title, slopes, others, label):
    print(f"\n### {title}\n")
    print("| name | " + " | ".join(f"{label}={o}" for o in others) + " |")
    print("|---|" + "---|" * len(others))
    for name, row in slopes.items():
        print(f"| {name} | " + " | ".join(f"{row[o][0]:+.3f} ± {row[o][1]:.3f}" if o in row else "-" for o in others)
              + " |")


def flat(slopes):
    return [v[0] for row in slopes.values() for v in row.values() if v[0] == v[0]]


W, D = (1, 2, 4), (1, 2)
print(f"runs {len(RUNS)}, errors {len(ERRORS)}")
for e in ERRORS:
    print("ERROR", e["arm"], e["width"], e["depth"], e["seed"], e["error"])

print("\n## Run health (final loss; ln 32 = 3.47 is a dead model)\n")
print("| arm | tag | lr | wd | width | depth | steps | final loss (seeds) | min theta_eq / predicted |")
print("|---|---|---|---|---|---|---|---|---|")
health = defaultdict(list)
for r, s in STATS:
    health[(r["arm"], r["tag"], r["lr"], r["wd"], r["width"], r["depth"], r["steps"])].append(
        (float(np.mean(r["loss"][-5:])), min((v["theta"] / v["predicted"] for v in s.values() if v["predicted"] > 0),
                                              default=math.nan)))
for key, rows in sorted(health.items()):
    print("| " + " | ".join(str(k) for k in key) + " | " + ", ".join(f"{a:.2f}" for a, _ in rows) + " | "
          + ", ".join(f"{b:.2g}" for _, b in rows) + " |")

print("\n## P1: equilibrium angle per step, default decay\n")
print("theta_eq (seed mean) and the engine-read sqrt(2 lr wd):\n")
print("| name | " + " | ".join(f"w{w} d{d}" for w in W for d in D) + " | sqrt(2 lr wd) |")
print("|---|" + "---|" * 7)
for name in NAMES:
    print(f"| {name} | " + " | ".join(f"{np.mean(cell('default', 'main', 'theta', name, width=w, depth=d)):.4f}"
                                     for w in W for d in D)
          + f" | {np.mean(cell('default', 'main', 'predicted', name)):.4f} |")
p1w = axis_slopes("default", "theta", "width", "depth", W, D)
p1d = axis_slopes("default", "theta", "depth", "width", D, W)
table("width slope of theta_eq (default)", p1w, D, "depth")
table("depth slope of theta_eq (default)", p1d, W, "width")
plant = axis_slopes("plant", "theta", "width", "depth", W, (1,))
table("width slope of theta_eq (plant: wd x width^1/2; predicted 0.25)", plant, (1,), "depth")
table("width slope of the engine-read sqrt(2 lr wd), plant", axis_slopes("plant", "predicted", "width", "depth", W, (1,)),
      (1,), "depth")
worst = max(abs(x) for x in flat(p1w) + flat(p1d))
power = all(0.15 <= x <= 0.35 for x in flat(plant))
verdict = "CONFIRMED" if worst <= 0.10 else "REFUTED" if worst > 0.20 else "MIXED"
print(f"\nP1: max |slope| {worst:.3f} -> {verdict}; plant slopes {min(flat(plant)):.3f}..{max(flat(plant)):.3f} -> "
      f"{'power' if power else 'NO POWER'}")

print("\n## P2: time to equilibrium\n")
configs = ((1e-2, 4.0, "horizon"), (1e-2, 1.0, "main"), (1e-2, 0.25, "horizon"), (2e-2, 0.5, "horizon"))
medians = []
for w, d in ((1, 1), (4, 2)):
    print(f"\nwidth {w} depth {d}: t_eq in steps (seed mean; `-` no resolvable warmup), slope over lr = 1e-2, "
          "and t_eq(2e-2, 0.5) / t_eq(1e-2, 1)\n")
    print("| name | " + " | ".join(f"lr {lr} wd {wd}" for lr, wd, _ in configs) + " | slope | ratio | e-fold x lr wd |")
    print("|---|" + "---|" * 7)
    for name in NAMES:
        ts = [cell("default", tag, "t_eq", name, width=w, depth=d, lr=lr, wd=wd) for lr, wd, tag in configs]
        means = [float(np.nanmean(x)) if len(x) else math.nan for x in ts]
        fold = [np.nanmean(cell("default", tag, "efold", name, width=w, depth=d, lr=lr, wd=wd)) * lr * wd
                for lr, wd, tag in configs]
        s = slope([0.04, 0.01, 0.0025], means[:3])
        ratio = means[3] / means[1]
        medians.append((s, ratio))
        print(f"| {name} | " + " | ".join("-" if m != m else f"{m:.0f}" for m in means) + f" | {s:+.2f} | {ratio:.2f} | "
              + ", ".join(f"{f:.2f}" for f in fold) + " |")
s_med = float(np.nanmedian([m[0] for m in medians]))
r_med = float(np.nanmedian([m[1] for m in medians]))
ok = -1.2 <= s_med <= -0.8 and abs(r_med - 1) <= 0.25
verdict = "CONFIRMED" if ok else "REFUTED" if not -1.4 <= s_med <= -0.6 else "MIXED"
print(f"\nP2: median slope {s_med:+.2f}, median equal-product ratio {r_med:.2f} -> {verdict}")

print("\n## P3: decay_radius='init'\n")
print("horizons run (steps x lr wd, seed mean):\n")
print("| name | " + " | ".join(f"w{w} d{d}" for w in W for d in D) + " |")
print("|---|" + "---|" * 6)
for name in NAMES:
    print(f"| {name} | " + " | ".join(f"{np.mean(cell('init', 'main', 'horizons', name, width=w, depth=d)):.1f}"
                                     for w in W for d in D) + " |")
for stat, what in (("F", "Frobenius ratio F"), ("A", "aligned share A"), ("theta", "theta_eq")):
    print(f"\n{what}, init arm (seed mean):\n")
    print("| name | " + " | ".join(f"w{w} d{d}" for w in W for d in D) + " |")
    print("|---|" + "---|" * 6)
    for name in NAMES:
        print(f"| {name} | " + " | ".join(f"{np.nanmean(cell('init', 'main', stat, name, width=w, depth=d)):.3g}"
                                         for w in W for d in D) + " |")
fw = axis_slopes("init", "F", "width", "depth", W, D)
aw = axis_slopes("init", "A", "width", "depth", W, D)
table("width slope of F (init)", fw, D, "depth")
table("width slope of A (init; predicted 0.5 where fan-in grows)", aw, D, "depth")
table("width slope of A (default arm, descriptive)", axis_slopes("default", "A", "width", "depth", W, D), D, "depth")
table("width slope of theta_eq (init)", axis_slopes("init", "theta", "width", "depth", W, D), D, "depth")
table("width slope of the engine-read sqrt(2 lr wd) (init)",
      axis_slopes("init", "predicted", "width", "depth", W, D), D, "depth")
grows = [n for n in NAMES if len({tuple(cell("init", "main", "fan_in", n, width=w, depth=1)) for w in W}) > 1]
a_med = float(np.nanmedian([v[0] for n in grows for v in aw[n].values()]))
f_max = max(abs(x) for x in flat(fw))
print(f"\nfan-in grows with width: {grows}")
print(f"P3a: max |F width slope| {f_max:.3f} -> {'HELD' if f_max <= 0.15 else 'NOT HELD'}")
print(f"P3b: median A width slope {a_med:+.3f} -> "
      f"{'CONFIRMED' if 0.35 <= a_med <= 0.65 else 'WEAKER' if 0.10 < a_med < 0.35 else 'REFUTED' if a_med <= 0.10 else 'STRONGER'}")

print("\n## Control: Sphere(ADAM)\n")
print("| name | max over runs of max_t abs(F - 1) | early theta / plateau theta (range over runs) |")
print("|---|---|---|")
for name in NAMES:
    dev = [s[name]["Fdev"] for r, s in STATS if r["arm"] == "sphere"]
    ratio = [s[name]["early"] / s[name]["theta"] for r, s in STATS if r["arm"] == "sphere"]
    print(f"| {name} | {np.nanmax(dev):.2g} | {min(ratio):.2f}..{max(ratio):.2f} |")
