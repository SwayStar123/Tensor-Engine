"""Tables of the H test: measured optima per horizon against the frozen ratios, and the arms' regret.

    python -m experiments.test_h.report --sweep DIR --arms DIR --predictions FILE --model mlp [--json FILE]

Per (optimizer, horizon, class): log2 of the measured optimum multiplier (seed spread: the sd over seeds 0-2 of the
per-seed parabola vertex on the last round's sweep), whether it is resolved (on both sides of the last sweep's minimum some point is higher by more
than twice the standard error of the seed-paired difference), the measured ratio to Adam's optimum and its
log2 error against each predictor. Per (optimizer, horizon): each arm's regret in nats (mean and standard error over
seeds 100-107, paired) and the seed sd of the loss at the own optimum.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from experiments.test_h import common
from experiments.test_h.predict import PREDICTORS
from experiments.test_h.sweep import vertex

LOG15 = math.log2(1.5)


def fin(x):
    return math.inf if x == "inf" else float(x)


def spread(sweep) -> tuple[float, bool]:
    """(sd over seeds of the per-seed vertex, in octaves; resolved) of one class's last sweep."""
    js, per_seed = sweep["j"], [[fin(x) for x in row] for row in sweep["per_seed"]]
    seeds = range(len(per_seed[0]))
    verts = [vertex(js, [row[s] for row in per_seed]) * LOG15 for s in seeds]
    mean_v = sum(verts) / len(verts)
    sd_v = math.sqrt(sum((v - mean_v) ** 2 for v in verts) / (len(verts) - 1))
    ys = [sum(row) / len(row) if all(map(math.isfinite, row)) else math.inf for row in per_seed]
    i = min(range(len(ys)), key=ys.__getitem__)

    def rises(rows) -> bool:
        """Some point of ``rows`` lies above the minimum by more than twice the paired standard error (or diverged)."""
        for row in rows:
            if not all(map(math.isfinite, row)):
                return True
            d = [x - y for x, y in zip(row, per_seed[i])]
            m = sum(d) / len(d)
            se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
            if m > 2 * se and m > 0:
                return True
        return False
    resolved = rises(per_seed[:i]) and rises(per_seed[i + 1:])
    return sd_v, resolved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--arms", required=True)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--json")
    args = ap.parse_args()
    cells = json.loads((Path(args.sweep) / "cells.json").read_text())
    arm_path = Path(args.arms) / "arms.json"
    arms = json.loads(arm_path.read_text()) if arm_path.exists() else {}
    ratios = json.loads(Path(args.predictions).read_text())["models"][args.model]["ratios"]
    out = {}
    horizons = sorted({int(k.split("/")[2]) for k in cells if k.startswith(args.model + "/")})
    for optimizer in common.OPTIMIZERS:
        for t in horizons:
            name = f"{args.model}/{optimizer}/{t}"
            if name not in cells:
                continue
            rec, row = cells[name], {"classes": {}}
            adam = cells.get(f"{args.model}/adam/{t}")
            for cls in common.CLASSES:
                sd_v, resolved = spread(rec["rounds"][-1][cls])
                entry = {"log2_opt": math.log2(rec["optimum"][cls]), "seed_sd_oct": sd_v, "resolved": resolved}
                if optimizer != "adam" and adam:
                    measured = math.log2(rec["optimum"][cls] / adam["optimum"][cls])
                    entry["log2_ratio"] = measured
                    entry["error"] = {p: math.log2(ratios[optimizer][cls][p]) - measured for p in PREDICTORS}
                    entry["adam_resolved"] = spread(adam["rounds"][-1][cls])[1]
                row["classes"][cls] = entry
            row["rounds"] = len(rec["rounds"])
            if name in arms:
                n = len(arms[name]["own"]["per_seed"])
                row["own_loss"] = arms[name]["own"]["loss"]["mean"]
                row["own_sd"] = arms[name]["own"]["loss"]["sd"]
                row["regret"] = {a: (fin(r["regret"]["mean"]), fin(r["regret"]["sd"]) / math.sqrt(n))
                                 for a, r in arms[name].items() if a != "own"}
            out[name] = row
            line = " ".join(
                f"{cls[:3]} {e['log2_opt']:+.2f}±{e['seed_sd_oct']:.2f}{'' if e['resolved'] else '?'}"
                + (f" (r {e['log2_ratio']:+.2f}, gain err {e['error']['gain']:+.2f}, stat {e['error']['stat_gain']:+.2f})"
                   if "error" in e else "")
                for cls, e in row["classes"].items())
            print(f"{name:14s} {line}")
            if "regret" in row:
                print(f"{'':14s} own {row['own_loss']:.4f} sd {row['own_sd']:.4f} | regret " + " ".join(
                    f"{a} {m:+.4f}({s:.4f})" for a, (m, s) in row["regret"].items()))
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
