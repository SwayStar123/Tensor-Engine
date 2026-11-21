"""Report of `frontier_transfer` runs: how the best learning rate moves along a scaling axis.

Reads one or more JSONL files (glob patterns allowed) and, per (model, arm, axis, steps) (and the other sizes held
fixed and the batch, when those differ), prints for every value of the swept axis:
* the mean validation loss per log2 lr over seeds (``inf``: some seed diverged);
* the best log2 lr on validation, and the test loss (mean +- sample sd over seeds) at that lr;
* the fitted optimum: the parabola through the best grid point and its two neighbours, in log2 lr (flagged ``edge`` when
  the best grid point is the end of the grid: the optimum is not bracketed, so no fit; ``flat`` when the three points are
  not convex or a neighbour diverged: the grid point is reported).
Then the drift of the optimum, in octaves of log2 lr per doubling of the axis value (least squares over the values with a
fitted optimum; ``edge`` / ``flat`` values are skipped, and the grid-best drift over all values is given for reference),
and the regret: validation loss at each value with the lr chosen at the smallest value, minus that value's best
validation loss (the grid best), i.e. what is lost by not re-tuning.

    python -m experiments.frontier_transfer_report "results/frontier_transfer*.jsonl"
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.reporting import bootstrap_optimum, mean_spread, quadratic_optimum, regret

SIZE_AXES = ("width", "depth", "experts")
EXPOSURE_EPS_FIELDS = ("exposure_eps_policy", "exposure_base_eps")


def load(patterns: list[str]) -> list[dict]:
    """Load all records from files matching ``patterns``."""
    paths = sorted({p for pattern in patterns for p in (glob.glob(pattern) or [pattern])})
    rows = []
    for path in paths:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def cell_key(rec: dict) -> tuple:
    """Identify one run."""
    return (rec["model"], rec["arm"], rec["axis"], rec["value"], rec.get("width"), rec.get("depth"),
            rec.get("experts"), rec["log2_lr"], rec["seed"], rec["steps"], rec.get("batch"),
            *(rec[field] for field in EXPOSURE_EPS_FIELDS))


def report_eps_settings(rows: list[dict]) -> dict:
    """The exposure eps settings shared by a report's rows."""
    settings = {tuple(row[field] for field in EXPOSURE_EPS_FIELDS) for row in rows}
    if len(settings) != 1:
        raise ValueError("a report requires one exposure eps policy and value")
    return dict(zip(EXPOSURE_EPS_FIELDS, settings.pop()))


def unique(rows: list[dict]) -> list[dict]:
    """The last record of each run (the same run in several files, or run twice, counts once)."""
    return list({cell_key(row): row for row in rows}.values())


def mean_or_inf(xs: list[float]) -> float:
    return float(np.mean(xs)) if all(math.isfinite(x) for x in xs) else float("inf")


def cells(rows: list[dict]) -> dict[float, dict]:
    """Per log2 lr: seeds, mean val, mean / sd test."""
    by = defaultdict(list)
    for r in rows:
        by[r["log2_lr"]].append(r)
    out = {}
    for e, rs in sorted(by.items()):
        test = [r["test"] for r in rs]
        out[e] = {"n": len(rs), "val": mean_or_inf([r["val"] for r in rs]), "test": mean_or_inf(test),
                  "test_sd": float(np.std(test, ddof=1)) if len(rs) > 1 and all(math.isfinite(t) for t in test)
                  else 0.0}
    return out


def optimum(grid: dict[float, dict]) -> dict:
    """Best grid point selected on validation and its guarded local quadratic fit."""
    finite = [e for e in grid if math.isfinite(grid[e]["val"])]
    if not finite:
        best = min(grid)
        return {"best": best, "val": grid[best]["val"], "test": grid[best]["test"],
                "test_sd": grid[best]["test_sd"], "n": grid[best]["n"], "fit": None,
                "flag": "all diverged"}
    fit = quadratic_optimum(list(grid), [grid[e]["val"] for e in grid])
    best = fit.grid
    return {"best": best, "val": grid[best]["val"], "test": grid[best]["test"],
            "test_sd": grid[best]["test_sd"], "n": grid[best]["n"], "fit": fit.fit, "flag": fit.flag}


def slope(xs: list[float], ys: list[float]) -> float | None:
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 and len(set(xs)) >= 2 else None


def fmt(x: float) -> str:
    return "inf" if not math.isfinite(x) else f"{x:.3f}"


def report_group(key: tuple, rows: list[dict]) -> None:
    eps = report_eps_settings(rows)
    model, arm, axis, steps, fixed, batch = key
    fixed_text = ", ".join(f"{a}={v}" for a, v in fixed)
    print(f"== {model} {arm} axis={axis} steps={steps} batch={batch}" + (f" ({fixed_text})" if fixed_text else ""))
    print(f"  exposure eps: {eps['exposure_eps_policy']} ({eps['exposure_base_eps']})")
    by_value = defaultdict(list)
    for r in rows:
        by_value[r["value"]].append(r)
    values = sorted(by_value)
    grids = {v: cells(by_value[v]) for v in values}
    lrs = sorted({e for g in grids.values() for e in g})
    print("  mean val loss by log2 lr (fewest seeds at any lr in brackets)")
    print("  " + f"{axis:>8s} | " + " ".join(f"{e:>+7.1f}" for e in lrs))
    for v in values:
        cols = [fmt(grids[v][e]["val"]).rjust(7) if e in grids[v] else " " * 6 + "-" for e in lrs]
        print(f"  {v:>8d} | " + " ".join(cols) + f"   [{min(g['n'] for g in grids[v].values())} seeds]")
    opt = {v: optimum(grids[v]) for v in values}
    print("  per value: best log2 lr (val), val, test +- sd at it, fitted optimum")
    for v in values:
        o = opt[v]
        fit = "  n/a" if o["fit"] is None else f"{o['fit']:+.2f}"
        note = f"  <- {o['flag']}" if o["flag"] else ""
        print(f"  {v:>8d}: best {o['best']:+5.1f}  val {fmt(o['val'])}  test {mean_spread([r['test'] for r in by_value[v] if r['log2_lr'] == o['best']], 3)}"
              f"  fit {fit}{note}")
    seed_grids = {v: {seed: {r["log2_lr"]: r["val"] for r in by_value[v] if r["seed"] == seed}
                       for seed in {r["seed"] for r in by_value[v]}} for v in values}
    fit_ci, drift_ci = bootstrap_optimum(seed_grids)
    for v in values:
        if fit_ci[v] is not None:
            print(f"    {v}: fitted optimum 68% bootstrap [{fit_ci[v][0]:+.2f}, {fit_ci[v][1]:+.2f}]")
    print("  drift of the optimum, octaves per doubling of the axis value")
    usable = [v for v in values if opt[v]["flag"] == ""]
    skipped = [f"{v} ({opt[v]['flag']})" for v in values if opt[v]["flag"]]
    d = slope([math.log2(v) for v in usable], [opt[v]["fit"] for v in usable])
    if d is None:
        print(f"    fitted: n/a (fewer than 2 values with a fitted optimum; skipped {', '.join(skipped) or 'none'})")
    else:
        print(f"    fitted: {d:+.3f}" + (f" [68% {drift_ci[0]:+.3f}, {drift_ci[1]:+.3f}]" if drift_ci else "") + f" over values {usable}" + (f"; skipped {', '.join(skipped)}" if skipped else ""))
    finite = [v for v in values if math.isfinite(opt[v]["val"])]
    g = slope([math.log2(v) for v in finite], [opt[v]["best"] for v in finite])
    if g is not None:
        print(f"    grid best (all values, incl. edges): {g:+.3f}")
    base = values[0]
    chosen = opt[base]["best"]
    print(f"  regret of the lr chosen at {axis}={base} (log2 lr {chosen:+.1f}"
          + (f", {opt[base]['flag']}" if opt[base]["flag"] else "") + "): val - best val at that value")
    for v in values:
        if chosen in grids[v]:
            print(f"  {v:>8d}: {regret({e: [r for r in by_value[v] if r["log2_lr"] == e] for e in grids[v]}, chosen, lambda r: r["val"]):+.4f}  (val {fmt(grids[v][chosen]['val'])},"
                  f" best {fmt(opt[v]['val'])})")
        else:
            print(f"  {v:>8d}: n/a (lr not run at this value)")
    print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="JSONL files or glob patterns")
    ap.add_argument("--model", default=None)
    ap.add_argument("--arm", default=None)
    ap.add_argument("--axis", default=None)
    args = ap.parse_args()
    rows = unique(load(args.paths))
    groups = defaultdict(list)
    for r in rows:
        if (args.model and r["model"] != args.model) or (args.arm and r["arm"] != args.arm) \
                or (args.axis and r["axis"] != args.axis):
            continue
        fixed = tuple((a, r[a]) for a in SIZE_AXES if a != r["axis"] and r.get(a) is not None)
        groups[(r["model"], r["arm"], r["axis"], r["steps"], fixed, r.get("batch"))].append(r)
    if not groups:
        print("no records")
    for key in sorted(groups, key=str):
        report_group(key, groups[key])


if __name__ == "__main__":
    main()
