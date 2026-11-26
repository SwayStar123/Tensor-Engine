"""Learning-rate transfer across width or depth on architectures beyond the GPT (validation target 2).

For each arm (sp: standard parameterization, one AdamW lr; mup / hyperp: the engine's rules for the
traced model, base lr at the --reference size, sweep-wide, whose selected lr the regret transfers) and each width
(or depth), sweep the lr over an octave grid with several seeds, cosine to 0 with 5% warmup. The grid is
extended by an octave at an edge while the best lr (mean val loss over seeds) sits there. Results are JSON
lines (one per run; reruns skip runs already recorded, so a killed job resumes).

With correct rules the best lr (selected on val) stays put across the axis; under sp it drifts.
Reported per arm: mean val loss per lr, the best lr, the test loss there (mean +- sd over seeds),
the sub-grid optimum (parabola through the best point and its neighbours, per seed), the drift of
that optimum per doubling of the axis, and the transfer regret: test loss at each size using the lr
selected at the recorded reference size, minus the test loss at that size's own best lr. A one-size run is a shard
of a larger sweep and names the sweep's --reference; a report refuses records tuned at different builds.

    python -m experiments.xarch_transfer --task vit --axis width --values 64,128,256,512 --depth 4
    python -m experiments.xarch_transfer --task vit --axis depth --values 2,4,8,16 --width 128
    python -m experiments.xarch_transfer --task vit --axis width --report results/xarch_transfer_vit_width.jsonl
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.xarch_common import TASKS, cached_run, load
from experiments.reporting import quadratic_vertex

OFFSETS = (-3, -2, -1, 0, 1, 2)       # initial grid: octaves around the task's centre for the arm


def fit_optimum(log2_lrs, losses):
    """Fit log loss around the grid minimum, using up to two neighbours each side; None at an edge or nonconvex fit."""
    x, y = np.asarray(log2_lrs, float), np.log(np.asarray(losses, float))
    finite = np.isfinite(y)
    if not finite.any():
        return None
    i = int(np.nanargmin(np.where(finite, y, np.inf)))
    if i == 0 or i == len(x) - 1 or not (finite[i - 1] and finite[i + 1]):
        return None
    keep = [k for k in range(max(0, i - 2), min(len(x), i + 3)) if finite[k]]
    vertex, a = quadratic_vertex(x[keep], y[keep])
    return vertex if a > 0 else None


def _validate_grid_coordinate(name, value, *, positive=False):
    if not math.isfinite(value) or (positive and value <= 0):
        qualifier = "positive " if positive else "finite "
        raise ValueError(f"{name} must be {qualifier}and finite, got {value}")


def mean_val(records, log2_lr):
    lr = 2.0 ** log2_lr
    vals = [r["val_loss"] for r in records if r["lr"] == lr]
    return float(np.mean(vals)) if vals and all(np.isfinite(vals)) else float("inf")


def per_seed_drifts(records, axis):
    """Fitted optimum drift for seeds having a bracketed fit at every size."""
    sizes = sorted({r[axis] for r in records})
    seeds = sorted({r["seed"] for r in records})
    out = {}
    for seed in seeds:
        fits = []
        for size in sizes:
            selected = [r for r in records if r[axis] == size and r["seed"] == seed]
            per = {math.log2(r["lr"]): r["val_loss"] for r in selected}
            xs = sorted(per)
            fit = fit_optimum(xs, [per[x] for x in xs])
            if fit is None:
                break
            fits.append(fit)
        if len(fits) == len(sizes) and len(sizes) >= 2:
            out[seed] = float(np.polyfit(np.log2(sizes), fits, 1)[0])
    return out


def sweep(path, task, method, width, depth, steps, seeds, centre, reference, spacing=1.0, max_extend=3):
    """Grid of ``spacing`` octaves around ``centre`` (base lrs at the (width, depth) ``reference``), extended at an edge
    while the best mean val loss is there."""
    _validate_grid_coordinate("spacing", spacing, positive=True)
    _validate_grid_coordinate("centre", centre)
    grid = [centre + o * spacing for o in OFFSETS]
    records = []

    def run_point(e):
        for s in seeds:
            records.append(cached_run(path, task_name=task, method=method, width=width, depth=depth, seed=s,
                                      steps=steps, lr=2.0 ** e, reference=reference))

    for e in grid:
        run_point(e)
    for _ in range(max_extend):
        best = min(grid, key=lambda e: mean_val(records, e))
        if best == min(grid) and math.isfinite(mean_val(records, best)):
            grid.insert(0, best - spacing)
            run_point(best - spacing)
        elif best == max(grid):
            grid.append(best + spacing)
            run_point(best + spacing)
        else:
            break
    return records


def report(path, axis):
    """Report each sweep along ``axis`` in ``path``: rows whose other size is their tuning build's, grouped by that size,
    steps, batch and wd (rows of the other axis's sweeps never enter); one tuning build per sweep."""
    fixed = "depth" if axis == "width" else "width"
    sweeps = defaultdict(list)
    for r in load(path):
        reference = dict(zip(("width", "depth"), r["reference"]))
        if r[fixed] == reference[fixed]:
            sweeps[(r[fixed], r["steps"], r["batch_size"], r["wd"])].append(r)
    for (size, steps, batch, wd), records in sorted(sweeps.items()):
        references = {tuple(r["reference"]) for r in records}
        if len(references) > 1:
            raise ValueError(f"{path}: {fixed} {size} sweep records tuned at different builds {sorted(references)}")
        reference = dict(zip(("width", "depth"), references.pop()))
        print(f"reference build (base lrs tuned there): {reference}, steps {steps}, batch {batch}, wd {wd}")
        report_sweep(records, axis, reference)


def report_sweep(records, axis, reference):
    rows = defaultdict(list)
    for r in records:
        rows[(r["method"], r[axis])].append(r)
    methods = sorted({m for m, _ in rows}, key=lambda m: ("sp", "mup", "hyperp").index(m) if m in ("sp", "mup", "hyperp") else 9)
    for method in methods:
        sizes = sorted(v for m, v in rows if m == method)
        lrs = sorted({math.log2(r["lr"]) for v in sizes for r in rows[(method, v)]})
        print(f"\n{method}: mean val loss over seeds (log2 lr columns); best on val; test at best (mean +- sd);"
              f" fitted optimum per seed (median [min, max])")
        print(f"{axis:>6} " + " ".join(f"{e:>7g}" for e in lrs) + "   best   test at best        fit")
        best_lr, test_at, optima = {}, {}, {}
        for v in sizes:
            recs = rows[(method, v)]
            means = [mean_val(recs, e) for e in lrs]
            b = lrs[int(np.argmin(means))]
            best_lr[v] = b
            tests = [r["test_loss"] for r in recs if math.log2(r["lr"]) == b]
            test_at[v] = {e: [r["test_loss"] for r in recs if math.log2(r["lr"]) == e] for e in lrs}
            seeds = sorted({r["seed"] for r in recs})
            fits = []
            for s in seeds:
                per = {math.log2(r["lr"]): r["val_loss"] for r in recs if r["seed"] == s}
                xs = [e for e in lrs if e in per]
                f = fit_optimum(xs, [per[e] for e in xs])
                if f is not None:
                    fits.append(f)
            optima[v] = float(np.median(fits)) if len(fits) == len(seeds) else None
            fit = (f"{np.median(fits):+.2f} [{min(fits):+.2f}, {max(fits):+.2f}]" if len(fits) == len(seeds)
                   else f"edge for {len(seeds) - len(fits)} seed(s)")
            acc = [r.get("test_acc") for r in recs if math.log2(r["lr"]) == b]
            acc_s = f" acc {np.mean(acc):.3f}" if acc and acc[0] is not None else ""
            print(f"{v:>6} " + " ".join(f"{m:7.4f}" if math.isfinite(m) else "    inf" for m in means)
                  + f"  {b:+5g}   {np.mean(tests):.4f} +- {np.std(tests):.4f}{acc_s}   {fit}")
        fitted = [(v, o) for v, o in optima.items() if o is not None]
        if len(fitted) >= 2:
            slope = np.polyfit(np.log2([v for v, _ in fitted]), [o for _, o in fitted], 1)[0]
            print(f"  drift of the fitted optimum: {slope:+.2f} octaves per doubling of {axis}"
                  f" (0 = perfect transfer; sp under muP theory: about -1 for hidden-dominated width)")
            method_records = [r for v in sizes for r in rows[(method, v)]]
            per_seed = per_seed_drifts(method_records, axis)
            if per_seed:
                print(f"  per-seed drift (seeds fitted at every {axis}): "
                      + ", ".join(f"seed {s} {d:+.2f}" for s, d in per_seed.items()))
        base = reference[axis]
        if base not in best_lr:
            print(f"  transfer regret: n/a (the reference {axis} {base} was not run)")
            continue
        regrets = []
        for v in sizes:
            if v == base:
                continue
            at_base = test_at[v].get(best_lr[base], [])
            own = test_at[v][best_lr[v]]
            if at_base:
                regrets.append(f"{v}: {np.mean(at_base) - np.mean(own):+.4f}")
            else:
                regrets.append(f"{v}: (lr 2^{best_lr[base]:g} not run)")
        print(f"  transfer regret (test, lr selected at {axis} {base}): " + ", ".join(regrets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="vit", choices=sorted(TASKS))
    ap.add_argument("--axis", default="width", choices=("width", "depth"))
    ap.add_argument("--values", default="64,128,256,512")
    ap.add_argument("--reference", type=int, default=None,
                    help="size along --axis the lrs are tuned at, sweep-wide (default: the first of --values; "
                         "required with one value, a shard)")
    ap.add_argument("--width", type=int, default=128, help="fixed width when sweeping depth")
    ap.add_argument("--depth", type=int, default=4, help="fixed depth when sweeping width")
    ap.add_argument("--methods", default="sp,mup,hyperp")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--spacing", type=float, default=1.0, help="grid spacing in octaves")
    ap.add_argument("--centre", type=float, default=None, help="log2 lr at the grid's centre (default: the task's)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="only print the report of this results file")
    args = ap.parse_args()
    if args.report:
        report(args.report, args.axis)
        return
    out = args.out or f"results/xarch_transfer_{args.task}_{args.axis}.jsonl"
    task = TASKS[args.task]
    seeds = [int(s) for s in args.seeds.split(",")]
    values = [int(x) for x in args.values.split(",")]
    if args.reference is None:
        if len(values) < 2:
            ap.error("one --values entry is a shard: it requires --reference, the sweep's tuning size")
        args.reference = values[0]
    if len(values) > 1 and args.reference not in values:
        ap.error(f"--reference {args.reference} is not one of the sweep's --values {values}")
    reference = (args.reference, args.depth) if args.axis == "width" else (args.width, args.reference)
    for method in args.methods.split(","):
        for v in values:
            width, depth = (v, args.depth) if args.axis == "width" else (args.width, v)
            centre = task.centre["hyperp" if method == "hyperp_spectral" else method] if args.centre is None else args.centre
            recs = sweep(out, args.task, method, width, depth, args.steps, seeds, centre, reference, args.spacing)
            best = min({math.log2(r["lr"]) for r in recs}, key=lambda e: mean_val(recs, e))
            print(f"{method} {args.axis} {v}: best log2 lr {best:g}, val {mean_val(recs, best):.4f}"
                  f" ({sum(r['seconds'] for r in recs):.0f}s)", flush=True)
    report(out, args.axis)


if __name__ == "__main__":
    main()
