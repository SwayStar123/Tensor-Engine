"""lr-free training vs tuned baselines on one architecture / size (validation target 3).

Same model, data, steps and batch for every arm; three seeds; selection on val, test reported.
* Tuned baselines (sp AdamW, engine mup AdamW, engine HyperP), 5% warmup + cosine to 0, lr tuned per
  condition: half-octave grid around the task's centre, extended by half an octave at an edge while
  the best mean val loss (over seeds) sits there. Each baseline's selected lr is reported with its
  test loss (mean +- sd over seeds).
* lr-free arms (`xarch_common.LR_FREE`): run once per seed, no tuning. The anytime arm's averaging
  power r is chosen on val per run (its last iterate is reported too).
The gap of each lr-free arm is its test loss minus the best tuned baseline's (chosen on val).

    python -m experiments.xarch_lrfree --task vit --width 128 --depth 6 --steps 3000
    python -m experiments.xarch_lrfree --task vit --report results/xarch_lrfree_vit_w128_d6.jsonl
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict

import numpy as np

from experiments.xarch_common import LR_FREE, TASKS, TUNED, cached_run, load

HALF = 0.5


def mean_val(records, e):
    vals = [r["val_loss"] for r in records if r["lr"] is not None and round(math.log2(r["lr"]), 3) == round(e, 3)]
    return float(np.mean(vals)) if vals and all(np.isfinite(vals)) else float("inf")


def tune(path, task, method, width, depth, steps, seeds, centre, max_extend=6):
    grid = [centre + k * HALF for k in (-2, -1, 0, 1, 2)]
    records = []

    def run_point(e):
        for s in seeds:
            records.append(cached_run(path, task_name=task, method=method, width=width, depth=depth, seed=s,
                                      steps=steps, lr=2.0 ** e))

    for e in grid:
        run_point(e)
    for _ in range(max_extend):
        best = min(grid, key=lambda e: mean_val(records, e))
        if best == min(grid) and math.isfinite(mean_val(records, best)):
            grid.insert(0, best - HALF)
            run_point(best - HALF)
        elif best == max(grid):
            grid.append(best + HALF)
            run_point(best + HALF)
        else:
            break
    return records


def summary(values):
    v = np.asarray(values, float)
    return f"{v.mean():.4f} +- {v.std():.4f}" if np.all(np.isfinite(v)) else f"diverged in {int((~np.isfinite(v)).sum())}"


def report(path):
    by = defaultdict(list)
    for r in load(path):
        by[r["method"]].append(r)
    if not by:
        print("no records")
        return
    any_r = next(iter(by.values()))[0]
    print(f"\n{any_r['task']} width {any_r['width']} depth {any_r['depth']}, {any_r['steps']} steps, batch "
          f"{any_r['batch_size']}: test loss mean +- sd over seeds (selection on val)")
    classification = "test_acc" in any_r
    tuned = {}
    for method in TUNED:
        recs = by.get(method)
        if not recs:
            continue
        lrs = sorted({round(math.log2(r["lr"]), 3) for r in recs})
        best = min(lrs, key=lambda e: mean_val(recs, e))
        at = [r for r in recs if round(math.log2(r["lr"]), 3) == best]
        tuned[method] = np.mean([r["test_loss"] for r in at])
        acc = f"  acc {np.mean([r['test_acc'] for r in at]):.4f}" if classification else ""
        edge = " (best at grid edge!)" if best in (lrs[0], lrs[-1]) else ""
        curve = ", ".join(f"{e:g}: {mean_val(recs, e):.4f}" for e in lrs)
        print(f"  {method:13s} {summary([r['test_loss'] for r in at])}{acc}   lr 2^{best:g}{edge}   "
              f"[val by log2 lr: {curve}]")
    if not tuned:
        print("  (no tuned baselines yet)")
    best_name = min(tuned, key=tuned.get) if tuned else None
    ref = tuned[best_name] if tuned else float("nan")
    for method in LR_FREE:
        recs = by.get(method)
        if not recs:
            continue
        tests = [r["test_loss"] for r in recs]
        acc = f"  acc {np.mean([r.get('test_acc', np.nan) for r in recs]):.4f}" if classification else ""
        gap = np.mean(tests) - ref
        extra = ""
        if method == "anytime":
            last = [r["evals"]["last"]["test"]["loss"] for r in recs if "evals" in r]
            extra = (f"  r {[r['choice'] for r in recs]}  last iterate {summary(last)}  confined at "
                     f"{[r.get('t0') for r in recs]}")
        if "d" in recs[0]:
            extra += f"  d {[f'{r.get('d', float('nan')):.2e}' for r in recs]}"
        if recs[0].get("angle") is not None and method != "anytime":
            extra += f"  final angle {[f'{r['angle']:.2e}' for r in recs]}"
        print(f"  {method:13s} {summary(tests)}{acc}   gap to best tuned ({best_name}) {gap:+.4f}{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="vit", choices=sorted(TASKS))
    ap.add_argument("--width", type=int, default=None)
    ap.add_argument("--depth", type=int, default=None)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tuned", default=",".join(TUNED))
    ap.add_argument("--free", default=",".join(LR_FREE))
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None)
    args = ap.parse_args()
    if args.report:
        report(args.report)
        return
    task = TASKS[args.task]
    width, depth = args.width or task.width, args.depth or task.depth
    out = args.out or f"results/xarch_lrfree_{args.task}_w{width}_d{depth}.jsonl"
    seeds = [int(s) for s in args.seeds.split(",")]
    # lr-free first (cheap, and the point of the comparison), then the tuned baselines
    for method in filter(None, args.free.split(",")):
        for s in seeds:
            r = cached_run(out, task_name=args.task, method=method, width=width, depth=depth, seed=s, steps=args.steps)
            print(f"{method} seed {s}: val {r['val_loss']:.4f} test {r['test_loss']:.4f} ({r['seconds']:.0f}s)", flush=True)
    for method in filter(None, args.tuned.split(",")):
        recs = tune(out, args.task, method, width, depth, args.steps, seeds, task.centre[method])
        lrs = sorted({round(math.log2(r["lr"]), 3) for r in recs})
        best = min(lrs, key=lambda e: mean_val(recs, e))
        print(f"{method}: best log2 lr {best:g} val {mean_val(recs, best):.4f}", flush=True)
    report(out)


if __name__ == "__main__":
    main()
