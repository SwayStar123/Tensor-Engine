"""Coordinate check of the cross-architecture tasks (validation; CPU-sized).

Builds each arm exactly as `xarch_common.make_arm` does (the shipped param-group and optimizer path),
takes a few optimizer steps at several widths, and reports, per leaf module, the RMS of its output at
init and the RMS change of its output on a fixed probe batch, with the log-log slope against width.
Under correct rules every slope is ~0 (activations Theta(1) and each layer's change Theta(1)); a slope
means an assumption of the derivation does not hold for this architecture, or the rules are wrong.
Finite widths bias slopes; compare across arms rather than against exactly 0.

    python -m experiments.xarch_coord_check --task vit --widths 64,128,256,512 --methods sp,mup,hyperp
    python -m experiments.xarch_coord_check --task vit --axis depth --values 2,4,8,16 --width 64

Along depth, each model's first and last residual block are compared (``blocks.first.*``,
``blocks.last.*``); the engine's depth rules (CompleteP, alpha = 1) make each block's change ~ 1/L,
so a block's change has slope -1 and the stream's total change (ln_f, head) slope 0.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.xarch_common import TASKS, dataset, make_arm, trace_base

LR = {"sp": 2.0 ** -9, "mup": 2.0 ** -8, "hyperp": 2.0 ** -6}    # stated at no build: base lrs at the trace base


def measure(task_name, method, width, depth, steps, seed, data, batch_size):
    task = TASKS[task_name]
    arm = make_arm(task, method, width, depth, seed, LR[method], trace_base(task), allow_random_base=True)
    model = arm.model
    outputs = {}
    hooks = [m.register_forward_hook(lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach()))
             for name, m in model.named_modules() if name and not list(m.children())]
    probe, _ = data.batch(torch.Generator().manual_seed(7), batch_size, augment=False)
    model.eval()
    with torch.no_grad():
        model(*probe)
    before = dict(outputs)
    model.train()
    gen = torch.Generator().manual_seed(seed)
    for t in range(steps):
        arm.schedule(t, 10 * steps)        # inside the warmup / early schedule, as in the first steps of a run
        inputs, target = data.batch(gen, batch_size)
        loss = task.loss(model(*inputs), target)
        arm.opt.zero_grad()
        loss.backward()
        arm.opt.step()
    model.eval()
    with torch.no_grad():
        model(*probe)
    for h in hooks:
        h.remove()
    rms = lambda x: x.float().pow(2).mean().sqrt().item()  # noqa: E731
    return {k: (rms(before[k]), rms(outputs[k] - before[k])) for k in before if before[k].is_floating_point()}


def canonical(name: str, depth: int, axis: str) -> str | None:
    """Module name comparable across sizes: along depth, a block index becomes first / last (others None)."""
    if axis != "depth":
        return name
    m = re.match(r"^(\w+)\.(\d+)\.(.*)$", name)
    if not m:
        return name
    i = int(m.group(2))
    if i not in (0, depth - 1):
        return None
    return f"{m.group(1)}.{'first' if i == 0 else 'last'}.{m.group(3)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="vit", choices=sorted(TASKS))
    ap.add_argument("--axis", default="width", choices=("width", "depth"))
    ap.add_argument("--values", "--widths", dest="values", default="64,128,256,512")
    ap.add_argument("--width", type=int, default=64, help="fixed width when sweeping depth")
    ap.add_argument("--depth", type=int, default=2, help="fixed depth when sweeping width")
    ap.add_argument("--methods", default="sp,mup,hyperp")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()
    data = dataset(TASKS[args.task].data)
    values = [int(v) for v in args.values.split(",")]
    seeds = [int(s) for s in args.seeds.split(",")]
    lv = np.log2(values)
    fixed = f"depth {args.depth}" if args.axis == "width" else f"width {args.width}"
    for method in args.methods.split(","):
        runs = {}
        for v in values:
            width, depth = (v, args.depth) if args.axis == "width" else (args.width, v)
            per_seed = [measure(args.task, method, width, depth, args.steps, s, data, args.batch_size) for s in seeds]
            runs[v] = [{c: x for k, x in r.items() if (c := canonical(k, depth, args.axis)) is not None}
                       for r in per_seed]
        names = [k for k in runs[values[-1]][0] if all(k in runs[v][0] for v in values)]
        print(f"\n{args.task} {method} (base lr 2^{math.log2(LR[method]):g}), {fixed}, {args.steps} steps,"
              f" {len(seeds)} seeds: RMS change of each module's output, and slopes of log2 RMS vs log2 {args.axis}"
              f" [init output | change of output]")
        print(f"  {'module':34s}" + "".join(f"{v:>11}" for v in values) + "   slope init  slope change")
        slopes = []
        for k in names:
            init = [np.mean([r[k][0] for r in runs[v]]) for v in values]
            change = [np.mean([r[k][1] for r in runs[v]]) for v in values]
            if min(change) <= 0:
                continue
            si = np.polyfit(lv, np.log2(init), 1)[0] if min(init) > 0 else float("nan")   # zero-init (LoRA's B)
            sc = np.polyfit(lv, np.log2(change), 1)[0]
            slopes.append((k, si, sc))
            print(f"  {k:34s}" + "".join(f"{c:11.3e}" for c in change) + f"   {si:+9.2f}  {sc:+11.2f}")
        worst = max(slopes, key=lambda s: abs(s[2]))
        print(f"  median |slope| of the change {np.median([abs(s[2]) for s in slopes]):.2f};"
              f" worst {worst[0]} {worst[2]:+.2f}; median |slope| at init {np.nanmedian([abs(s[1]) for s in slopes]):.2f}",
              flush=True)


if __name__ == "__main__":
    main()
