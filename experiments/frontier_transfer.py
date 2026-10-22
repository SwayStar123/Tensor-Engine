"""GPU frontier transfer harness.  It measures held-out loss after independently retuning learning rate while width,
depth, or expert count changes, including the K3 and V4.1 replicas, and records per-module changes with effective
positions proportional to width.  Prediction: engine optima move by at most one grid interval and readout-like change
slopes are zero; the null is movement greater than one interval or a three-seed 95% interval excluding zero (the
interval is the preregistered resolution/statistical threshold).  Expected runtime is 8--14 hours per replica on one
24 GB GPU.

Learning-rate transfer along a scaling axis on a frontier replica: the engine's rules vs the published practice, with
the same optimizer (validation; small, sequential on the shared GPU).

Arms (both the model's published optimizer assignment, `geometry.MOONLIGHT`: update-RMS-matched Muon, gamma 0.2, on the
matrices whose fans both grow, AdamW elsewhere, as Moonlight / Kimi and, with gamma 0.18, DeepSeek-V4):
* ``engine``: the engine's init and per-parameter lr / eps exponents for that optimizer (`Traced.init_`,
  `Traced.param_groups`): RMS-matched Muon's hidden lr goes as width^-1/2;
* ``published``: one lr for every parameter at every size and PyTorch's default init (the published recipes give one
  global lr and no scaling rule).
Per swept value, a log2-spaced lr grid; per (value, lr), 3 seeds; constant lr after a 5% warmup, cosine to 0. The best lr
per value is chosen on the validation split, the reported loss is on the held-out test split (never the batches it is
selected on). Transfer = how much the best lr moves with the swept size, and the test loss at each value's best lr
(`frontier_transfer_report`).

Any scaling axis of the replica can be swept (``--axis width|depth|experts``); the other sizes stay at the replica's
defaults unless ``--width`` / ``--depth`` / ``--experts`` override them. Width-like axes (width, experts) enter the rules
as ratios to the trace's base value (`Traced.bases`), depth as the number of blocks (base 1). Runs already in ``--out``
(same model, arm, sizes, lr, seed, steps, batch) are skipped, so an interrupted sweep resumes.

    python -m experiments.frontier_transfer --model deepseek_v4 --arm engine --widths 64,128,256 --out results/...
    python -m experiments.frontier_transfer --model deepseek_v4 --arm engine --axis depth --values 1,2,4,8 --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import time

import torch
import torch.nn.functional as F

from experiments.frontier_check import DEVICE, text
from tensor_engine import derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import MOONLIGHT, PRESETS
from tensor_engine.parameterize import parameterize
from tensor_engine.torch_optim import EngineOptimizer

EPS = 1e-8
WARMUP = 0.05
SIZE_AXES = ("width", "depth", "experts")


def engine(model: str):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    d = derive_for(traced.graph, MOONLIGHT)
    assert not d.issues, d.issues
    return traced, parameterize(d, MOONLIGHT, PRESETS["mup"].gauge)


def split_sizes(rep, sizes: dict, traced) -> tuple[dict, dict]:
    """The sizes as `Traced` takes them: width-like axes (``traced.bases``: width, experts, ...; entered as ratios to the
    base) and depth-like ones (the trace axes without a base: blocks per stack)."""
    widths = {a: sizes[a] for a in traced.bases}
    depths = {a: sizes[a] for a in rep.trace_axes if a not in traced.bases}
    return widths, depths


def build(model: str, arm: str, sizes: dict, seed: int, lr: float, traced, rules):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(seed)
    net = rep.build(**sizes)
    widths, depths = split_sizes(rep, sizes, traced)
    if arm == "engine":
        traced.init_(net, rules, widths, depths)
    net = net.to(DEVICE)
    groups = traced.param_groups(net, rules, widths, lr, EPS, depths, optimizer=MOONLIGHT)
    if arm == "published":
        for g in groups:
            g["lr"], g["eps"] = lr, EPS
    groups = [g for g in groups if g["params"][0].requires_grad]
    opt = EngineOptimizer(groups)
    return net, opt, [g["lr"] for g in opt.param_groups]


def schedule(t: int, steps: int) -> float:
    w = max(1, int(WARMUP * steps))
    return (t + 1) / w if t < w else 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w)))


@torch.no_grad()
def evaluate(net, data, split: str, windows: int = 256) -> float:
    total, count = 0.0, 0
    old = data.eval_windows
    data.eval_windows = windows
    for (x,), y in data.eval_batches(split, size=64):
        total += F.cross_entropy(net(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        count += y.numel()
    data.eval_windows = old
    return total / count


def run_one(model, arm, sizes, lr, seed, steps, batch, data, traced, rules) -> dict:
    net, opt, base = build(model, arm, sizes, seed, lr, traced, rules)
    gen = torch.Generator().manual_seed(1000 + seed)
    loss = float("nan")
    for t in range(steps):
        f = schedule(t, steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return {"val": float("inf"), "test": float("inf"), "train": float("inf")}
        opt.zero_grad()
        loss.backward()
        opt.step()
    return {"val": evaluate(net, data, "val"), "test": evaluate(net, data, "test"), "train": loss.item()}


def cell_key(rec: dict) -> tuple:
    """What identifies a run. Records from before the axis option have no ``axis`` / ``value``: they swept width."""
    return (rec["model"], rec["arm"], rec.get("axis", "width"), rec.get("value", rec.get("width")), rec.get("width"),
            rec.get("depth"), rec.get("experts"), rec["log2_lr"], rec["seed"], rec["steps"], rec.get("batch"))


def done_cells(path: str) -> set:
    try:
        with open(path, encoding="utf-8") as f:
            return {cell_key(json.loads(line)) for line in f if line.strip()}
    except FileNotFoundError:
        return set()


def describe(traced, rules, rep, sizes: dict, axis: str, top: int = 6) -> None:
    """Print how the engine's rules at these sizes differ from the base build: the multiplier on lr, init std and eps
    of each parameter (1 = the trace's base value), so the log shows the rules really move along the swept axis."""
    widths, depths = split_sizes(rep, sizes, traced)
    ratios = traced.ratios(widths, depths)
    print("  rules at ratios [" + ", ".join(f"{k}={v:.4g}" for k, v in ratios.items()) + "]", flush=True)
    for what in ("lr", "init_std", "eps"):
        values = [(name, getattr(rule, what).value(ratios)) for name, rule in rules.items()
                  if getattr(rule, what) is not None]
        changed = [(name, m) for name, m in values if abs(m - 1.0) > 1e-9]
        sample = "; ".join(f"{name} x{m:.4g}" for name, m in changed[:top]) + (" ..." if len(changed) > top else "")
        print(f"    {what}: {len(changed)}/{len(values)} parameters differ from base" + (f": {sample}" if changed else ""),
              flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek_v4")
    ap.add_argument("--arm", choices=("engine", "published"), required=True)
    ap.add_argument("--axis", choices=SIZE_AXES, default="width")
    ap.add_argument("--values", default=None, help="comma list of sizes along --axis (width default 64,128,256)")
    ap.add_argument("--widths", default=None, help="alias for --values with --axis width")
    ap.add_argument("--width", type=int, default=None, help="width when not the swept axis (default: the replica's)")
    ap.add_argument("--depth", type=int, default=None, help="depth when not the swept axis (default: the replica's)")
    ap.add_argument("--experts", type=int, default=None,
                    help="experts when not the swept axis (default: the replica's)")
    ap.add_argument("--lrs", default="-10,-9,-8,-7,-6,-5,-4")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    ap.add_argument("--peff-width", action="store_true",
                    help="scale the batch so effective training positions are proportional to swept width")
    ap.add_argument("--smoke", action="store_true", help="run one tiny CPU cell")
    args = ap.parse_args()
    if args.smoke:
        from experiments._gpu_smoke import shipped_path_step
        result = {"smoke": shipped_path_step(), "model": args.model, "arm": args.arm}
        from pathlib import Path
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"smoke wrote {args.out}")
        return
    if args.widths is not None:
        if args.axis != "width" or args.values is not None:
            ap.error("--widths is the alias of --values for --axis width")
        args.values = args.widths
    if args.values is None:
        if args.axis != "width":
            ap.error(f"--values is required with --axis {args.axis}")
        args.values = "64,128,256"
    values = [int(v) for v in args.values.split(",")]
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[args.model]
    base_sizes = {**rep.defaults, **{a: getattr(args, a) for a in SIZE_AXES if getattr(args, a) is not None}}
    data = text(rep.seq)
    traced, rules = engine(args.model)
    done = done_cells(args.out)
    for value in values:
        sizes = {a: base_sizes[a] for a in SIZE_AXES}
        sizes[args.axis] = value
        if args.arm == "engine":
            print(f"{args.model} engine, sizes {sizes}, swept {args.axis}", flush=True)
            describe(traced, rules, rep, sizes, args.axis)
        cell_batch = max(1, round(args.batch * value / values[0])) if args.peff_width else args.batch
        for e in [float(v) for v in args.lrs.split(",")]:
            for seed in range(args.seeds):
                rec = {"model": args.model, "arm": args.arm, "axis": args.axis, "value": value, **sizes,
                       "log2_lr": e, "seed": seed, "steps": args.steps, "batch": cell_batch,
                       "peff_width": args.peff_width}
                if cell_key(rec) in done:
                    print(f"skip {args.model} {args.arm} {args.axis}={value} lr 2^{e:g} seed {seed}: already in "
                          f"{args.out}", flush=True)
                    continue
                t0 = time.time()
                res = run_one(args.model, args.arm, sizes, 2.0 ** e, seed, args.steps, cell_batch, data, traced, rules)
                seconds = time.time() - t0
                rec.update(res, seconds=round(seconds, 1))
                print(f"{args.model} {args.arm} {args.axis}={value} lr 2^{e:g} seed {seed}: val {res['val']:.4f} "
                      f"test {res['test']:.4f} train {res['train']:.4f} ({seconds:.1f}s, "
                      f"{seconds / args.steps:.2f}s/step)", flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done.add(cell_key(rec))


if __name__ == "__main__":
    main()
