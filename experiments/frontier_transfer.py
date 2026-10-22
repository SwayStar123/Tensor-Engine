"""GPU learning-rate and module-change transfer for the K3 and V4.1 replicas.

Prediction: after per-size LR tuning, optima move by at most one grid interval and module outputs whose engine delta
exponent is zero have width slopes whose paired three-seed 95% interval includes zero.  The complementary outcomes are
the nulls; expected runtime is 8--14 hours per replica on one 24 GB GPU.  ``--peff-width`` keeps training positions per
step proportional to width.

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
_DERIVATIONS = {}


def engine(model: str):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    d = derive_for(traced.graph, MOONLIGHT)
    assert not d.issues, d.issues
    _DERIVATIONS[id(traced)] = d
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


def run_one(model, arm, sizes, lr, seed, steps, batch, data, traced, rules, axis="width") -> dict:
    net, opt, base = build(model, arm, sizes, seed, lr, traced, rules)
    outputs = {}
    hooks = [module.register_forward_hook(
        lambda _module, _inputs, output, name=name: outputs.__setitem__(name, output.detach())
        if torch.is_tensor(output) and output.is_floating_point() else None)
        for name, module in net.named_modules() if name]
    (probe,), _ = data.batch(torch.Generator().manual_seed(91), min(batch, 2))
    with torch.no_grad():
        net(probe)
    before_outputs = dict(outputs)
    before_params = {name: param.detach().clone() for name, param in net.named_parameters() if param.requires_grad}
    gen = torch.Generator().manual_seed(1000 + seed)
    loss = float("nan")
    for t in range(steps):
        f = schedule(t, steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            for hook in hooks:
                hook.remove()
            return {"val": float("inf"), "test": float("inf"), "train": float("inf"),
                    "module_changes": {}, "parameter_update": float("nan"), "optimizer_groups": []}
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        net(probe)
    for hook in hooks:
        hook.remove()
    rms = lambda tensor: tensor.double().pow(2).mean().sqrt().item()  # noqa: E731
    changes = {name: rms(outputs[name] - value) for name, value in before_outputs.items()
               if name in outputs and outputs[name].shape == value.shape}
    parameter_update = math.sqrt(sum((param.detach() - before_params[name]).double().pow(2).sum().item()
                                     for name, param in net.named_parameters() if name in before_params) /
                                 sum(param.numel() for param in before_params.values()))
    group_behavior = [{"direction": group["direction"], "lr": float(base_lr)}
                      for group, base_lr in zip(opt.param_groups, base)]
    from experiments.frontier_check import _predicted
    derivation = _DERIVATIONS[id(traced)]
    expected = {name: prediction["delta"] for name in changes
                if "delta" in (prediction := _predicted(traced, derivation, name, axis))}
    return {"val": evaluate(net, data, "val"), "test": evaluate(net, data, "test"), "train": loss.item(),
            "module_changes": changes, "module_expected": expected, "parameter_update": parameter_update,
            "optimizer_groups": group_behavior}


def module_change_intervals(rows: list[dict]) -> list[dict]:
    """Per-module width slopes and their three-seed t intervals, separately for each learning rate."""
    grouped = {}
    for row in rows:
        if row.get("axis", "width") != "width":
            continue
        for module, change in row.get("module_changes", {}).items():
            if row.get("module_expected", {}).get(module) == 0 and change > 0 and math.isfinite(change):
                grouped.setdefault((row["model"], row["arm"], row["log2_lr"], module), {}).setdefault(
                    row["seed"], []).append((row["width"], change))
    reports = []
    for (model, arm, log2_lr, module), by_seed in sorted(grouped.items()):
        slopes = []
        for points in by_seed.values():
            if len({width for width, _ in points}) >= 2:
                points = [(math.log2(width), math.log2(change)) for width, change in sorted(points)]
                x_mean = sum(x for x, _ in points) / len(points)
                slopes.append(sum((x - x_mean) * y for x, y in points) /
                              sum((x - x_mean) ** 2 for x, _ in points))
        if len(slopes) != 3:
            continue
        mean = sum(slopes) / 3
        sd = math.sqrt(sum((slope - mean) ** 2 for slope in slopes) / 2)
        radius = 4.303 * sd / math.sqrt(3)
        low, high = mean - radius, mean + radius
        reports.append({"model": model, "arm": arm, "log2_lr": log2_lr, "module": module,
                        "slope": mean, "ci95": [low, high], "zero_in_interval": low <= 0 <= high})
    return reports


class SmokeText:
    """Deterministic byte data with the production data interface, without a download."""

    def __init__(self, seq: int):
        self.seq = seq
        self.eval_windows = 1

    def batch(self, generator, size):
        tokens = torch.randint(0, 256, (size, self.seq + 1), generator=generator, device=DEVICE)
        return (tokens[:, :-1],), tokens[:, 1:]

    def eval_batches(self, _split, size):
        yield self.batch(torch.Generator().manual_seed(71), min(size, 2))


def smoke(model: str, arm: str) -> dict:
    """One real replica step through tracing, parameter groups, schedule, training, and evaluation."""
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    sizes = dict(rep.defaults)
    sizes.update(width=16, depth=1)
    if "experts" in sizes:
        sizes["experts"] = 2
    fixed = {name: value for name, value in sizes.items() if name not in ("width", "depth")}
    torch.manual_seed(0)
    traced = trace(lambda width, depth: rep.build(width=width, depth=depth, **fixed),
                   lambda _module: (torch.randint(0, 256, (1, 8)),), None, {"idx": "BT"},
                   axes={"width": (16, 32), "depth": (1, 2)})
    derivation = derive_for(traced.graph, MOONLIGHT)
    if derivation.issues:
        raise RuntimeError(f"{model} smoke derivation issues {derivation.issues}")
    rules = parameterize(derivation, MOONLIGHT, PRESETS["mup"].gauge)
    _DERIVATIONS[id(traced)] = derivation
    result = run_one(model, arm, sizes, 2.0 ** -8, 0, 1, 1, SmokeText(8), traced, rules)
    if not all(math.isfinite(result[key]) for key in ("train", "val", "test", "parameter_update")):
        raise RuntimeError(f"{model} {arm} smoke produced a non-finite result")
    if result["parameter_update"] == 0:
        raise RuntimeError(f"{model} {arm} smoke did not update parameters")
    if not result["optimizer_groups"]:
        raise RuntimeError(f"{model} {arm} smoke constructed no optimizer groups")
    return result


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
    ap.add_argument("--report", default=None, help="module-change decision JSON (default: OUT.modules.json)")
    ap.add_argument("--peff-width", action="store_true",
                    help="scale the batch so effective training positions are proportional to swept width")
    ap.add_argument("--smoke", action="store_true", help="run one tiny CPU cell")
    args = ap.parse_args()
    if args.peff_width and args.axis != "width":
        ap.error("--peff-width requires --axis width")
    if args.smoke:
        result = {"smoke": smoke(args.model, args.arm), "model": args.model, "arm": args.arm}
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
                res = run_one(args.model, args.arm, sizes, 2.0 ** e, seed, args.steps, cell_batch, data, traced, rules,
                              args.axis)
                seconds = time.time() - t0
                rec.update(res, seconds=round(seconds, 1))
                print(f"{args.model} {args.arm} {args.axis}={value} lr 2^{e:g} seed {seed}: val {res['val']:.4f} "
                      f"test {res['test']:.4f} train {res['train']:.4f} ({seconds:.1f}s, "
                      f"{seconds / args.steps:.2f}s/step)", flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done.add(cell_key(rec))
    with open(args.out, encoding="utf-8") as f:
        intervals = module_change_intervals([json.loads(line) for line in f if line.strip()])
    report_path = args.report or args.out + ".modules.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(intervals, f, indent=2)
    for result in intervals:
        decision = "consistent" if result["zero_in_interval"] else "reject"
        low, high = result["ci95"]
        print(f"module {result['module']} lr 2^{result['log2_lr']:g}: slope {result['slope']:+.3f}, "
              f"95% CI [{low:+.3f}, {high:+.3f}] => {decision} with zero", flush=True)


if __name__ == "__main__":
    main()
