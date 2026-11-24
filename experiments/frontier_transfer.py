"""Measure LR transfer and zero-exponent module changes across width, depth, or experts in frontier replicas; the
prediction is at most one LR-grid interval of optimum movement and a three-seed 95% slope interval containing zero at
the base-size-selected LR, while either miss rejects its null; expected GPU runtime is 2--8 hours per model/axis arm."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.frontier_check import DEVICE, text
from tensor_engine import derive_for
from tensor_engine.frontend import trace
from tensor_engine.geometry import MOONLIGHT, PRESETS
from tensor_engine.parameterization import parameterize
from tensor_engine.torch_optim import EngineOptimizer

EPS = 1e-8
WARMUP = 0.05
SIZE_AXES = ("width", "depth", "experts")
_DERIVATIONS = {}
DEFAULT_BATCH = 16


def engine(model: str):
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(0)
    traced = trace(lambda **kw: rep.build(**kw), lambda m: (torch.randint(0, 256, (2, rep.seq)),), None,
                   {"idx": "BT"}, axes=rep.trace_axes)
    d = derive_for(traced.graph, MOONLIGHT)
    assert not d.unresolved, d.unresolved
    _DERIVATIONS[id(traced)] = d
    return traced, parameterize(d, MOONLIGHT, PRESETS["mup"].gauge)


def scale_of(sizes: dict, traced) -> dict:
    """Absolute targets of the axes the trace recorded bases for."""
    return {a: sizes[a] for a in traced.bases}


def build(model: str, arm: str, sizes: dict, seed: int, lr: float, traced, rules, reference: dict):
    """``lr`` is the base lr at ``reference``, the build it is selected at."""
    from experiments.models.frontier import REPLICAS
    rep = REPLICAS[model]
    torch.manual_seed(seed)
    net = rep.build(**sizes)
    scale = scale_of(sizes, traced)
    if arm == "engine":
        traced.init_(net, rules, scale)
    net = net.to(DEVICE)
    groups = traced.param_groups(net, rules, scale, lr, EPS, optimizer=MOONLIGHT, base_betas=(0.9, 0.99),
                                 reference=reference)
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


def require_finite_parameters(net, context: str) -> None:
    """Raise with the parameter name when a model contains a non-finite value."""
    for name, parameter in net.named_parameters():
        if not torch.isfinite(parameter).all():
            raise RuntimeError(f"non-finite parameter {name} {context}")


def fit(net, opt, base, seed: int, steps: int, batch: int, data) -> float:
    """Train with the warmup-cosine schedule; the final loss, or inf on divergence."""
    gen = torch.Generator().manual_seed(1000 + seed)
    loss = float("nan")
    for t in range(steps):
        f = schedule(t, steps)
        for g, b in zip(opt.param_groups, base):
            g["lr"] = b * f
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(net(x).flatten(0, 1), y.flatten())
        if not torch.isfinite(loss):
            return float("inf")
        opt.zero_grad()
        loss.backward()
        opt.step()
        require_finite_parameters(net, f"after training step {t + 1}")
    return loss.item()


def train(model, arm, sizes, lr, seed, steps, batch, data, traced, rules, reference):
    net, opt, base = build(model, arm, sizes, seed, lr, traced, rules, reference)
    return net, fit(net, opt, base, seed, steps, batch, data)


def run_one(model, arm, sizes, lr, seed, steps, batch, data, traced, rules, reference, axis="width") -> dict:
    net, opt, base = build(model, arm, sizes, seed, lr, traced, rules, reference)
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
    loss = fit(net, opt, base, seed, steps, batch, data)
    if not math.isfinite(loss):
        for hook in hooks:
            hook.remove()
        return {"status": "diverged", "val": float("inf"), "test": float("inf"), "train": float("inf"),
                "module_changes": {}, "parameter_update": float("nan"), "optimizer_groups": []}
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
    return {"status": "complete", "val": evaluate(net, data, "val"), "test": evaluate(net, data, "test"),
            "train": loss,
            "module_changes": changes, "module_expected": expected, "parameter_update": parameter_update,
            "optimizer_groups": group_behavior}


def module_change_intervals(rows: list[dict]) -> list[dict]:
    """Per-module width slopes and their paired three-seed t intervals."""
    grouped = {}
    for row in rows:
        for module, expected in row["module_expected"].items():
            if expected != 0:
                continue
            change = row["module_changes"].get(module)
            if change is None or not math.isfinite(change) or change <= 0:
                raise ValueError(f"{module}: missing, non-finite, or nonpositive module change")
            grouped.setdefault((row["model"], row["arm"], module), {}).setdefault(row["seed"], []).append(
                (row["value"], change))
    reports = []
    for (model, arm, module), by_seed in sorted(grouped.items()):
        slopes = []
        if set(by_seed) != {0, 1, 2}:
            raise ValueError(f"{module}: expected seeds 0, 1, 2")
        for seed, points in by_seed.items():
            if len({value for value, _ in points}) < 2:
                raise ValueError(f"{module}: seed {seed} has fewer than two sizes")
            points = [(math.log2(value), math.log2(change)) for value, change in sorted(points)]
            x_mean = sum(x for x, _ in points) / len(points)
            slopes.append(sum((x - x_mean) * y for x, y in points) /
                          sum((x - x_mean) ** 2 for x, _ in points))
        mean = sum(slopes) / 3
        sd = math.sqrt(sum((slope - mean) ** 2 for slope in slopes) / 2)
        radius = 4.303 * sd / math.sqrt(3)
        low, high = mean - radius, mean + radius
        reports.append({"model": model, "arm": arm, "module": module,
                        "slope": mean, "ci95": [low, high], "zero_in_interval": low <= 0 <= high})
    if not reports:
        raise ValueError("no zero-exponent modules were measured")
    return reports


def transfer_report(rows: list[dict], model: str, arm: str, axis: str, values: list[int],
                    lrs: list[float], seeds: int, reference: dict) -> dict:
    """Validate the sweep and evaluate transfer from the learning rate selected at the ``reference`` build."""
    if seeds != 3:
        raise ValueError("the preregistered report requires exactly three seeds")
    by_cell = {}
    for row in rows:
        if row["model"] != model or row["arm"] != arm or row["axis"] != axis:
            continue
        if row["reference"] != reference:
            raise ValueError(f"record tuned at {row['reference']}, the sweep at {reference}")
        key = (row["value"], row["log2_lr"], row["seed"])
        if key in by_cell:
            raise ValueError(f"duplicate cell {key}")
        by_cell[key] = row
    required = {(value, lr, seed) for value in values for lr in lrs for seed in range(seeds)}
    missing = sorted(required - set(by_cell))
    extra = sorted(set(by_cell) - required)
    if missing or extra:
        raise ValueError(f"incomplete sweep: missing={missing}, extra={extra}")
    for key, row in by_cell.items():
        if row.get("status") != "complete":
            raise ValueError(f"cell {key}: run did not complete")
        for metric in ("val", "test", "train", "parameter_update"):
            value = row.get(metric)
            if value is None or not math.isfinite(value):
                raise ValueError(f"cell {key}: {metric} is missing or non-finite")
        if not row.get("module_expected"):
            raise ValueError(f"cell {key}: module expectations are missing")
        for module, exponent in row["module_expected"].items():
            if exponent == 0:
                change = row.get("module_changes", {}).get(module)
                if change is None or not math.isfinite(change) or change <= 0:
                    raise ValueError(f"cell {key}, {module}: unusable module change")

    selected = {}
    for value in values:
        means = {lr: sum(by_cell[value, lr, seed]["val"] for seed in range(seeds)) / seeds for lr in lrs}
        # Exact ties select the lower learning rate exponent.
        selected[value] = min(lrs, key=lambda lr: (means[lr], lr))
    indices = [sorted(lrs).index(selected[value]) for value in values]
    module_lr = selected[reference[axis]]
    module_rows = [by_cell[value, module_lr, seed] for value in values for seed in range(seeds)]
    zero_sets = [{name for name, exponent in row["module_expected"].items() if exponent == 0}
                 for row in module_rows]
    if not zero_sets[0] or any(names != zero_sets[0] for names in zero_sets[1:]):
        raise ValueError("transferred-LR cells do not share a nonempty set of zero-exponent modules")
    modules = module_change_intervals(module_rows)
    return {"tie_rule": "lowest log2_lr", "selected_log2_lr": {str(v): selected[v] for v in values},
            "module_log2_lr": module_lr,
            "movement_grid_intervals": max(indices) - min(indices),
            "movement_accepts": max(indices) - min(indices) <= 1, "modules": modules}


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
    if derivation.unresolved:
        raise RuntimeError(f"{model} smoke derivation issues {derivation.unresolved}")
    rules = parameterize(derivation, MOONLIGHT, PRESETS["mup"].gauge)
    _DERIVATIONS[id(traced)] = derivation
    result = run_one(model, arm, sizes, 2.0 ** -8, 0, 1, 1, SmokeText(8), traced, rules, scale_of(sizes, traced))
    if not all(math.isfinite(result[key]) for key in ("train", "val", "test", "parameter_update")):
        raise RuntimeError(f"{model} {arm} smoke produced a non-finite result")
    if result["parameter_update"] == 0:
        raise RuntimeError(f"{model} {arm} smoke did not update parameters")
    if not result["optimizer_groups"]:
        raise RuntimeError(f"{model} {arm} smoke constructed no optimizer groups")
    return result


def cell_key(rec: dict) -> tuple:
    """Identify one run."""
    return (rec["model"], rec["arm"], rec["axis"], rec["value"], rec.get("width"), rec.get("depth"),
            rec.get("experts"), rec["log2_lr"], rec["seed"], rec["steps"], rec.get("batch"),
            tuple(sorted(rec["reference"].items())))


def done_cells(path: str) -> set:
    try:
        with open(path, encoding="utf-8") as f:
            return {cell_key(json.loads(line)) for line in f if line.strip()}
    except FileNotFoundError:
        return set()


def describe(traced, rules, sizes: dict, axis: str, top: int = 6) -> None:
    """Print parameter multipliers at ``sizes``."""
    ratios = traced.ratios(scale_of(sizes, traced))
    print("  rules at ratios [" + ", ".join(f"{k}={float(v):.4g}" for k, v in ratios.items()) + "]", flush=True)
    for what in ("lr", "init_std", "eps"):
        values = [(name, getattr(rule, what).value(ratios)) for name, rule in rules.items()
                  if getattr(rule, what) is not None]
        changed = [(name, m) for name, m in values if abs(m - 1.0) > 1e-9]
        sample = "; ".join(f"{name} x{m:.4g}" for name, m in changed[:top]) + (" ..." if len(changed) > top else "")
        print(f"    {what}: {len(changed)}/{len(values)} parameters differ from base" + (f": {sample}" if changed else ""),
              flush=True)


def validate_sweep(ap: argparse.ArgumentParser, args) -> tuple[list[int], list[float], list[int]]:
    """Parse and validate a production sweep before any work or output creation.

    A ``--shard`` is one slice of a larger sweep (merged and reported by `frontier_transfer_report`), so the
    three-seed and two-size requirements of the preregistered per-run report do not apply to it."""
    if args.steps <= 0:
        ap.error("--steps must be positive")
    if args.batch <= 0:
        ap.error("--batch must be positive")
    try:
        seeds = [int(seed) for seed in args.seeds.split(",")]
    except ValueError:
        ap.error("--seeds must be a comma-separated list of integers")
    if len(set(seeds)) != len(seeds):
        ap.error("--seeds must not contain duplicate seeds")
    if not args.shard and seeds != [0, 1, 2]:
        ap.error("--seeds must be 3 seeds, 0,1,2, for the preregistered three-seed report")
    for axis in SIZE_AXES:
        size = getattr(args, axis)
        if size is not None and size <= 0:
            ap.error(f"--{axis} must be positive")
    if args.values is None:
        if args.axis != "width":
            ap.error(f"--values is required with --axis {args.axis}")
        args.values = "64,128,256"
    try:
        values = [int(value) for value in args.values.split(",")]
    except ValueError:
        ap.error("--values must be a comma-separated list of integers")
    if any(value <= 0 for value in values):
        ap.error("--values must contain only positive sizes")
    if len(values) < 2 and not args.shard:
        ap.error("--values must contain at least two sizes")
    if len(set(values)) != len(values):
        ap.error("--values must not contain duplicate sizes")
    if args.reference is None:
        if args.shard:
            ap.error("--shard requires --reference, the sweep's tuning size")
        args.reference = values[0]
    if args.reference <= 0:
        ap.error("--reference must be positive")
    if not args.shard and args.reference not in values:
        ap.error("--reference must be one of --values")
    try:
        lrs = [float(value) for value in args.lrs.split(",")]
    except ValueError:
        ap.error("--lrs must be a comma-separated list of exponents")
    if not lrs or any(not math.isfinite(lr) for lr in lrs):
        ap.error("--lrs must contain only finite exponents")
    if len(set(lrs)) != len(lrs):
        ap.error("--lrs must not contain duplicate exponents")
    return values, lrs, seeds


def write_report(report: dict, path: str) -> None:
    """Write a report after creating its independently configured parent."""
    from pathlib import Path
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


def main():
    from experiments.models.frontier import REPLICAS
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(REPLICAS), default="deepseek_v4")
    ap.add_argument("--arm", choices=("engine", "published"), required=True)
    ap.add_argument("--axis", choices=SIZE_AXES, default="width")
    ap.add_argument("--values", default=None, help="comma list of sizes along --axis (width default 64,128,256)")
    ap.add_argument("--width", type=int, default=None, help="width when not the swept axis (default: the replica's)")
    ap.add_argument("--depth", type=int, default=None, help="depth when not the swept axis (default: the replica's)")
    ap.add_argument("--experts", type=int, default=None,
                    help="experts when not the swept axis (default: the replica's)")
    ap.add_argument("--lrs", default="-10,-9,-8,-7,-6,-5,-4")
    ap.add_argument("--seeds", default="0,1,2", help="comma list of seed values")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=DEFAULT_BATCH)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default=None, help="module-change decision JSON (default: OUT.modules.json)")
    ap.add_argument("--peff-width", action="store_true",
                    help="scale the batch so effective training positions are proportional to swept width")
    ap.add_argument("--shard", action="store_true",
                    help="run one slice of a larger sweep: any seeds and sizes, no per-run report")
    ap.add_argument("--reference", type=int, default=None,
                    help="size along --axis the lrs are tuned at, sweep-wide (default: the first of --values; "
                         "required with --shard)")
    ap.add_argument("--smoke", action="store_true", help="run one tiny CPU cell")
    args = ap.parse_args()
    if args.peff_width and args.axis != "width":
        ap.error("--peff-width requires --axis width")
    values, lrs, seeds = validate_sweep(ap, args)
    if args.smoke:
        result = {"smoke": smoke(args.model, args.arm), "model": args.model, "arm": args.arm}
        from pathlib import Path
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"smoke wrote {args.out}")
        return
    from pathlib import Path
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    rep = REPLICAS[args.model]
    base_sizes = {**rep.defaults, **{a: getattr(args, a) for a in SIZE_AXES if getattr(args, a) is not None}}
    data = text(rep.seq)
    traced, rules = engine(args.model)
    # every base lr is its value at the tuning build, the one whose selected lr the reports transfer
    reference = {**{a: base_sizes[a] for a in SIZE_AXES}, args.axis: args.reference}
    done = done_cells(args.out)
    for value in values:
        sizes = {a: base_sizes[a] for a in SIZE_AXES}
        sizes[args.axis] = value
        if args.arm == "engine":
            print(f"{args.model} engine, sizes {sizes}, swept {args.axis}", flush=True)
            describe(traced, rules, sizes, args.axis)
        cell_batch = max(1, round(args.batch * value / args.reference)) if args.peff_width else args.batch
        for e in lrs:
            for seed in seeds:
                rec = {"model": args.model, "arm": args.arm, "axis": args.axis, "value": value, **sizes,
                       "log2_lr": e, "seed": seed, "steps": args.steps, "batch": cell_batch,
                       "peff_width": args.peff_width, "reference": reference}
                if cell_key(rec) in done:
                    print(f"skip {args.model} {args.arm} {args.axis}={value} lr 2^{e:g} seed {seed}: already in "
                          f"{args.out}", flush=True)
                    continue
                t0 = time.time()
                res = run_one(args.model, args.arm, sizes, 2.0 ** e, seed, args.steps, cell_batch, data, traced, rules,
                              scale_of(reference, traced), args.axis)
                seconds = time.time() - t0
                rec.update(res, seconds=round(seconds, 1))
                print(f"{args.model} {args.arm} {args.axis}={value} lr 2^{e:g} seed {seed}: val {res['val']:.4f} "
                      f"test {res['test']:.4f} train {res['train']:.4f} ({seconds:.1f}s, "
                      f"{seconds / args.steps:.2f}s/step)", flush=True)
                with open(args.out, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                done.add(cell_key(rec))
    if args.shard:
        return
    with open(args.out, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    report = transfer_report(rows, args.model, args.arm, args.axis, values, lrs, len(seeds), reference)
    report_path = args.report or args.out + ".modules.json"
    write_report(report, report_path)
    print(f"optimum movement: {report['movement_grid_intervals']} grid intervals; "
          f"{'accept' if report['movement_accepts'] else 'reject'}", flush=True)
    for result in report["modules"]:
        decision = "consistent" if result["zero_in_interval"] else "reject"
        low, high = result["ci95"]
        print(f"module {result['module']}: slope {result['slope']:+.3f}, "
              f"95% CI [{low:+.3f}, {high:+.3f}] => {decision} with zero", flush=True)


if __name__ == "__main__":
    main()
