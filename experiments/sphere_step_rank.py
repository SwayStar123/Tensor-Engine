"""Measure the spectrum and functional effect of optimizer matrix steps.

This is a validation experiment only: measurements are written to JSONL and are
never consumed by Tensor Engine.
"""
from __future__ import annotations

import argparse
import math
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from torch.func import functional_call

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.xarch_common import (
    TASKS,
    SpectralSphereOptimizer,  # noqa: F401  (public experiment counterfactual used by tests and notebooks)
    append,
    dataset,
    load,
    run,
    trace_base,
    trace_task,
)
from tensor_engine.newton_schulz import orthogonalise
from tensor_engine.param_geometry import param_geometry
from tensor_engine.probes import muon_effective_rank

# no build stated: base lrs at the trace base
DEFAULT_LR = {"hyperp": -6.0, "hyperp_spectral": -6.0, "mup": -8.0, "sp": -9.0}


def matrix_view(parameter: torch.Tensor, group: dict) -> torch.Tensor:
    """Return the single matrix view used by the optimizer for a parameter."""
    stacked = group.get("group_ndim", 0)
    if stacked or "member_shape" in group:
        raise ValueError(f"{group.get('name', '<unnamed>')}: stacked optimizer matrices are not one parameter matrix")
    out_ndim = group.get("out_ndim", 1)
    rows = parameter.shape[:out_ndim].numel()
    return parameter.reshape(rows, -1)


def stable_rank(matrix: torch.Tensor) -> float:
    singular = torch.linalg.svdvals(matrix.detach().double())
    if not singular.numel() or singular[0] == 0:
        raise ValueError("stable rank is undefined for a zero step")
    return float(singular.square().sum() / singular[0].square())


def _tensor_output(output, name):
    if not isinstance(output, torch.Tensor):
        raise TypeError(f"{name}: owning leaf module must return one tensor, got {type(output).__name__}")
    return output


class StepMeasurement:
    """Two-phase callback for :func:`xarch_common.run`."""

    def __init__(self, model, optimizer, probe, log_steps, scaling):
        self.model = model
        self.optimizer = optimizer
        self.probe = tuple(x.detach().clone() for x in probe)
        model_devices = {parameter.device for parameter in model.parameters()}
        probe_devices = {value.device for value in self.probe if isinstance(value, torch.Tensor)}
        if len(model_devices) != 1 or probe_devices != model_devices:
            raise ValueError(
                f"measurement model/data devices disagree: model={sorted(map(str, model_devices))}, "
                f"data={sorted(map(str, probe_devices))}"
            )
        self.log_steps = set(log_steps)
        self.records = []
        self.inputs = {}
        self.snapshots = {}
        self.old_logits = None
        self.groups = {id(p): g for g in optimizer.param_groups for p in g["params"]}
        self.scaling = scaling
        owners = defaultdict(list)
        for module_name, module in model.named_modules():
            if module_name and not list(module.children()):
                for local_name, parameter in module.named_parameters(recurse=False):
                    owners[id(parameter)].append((module_name, module, local_name))
        self.owners = {}
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and parameter.dim() >= 2:
                found = owners[id(parameter)]
                if len(found) != 1:
                    raise ValueError(f"{name}: expected exactly one owning leaf module, found {len(found)}")
                self.owners[id(parameter)] = found[0]
        self.names = {id(p): n for n, p in model.named_parameters()}
        for parameter_id in self.owners:
            if parameter_id not in scaling:
                raise ValueError(f"{self.names[parameter_id]}: missing fan-scaling metadata")
        self.hooks = [
            module.register_forward_pre_hook(
                lambda mod, args, module_name=module_name: self.inputs.__setitem__(
                    module_name, tuple(x.detach().clone() if isinstance(x, torch.Tensor) else x for x in args)
                )
            )
            for module_name, module, _ in self.owners.values()
        ]

    def close(self):
        for hook in self.hooks:
            hook.remove()

    @torch.no_grad()
    def __call__(self, phase, step, arm, inputs):
        if phase == "start":
            return
        if phase not in ("before_step", "after_step"):
            raise ValueError(f"unknown measurement phase {phase!r}")
        if step not in self.log_steps:
            return
        if phase == "before_step":
            captured = dict(self.inputs)
            self.snapshots = {
                id(p): (p.detach().clone(), captured[self.owners[id(p)][0]])
                for p in self.model.parameters()
                if id(p) in self.owners
            }
            training = self.model.training
            self.model.eval()
            self.old_logits = _tensor_output(self.model(*self.probe), "model").detach().clone()
            self.model.train(training)
            return

        if not self.snapshots or self.old_logits is None:
            raise RuntimeError(f"after_step {step} has no matching before_step measurement")

        training = self.model.training
        self.model.eval()
        new_logits = _tensor_output(self.model(*self.probe), "model")
        denominator = self.old_logits.double().norm()
        logit_change = float((new_logits.double() - self.old_logits.double()).norm() / denominator.clamp_min(1e-300))
        self.model.train(training)

        for parameter in self.model.parameters():
            if id(parameter) not in self.snapshots:
                continue
            name = self.names[id(parameter)]
            old, module_inputs = self.snapshots[id(parameter)]
            group = self.groups[id(parameter)]
            old_matrix = matrix_view(old, group)
            new_matrix = matrix_view(parameter, group)
            delta = new_matrix - old_matrix
            singular = torch.linalg.svdvals(delta.double())
            if singular[0] == 0:
                raise ValueError(f"{name}: optimizer produced a zero matrix step at logged step {step}")
            module_name, module, local_name = self.owners[id(parameter)]
            old_output = _tensor_output(functional_call(module, {local_name: old}, module_inputs), module_name)
            new_output = _tensor_output(functional_call(module, {local_name: parameter}, module_inputs), module_name)
            old_output = old_output.double()
            rho = float((new_output.double() - old_output).norm() / old_output.norm().clamp_min(1e-300))
            transform = group.get("transform")
            fan_in_grows, fan_out_grows = self.scaling[id(parameter)]
            self.records.append({
                "step": step,
                "parameter": name,
                "fan_out": old_matrix.shape[0],
                "fan_in": old_matrix.shape[1],
                "fan_in_grows": fan_in_grows,
                "fan_out_grows": fan_out_grows,
                "relative_frobenius": float(delta.double().norm() / old_matrix.double().norm().clamp_min(1e-300)),
                "relative_spectral": float(
                    singular[0] / torch.linalg.svdvals(old_matrix.double())[0].clamp_min(1e-300)
                ),
                "r_eff": float(singular.square().sum() / singular[0].square()),
                "participation": float(muon_effective_rank(delta)),
                "rho": rho,
                "logit_change": logit_change,
                "sphere": bool(group.get("sphere", False)),
                "group": group.get("direction", getattr(transform, "name", type(transform).__name__)),
            })
        self.snapshots.clear()


def default_log_steps(steps):
    values = set(range(250, steps + 1, 250))
    power = 1
    while power <= steps:
        values.add(power)
        power *= 2
    values.add(steps)
    return sorted(values)


def parse_lrs(text):
    values = dict(DEFAULT_LR)
    if text:
        for item in text.split(","):
            method, value = item.split("=", 1)
            values[method] = float(value)
    return values


def cell_key(record):
    return (
        record["task"], record["method"], record["axis"], record["value"], record["seed"],
        record["width"], record["depth"], record["steps"], record["lr"],
        record["batch_size"], tuple(sorted(set(record["log_steps"]))),
    )


def measure(task_name, method, axis, value, width, depth, seed, steps, lr, log_steps, data_obj=None,
            batch_size=None):
    invalid = sorted(set(log_steps) - set(range(1, steps + 1)))
    if invalid:
        raise ValueError(f"log steps must be in 1..{steps}, got {invalid}")
    width, depth = (value, depth) if axis == "width" else (width, value)
    task = TASKS[task_name]
    effective_batch_size = task.batch_size if batch_size is None else batch_size
    if effective_batch_size <= 0:
        raise ValueError(f"batch size must be positive, got {effective_batch_size}")
    traced = trace_task(task_name)
    geometry = param_geometry(traced.graph)
    data_obj = data_obj or dataset(task.data)
    probe, _ = data_obj.batch(torch.Generator().manual_seed(7), effective_batch_size, augment=False)
    holder = {}

    def callback(phase, step, arm, inputs):
        if phase == "start":
            scaling = {}
            for name, parameter in arm.model.named_parameters():
                if parameter.requires_grad and parameter.dim() >= 2:
                    graph_name = traced.engine_name(name)
                    if graph_name not in geometry:
                        raise ValueError(f"{name}: missing fan-scaling metadata for {graph_name}")
                    parameter_geometry = geometry[graph_name]
                    scaling[id(parameter)] = (parameter_geometry.fan_in_grows, parameter_geometry.fan_out_grows)
            holder["measurement"] = StepMeasurement(arm.model, arm.opt, probe, log_steps, scaling)
            return
        holder["measurement"](phase, step, arm, inputs)

    try:
        result = run(task_name, method, width, depth, seed, steps, lr=lr, reference=trace_base(task),
                     data=data_obj, batch_size=effective_batch_size, allow_random_base=True, step_callback=callback)
    finally:
        measurement = holder.get("measurement")
        if measurement is not None:
            measurement.close()
    if measurement is None:
        raise RuntimeError("training did not emit the start callback")
    return {
        "task": task_name, "method": method, "axis": axis, "value": value, "width": width, "depth": depth,
        "seed": seed, "steps": steps, "lr": lr, "batch_size": effective_batch_size,
        "log_steps": sorted(set(log_steps)), "measurements": measurement.records,
        "train_loss": result.get("train_loss"), "diverged": result["diverged"],
    }


def _mean_sd(values):
    return float(np.mean(values)), float(np.std(values))


def _slope(values, ys):
    return float(np.polyfit(np.log2(values), ys, 1)[0])


def hidden_families(runs):
    """Select structurally both-fan-growing families present in every run."""
    values = {record["value"] for record in runs}
    flags = defaultdict(lambda: defaultdict(set))
    for record in runs:
        for row in record["measurements"]:
            flags[row["parameter"]][record["value"]].add(
                (row["fan_in_grows"], row["fan_out_grows"])
            )
    for name, by_value in flags.items():
        for value, observed in by_value.items():
            if len(observed) != 1:
                raise ValueError(f"{name}: inconsistent fan scaling at value {value}: {sorted(observed)}")
    return {
        name for name, by_value in flags.items()
        if set(by_value) == values
        and all(any(row["parameter"] == name for row in record["measurements"]) for record in runs)
        and all(next(iter(observed)) == (True, True) for observed in by_value.values())
    }


def null_shapes(selected, value):
    """Return the selected shape multiset, including its layer, step, and seed weighting."""
    return [(row["fan_in"], row["fan_out"]) for record, row in selected if record["value"] == value]


def report(path):
    records = load(path)
    by_config = defaultdict(list)
    for record in records:
        fixed = record["depth"] if record["axis"] == "width" else record["width"]
        by_config[(record["task"], record["method"], record["axis"], fixed, record["steps"],
                   record["lr"], record["batch_size"],
                   tuple(record["log_steps"]))].append(record)
    windows = {
        "early": lambda t: t <= 10,
        "mid": lambda t: 11 <= t <= 500,
        "late": lambda t: t > 500,
        "average>=100": lambda t: t >= 100,
    }
    for config, runs in sorted(by_config.items()):
        task, method, axis, fixed, steps, lr, batch_size, log_steps = config
        values = sorted({r["value"] for r in runs})
        if len(values) < 2 or any(value <= 0 for value in values):
            raise ValueError(f"{task} {method} {axis}: report needs at least two positive values")
        hidden = hidden_families(runs)
        complement = "depth" if axis == "width" else "width"
        print(f"\n{task} {method} {axis}; {complement} {fixed}; steps {steps}; log2 lr {math.log2(lr):g}; "
              f"batch {batch_size}; log steps {','.join(map(str, log_steps))}")
        selected = [
            (record, row) for record in runs for row in record["measurements"]
            if row["parameter"] in hidden
        ]
        cells = [(record["value"], record["seed"]) for record in runs]
        duplicates = sorted(cell for cell in set(cells) if cells.count(cell) > 1)
        if duplicates:
            raise ValueError(f"{task} {method} {axis}: duplicate value/seed cells {duplicates}")
        print("  hidden families: " + ", ".join(sorted(hidden)))
        missing = [value for value in values if not any(record["value"] == value for record, _ in selected)]
        if missing:
            raise ValueError(f"{task} {method} {axis}: no hidden-family rows for values {missing}")
        for window, contains in windows.items():
            per_run = {}
            for record in runs:
                rows = [row for owner, row in selected if owner is record and contains(row["step"])]
                if not rows:
                    continue
                for row in rows:
                    for key in ("r_eff", "rho", "logit_change"):
                        if not math.isfinite(row[key]) or row[key] <= 0:
                            raise ValueError(
                                f"{row['parameter']}: {key} must be finite and positive at step {row['step']}"
                            )
                per_run[(record["value"], record["seed"])] = {
                    "rank": float(np.median([math.log2(row["r_eff"]) for row in rows])),
                    "gap": float(np.median([math.log2(min(row["fan_in"], row["fan_out"]) / row["r_eff"]) for row in rows])),
                    "rho": float(np.median([math.log2(row["rho"]) for row in rows])),
                    "logit": float(np.median([math.log2(row["logit_change"]) for row in rows])),
                }
            if not per_run:
                continue
            print(f"  {window}")
            for value in values:
                cells = [stats for (v, _), stats in per_run.items() if v == value]
                fields = []
                for key in ("rank", "gap", "rho", "logit"):
                    if not cells:
                        raise ValueError(f"{task} {method} {axis}: {window} has no rows for value {value}")
                    mean, sd = _mean_sd([cell[key] for cell in cells])
                    if not (math.isfinite(mean) and math.isfinite(sd)):
                        raise ValueError(f"{task} {method} {axis}: non-finite {window} {key} at value {value}")
                    fields.append(f"log2 {key} {mean:+.3f} +- {sd:.3f}")
                print(f"    {axis} {value}: " + "; ".join(fields))
            seeds = sorted({seed for _, seed in per_run})
            slopes = defaultdict(list)
            for seed in seeds:
                if all((value, seed) in per_run for value in values):
                    for key in ("rank", "gap", "rho", "logit"):
                        slopes[key].append(_slope(values, [per_run[(value, seed)][key] for value in values]))
            if slopes:
                for key in ("rank", "gap", "rho", "logit"):
                    mean, sd = _mean_sd(slopes[key])
                    print(f"    {key} slope {mean:+.3f} +- {sd:.3f} (seeds: "
                          + ", ".join(f"{x:+.3f}" for x in slopes[key]) + ")")
                predicted = [-0.5 * value for value in slopes["gap"]]
                print(f"    PREDICTED drift from rank {_mean_sd(predicted)[0]:+.3f} +- {_mean_sd(predicted)[1]:.3f}; "
                      f"MEASURED rho { _mean_sd(slopes['rho'])[0]:+.3f} +- {_mean_sd(slopes['rho'])[1]:.3f}; "
                      f"logit { _mean_sd(slopes['logit'])[0]:+.3f} +- {_mean_sd(slopes['logit'])[1]:.3f}")
        if values:
            for null_name in ("gaussian", "newton_schulz"):
                medians = []
                for value in values:
                    shapes = null_shapes(selected, value)
                    ranks = []
                    for occurrence, (fan_in, fan_out) in enumerate(shapes):
                        generator = torch.Generator().manual_seed(value + fan_in + fan_out + occurrence)
                        matrix = torch.randn(fan_out, fan_in, generator=generator, dtype=torch.float64)
                        if null_name == "newton_schulz":
                            matrix = orthogonalise(matrix)
                        ranks.append(stable_rank(matrix))
                    if ranks:
                        medians.append(float(np.median(ranks)))
                if len(medians) != len(values):
                    continue
                if medians:
                    rows = ", ".join(f"{axis} {value}: {math.log2(rank):+.3f}"
                                     for value, rank in zip(values, medians))
                    print(f"  null {null_name}: log2 stable rank [{rows}]; slope "
                          f"{_slope(values, np.log2(medians)):+.3f}")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="vit", choices=sorted(TASKS))
    parser.add_argument("--method", "--methods", dest="methods", default="hyperp")
    parser.add_argument("--axis", choices=("width", "depth"), default="width")
    parser.add_argument("--values", default="64,128,256,512")
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--lr", default="")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--log-steps", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--out", default="results/sphere_step_rank.jsonl")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        report(args.out)
        return
    values = [int(value) for value in args.values.split(",")]
    if len(set(values)) != len(values) or any(value <= 0 for value in values):
        raise ValueError("values must contain distinct positive integers")
    seeds = [int(seed) for seed in args.seeds.split(",")]
    log_steps = default_log_steps(args.steps) if args.log_steps is None else [int(x) for x in args.log_steps.split(",")]
    invalid = sorted(set(log_steps) - set(range(1, args.steps + 1)))
    if invalid:
        raise ValueError(f"log steps must be in 1..{args.steps}, got {invalid}")
    lrs = parse_lrs(args.lr)
    existing = {cell_key(record) for record in load(args.out)}
    for method in args.methods.split(","):
        if method not in DEFAULT_LR:
            raise ValueError(f"{method}: expected one of {sorted(DEFAULT_LR)}")
        lr = 2.0 ** lrs[method]
        for value in values:
            for seed in seeds:
                probe = dict(task=args.task, method=method, axis=args.axis, value=value, seed=seed,
                             width=value if args.axis == "width" else args.width,
                             depth=args.depth if args.axis == "width" else value,
                             steps=args.steps, lr=lr,
                             batch_size=TASKS[args.task].batch_size if args.batch_size is None else args.batch_size,
                             log_steps=sorted(set(log_steps)))
                if cell_key(probe) in existing:
                    continue
                record = measure(args.task, method, args.axis, value, args.width, args.depth, seed, args.steps,
                                 lr, log_steps, batch_size=args.batch_size)
                append(args.out, record)
                print(f"{method} {args.axis} {value} seed {seed}: {len(record['measurements'])} measurements")
    report(args.out)


if __name__ == "__main__":
    main()

