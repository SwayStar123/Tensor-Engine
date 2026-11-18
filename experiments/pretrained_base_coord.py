"""Measure coordinate changes after Muon or HyperP pretraining followed by Adam fine-tuning; the prediction is each
engine-derived width exponent, and the null is rejected when any three-seed slope differs by more than 0.25 (one octave
over the 16x width range); expected GPU runtime is about 6 hours per pretraining arm."""
from __future__ import annotations

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
import sys

import torch
import torch.nn.functional as F
from torch import nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.lora_coord_check import CodeBytes, DEPTH, EPS, HEAD, LR, RANK, SEQ, parse_integers
from experiments.models.lora import add_lora, load_base, lora_gpt
from tensor_engine import ADAM, MUON, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.geometry import PRESETS
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.model_zoo.torch_models import GPT


SMOKE_SEQ = 4


class SmokeModel(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(256, width)
        self.hidden = nn.Linear(width, width, bias=False)
        self.readout = nn.Linear(width, 256, bias=False)

    def forward(self, idx):
        return self.readout(F.gelu(self.hidden(self.embed(idx))))


class SmokeData:
    def batch(self, gen, n):
        sequence = torch.randint(0, 256, (n, SMOKE_SEQ + 1), generator=gen)
        return (sequence[:, :-1],), sequence[:, 1:]


def smoke_build(width: int, depth: int, trained: bool = False):
    model = SmokeModel(width)
    return add_lora(model, RANK, targets=("hidden",)) if trained else model


def pretrain_build(width: int, depth: int, smoke: bool = False):
    """Build the adapter-free base used during pretraining."""
    return SmokeModel(width) if smoke else GPT(width, n_layer=depth, vocab=256, block_size=SEQ, head_dim=HEAD)


def finetune_build(width: int, depth: int, smoke: bool = False):
    """Build a frozen base with fresh adapters for fine-tuning."""
    return smoke_build(width, depth, True) if smoke else lora_gpt(
        width, RANK, n_layer=depth, block_size=SEQ, head_dim=HEAD
    )


def at_eps(optimizer):
    """``optimizer`` at the experiment's base eps (the rules and groups record it)."""
    return optimizer.with_base(optimizer.base.betas, EPS)


@lru_cache
def setup(optimizer, gauge, smoke=False, adapters=True):
    optimizer = at_eps(optimizer)
    builder = finetune_build if adapters else pretrain_build
    seq = SMOKE_SEQ if smoke else SEQ
    trace_widths = (16, 32) if smoke else (32, 64)
    stacks = None if smoke else {"h": "depth"}
    traced = trace(lambda w: builder(w, 1, smoke), lambda m: (torch.randint(0, 256, (2, seq)),), trace_widths,
                   {"idx": "BT"}, stacks=stacks, pretrained=True if adapters else None)
    derivation = derive_for(traced.graph, optimizer)
    if derivation.unresolved:
        raise RuntimeError(f"derivation issues: {derivation.unresolved}")
    return traced, derivation, parameterize(derivation, optimizer, gauge)


def scale_of(traced, width, depth):
    """Absolute targets; depth only when the trace recorded it as a stack."""
    return {axis: size for axis, size in (("width", width), ("depth", depth)) if axis in traced.bases}


def groups(traced, rules, model, width, optimizer, lr, depth=DEPTH):
    result = traced.param_groups(model, rules, scale_of(traced, width, depth), lr, optimizer=at_eps(optimizer))
    return [group for group in result if group["params"][0].requires_grad]


def train(model, opt, data, seed, steps, batch):
    gen = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        (x,), y = data.batch(gen, batch)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()


def parameter_coordinates(delta):
    """Return the absolute update of every parameter coordinate."""
    return delta.flatten().abs()


def run_contract(arm, width, depth=DEPTH, smoke=False):
    """Derive the measurements and optimizer structure required for one run."""
    pre_optimizer, pre_gauge = ((MUON, PRESETS["mup"].gauge) if arm == "muon" else
                                (PRESETS["hyperp"].optimizer, PRESETS["hyperp"].gauge))
    traced, _, pre_rules = setup(pre_optimizer, pre_gauge, smoke, adapters=False)
    model = pretrain_build(width, depth, smoke)
    pre_groups = groups(traced, pre_rules, model, width, pre_optimizer, 2.0 ** -7, depth)
    adam_traced, adam_derivation, _ = setup(ADAM, PRESETS["mup"].gauge, smoke, adapters=True)
    if adam_derivation.unresolved:
        raise RuntimeError(f"Adam derivation issues: {adam_derivation.unresolved}")
    adam_rules = parameterize(adam_derivation, at_eps(ADAM), PRESETS["mup"].gauge)
    adapted = finetune_build(width, depth, smoke)
    adam_groups = groups(adam_traced, adam_rules, adapted, width, ADAM, LR, depth)
    parameter_outputs = {result.param: op.output.name for op in adam_derivation.graph.ops
                         for result in adam_derivation.params.values() if op.param is result.param}
    metrics = {f"parameter {name}" for name, value in adapted.named_parameters()
               if value.ndim >= 2 and value.requires_grad}
    for name, _ in adapted.named_modules():
        if not name:
            continue
        engine_module = "h.0." + name.split(".", 2)[2] if name.startswith("h.") else name
        parameter = next((p for p in adam_derivation.params if p.rsplit(".", 1)[0] == engine_module), None)
        if parameter is not None and adam_derivation.delta.get(
                parameter_outputs[adam_derivation.params[parameter].param]) is not None:
            metrics.add(f"hidden {name}")
    scales = {"hidden"} if smoke else {f"h.{depth - 1}", "ln_f"}
    return {"metrics": metrics, "scales": scales, "pretrain_optimizer": arm,
            "pretrain_directions": {group["direction"] for group in pre_groups},
            "pretrain_groups": len(pre_groups), "adam_groups": len(adam_groups)}


def validate_results(results, widths, seeds, contracts, smoke=False):
    """Reject incomplete or invalid experiment grids before reporting them."""
    if len(set(seeds)) != len(seeds) or (not smoke and len(seeds) != 3):
        raise ValueError("production runs require exactly three distinct seeds")
    if len(set(widths)) != len(widths) or (not smoke and len(widths) < 2):
        raise ValueError("production runs require at least two distinct widths")
    if set(results) != set(seeds):
        raise ValueError("result seeds do not match requested seeds")
    for seed in seeds:
        if set(results[seed]) != set(widths):
            raise ValueError(f"seed {seed} widths do not match requested widths")
        for width in widths:
            record = results[seed][width]
            contract = contracts[width]
            if not record.get("pretrain_updated"):
                raise ValueError(f"seed {seed}, width {width} produced no base pretraining update")
            if not record.get("finetune_updated"):
                raise ValueError(f"seed {seed}, width {width} produced no adapter fine-tuning update")
            pretrain_update = record.get("pretrain_update")
            if not isinstance(pretrain_update, (int, float)) or not math.isfinite(pretrain_update) or pretrain_update <= 0:
                raise ValueError(f"seed {seed}, width {width} produced no base pretraining update")
            if record.get("pretrain_optimizer") != contract["pretrain_optimizer"]:
                raise ValueError(f"seed {seed}, width {width} has wrong pretraining optimizer")
            if record.get("pretrain_directions") != sorted(contract["pretrain_directions"]):
                raise ValueError(f"seed {seed}, width {width} has wrong pretraining directions")
            for key in ("pretrain_groups", "adam_groups"):
                if record.get(key) != contract[key]:
                    raise ValueError(f"seed {seed}, width {width} has wrong {key}")
            metrics = record.get("metrics", {})
            if set(metrics) != contract["metrics"]:
                raise ValueError(f"seed {seed}, width {width} has incomplete metrics")
            for name, metric in metrics.items():
                for key in ("rms", "coordinate_median", "coordinate_max"):
                    value = metric.get(key)
                    if not isinstance(value, (int, float)) or not math.isfinite(value):
                        raise ValueError(f"seed {seed}, width {width}, {name} has invalid {key}")
                    if (value < 0 if smoke else value <= 0):
                        raise ValueError(f"seed {seed}, width {width}, {name} has invalid {key}")
            scales = record.get("pretrain_scales", {})
            if set(scales) != contract["scales"]:
                raise ValueError(f"seed {seed}, width {width} has incomplete pretraining scales")
            if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0
                   for value in scales.values()):
                raise ValueError(f"seed {seed}, width {width} has invalid pretraining scale")


def run(arm, width, seed, pretrain_steps, finetune_steps, batch, depth=DEPTH, smoke=False):
    if pretrain_steps <= 0 or finetune_steps <= 0:
        raise ValueError("pretraining and fine-tuning steps must be positive")
    pre_optimizer, pre_gauge = ((MUON, PRESETS["mup"].gauge) if arm == "muon" else
                                (PRESETS["hyperp"].optimizer, PRESETS["hyperp"].gauge))
    pre_traced, _, pre_rules = setup(pre_optimizer, pre_gauge, smoke, adapters=False)
    torch.manual_seed(seed)
    base = pretrain_build(width, depth, smoke)
    pre_traced.init_(base, pre_rules, scale_of(pre_traced, width, depth))
    data = SmokeData() if smoke else CodeBytes()
    pre_groups = groups(pre_traced, pre_rules, base, width, pre_optimizer, 2.0 ** -7, depth)
    pre_directions = sorted({group["direction"] for group in pre_groups})
    base_before = {name: value.detach().clone() for name, value in base.named_parameters()}
    train(base, EngineOptimizer(pre_groups), data, seed, pretrain_steps, batch)
    pretrain_update = math.sqrt(sum((value.detach() - base_before[name]).double().pow(2).sum().item()
                                    for name, value in base.named_parameters()) /
                                sum(value.numel() for value in base.parameters()))
    if not math.isfinite(pretrain_update) or pretrain_update <= 0:
        raise ValueError(f"{arm} base pretraining produced no update at width {width}, seed {seed}")

    adam_traced, adam_derivation, _ = setup(ADAM, PRESETS["mup"].gauge, smoke, adapters=True)
    if adam_derivation.unresolved:
        raise RuntimeError(f"Adam derivation issues: {adam_derivation.unresolved}")
    adam_rules = parameterize(adam_derivation, at_eps(ADAM), PRESETS["mup"].gauge)
    model = finetune_build(width, depth, smoke)
    adam_traced.init_(model, adam_rules, scale_of(adam_traced, width, depth))
    load_base(model, base.state_dict())
    opt = EngineOptimizer(groups(adam_traced, adam_rules, model, width, ADAM, LR, depth))
    before = {name: value.detach().clone() for name, value in model.named_parameters()}
    outputs = {}
    hooks = [module.register_forward_hook(
        lambda mod, inp, out, name=name: outputs.__setitem__(name, out.detach())
    ) for name, module in model.named_modules() if name]
    probe, _ = data.batch(torch.Generator().manual_seed(10_000 + seed), batch)
    with torch.no_grad():
        model(*probe)
    hidden_before = dict(outputs)
    train(model, opt, data, 1000 + seed, finetune_steps, batch)
    with torch.no_grad():
        model(*probe)
    hidden_after = dict(outputs)
    for hook in hooks:
        hook.remove()
    records = {}
    for name, value in model.named_parameters():
        delta = (value.detach() - before[name]).double()
        if delta.ndim >= 2 and value.requires_grad:
            coordinate = parameter_coordinates(delta)
            engine_parameter = "h.0." + name.split(".", 2)[2] if name.startswith("h.") else name
            expected = adam_rules[engine_parameter].lr.get("width")
            records[f"parameter {name}"] = {
                "rms": delta.pow(2).mean().sqrt().item(),
                "coordinate_median": coordinate.median().item(),
                "coordinate_max": coordinate.max().item(),
                "expected": float(expected),
            }
    parameter_outputs = {result.param: op.output.name for op in adam_derivation.graph.ops
                         for result in adam_derivation.params.values() if op.param is result.param}
    for name, value in hidden_after.items():
        if not value.is_floating_point() or name not in hidden_before:
            continue
        delta = (value - hidden_before[name]).double().flatten(0, -2)
        coordinate = delta.pow(2).mean(0).sqrt()
        engine_module = "h.0." + name.split(".", 2)[2] if name.startswith("h.") else name
        parameter = next((p for p in adam_derivation.params if p.rsplit(".", 1)[0] == engine_module), None)
        if parameter is None:
            continue
        expected = adam_derivation.delta.get(parameter_outputs[adam_derivation.params[parameter].param])
        if expected is None:
            continue
        records[f"hidden {name}"] = {
            "rms": delta.pow(2).mean().sqrt().item(),
            "coordinate_median": coordinate.median().item(),
            "coordinate_max": coordinate.max().item(),
            "pretrain_scale": hidden_before[name].double().pow(2).mean().sqrt().item(),
            "finetune_scale": value.double().pow(2).mean().sqrt().item(),
            "expected": float(expected.get("width")),
        }
    scale_names = ("hidden",) if smoke else (f"h.{depth - 1}", "ln_f")
    pretrain_scales = {name: value.double().pow(2).mean().sqrt().item()
                       for name, value in hidden_before.items() if name in scale_names}
    return {"metrics": records, "pretrain_scales": pretrain_scales,
            "pretrain_updated": any(not torch.equal(value, base_before[name])
                                    for name, value in base.named_parameters()),
            "finetune_updated": any(not torch.equal(value, before[name])
                                    for name, value in model.named_parameters()),
            "pretrain_update": pretrain_update,
            "pretrain_optimizer": arm, "pretrain_directions": pre_directions,
            "pretrain_groups": len(pre_groups), "adam_groups": len(opt.param_groups)}


def analyse(results, widths, seeds):
    """Fit per-seed log-width slopes and apply the preregistered 0.25 rule."""
    names = set(results[seeds[0]][widths[0]]["metrics"])
    if not names:
        raise ValueError("analysis requires at least one metric")
    for seed in seeds:
        for width in widths:
            metrics = results[seed][width]["metrics"]
            if set(metrics) != names:
                raise ValueError(f"seed {seed}, width {width} has incomplete metrics")
            for name in names:
                value = metrics[name]["coordinate_median"]
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"seed {seed}, width {width}, {name} has invalid coordinate_median")
    report = {}
    for name in sorted(names):
        expected = results[seeds[0]][widths[0]]["metrics"][name]["expected"]
        slopes = []
        for seed in seeds:
            values = [results[seed][width]["metrics"][name]["coordinate_median"] for width in widths]
            slopes.append(float(np.polyfit(np.log2(widths), np.log2(values), 1)[0])
                          if min(values) > 0 else math.nan)
        mean = float(np.mean(slopes))
        half = 4.303 * float(np.std(slopes, ddof=1)) / math.sqrt(3) if len(slopes) == 3 else math.nan
        report[name] = {"expected": expected, "slopes": slopes, "mean": mean,
                        "ci95": [mean - half, mean + half],
                        "accept": all(math.isfinite(x) and abs(x - expected) <= 0.25 for x in slopes)}
    return report


def validate_configuration(widths, seeds, batch, smoke):
    if any(width <= 0 for width in widths) or len(widths) != len(set(widths)):
        raise ValueError("widths must be distinct positive integers")
    if not smoke and len(widths) < 2:
        raise ValueError("production runs require at least two widths")
    if not smoke and (len(seeds) != 3 or len(set(seeds)) != 3):
        raise ValueError("production runs require exactly three distinct seeds")
    if batch <= 0:
        raise ValueError("--batch must be positive")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("muon", "hyperp"), required=True)
    parser.add_argument("--widths", default="64,128,256,512")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--pretrain-steps", type=int, default=1000)
    parser.add_argument("--finetune-steps", type=int, default=20)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--out", required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.pretrain_steps <= 0 or args.finetune_steps <= 0:
        parser.error("--pretrain-steps and --finetune-steps must be positive")
    try:
        requested_widths = parse_integers(args.widths, "--widths")
        requested_seeds = parse_integers(args.seeds, "--seeds")
        validate_configuration(requested_widths, requested_seeds, args.batch, False)
    except ValueError as error:
        parser.error(str(error))
    if args.smoke:
        args.widths = "16"
        args.seeds = "0"
        args.pretrain_steps = 1
        args.finetune_steps = 1
        args.batch = 1
    widths = parse_integers(args.widths, "--widths") if args.smoke else requested_widths
    seeds = parse_integers(args.seeds, "--seeds") if args.smoke else requested_seeds
    torch.set_num_threads(4)
    depth = 1 if args.smoke else DEPTH
    contracts = {width: run_contract(args.arm, width, depth, args.smoke) for width in widths}
    runs = {seed: {width: run(args.arm, width, seed, args.pretrain_steps, args.finetune_steps, args.batch, depth,
                                    args.smoke)
                     for width in widths}
              for seed in seeds}
    validate_results(runs, widths, seeds, contracts, args.smoke)
    result = {"runs": runs, "analysis": analyse(runs, widths, seeds) if len(widths) > 1 else {}}
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
