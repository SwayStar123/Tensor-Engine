"""Update stagnation in real bf16 / fp16 storage against `tensor_engine.precision.stagnation`.

An engine-ruled MLP computes one optimizer step on a float64 master (torch.optim.Adam or SGD on the engine's lr groups;
low-precision optimizer state is a range question, rule 3). Torch's own in-place add applies that step to the weights
stored in the format (in fp32 arithmetic, as a mixed-precision update does) and to an fp32 copy, the null. Per group and width, the fraction of stored entries left unchanged
is compared with the theory twice: "local" (the formula at that width's measured weight RMS and step law) checks the
per-entry probability; "transfer" (base width only: its weight RMS and step law, each scaled along width by the
engine's exponents) checks the exponent and the crossing. Both scales are needed, not only their ratio: for a step law
with an atom (Adam's first step is +-lr) the stalled fraction is a staircase in log2(step / weight). The base lr is set to k * u_F so each format's crossing falls
inside the width range.

    python -m experiments.precision_stagnation [--widths 64,...] [--seeds 3] [--out results/precision_stagnation.json]
"""
import argparse
import copy
import json
import math
from bisect import bisect_left
from pathlib import Path

import torch
from torch import nn

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.frontend import trace
from tensor_engine.precision.stagnation import ratio, stagnation, threshold, unchanged_fraction

DTYPES = {BF16: torch.bfloat16, FP16: torch.float16}
# engine optimizer, torch optimizer, base lr in units of u_F (puts the hidden matrix's crossing inside the widths)
OPTIMIZERS = {"adam": (ADAM, torch.optim.Adam, 1.3), "sgd": (SGD, torch.optim.SGD, 80.0)}


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def _step(traced, rules, torch_optimizer, base_lr, width, seed, dtype):
    """name -> (stored before, after, fp32 before, after, intended step) for one step: the step is computed on a float64
    master (so the step law is not censored by any storage) and added in fp32 to the format (torch's own kernel)."""
    torch.manual_seed(seed)
    model = MLP(width)
    scale = {"width": width}
    traced.init_(model, rules, scale)
    x, y = torch.randn(32, 8), torch.randn(32, 2)
    (model(x) - y).square().mean().backward()
    master = copy.deepcopy(model).double()
    for p, source in zip(master.parameters(), model.parameters()):
        p.grad = source.grad.double()
    before = {name: p.detach().clone() for name, p in master.named_parameters()}
    torch_optimizer(traced.param_groups(master, rules, scale, base_lr=base_lr, base_eps=1e-8), foreach=False).step()
    result = {}
    for name, p in master.named_parameters():
        step = p.detach() - before[name]
        stored, fp32 = before[name].to(dtype), before[name].float()
        result[name] = (stored, stored.clone().add_(step.float()), fp32, fp32.clone().add_(step), step)
    return result


def _law(step):
    values = sorted(step.abs().flatten().tolist())
    return lambda x: bisect_left(values, x) / len(values)


def _rms(t):
    return t.double().square().mean().sqrt().item()


def run(kind, fmt, widths, seeds):
    engine_optimizer, torch_optimizer, lr_units = OPTIMIZERS[kind]
    base_lr = lr_units * float(fmt.unit_roundoff)
    torch.manual_seed(0)    # the traced base init std is read off a randomly initialised base module
    traced = trace(MLP, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    derivation = derive_for(traced.graph, engine_optimizer)
    rules = parameterize(derivation, engine_optimizer)
    exponents = {name: exponent for name, (exponent, _) in ratio(derivation, engine_optimizer).items()}
    rows, crossings = [], []
    for seed in seeds:
        base = {}
        for width in widths:
            for name, (stored, after, fp32, fp32_after, step) in _step(
                    traced, rules, torch_optimizer, base_lr, width, seed, DTYPES[fmt]).items():
                law, weight = _law(step), _rms(stored)
                w0, s0, law0 = base.setdefault(name, (weight, _rms(step), law))
                ratios = {"width": width / widths[0]}
                # every group here is randomly initialised, so its stored weight scales as its init std
                weight_factor = rules[name].init_std.value(ratios)
                factor = exponents[name].value(ratios)
                rows.append({
                    "optimizer": kind, "format": fmt.name, "seed": seed, "width": width, "param": name,
                    "entries": stored.numel(),
                    "ratio_transfer": s0 / w0 * factor, "ratio_measured": _rms(step) / weight,
                    "unchanged_measured": (after == stored).double().mean().item(),
                    "unchanged_local": unchanged_fraction(fmt, weight, law),
                    "unchanged_transfer": unchanged_fraction(fmt, w0 * weight_factor,
                                                             lambda x: law0(x / (factor * weight_factor))),
                    "fp32_unchanged_measured": (fp32_after == fp32).double().mean().item(),
                    "fp32_unchanged_local": unchanged_fraction(FP32, _rms(fp32), law)})
        records = stagnation(derivation, engine_optimizer, fmt, {name: (w, s) for name, (w, s, _) in base.items()},
                             {"width": widths[0]})
        crossings += [{"optimizer": kind, "format": fmt.name, "seed": seed, "param": r.param,
                       "crossing_width": r.crossings["width"],
                       "fp32_crossing_width": r.fix_crossings["fp32 master weights"]["width"]} for r in records]
    return rows, crossings


def _pooled(rows, key):
    """Entry-weighted mean over seeds and its binomial standard error."""
    n = sum(row["entries"] for row in rows)
    p = sum(row[key] * row["entries"] for row in rows) / n
    return p, math.sqrt(max(p * (1 - p), 1 / n) / n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", default="64,128,256,512,1024,2048,4096")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", default="results/precision_stagnation.json")
    args = parser.parse_args()
    widths = [int(w) for w in args.widths.split(",")]
    rows, crossings = [], []
    for kind in OPTIMIZERS:
        for fmt in DTYPES:
            kind_rows, kind_crossings = run(kind, fmt, widths, range(args.seeds))
            rows += kind_rows
            crossings += kind_crossings
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "crossings": crossings}, indent=1))
    print(f"threshold u/2: bf16 {float(threshold(BF16)):.3g}, fp16 {float(threshold(FP16)):.3g}")
    for c in crossings:
        if c["crossing_width"] is not None:
            print(f"{c['optimizer']} {c['format']} seed {c['seed']} {c['param']}: ratio reaches u/2 at width "
                  f"{c['crossing_width']:.0f} (fp32: {c['fp32_crossing_width']:.3g})")
    print("optimizer format param width | ratio transfer/measured | unchanged measured +- se | local | transfer "
          "| fp32 measured / local")
    for key in sorted({(r["optimizer"], r["format"], r["param"], r["width"]) for r in rows}):
        group = [r for r in rows if (r["optimizer"], r["format"], r["param"], r["width"]) == key]
        measured, se = _pooled(group, "unchanged_measured")
        local, transfer = _pooled(group, "unchanged_local")[0], _pooled(group, "unchanged_transfer")[0]
        fp32 = _pooled(group, "fp32_unchanged_measured")[0], _pooled(group, "fp32_unchanged_local")[0]
        transfer_ratio = sum(r["ratio_transfer"] for r in group) / len(group)
        measured_ratio = sum(r["ratio_measured"] for r in group) / len(group)
        print(f"{key[0]} {key[1]} {key[2]:11} {key[3]:5} | {transfer_ratio:.3g}/{measured_ratio:.3g} | "
              f"{measured:.4f} +- {se:.4f} | {local:.4f} | {transfer:.4f} | {fp32[0]:.2g} / {fp32[1]:.2g}")


if __name__ == "__main__":
    main()
