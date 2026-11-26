"""Update stagnation in real bf16 / fp16 storage against `tensor_engine.precision.stagnation`.

An engine-ruled MLP computes one optimizer step on a float64 master (torch Adam or SGD on the engine's lr groups;
low-precision optimizer state is rule 3). Torch's in-place add applies it to the weights stored in the format (fp32
arithmetic, as a mixed-precision update) and to an fp32 copy, the null. Every width sees the seed's batch. It is a first
step (Adam's is sign-like, RMS lr, not the stationary step `stagnation` asks for), so only the width axis is checked,
along which both scale as lr. Per group and width, the stalled fraction is checked (5 pooled binomial standard errors)
against:
- local: the formula at that width's measured weight RMS and step law (all runs; fp32 null too);
- transfer: the base width's law pooled over BASE_INITS inits, weight and step each scaled by the engine's exponents
  (its own sampling error added); the KNOWN_GAPS widths are reported, not asserted, and fail if they stop firing;
  a step / weight ratio more than 10% off its transfer is printed as a NOTE;
- onset: the first width where half the hidden matrix's entries stall, predicted by `stagnation` (constant law) for two
  base lrs a factor 2 apart, whose onsets must differ (4x in width).

    python -m experiments.precision_stagnation [--seeds 3] [--out results/precision_stagnation.json]
"""
import argparse
import copy
import json
import math
from bisect import bisect_left
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from experiments.reporting import rms

from tensor_engine import ADAM, SGD, derive_for, parameterize
from tensor_engine.formats import BF16, FP16, FP32
from tensor_engine.frontend import trace
from tensor_engine.precision.stagnation import StepLaw, ratio, stagnation, unchanged_fraction

DTYPES = {BF16: torch.bfloat16, FP16: torch.float16}
WIDTHS = (64, 128, 256, 512, 1024, 2048, 4096)
LEVEL = 0.5
BASE_INITS = 16
# (run, format, param) -> the widths whose transfer misses: reported, not asserted, and must keep firing. SGD's
# hidden-matrix step law |d| / RMS(d) changes shape with width up to ~1024 (its gradient sums 32 outer products), so a
# base-width law shape does not transfer there; Adam's sign-like first step has a width-invariant shape.
SGD_SHAPE = (128, 256, 512)
KNOWN_GAPS = {("sgd", "bf16", "fc2.weight"): SGD_SHAPE, ("sgd", "fp16", "fc2.weight"): SGD_SHAPE}
TOLERANCE = 5     # standard errors
# label, engine optimizer, torch optimizer, format, base lr in units of u_F (puts the hidden crossing inside WIDTHS)
RUNS = (("adam", ADAM, torch.optim.Adam, BF16, 1.3), ("adam lr x2", ADAM, torch.optim.Adam, BF16, 2.6),
        ("adam", ADAM, torch.optim.Adam, FP16, 1.3), ("sgd", SGD, torch.optim.SGD, BF16, 80.0),
        ("sgd", SGD, torch.optim.SGD, FP16, 80.0))


class MLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.fc2 = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)

    def forward(self, x):
        return self.head(torch.tanh(self.fc2(torch.tanh(self.fc1(x)))))


def _step(traced, rules, engine_optimizer, torch_optimizer, base_lr, width, seed, init, dtype):
    """name -> (stored before, after, fp32 before, after, intended step) for one step on the seed's shared batch."""
    data = torch.Generator().manual_seed(1000 + seed)
    x, y = torch.randn(32, 8, generator=data), torch.randn(32, 2, generator=data)
    torch.manual_seed(init)
    model = MLP(width)
    scale = {"width": width}
    traced.init_(model, rules, scale)
    (model(x) - y).square().mean().backward()
    master = copy.deepcopy(model).double()
    for p, source in zip(master.parameters(), model.parameters()):
        p.grad = source.grad.double()
    before = {name: p.detach().clone() for name, p in master.named_parameters()}
    # RUNS' base lrs are at the base width, which places the hidden crossing inside WIDTHS
    torch_optimizer(traced.param_groups(master, rules, scale, base_lr=base_lr, base_eps=1e-8, base_betas=(0.9, 0.999),
                                        optimizer=engine_optimizer, reference={"width": WIDTHS[0]}), foreach=False).step()
    result = {}
    for name, p in master.named_parameters():
        step = p.detach() - before[name]
        stored, fp32 = before[name].to(dtype), before[name].float()
        result[name] = (stored, stored.clone().add_(step.float()), fp32, fp32.clone().add_(step), step)
    return result


def _law(step):
    values = sorted(step.abs().flatten().tolist())
    return lambda x: bisect_left(values, x) / len(values)


def run(label, engine_optimizer, torch_optimizer, fmt, lr_units, seeds):
    torch.manual_seed(0)    # the traced base init std is read off a randomly initialised base module
    traced = trace(MLP, lambda model: (torch.randn(2, 8),), widths=(4, 8), layouts={"x": "BF"})
    derivation = derive_for(traced.graph, engine_optimizer)
    rules = parameterize(derivation, engine_optimizer)
    exponents = {name: q.exponent for name, (q, _) in ratio(derivation, engine_optimizer).items()}
    rows, onsets = [], []
    base_lr = lr_units * float(fmt.unit_roundoff)
    for seed in seeds:
        # the base law pools BASE_INITS inits at the base width, so its sampling error does not dominate the check
        pooled = [_step(traced, rules, engine_optimizer, torch_optimizer, base_lr, WIDTHS[0], seed,
                        10_000 * (seed + 1) + init,
                        DTYPES[fmt]) for init in range(BASE_INITS)]
        base = {}
        for name in pooled[0]:
            weights, steps = (torch.cat([run_[name][k].flatten() for run_ in pooled]) for k in (0, 4))
            # the law's shape: each init's |d| / its own RMS, pooled, then put at the pooled RMS
            shape = _law(torch.cat([run_[name][4].flatten() / rms(run_[name][4]) for run_ in pooled]))
            scale = rms(steps)
            base[name] = (rms(weights), scale, lambda x, shape=shape, scale=scale: shape(x / scale), steps.numel())
        for width in WIDTHS:
            steps = _step(traced, rules, engine_optimizer, torch_optimizer, base_lr, width, seed, seed, DTYPES[fmt])
            for name, (stored, after, fp32, fp32_after, step) in steps.items():
                law, weight = _law(step), rms(stored)
                w0, s0, law0, base_entries = base[name]
                ratios = {"width": width / WIDTHS[0]}
                weight_factor = rules[name].init_std.value(ratios)    # every group here is randomly initialised
                factor = exponents[name].value(ratios)
                rows.append({
                    "run": label, "format": fmt.name, "seed": seed, "width": width, "param": name,
                    "entries": stored.numel(), "base_entries": base_entries,
                    "ratio_transfer": s0 / w0 * factor, "ratio_measured": rms(step) / weight,
                    "measured": (after == stored).double().mean().item(),
                    "local": unchanged_fraction(fmt, weight, law),
                    "transfer": unchanged_fraction(fmt, w0 * weight_factor,
                                                   lambda x: law0(x / (factor * weight_factor))),
                    "fp32_measured": (fp32_after == fp32).double().mean().item(),
                    "fp32_local": unchanged_fraction(FP32, rms(fp32), law)})
        # base values from first steps: valid along width only, where they scale as the stationary step (lr)
        record = next(r for r in stagnation(derivation, engine_optimizer, fmt, StepLaw.CONSTANT, LEVEL,
                                            {name: (w, s) for name, (w, s, _, _) in base.items()}, {"width": WIDTHS[0]})
                      if r.param == "fc2.weight")
        onsets.append({"run": label, "format": fmt.name, "seed": seed, "predicted": record.crossings["width"],
                       "guaranteed": record.guaranteed["width"]})
    return rows, onsets


def _pooled(rows, key):
    """Entry-weighted mean over seeds and its binomial standard error."""
    n = sum(row["entries"] for row in rows)
    p = sum(row[key] * row["entries"] for row in rows) / n
    return p, math.sqrt(max(p * (1 - p), 1 / n) / n)


def _check(rows, onsets):
    failures, gaps = [], []
    print("run format param width | ratio transfer/measured | stalled measured +- se | local | transfer | fp32 "
          "measured / local")
    for key in sorted({(r["run"], r["format"], r["param"], r["width"]) for r in rows}):
        group = [r for r in rows if (r["run"], r["format"], r["param"], r["width"]) == key]
        measured, se = _pooled(group, "measured")
        local, transfer = _pooled(group, "local")[0], _pooled(group, "transfer")[0]
        fp32_measured, fp32_se = _pooled(group, "fp32_measured")
        fp32_local = _pooled(group, "fp32_local")[0]
        ratio_transfer = sum(r["ratio_transfer"] for r in group) / len(group)
        ratio_measured = sum(r["ratio_measured"] for r in group) / len(group)
        print(f"{key[0]} {key[1]} {key[2]:11} {key[3]:5} | {ratio_transfer:.3g}/{ratio_measured:.3g} | "
              f"{measured:.4f} +- {se:.4f} | {local:.4f} | {transfer:.4f} | {fp32_measured:.2g} / {fp32_local:.2g}")
        if abs(measured - local) > TOLERANCE * se:
            failures.append(f"local {key}: {measured:.4f} vs {local:.4f}")
        if abs(fp32_measured - fp32_local) > TOLERANCE * fp32_se:
            failures.append(f"fp32 null {key}: {fp32_measured:.2g} vs {fp32_local:.2g}")
        if abs(ratio_measured / ratio_transfer - 1) > 0.1:      # reported, not asserted: a base-constant question
            print(f"  NOTE step/weight ratio {ratio_measured / ratio_transfer - 1:+.0%} off its transfer from width "
                  f"{WIDTHS[0]}: the O(1) constant has not settled at the base width")
        base_entries = sum(r["base_entries"] for r in group)
        base_se = math.sqrt(max(transfer * (1 - transfer), 1 / base_entries) / base_entries)
        if abs(measured - transfer) > TOLERANCE * math.hypot(se, base_se):
            message = (f"transfer {key}: {measured:.4f} vs {transfer:.4f} (step ratio {ratio_measured:.3g} measured "
                       f"vs {ratio_transfer:.3g} transferred)")
            if key[3] in KNOWN_GAPS.get(key[:3], ()):
                gaps.append(key)
                print(f"  KNOWN GAP {message}")
            else:
                failures.append(message)
    measured_onset = {}
    for label in sorted({o["run"] for o in onsets if o["format"] == "bf16" and o["run"].startswith("adam")}):
        group = [r for r in rows if r["run"] == label and r["format"] == "bf16" and r["param"] == "fc2.weight"]
        stalled = {w: _pooled([r for r in group if r["width"] == w], "measured")[0] for w in WIDTHS}
        measured_onset[label] = next((w for w in WIDTHS if stalled[w] >= LEVEL), None)
        predicted = sorted(o["predicted"] for o in onsets if o["run"] == label and o["format"] == "bf16")
        median = predicted[len(predicted) // 2]
        expected = next((w for w in WIDTHS if w >= median), None)
        print(f"onset {label} bf16: half of fc2 stalls from width {measured_onset[label]}; predicted crossing "
              f"{', '.join(f'{p:.0f}' for p in predicted)} (first grid width {expected})")
        if measured_onset[label] != expected:
            failures.append(f"onset {label}: measured {measured_onset[label]}, predicted {expected}")
    if len(set(measured_onset.values())) != len(measured_onset):
        failures.append(f"onsets do not separate: {measured_onset}")
    failures += [f"known gap {(*group, width)} no longer fires" for group, widths in KNOWN_GAPS.items()
                 for width in widths if (*group, width) not in gaps]
    return failures


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", default="results/precision_stagnation.json")
    args = parser.parse_args()
    rows, onsets = [], []
    for spec in RUNS:
        run_rows, run_onsets = run(*spec, range(args.seeds))
        rows += run_rows
        onsets += run_onsets
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"rows": rows, "onsets": onsets}, indent=1))
    failures = _check(rows, onsets)
    if failures:
        raise SystemExit("FAILED\n" + "\n".join(failures))
    print("all checks passed")


if __name__ == "__main__":
    main()
