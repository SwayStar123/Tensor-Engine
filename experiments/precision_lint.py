"""Executed check of `lint`'s stagnation and range findings on the shipped training path (validation, not an input).

model_zoo `mlp(2)` (one-hot input, zero-init biases) and `prenorm_mlp_stack` (dense input, one block), muP
(`MultiplierFree`) and unit (`UnitInit`) gauges, ADAM and SGD, each trained STEPS steps by `GraphModel` +
`param_groups` + `EngineOptimizer` on a noisy teacher task, across WIDTHS (x the base 64), three seeds. lint is given
the same derivation, gauge and formats.

Stagnation: the weights are stored in bf16 / fp16 (each step's fp32 result rounded to nearest into the format and
written back); the null is the same run stored in fp32. Per parameter, over the second half of the run: the fraction
of entries a step leaves unchanged (its excess over the null) and the step / weight RMS ratio. Asserted:
- set: lint's stagnation parameters (shrinking along width) are exactly those whose excess stalled fraction grows at
  each of the sweep's last two doublings by more than TOLERANCE paired seed SE (a finite-width drift fades, a power law
  does not); the fp32 null alone shows no such growth for an unflagged parameter (a flagged one's fp32 stall, 1e-5 to
  6e-4 at the widest width, may grow: the exponent is the format's too, at u = 2^-24);
- sign: every flagged parameter's excess grows at every doubling;
- ratio: the measured ratio exponent (log-log slope) is within RESOLUTION of `stagnation.ratio`'s.
Reported: the largest gap between the measured stalled fraction and `unchanged_fraction` at each width's measured weight
RMS and step law (local), and at the base width's, scaled by the engine's exponents (transfer).

Range: entry RMS of every stored tensor `stored_tensors` lists (init rows at step 0, trained rows at the last step,
fp32 run). Asserted, against lint with E4M3 (its reach rule flags |power| >= 15 / 63 = 0.24 along width, between the
exponents 0 and 1/2 these graphs have; fp16's 30 / 63 = 0.48 sits at 1/2, so a measured slope cannot resolve it):
- set: for rows with a declared range law, lint's (kind, regime, parameter or unowned tensor, direction) along width
  equal the measured ones, where a
  tensor drifts when its slope's magnitude reaches the same 15 / 63, and an effective weight counts only where its
  measured multiplier changes with width (lint's unit-multiplier rule);
- exponent: every measured slope within RESOLUTION of the engine's; exact-zero tensors are exactly `ZERO_INIT` rows.
KNOWN rows are contradictions, printed and excluded from the asserts (the checks fail on any other).

    python -m experiments.precision_lint [--seeds 3] [--out results/precision_lint.json] [--load]
"""
from __future__ import annotations

import argparse
import json
import math
import re
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import ADAM, SGD, Precision, derive_for, lint, parameterize
from tensor_engine.findings import nearest_params
from tensor_engine.formats import BF16, E4M3, FP16
from tensor_engine.model_zoo.models import mlp, prenorm_mlp_stack
from tensor_engine.parameterization import MultiplierFree, UnitInit
from tensor_engine.precision.lint import MAX_AXIS_BINADES
from tensor_engine.precision.range import ZERO_INIT, Kind, Regime, stored_tensors
from tensor_engine.precision.stagnation import ratio, unchanged_fraction
from tensor_engine.sde import Undetermined
from tensor_engine.torch_model import GraphModel, Shape, loss_fn, param_groups
from tensor_engine.torch_optim import EngineOptimizer

BATCH, SEQ, STEPS = 32, 4, 40
NOISE = 0.5                 # fraction of targets replaced by uniform labels: the loss stays away from zero
WIDTHS = (1, 2, 4, 8, 16)
TOLERANCE = 5               # paired seed standard errors
RESOLUTION = Fraction(1, 4)     # half the spacing of the exponents here (multiples of 1/2): a slope within it names one
RANGE_FORMAT = E4M3
SETUPS = {"mlp": (lambda: mlp(2), {"in": 32, "hidden": 64, "out": 16}, {}),
          "stack": (prenorm_mlp_stack, {"in": 32, "d_model": 64, "d_ff": 64, "out": 16}, {"stream": 1})}
GAUGES = {"mup": MultiplierFree(), "unit": UnitInit()}
OPTIMIZERS = {name: o.with_base(o.base.betas, 1e-8) for name, o in {"adam": ADAM, "sgd": SGD}.items()}
DTYPES = {BF16: torch.bfloat16, FP16: torch.float16}
LR_UNITS = {("adam", "mup"): 1.0, ("adam", "unit"): 4.0, ("sgd", "mup"): 128.0, ("sgd", "unit"): 128.0}   # x u_F
# (setup, row) -> why the measurement contradicts lint; row = (kind, tensor, regime), or ("ratio", parameter)
KNOWN = {
    ("mlp", ("activation", "b_out", "init")):
        "a zero-init op's init row is the derivation's forward scale, its trained one (Theta(1)); at init the stored "
        "output equals the op's input, the logits (n^-1/2)",
    ("mlp", ("weight", "b_out", "trained")):
        "the zero-init readout bias's accumulated updates shrink along width at these widths and steps (slope -0.14 "
        "to -0.28; DOMINANT_PART's accumulated-update scale)",
    ("mlp", ("ratio", "b_out")): "the same bias: its weight RMS shrinks, so its step / weight ratio grows",
}
STORED = re.compile(r"^stored (.+?) entries \(([^)]*)\) drift")
UNOWNED = re.compile(r"tensors of no parameter: (.+)$")
TOWARD = re.compile(r"toward (underflow|overflow) along ([^;]+)")
SHRINKING = re.compile(r"shrinking along (.+)$")


def _rms(x: torch.Tensor) -> float:
    return x.detach().double().pow(2).mean().sqrt().item()


def _cat(xs) -> torch.Tensor:
    return torch.cat([x.detach().flatten() for x in xs])


def train(graph, d, rules, setup, gauge, optimizer, base_lr, width, seed, dtype, steps=STEPS) -> dict:
    """One run at ``width`` (x base) with weights stored in ``dtype`` (None: fp32). Per engine parameter, over the
    second half: mean stalled fraction, step / weight RMS ratio and weight RMS, and the sorted pooled |step|; the entry
    RMS of every stored tensor (keyed like `Stored.key`, values) at init and at the last step; the multipliers."""
    _, base, depth = setup
    torch.manual_seed(seed)
    model = GraphModel(graph, d, rules, Shape(base, {"width": float(width), "depth": 1.0}, depth),
                       unit=isinstance(gauge, UnitInit))
    opt = EngineOptimizer(param_groups(model, base_lr, optimizer=optimizer))
    copies: dict[str, list[str]] = {}
    for key in model.params.keys():
        copies.setdefault(key.rsplit("__", 1)[0], []).append(key)
    gen = torch.Generator().manual_seed(1000 + seed)
    first = next(t for t in graph.tensors.values() if t.producer is None)
    size, classes = base[first.dims[0].name], base["out"]
    dense = first.encoding == "dense"
    teacher = torch.randn(size, classes, generator=gen) if dense else torch.randint(0, classes, (size,), generator=gen)
    window = {stat: {name: [] for name in copies} for stat in ("stall", "ratio", "weight", "law")}
    stored = {}

    def record(regime, recorded, update=None):
        for name, values in recorded.items():
            stored[Kind.ACTIVATION.value, name, regime.value] = _rms(_cat(values))
            grads = [v.grad for v in values if v.grad is not None]
            if grads:
                stored[Kind.BACKWARD.value, name, regime.value] = _rms(_cat(grads))
        for name, keys in copies.items():
            params = [model.params[k] for k in keys]
            values = {Kind.WEIGHT: params, Kind.EFFECTIVE_WEIGHT: [p * model.multiplier(name) for p in params]}
            if update is not None:
                values.update({Kind.GRADIENT: [p.grad for p in params], Kind.UPDATE: [update[k] for k in keys]})
                if "v" in opt.state[params[0]]:
                    values[Kind.SECOND_MOMENT] = [opt.state[p]["v"] for p in params]
            for kind, tensors in values.items():
                stored[kind.value, name, regime.value] = _rms(_cat(tensors))

    for t in range(steps):
        if dense:
            x = torch.randn(BATCH, SEQ, size, generator=gen)
            tokens, inputs, targets = None, {first.name: x}, (x @ teacher).argmax(-1)
        else:
            tokens = torch.randint(0, size, (BATCH, SEQ), generator=gen)
            inputs, targets = None, teacher[tokens]
        noisy = torch.rand(targets.shape, generator=gen) < NOISE
        targets = torch.where(noisy, torch.randint(0, classes, targets.shape, generator=gen), targets)
        opt.zero_grad()
        last = t == steps - 1
        logits, recorded = model(tokens, inputs=inputs, record=t == 0 or last, retain_grad=last)
        if t == 0:
            record(Regime.INIT, recorded)
        loss_fn(logits, targets).backward()
        before = {k: p.detach().clone() for k, p in model.params.items()}
        opt.step()
        with torch.no_grad():
            update = {k: p - before[k] for k, p in model.params.items()}
            if dtype is not None:
                for p in model.params.values():
                    p.copy_(p.to(dtype).float())
            if t >= steps // 2:
                for name, keys in copies.items():
                    old, new, step = (_cat([s[k] for k in keys]) for s in (before, model.params, update))
                    window["stall"][name].append((new == old).double().mean().item())
                    window["ratio"][name].append(_rms(step) / _rms(old))
                    window["weight"][name].append(_rms(old))
                    window["law"][name].append(step.abs())
        if last:
            record(Regime.TRAINED, recorded, update)
    result = {stat: {name: sum(v) / len(v) for name, v in window[stat].items()}
              for stat in ("stall", "ratio", "weight")}
    result["law"] = {name: torch.cat(v).sort().values for name, v in window["law"].items()}
    result["stored"] = stored
    result["multiplier"] = {name: model.multiplier(name) for name in copies}
    return result


def _cdf(values: torch.Tensor):
    """P(|step| < x) of the pooled sorted |step|."""
    return lambda x: torch.searchsorted(values, torch.tensor([x], dtype=values.dtype)).item() / values.numel()


def measure(setup_name, opt_name, gauge_name, fmts, seeds, widths=WIDTHS, setup=None, steps=STEPS):
    """The graph, its derivation, stagnation rows (per format, seed, width, parameter) and range rows (per seed, width,
    stored tensor or multiplier, from the first format's fp32 null runs)."""
    setup = setup or SETUPS[setup_name]
    optimizer, gauge = OPTIMIZERS[opt_name], GAUGES[gauge_name]
    graph = setup[0]()
    d = derive_for(graph, optimizer)
    rules = parameterize(d, optimizer, gauge)
    weight_exponent = {t.name: t.rms.get("width") for t in stored_tensors(d, optimizer, gauge)[0]
                       if t.kind is Kind.WEIGHT and t.regime is Regime.TRAINED}
    ratio_exponent = {name: q.exponent.get("width") for name, (q, _) in ratio(d, optimizer).items()}
    stagnation, ranges = [], []
    for fmt in fmts:
        lr = LR_UNITS[opt_name, gauge_name] * float(fmt.unit_roundoff)
        for seed in seeds:
            base = {}
            for width in widths:
                run = train(graph, d, rules, setup, gauge, optimizer, lr, width, seed, DTYPES[fmt], steps)
                null = train(graph, d, rules, setup, gauge, optimizer, lr, width, seed, None, steps)
                for name, stall in run["stall"].items():
                    weight, law = run["weight"][name], _cdf(run["law"][name])
                    base.setdefault(name, (weight, law))
                    w0, law0 = base[name]
                    weight_factor = (width / widths[0]) ** float(weight_exponent[name])
                    step_factor = weight_factor * (width / widths[0]) ** float(ratio_exponent[name])
                    stagnation.append({
                        "format": fmt.name, "seed": seed, "width": width, "param": name, "stall": stall,
                        "null": null["stall"][name], "ratio": run["ratio"][name],
                        "local": unchanged_fraction(fmt, weight, law),
                        "transfer": unchanged_fraction(fmt, w0 * weight_factor,
                                                       lambda x, law0=law0, f=step_factor: law0(x / f))})
                if fmt is fmts[0]:
                    ranges += [{"seed": seed, "width": width, "row": list(key), "rms": value}
                               for key, value in null["stored"].items()]
                    ranges += [{"seed": seed, "width": width, "row": ["multiplier", name], "rms": value}
                               for name, value in null["multiplier"].items()]
    return d, stagnation, ranges


def lint_flags(found) -> tuple[set[str], dict[tuple, int]]:
    """lint's stagnation parameters along width, and its range (kind, regime, "param" | "tensor", name) -> direction."""
    stalls = {p for f in found if f.kind == "stagnation" and "width" in SHRINKING.search(f.scaling)[1].split(", ")
              for p in f.params}
    drifts = {}
    for f in found:
        stored = STORED.match(f.reason)
        if f.kind != "range" or not stored:
            continue        # one loss scale's spread: not a per-tensor drift
        signs = {1 if end == "overflow" else -1 for end, axes in TOWARD.findall(f.scaling)
                 if "width" in axes.split(", ")}
        if not signs:
            continue
        (sign,) = signs
        unowned = UNOWNED.search(f.reason)
        owners = [("param", p) for p in f.params] + [("tensor", n) for n in (unowned[1].split(", ") if unowned else ())]
        for regime in stored[2].split(", "):
            for owner in owners:
                key = (stored[1], regime, *owner)
                if drifts.setdefault(key, sign) != sign:
                    raise AssertionError(f"lint gives {key} both directions")
    return stalls, drifts


def _slope(widths, series) -> tuple[float, float]:
    """Mean over seeds of the log2-log2 slope of ``series`` (seed -> values per width), and its standard error."""
    slopes = [np.polyfit(np.log2(widths), np.log2(values), 1)[0] for values in series.values()]
    return float(np.mean(slopes)), float(np.std(slopes, ddof=1) / math.sqrt(len(slopes)))


def _increments(series) -> list[tuple[float, float]]:
    """Per step of the sweep: the mean over seeds of the paired increment, and its standard error."""
    steps = np.diff(np.array([series[s] for s in sorted(series)]), axis=1)
    return [(float(m), float(e)) for m, e in zip(steps.mean(0), steps.std(0, ddof=1) / math.sqrt(len(series)))]


def _growing(increments) -> bool:
    return all(m > TOLERANCE * se for m, se in increments[-2:])


def check_stagnation(setup_name, rows, d, optimizer, gauge, fmt, widths):
    """Table lines and failures of the stagnation checks of one format's rows; also lint's flagged set."""
    stalls, _ = lint_flags(lint(d.graph, optimizer, derivation=d, precision=Precision(fmt, fmt, gauge=gauge)))
    exponents = {name: q.exponent.get("width") for name, (q, _) in ratio(d, optimizer).items()}
    lines, failures, growing = [], [], set()
    for name in sorted({r["param"] for r in rows}):
        cell = {(r["seed"], r["width"]): r for r in rows if r["param"] == name}
        seeds = sorted({s for s, _ in cell})

        def series(key):
            return {s: [cell[s, w][key] for w in widths] for s in seeds}

        stall, null = series("stall"), series("null")
        steps = _increments({s: [a - b for a, b in zip(stall[s], null[s])] for s in seeds})
        if _growing(steps):
            growing.add(name)
        if name not in stalls and _growing(_increments(null)):
            failures.append(f"{fmt.name} {name}: unflagged, but the fp32 null's stalled fraction grows")
        if name in stalls and not all(m > 0 for m, _ in steps):
            failures.append(f"{fmt.name} {name}: flagged, but its excess stalled fraction falls at a doubling: {steps}")
        slope, se = _slope(widths, series("ratio"))
        known = KNOWN.get((setup_name, ("ratio", name)))
        if abs(slope - exponents[name]) >= RESOLUTION:
            (lines if known else failures).append(
                f"{'CONTRADICTION' if known else 'ratio'} {fmt.name} {name}: slope {slope:+.3f} vs {exponents[name]}"
                + (f" (known: {known})" if known else ""))
        mean = {key: [np.mean([cell[s, w][key] for s in seeds]) for w in widths]
                for key in ("stall", "null", "local", "transfer")}
        lines.append(f"{fmt.name:4} {name:6} {'yes' if name in stalls else 'no':3} | "
                     + " ".join(f"{m - n:.3f}" for m, n in zip(mean["stall"], mean["null"]))
                     + " | " + " ".join(f"{m / max(e, 1e-12):+.0f}" for m, e in steps)
                     + f" | {mean['null'][-1]:.1e} | {slope:+.2f}+-{se:.2f} ({exponents[name]}) | "
                     + " ".join(f"{max(abs(a - b) for a, b in zip(mean['stall'], mean[k])):.3f}"
                                for k in ("local", "transfer")))
    if stalls != growing:
        failures.append(f"{fmt.name}: lint flags {sorted(stalls)}, the stall grows for {sorted(growing)}")
    return lines, failures, stalls


def check_range(setup_name, rows, d, optimizer, gauge, widths):
    """Table lines and failures of the range checks; also lint's flagged rows."""
    _, drifts = lint_flags(lint(d.graph, optimizer, derivation=d,
                                precision=Precision(RANGE_FORMAT, RANGE_FORMAT, gauge=gauge)))
    cut = (math.log2(RANGE_FORMAT.overflow) - math.log2(RANGE_FORMAT.normal)) / MAX_AXIS_BINADES
    series: dict[tuple, dict[int, dict[float, float]]] = {}
    for r in rows:
        series.setdefault(tuple(r["row"]), {}).setdefault(r["seed"], {})[r["width"]] = r["rms"]
    series = {key: {s: [v[w] for w in widths] for s, v in by_seed.items()} for key, by_seed in series.items()}
    lines, failures, found = [], [], {}
    for t in stored_tensors(d, optimizer, gauge)[0]:
        key = (t.kind.value, t.name, t.regime.value)
        if isinstance(t.rms, Undetermined) and t.rms != ZERO_INIT:
            lines.append(f"{key}: unchecked: {t.rms.reason}")
            continue
        if key not in series:       # graph inputs are not recorded: they must be flat
            if isinstance(t.rms, Undetermined) or t.rms.get("width"):
                failures.append(f"{key}: not measured")
            continue
        zero = any(v == 0 for values in series[key].values() for v in values)
        if zero != (t.rms == ZERO_INIT):
            failures.append(f"{key}: exact zeros measured {zero}, ZERO_INIT {t.rms == ZERO_INIT}")
        if zero:
            continue
        multipliers = {v for vs in series.get(("multiplier", t.name), {}).values() for v in vs}
        if t.kind is Kind.EFFECTIVE_WEIGHT and len(multipliers) == 1:
            continue        # a width-independent multiplier: the stored weight itself
        slope, se = _slope(widths, series[key])
        power = (t.rms * t.power).get("width")
        known = KNOWN.get((setup_name, key))
        if abs(slope) >= cut and not known and t.range_law is None:
            owners = [("param", t.param)] if t.param else [("tensor", t.name)] + [
                ("param", p) for p in nearest_params(d.graph, t.name)]
            found.update({(key[0], key[2], *owner): int(np.sign(slope)) for owner in owners})
        if abs(slope - power) >= RESOLUTION:
            (lines if known else failures).append(
                f"{'CONTRADICTION' if known else 'exponent'} {key}: slope {slope:+.3f}+-{se:.3f}, engine {power}"
                + (f" (known: {known})" if known else ""))
        lines.append(f"{key[0]:15} {key[1]:7} {key[2]:7} | {slope:+.3f}+-{se:.3f} | {power}"
                     + (" | drifts" if abs(slope) >= cut else "")
                     + (f" | range unchecked: {t.range_law.reason}" if t.range_law is not None else ""))
    lint_only, measured_only = set(drifts.items()) - set(found.items()), set(found.items()) - set(drifts.items())
    if lint_only or measured_only:
        failures.append(f"range sets differ: lint only {sorted(lint_only)}, measured only {sorted(measured_only)}")
    return lines, failures, drifts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--out", default="results/precision_lint.json")
    parser.add_argument("--load", action="store_true", help="re-check the runs saved in --out instead of training")
    args = parser.parse_args()
    torch.set_num_threads(1)
    failures = []
    report = json.loads(Path(args.out).read_text()) if args.load else {}
    for opt_name, optimizer in OPTIMIZERS.items():
        for setup_name in SETUPS:
            for gauge_name, gauge in GAUGES.items():
                label = f"{opt_name} {setup_name} {gauge_name}"
                if args.load:
                    d = derive_for(SETUPS[setup_name][0](), optimizer)
                    stagnation, ranges = report[label]["stagnation"], report[label]["range"]
                else:
                    d, stagnation, ranges = measure(setup_name, opt_name, gauge_name, tuple(DTYPES), range(args.seeds))
                    report[label] = {"stagnation": stagnation, "range": ranges}
                print(f"== {label}\nformat param lint | excess stalled fraction per width | increment / SE per "
                      "doubling | fp32 null at the widest | ratio slope (engine) | max |measured - local|, "
                      "|measured - transfer|")
                for fmt in DTYPES:
                    lines, found, _ = check_stagnation(setup_name, [r for r in stagnation if r["format"] == fmt.name],
                                                       d, optimizer, gauge, fmt, WIDTHS)
                    print("\n".join(lines))
                    failures += [f"{label}: {f}" for f in found]
                lines, found, _ = check_range(setup_name, ranges, d, optimizer, gauge, WIDTHS)
                print(f"range ({RANGE_FORMAT.name}): kind tensor regime | entry RMS slope along width | engine\n"
                      + "\n".join(lines))
                failures += [f"{label}: {f}" for f in found]
    if not args.load:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report))
    if failures:
        raise SystemExit("FAILED\n" + "\n".join(failures))
    print("all checks passed")


if __name__ == "__main__":
    main()
