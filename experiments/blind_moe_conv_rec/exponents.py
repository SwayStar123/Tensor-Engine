"""Exponent Monte Carlo of a case along one axis: per graph tensor the init RMS, the RMS of the mean loss's gradient
and the RMS change after one step of every parameter under the engine's lr factors (tiny base lr: the first-order
change per unit base lr); per parameter the stored gradient's RMS and its own step's change of the logits. The
log-log slopes are compared with the engine's exponents (`Derivation.forward`, `.grad`, `.delta`, the rules' eps)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F

from common import draw_weights, effective_weights, engine_numbers, hashed_seeds, mean_se, slope

ETA = 1e-7


@dataclass
class Case:
    """``build(optimizer, ratio) -> (GraphModel, derivation, rules, ratios)``; ``shapes(model)``: the plain weights'
    shapes by parameter; ``forward(w, x) -> (logits, tensors)``; ``draw(model) -> x``; ``axis``, ``ratios``: the
    sizes run; ``classes``: the logits' count."""
    build: Callable
    shapes: Callable
    forward: Callable
    draw: Callable
    axis: str
    ratios: tuple
    classes: int


def measure(case: Case, shapes, numbers, x, sign: bool) -> dict[str, float]:
    w = draw_weights(shapes, numbers)
    logits, tensors = case.forward(w, x)
    for value in tensors.values():
        value.retain_grad()
    targets = torch.randint(0, case.classes, logits.shape[:-1])
    F.cross_entropy(logits.flatten(0, -2), targets.flatten()).backward()
    out = {}
    for name, value in tensors.items():
        out[f"forward:{name}"] = float(value.detach().pow(2).mean().sqrt())
        out[f"grad:{name}"] = float(value.grad.pow(2).mean().sqrt())
    steps = {}
    for name, value in w.items():
        g = value.grad * numbers[name]["mult"]
        out[f"param_grad:{name}"] = float(g.pow(2).mean().sqrt())
        steps[name] = ETA * numbers[name]["lr"] * numbers[name]["mult"] * (torch.sign(g) if sign else g)
    with torch.no_grad():
        _, after = case.forward({name: value - steps[name] for name, value in w.items()}, x)
        for name, value in tensors.items():
            out[f"delta:{name}"] = float((after[name] - value).pow(2).mean().sqrt()) / ETA
        for name in w:
            moved, _ = case.forward({key: value - steps[key] if key == name else value for key, value in w.items()}, x)
            out[f"own:{name}"] = float((moved - logits).pow(2).mean().sqrt()) / ETA
    return out


def engine_slope(scale, lo: dict, hi: dict, axis: str) -> float | None:
    """The engine's exponent along ``axis`` between two builds (an envelope's local slope)."""
    if scale is None:
        return None
    return math.log(scale.value(hi) / scale.value(lo)) / math.log(hi[axis] / lo[axis])


def run(case: Case, optimizer, seeds: int, block: int) -> dict:
    """{quantity: (MC slope, SE, engine exponent or None, engine expression, MC means)} along the case's axis."""
    per_ratio, built = [], []
    for ratio in case.ratios:
        model, derivation, rules, shape_ratios = case.build(optimizer, ratio)
        built.append(shape_ratios)
        numbers = engine_numbers(model, optimizer)
        shapes = case.shapes(model)
        x = case.draw(model)
        plain = {name: value.reshape(shapes[name]) for name, value in effective_weights(model).items()}
        with torch.no_grad():
            shipped = model(None, inputs={"x": x})[0][0]
            gap = float((shipped - case.forward(plain, x)[0].reshape(shipped.shape)).abs().max())
        assert gap < 1e-9, gap                         # the plain forward is the shipped model's
        runs = []
        for seed in hashed_seeds(seeds, 100 * block + int(ratio)):
            torch.manual_seed(seed)
            runs.append(measure(case, shapes, numbers, case.draw(model), sign=optimizer.name == "adam"))
        per_ratio.append({q: mean_se([r[q] for r in runs]) for q in runs[0]})
    lo, hi = built[0], built[-1]
    table = {}
    for quantity in per_ratio[0]:
        means = [p[quantity][0] for p in per_ratio]
        kind, name = quantity.split(":")
        if kind == "param_grad":
            scale = rules[name].eps if optimizer.name == "adam" else None
        elif kind == "own":
            scale = None
        else:
            scale = getattr(derivation, kind).get(name)
        engine = engine_slope(scale, lo, hi, case.axis)
        if min(means) <= 0:
            table[quantity] = (float("nan"), float("nan"), engine, str(scale), means)
            continue
        b, se = slope([r[case.axis] for r in built], means, [p[quantity][1] for p in per_ratio])
        table[quantity] = (b, se, engine, str(scale), means)
    return table


def show(title: str, table: dict) -> None:
    print(f"## {title}")
    print(f"{'quantity':24} {'MC slope':>16} {'engine':>8}  engine expression   [MC means per size]")
    for quantity, (b, se, engine, expression, means) in table.items():
        engine_text = "-" if engine is None else f"{engine:+.3f}"
        flag = "" if engine is None or not np.isfinite(b) or abs(b - engine) < max(0.15, 4 * se) else "  <-- differs"
        print(f"{quantity:24} {b:+8.3f} ± {se:5.3f} {engine_text:>8}  {expression}{flag}   "
              f"[{', '.join(f'{m:.3g}' for m in means)}]", flush=True)
