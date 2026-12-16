"""`readout_into_stack` under SGD on the joint ray depth = outer (inner fixed): the two-axis rules against the ray's.

The graph is restricted to the ray (`Graph.along`). Arm two_axis replaces every rendered coefficient and op multiplier
by the two-axis rule's exponent on the ray (the shipped two-axis rules); arm ray executes the ray graph's own
derivation. Equal up to SGD's rescaling (multiplier c, lr c^-2; mid.down starts at zero), the arms run one network
(``same_network``: the largest relative difference of mid.res's change and gradient); the raw ratio below depends on
the gauge, so each arm is read against its own derivation.

Measured per ratio (outer = 32 r, L = 2 r, inner 32) and seed: |delta mid.down| / |forward mid|, the writes' step-1
change over the stream they are added to, and the slopes of its factors, over all ratios and per successive pair. Each
row is a step-1 quantity, so it is read against the derivation's step-1 reading (forward and gradient rows at init,
`gradient_reading`; change rows at the first step's updates, `first_step_reading`); the steady (training-scale) reading
is shown beside it with the onset recurrence's stream gradient per step (`onset.orders`), which never reaches it here.
``finite_size``: the slope a gradient or change row gains from the activations whose input vanishes and which lie on
every path its gradient takes to the loss (a step-1 SGD change is linear in the gradients of the parameters upstream),
each derivative's RMS at that input's predicted init RMS (`GraphModel.predicted_rms`, `constants.act_derivative_rms`)
over its value at 0, the asymptote the readings take. ``residual``: the measured slope minus the step-1 reading and
finite_size; ``band``: the null rows' largest miss plus 2 SE. delta mid.res sums two branches, the start's change
(t^-1/2) and the blocks' summed writes (t^-1, comparable at the base), so its slope is pre-asymptotic over this range
(findings_log 2026-12-16).

    python -m experiments.readout_stack_joint_ray --seeds 96 --out results/readout_stack_joint_ray.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # this checkout, not the editable install

from tensor_engine import SGD, Mono, derive_for, parameterize, validate  # noqa: E402
from tensor_engine.constants import act_derivative_rms  # noqa: E402
from tensor_engine.model_zoo.models import readout_into_stack  # noqa: E402
from tensor_engine.onset import orders  # noqa: E402
from tensor_engine.solve import upstream_ops  # noqa: E402
from tensor_engine.torch_model import AxisRatios, GraphModel, Shape  # noqa: E402

RATES = {"depth": Fraction(1), "outer": Fraction(1)}
FIELDS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
RATIOS = (1, 2, 4, 8, 16, 32, 64)
BASE = {"a": 32, "b": 32, "f": 32, "in": 32, "out": 32}
DEPTH = {"mid": 2}
NULLS = (("forward", "mid"), ("forward", "gelu(mid.up)"))       # exact at init: they calibrate the band
FACTORS = (("grad", "mid.res"), ("grad", "mid.down"), ("delta", "mid.down"), ("delta", "mid.res"))
SHARED = (("grad", "mid.res"), ("delta", "mid.res"))       # gauge invariant: one network, one value


def _slopes(values: np.ndarray, ratios=RATIOS) -> tuple[float, float]:
    """Mean and standard error over seeds of the log-log slope of ``values`` (ratio x seed) over ``ratios``."""
    rows = [RATIOS.index(r) for r in ratios]
    s = [float(np.polyfit(np.log(ratios), np.log(values[rows, k]), 1)[0]) for k in range(values.shape[1])]
    return float(np.mean(s)), float(np.std(s, ddof=1) / np.sqrt(len(s)))


def _pairs(series) -> dict:
    """``series`` (by ratio) between each two successive ratios: a crossover near the base shows as a drift."""
    return {f"{a}-{b}": series(a, b) for a, b in zip(RATIOS, RATIOS[1:])}


def _step_one(d, quantity: str, name: str, rates) -> float:
    """The step-1 reading of a row: forward and gradient at init, a change at the first step's updates."""
    if quantity == "delta":
        reading = validate.first_step_reading(d, SGD)[1]
    else:
        reading = validate.gradient_reading(d, "init", True)[0]
    return float(getattr(reading, quantity)[name].at(rates))


def _activation_factors(d) -> dict[str, list[float]]:
    """By activation whose input vanishes along t at init, its derivative's RMS at that input's predicted init RMS per
    ratio over its value at 0 (the asymptote the readings take). A growing input (saturation) is not read: it raises.
    The init prediction runs every ratio's build (minutes at the largest)."""
    rules = parameterize(d, SGD)
    init = validate.gradient_reading(d, "init", True)[0].forward
    rms = [GraphModel(d.graph, d, rules, Shape(BASE, AxisRatios(t=r), DEPTH)).predicted_rms(1, batch=1)
           for r in RATIOS]
    acts = [op for op in d.graph.ops if op.kind == "act"]
    if growing := [op.output.name for op in acts if init[op.inputs[0].name].at({"t": 1}) > 0]:
        raise ValueError(f"activation inputs growing along t, their saturation not read: {growing}")
    return {op.output.name: [act_derivative_rms(op.attrs["fn"], p[op.inputs[0].name][0])
                             / act_derivative_rms(op.attrs["fn"], 0.0) for p in rms]
            for op in acts if init[op.inputs[0].name].at({"t": 1}) < 0}


def _cut_by(graph, start, act: str) -> bool | None:
    """Whether every path from ``start`` to the loss passes ``act``'s output (None: no path reaches the loss)."""
    def reaches(skip):
        found = {start}
        for op in graph.ops:
            if op.output.name != skip and found.intersection(op.inputs):
                found.add(op.output)
        return bool(found.intersection(graph.loss_inputs))
    return None if not reaches(None) else not reaches(act)


def _finite_size(d, factors: dict[str, list[float]], quantity: str, name: str) -> dict:
    """A row's slope from the activations its gradient passes, over all ratios and per pair: a gradient row's from
    those on every path from its tensor to the loss; a step-1 SGD change, linear in the gradients of the parameters
    upstream, from those on every path from each of their outputs; a forward row has none. An activation on some
    paths only raises (its share is not read)."""
    t = d.graph.tensors[name]
    if quantity == "delta":
        above = {i for o in upstream_ops([t]) for i in o.inputs} | {t}
        starts = [op.output for op in d.graph.ops if op.param is not None and op.param.trainable and op.output in above]
    else:
        starts = [t] if quantity == "grad" else []
    f = np.ones(len(RATIOS))
    for act, values in factors.items():
        cut = {_cut_by(d.graph, s, act) for s in starts} - {None}
        if cut == {True, False}:
            raise ValueError(f"{quantity} {name}: {act} lies on some of its gradients' paths only")
        if cut == {True}:
            f = f * np.array(values)
    return dict(overall=float(np.polyfit(np.log(RATIOS), np.log(f), 1)[0]),
                local=_pairs(lambda a, b: math.log(f[RATIOS.index(b)] / f[RATIOS.index(a)]) / math.log(b / a)))


def run(seeds: int) -> dict:
    graph = readout_into_stack()
    two_axis = derive_for(graph, SGD)
    rules = parameterize(two_axis, SGD)
    ray = graph.along(RATES, axis="t")
    own = derive_for(ray, SGD, init_independent_of=("depth",))
    factors = {name: Mono.of(t=m.at(RATES)) for name, m in two_axis.factors.items()}
    activation = _activation_factors(own)

    def on_ray(rendered):
        for key in rendered:
            src = rules[str(key)]
            rendered[key] = replace(rendered[key], **{f: Mono.of(t=getattr(src, f).at(RATES)) for f in FIELDS
                                                      if getattr(src, f) is not None})
        return rendered

    def row(values, step_one, finite):
        measured = _slopes(values)
        return dict(step_one=step_one, finite_size=finite, measured=measured,
                    residual=measured[0] - step_one - finite["overall"],
                    local=_pairs(lambda a, b: _slopes(values, (a, b))))

    def measured(d, at, **rules_of):
        """Rows measured against ``d``'s readings at ``at`` (its axes on the ray)."""
        _, _, data, _ = validate.measure(ray, SGD, "t", RATIOS, BASE, DEPTH, batch=1, seq=1, seeds=seeds,
                                         **rules_of)
        series = {k: np.array([data[r][k] for r in RATIOS], dtype=float) for k in (*NULLS, *FACTORS)}
        rows = {f"{q} {n}": dict(row(series[(q, n)], _step_one(d, q, n, at),
                                     _finite_size(own, activation, q, n)),
                                 steady=float(d.exponent_at(q, n, at))) for q, n in (*NULLS, *FACTORS)}
        null = max(abs(rows[f"{q} {n}"]["residual"]) for q, n in NULLS)
        for found in rows.values():
            found["band"] = null + 2 * found["measured"][1]
        ratio = row(series[("delta", "mid.down")] / series[("forward", "mid")],
                    _step_one(d, "delta", "mid.down", at) - _step_one(d, "forward", "mid", at),
                    _finite_size(own, activation, "delta", "mid.down"))
        return series, dict(rows=rows, ratio=dict(ratio, band=null + 2 * ratio["measured"][1]))

    run_orders = orders(own, SGD)
    shared, two = measured(two_axis, RATES, edit_rules=on_ray, derivation=replace(own, factors=factors))
    alone, one = measured(own, {"t": Fraction(1)}, derivation=own)
    ray_rules = parameterize(own, SGD)
    return dict(
        lr={n: f"two-axis {rules[n].lr} -> t^({rules[n].lr.at(RATES)}); ray {ray_rules[n].lr}"
            for n in ("mid.up", "mid.down")},
        multiplier={"two-axis": {k: str(v) for k, v in factors.items()},
                    "ray graph's own": {k: str(v) for k, v in own.factors.items()}},
        stream_gradient_by_step={"steady": str(run_orders.steady["tensor_grad"]["mid"]),
                                 **{str(k + 1): str(step["mid"]) for k, step in enumerate(run_orders.tensor_grad)}},
        same_network={f"{q} {n}": float(np.max(np.abs(shared[(q, n)] / alone[(q, n)] - 1))) for q, n in SHARED},
        two_axis=two, ray=one)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=24)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.seeds), indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result)


if __name__ == "__main__":
    main()
