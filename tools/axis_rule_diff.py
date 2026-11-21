"""The engine's rule along one scaling axis against SP and width-only muP, flagging every contradicted group.

    python tools/axis_rule_diff.py tensor_engine.primitives.route:moe_block --axis granularity width --values 1 2 4

SP scales nothing: every exponent is 0 along every axis. muP is the release experiment's executed muP arm
(`experiments/release/arms.py`: `ordinary_init_std`, `ordinary_lr_scale`, TP5 Table 3 Adam), applied to the graph's
fans: a parameter's width class is whether its fan_in / fan_out grow with "width" (hidden both, output fan_in only,
input fan_out only, vector none of a matrix). The arm scales init and lr along width only and holds eps, weight decay,
the betas and every multiplier (`arms._ordinary_groups`). An exponent is read along one axis at a time (an Envelope
on that single-axis ray), not along a joint ray; "?" where undetermined. The engine rules are `parameterize`'s under
the release protocol's Engine arm (`TrainingScale.noise_dominated`, gamma_D = -1/2). A coefficient is the rule's ratio
to its value at the first axis value: (value / values[0]) ** exponent; the O(1) base constants stay open. An axis the
graph does not carry is an error.
"""
from __future__ import annotations

import argparse
from types import SimpleNamespace
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # this checkout, not the editable install

from experiments.release import arms
from tensor_engine import (ADAM, Derivation, DerivationError, ExposureUndetermined, MultiplierFree, Rule,
                           Undetermined, derive_for, parameterize)
from tensor_engine.graph import Graph
from tensor_engine.sde import resolve_eps

COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")
WIDTH = "width"    # the one axis the muP arm scales along (`arms.ordinary_scales`' "width")


@dataclass(frozen=True)
class Row:
    param: str
    coefficient: str
    axis: str
    engine: Fraction | Undetermined
    mup: Fraction
    ratios: tuple[float, ...] | None    # engine coefficient at each value over the first; None: undetermined

    @property
    def contradicts_sp(self) -> bool:
        return self.engine != 0

    @property
    def contradicts_mup(self) -> bool:
        return self.engine != self.mup


def carried_axes(derivation: Derivation, rules: dict[str, Rule]) -> set[str]:
    """The axes the graph's dims, sequence, positions and uses grow with, and those the rules' exponents mention."""
    graph = derivation.graph
    axes = set().union(*(d.size.axes for d in graph.dims.values()), graph.seq.axes, graph.positions.axes,
                       graph.uses.axes)
    for rule in rules.values():
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            axes.update(getattr(value, "axes", ()))
            if isinstance(value, ExposureUndetermined):
                axes.update(value.known.axes)
    return axes


def width_classes(graph: Graph) -> dict[str, str]:
    """Each parameter's muP width class by its fans along `WIDTH` (`arms._width_scaled_shapes`' by shape ratios)."""
    classes = {}
    for name, param in graph.params.items():
        grows = tuple(fan.get(WIDTH) for fan in (param.fan_in, param.fan_out))
        if param.is_matrix and not set(grows) <= {0, 1}:
            raise ValueError(f"{name}: fans grow as width^{grows}, muP's classes cover exponents 0 and 1 only")
        classes[name] = {(1, 1): "hidden", (1, 0): "output", (0, 1): "input", (0, 0): "fixed"}[grows] \
            if param.is_matrix else "vector"
    return classes


def mup_exponents(graph: Graph, axis: str) -> dict[str, dict[str, Fraction]]:
    """Per parameter, the muP arm's exponent of init std and lr along ``axis``: the log2 change of
    `arms.ordinary_init_std` / `arms.ordinary_lr_scale` as the axis doubles (the arm scales width only)."""
    shapes = width_classes(graph)
    base = SimpleNamespace(width=1, mup_base_width=1, sp_init_std=1.0)
    doubled = SimpleNamespace(**{**vars(base), "width": 2}) if axis == WIDTH else base
    exponents = {}
    for name, param in graph.params.items():
        stored = SimpleNamespace(ndim=2 if param.is_matrix else 1)
        std = [arms.ordinary_init_std(cfg, shapes, name, stored) or cfg.sp_init_std for cfg in (base, doubled)]
        lr = [arms.ordinary_lr_scale(cfg, shapes, name) for cfg in (base, doubled)]
        exponents[name] = {"init_std": arms._doubling_exponent(std[1] / std[0], f"{name} init std"),
                           "lr": arms._doubling_exponent(lr[1] / lr[0], f"{name} lr")}
    return exponents


def diff(derivation: Derivation, rules: dict[str, Rule], axes: tuple[str, ...], values: tuple[float, ...]) -> list[Row]:
    """One row per stepped parameter, coefficient and axis (zero-init and frozen coefficients have none)."""
    unknown = set(axes) - carried_axes(derivation, rules)
    if unknown:
        raise ValueError(f"axes {sorted(unknown)} are not carried by the graph")
    mups = {axis: mup_exponents(derivation.graph, axis) for axis in axes}
    rows = []
    for name, rule in rules.items():
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                continue
            for axis in axes:
                if coefficient == "eps":
                    ray = {**dict.fromkeys(rule.exposure.scale.axes, 1.0), axis: float("inf")}
                    try:
                        exponent = resolve_eps(value, ray, 1.0, render=lambda known, _: known.get(axis))
                    except DerivationError:
                        exponent = value
                else:
                    exponent = value if isinstance(value, Undetermined) else value.get(axis)
                ratios = None if isinstance(exponent, Undetermined) else tuple(
                    (v / values[0]) ** float(exponent) for v in values)
                mup = mups[axis][name].get(coefficient, Fraction(0))
                rows.append(Row(name, coefficient, axis, exponent, mup, ratios))
    return rows


def format_diff(rows: list[Row], values: tuple[float, ...]) -> str:
    """The rows as a table; ``contradicts`` names the baselines the engine's exponent differs from."""
    header = ("param", "coef", "axis", "exponent", *(f"x{v:g}" for v in values), "SP", "muP", "contradicts")
    body = [(r.param, r.coefficient, r.axis, str(r.engine),
             *(["?"] * len(values) if r.ratios is None else [f"{x:.4g}" for x in r.ratios]), "0",
             "?" if r.ratios is None else str(r.mup),
             "undetermined" if r.ratios is None else ", ".join(
                 n for n, c in (("SP", r.contradicts_sp), ("muP", r.contradicts_mup)) if c) or "-") for r in rows]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in [header, *body])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graph", help="module:callable returning the Graph to derive (Adam, MultiplierFree, the Engine arm's training scale)")
    parser.add_argument("--axis", nargs="+", required=True, help="axes the engine's rules are read along")
    parser.add_argument("--values", nargs="+", type=float, required=True, help="axis values, the first the reference")
    args = parser.parse_args()
    module, attribute = args.graph.split(":")
    derivation = derive_for(getattr(import_module(module), attribute)(), ADAM)
    rules = parameterize(derivation, ADAM, MultiplierFree(), training=arms.engine_training(derivation))
    values = tuple(args.values)
    print(format_diff(diff(derivation, rules, tuple(args.axis), values), values))


if __name__ == "__main__":
    main()
