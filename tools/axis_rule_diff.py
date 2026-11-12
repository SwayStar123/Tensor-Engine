"""The engine's rule along one scaling axis against SP and width-only muP, flagging every contradicted group.

    python tools/axis_rule_diff.py tensor_engine.primitives.route:moe_block --axis granularity --values 1 2 4 --mup-axes width

SP scales nothing: every exponent is 0 along every axis. Width-only muP keeps the engine's exponents along ``mup_axes``
and none along any other axis (for the Adam rules this is TP5 Table 3's hidden / output / input classes, which is what
a shape-classified muP arm prescribes). A coefficient is the rule's ratio to its value at the first axis value:
(value / values[0]) ** exponent, the exponent along the axis alone (an Envelope's read there); the O(1) base constants stay open. For another model call `diff` on its rules.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fractions import Fraction
from importlib import import_module
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # this checkout, not the editable install

from tensor_engine import ADAM, MultiplierFree, Rule, Undetermined, derive_for, parameterize

COEFFICIENTS = ("init_std", "multiplier", "lr")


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


def diff(rules: dict[str, Rule], axes: tuple[str, ...], values: tuple[float, ...],
         mup_axes: tuple[str, ...]) -> list[Row]:
    """One row per stepped parameter, coefficient and axis (zero-init and frozen coefficients have none)."""
    rows = []
    for name, rule in rules.items():
        for coefficient in COEFFICIENTS:
            value = getattr(rule, coefficient)
            if value is None:
                continue
            for axis in axes:
                exponent = value if isinstance(value, Undetermined) else value.get(axis)
                ratios = None if isinstance(exponent, Undetermined) else tuple((v / values[0]) ** float(exponent)
                                                                                for v in values)
                mup = Fraction(0) if axis not in mup_axes or ratios is None else exponent
                rows.append(Row(name, coefficient, axis, exponent, mup, ratios))
    return rows


def format_diff(rows: list[Row], values: tuple[float, ...]) -> str:
    """The rows as a table; ``contradicts`` names the baselines the engine's exponent differs from."""
    header = ("param", "coef", "axis", "exponent", *(f"x{v:g}" for v in values), "SP", "muP", "contradicts")
    body = [(r.param, r.coefficient, r.axis, str(r.engine),
             *(["?"] * len(values) if r.ratios is None else [f"{x:.4g}" for x in r.ratios]), "0", str(r.mup),
             "undetermined" if r.ratios is None else ", ".join(
                 n for n, c in (("SP", r.contradicts_sp), ("muP", r.contradicts_mup)) if c) or "-") for r in rows]
    widths = [max(len(row[i]) for row in [header, *body]) for i in range(len(header))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in [header, *body])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("graph", help="module:callable returning the Graph to derive (Adam, MultiplierFree)")
    parser.add_argument("--axis", nargs="+", required=True, help="axes the engine's rules are read along")
    parser.add_argument("--values", nargs="+", type=float, required=True, help="axis values, the first the reference")
    parser.add_argument("--mup-axes", nargs="*", default=[], help="axes width-only muP scales along")
    args = parser.parse_args()
    module, attribute = args.graph.split(":")
    derivation = derive_for(getattr(import_module(module), attribute)(), ADAM)
    rules = parameterize(derivation, ADAM, MultiplierFree())
    print(format_diff(diff(rules, tuple(args.axis), tuple(args.values), tuple(args.mup_axes)), tuple(args.values)))


if __name__ == "__main__":
    main()
