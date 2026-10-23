"""A matrix parameter's column norm ball (torch's embedding ``max_norm``): when a fixed radius binds along a scaling axis."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import Stated
from .exponents import mono_max

if TYPE_CHECKING:
    from .graph import Graph
    from .rules import ParamScales


@dataclass(frozen=True)
class NormBall:
    """Each column of a matrix parameter is kept in ``||column||_p <= radius`` of the effective weight, rescaled when a
    lookup reads it (a forward-time in-place renormalisation, not an optimizer projection)."""
    radius: float
    p: float = 2.0

    def __post_init__(self):
        if not (self.radius > 0 and self.p >= 1):
            raise ValueError(f"a norm ball needs a positive radius and a norm type p >= 1, got {self}")

    @property
    def exponent(self) -> Fraction:
        """The growth of a column's norm with its length n at Theta(1) entries: n^(1/p) (n^0 up to log factors at inf)."""
        return Fraction(0) if self.p == float("inf") else 1 / Fraction(self.p)


def ball_effects(graph: Graph, scales: dict[str, ParamScales]) -> tuple[list[str], list[Stated]]:
    """(issues, stated) for the graph's norm balls. A column norm growing along an axis, against the fixed radius, binds
    there; at p = inf Theta(1) entries over a growing length have a sup norm growing like sqrt(log n), so the effect is
    not derived; a norm shrinking along every axis leaves the ball inactive (needs the radius to exceed a base constant)."""
    issues, stated = [], []
    for name, param in graph.params.items():
        ball = param.ball
        entries = [v for v in (scales[name].sigma, scales[name].mu, scales[name].grown) if v is not None]
        if ball is None or not entries:
            continue
        norm = mono_max(entries) + param.fan_out * ball.exponent
        binding = sorted(a for a in norm.axes if norm.get(a) > 0)
        log_growth = sorted(a for a in param.fan_out.axes if ball.p == float("inf") and norm.get(a) == 0)
        where = f"{name}'s columns have {ball.p:g}-norm scale {norm} against the fixed radius {ball.radius:g} of their norm ball"
        if binding:
            issues.append(f"coefficients not derived: {where}, which binds along {', '.join(binding)}; the rules read "
                          "the table as unclipped")
        elif log_growth:
            issues.append(f"coefficients not derived: {where} with sup norm growing like sqrt(log n) along "
                          f"{', '.join(log_growth)}; whether the ball binds is not derived")
        else:
            stated.append(Stated("norm ball inactive", f"{name}: the columns' {ball.p:g}-norm (up to logarithmic "
                                 f"factors) stays below the radius {ball.radius:g}, which needs the radius to exceed a "
                                 "base constant the engine does not determine"))
    return issues, stated
