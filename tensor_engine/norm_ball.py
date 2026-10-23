"""A matrix parameter's column norm ball (torch's embedding ``max_norm``): when a fixed radius binds along a scaling axis."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import Stated
from .exponents import mono_max

if TYPE_CHECKING:
    from .graph import Graph, Op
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
        """The growth of a column's norm with its length n at Theta(1) entries: n^(1/p), p read as the decimal given."""
        return Fraction(0) if self.p == float("inf") else 1 / Fraction(repr(self.p))


def is_column_lookup(op: Op) -> bool:
    """Whether ``op`` is a lookup of a matrix's columns: an untransposed linear with one fan-in dim on a one-hot or
    position-index input, the only use that executes the parameter's ball."""
    from .param_geometry import is_lookup_input
    return (op.kind == "linear" and not op.param.group_dims and len(op.param.in_dims) == 1
            and not op.attrs.get("transpose") and is_lookup_input(op.inputs[0]))


def ball_effects(graph: Graph, scales: dict[str, ParamScales]) -> tuple[list[str], list[Stated]]:
    """(issues, stated) for the graph's norm balls, by the exponent of a column's norm scale against the fixed radius:
    positive binds along that axis (not derived); zero is Theta(1), so the ball clips by at most an O(1) factor
    (exponents unchanged, stated); negative is inactive for large sizes (stated). At p = inf, Theta(1) Gaussian-init
    entries over a growing length have a sup norm growing like sqrt(log n), so zero is not derived there."""
    issues, stated = [], []
    for name, param in graph.params.items():
        ball = param.ball
        entries = [v for v in (scales[name].sigma, scales[name].mu, scales[name].grown) if v is not None]
        if ball is None or not entries:
            continue
        norm = mono_max(entries) + param.fan_out * ball.exponent
        binding = sorted(a for a in norm.axes if norm.get(a) > 0)
        log_growth = sorted(a for a in param.fan_out.axes if ball.p == float("inf") and norm.get(a) == 0)
        where = (f"{name}'s columns have {ball.p:g}-norm scale {norm} against the fixed radius {ball.radius:g} of their "
                 "norm ball")
        if binding:
            issues.append(f"coefficients not derived: {where}, which binds along {', '.join(binding)}; the rules read "
                          "the table as unclipped")
        elif log_growth:
            issues.append(f"coefficients not derived: {where} with sup norm growing like sqrt(log n) along "
                          f"{', '.join(log_growth)} (Gaussian init); whether the ball binds is not derived")
        elif any(norm.get(a) < 0 for a in norm.axes):
            stated.append(Stated("norm ball inactive", f"{name}: the columns' {ball.p:g}-norm (up to logarithmic "
                                 f"factors) shrinks along every growing axis, so the radius {ball.radius:g} clips "
                                 "nothing at large sizes"))
        else:
            stated.append(Stated("norm ball clips at most O(1)", f"{name}: the columns' {ball.p:g}-norm is Theta(1) "
                                 f"against the radius {ball.radius:g}, so the ball clips by at most an O(1) factor "
                                 "and the exponents are unchanged; whether it clips (the radius against a base "
                                 "constant) is not determined"))
    return issues, stated
