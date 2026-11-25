"""A matrix parameter's column norm ball (torch's embedding ``max_norm``): when a fixed radius binds along a scaling
axis."""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import Check, NotDerived, Stated, Unverifiable
from .exponents import mono_max

if TYPE_CHECKING:
    from .graph import Graph, Op
    from .rules import ParamScales


NORM_BALL_INACTIVE = Check("norm_ball_inactive")    # the ball clips nothing at init on the base build


@dataclass(frozen=True)
class NormBall:
    """Each column of a matrix parameter is kept in ``||column||_p <= radius`` of the effective weight, rescaled when a
    lookup reads it (a forward-time in-place renormalisation, not an optimizer projection)."""
    radius: float
    p: float = 2.0

    def __post_init__(self):
        if not (0 < self.radius < math.inf and self.p >= 1):
            raise ValueError(f"a norm ball needs a positive finite radius and a norm type p >= 1, got {self}")

    @property
    def exponent(self) -> Fraction:
        """The growth of a column's norm with its length n at Theta(1) entries: n^(1/p), p read as the decimal given."""
        return Fraction(0) if self.p == float("inf") else 1 / Fraction(repr(self.p))

    def column_rms(self, length: int) -> float:
        """The largest RMS a column of ``length`` entries has in the ball: ||x||_2 <= length^max(0, 1/2 - 1/p) ||x||_p
        (Hoelder; attained by a constant column for p >= 2, by a basis vector for p <= 2), so
        RMS <= radius length^-min(1/2, 1/p), with 1/inf = 0."""
        return self.radius * length ** -min(0.5, 1 / self.p)


def is_column_lookup(op: Op) -> bool:
    """Whether ``op`` is a lookup of a matrix's columns: an untransposed linear with one fan-in dim on a one-hot or
    position-index input, the only use that executes the parameter's ball."""
    from .param_geometry import is_lookup_input
    return (op.kind == "linear" and not op.param.group_dims and len(op.param.in_dims) == 1
            and not op.attrs.get("transpose") and is_lookup_input(op.inputs[0]))


def applies_ball(op: Op) -> bool:
    """Whether ``op`` is a column lookup of a table with a norm ball: the use that renormalises the columns it reads."""
    return op.param.ball is not None and is_column_lookup(op)


def renorm(op: Op, xs: list, stored, multiplier: float) -> None:
    """Before the column lookup ``op`` runs: its ball renormalises the columns it reads (of ``multiplier * stored``), in
    place on ``stored``; the parameter's other uses read the clipped table. A parameter map (a stored layout, e.g.
    ``nn.Embedding``'s transposed table) names the stored axis that indexes the columns."""
    from . import torch_ops
    columns = xs[0].reshape(-1, xs[0].shape[-1]).ne(0).any(0)
    parameter_map = op.attrs.get("parameter_map")
    axis = -1 if parameter_map is None else parameter_map.axes[-1]
    torch_ops.renorm_columns_(stored, columns, multiplier, op.param.ball.radius, op.param.ball.p, axis)


def ball_effects(graph: Graph, scales: dict[str, ParamScales]) -> tuple[list[NotDerived], list[Stated]]:
    """(issues, stated) for the graph's norm balls. ``scales`` are those of the effective weight, which is what the ball
    constrains (a lookup's output factor acts after the renormalisation). The column norm's exponent against the fixed
    radius, per scaling axis of the graph: positive along some axis binds there (not derived); strictly negative along
    every axis is inactive (stated); otherwise Theta(1) along some axis, so the ball clips by at most an O(1) factor
    (exponents unchanged, stated). At p = inf, Theta(1) entries over a growing length (Gaussian init, SGD or Muon
    updates) can have a sup norm growing like sqrt(log n), so that case is not derived."""
    issues, stated = [], []
    axes = sorted(graph.scaling_axes)
    untransferred = "and constants tuned at sizes where it clips do not transfer to sizes where it does not"
    for name, param in graph.params.items():
        ball, scale = param.ball, scales[name]
        if ball is None:
            continue
        entries = [v for v in (scale.sigma, scale.mu, scale.grown) if v is not None]
        if not entries:
            stated.append(Stated("norm ball on a zero table", f"{name}: the table is identically zero (no "
                                 f"init or update part: an engine reading), so the radius {ball.radius:g} clips "
                                 "nothing", unverifiable=Unverifiable.IDEALISED))
            continue
        norm = mono_max(entries) + param.fan_out * ball.exponent
        binding = [a for a in axes if norm.get(a) > 0]
        log_growth = [a for a in axes if ball.p == float("inf") and param.fan_out.get(a) > 0 and norm.get(a) == 0]
        where = (f"{name}'s columns have {ball.p:g}-norm scale {norm} against the fixed radius {ball.radius:g} "
                 "of their norm ball")
        if binding:
            issues.append(NotDerived(f"coefficients not derived: {where}, which binds along {', '.join(binding)}; the "
                                     "rules read the table as unclipped", (name,)))
        elif log_growth:
            issues.append(NotDerived(f"coefficients not derived: {where}; Theta(1) entries (Gaussian init, SGD or Muon "
                                     "updates) can have a sup norm growing like sqrt(log n) along "
                                     f"{', '.join(log_growth)}, so whether the ball binds is not derived", (name,)))
        elif axes and all(norm.get(a) < 0 for a in axes):
            stated.append(Stated(
                "norm ball inactive", f"{name}: at init on the base build, every column of the effective table has "
                f"{ball.p:g}-norm at most the radius {ball.radius:g}: the ball clips nothing there",
                check=NORM_BALL_INACTIVE, remainder=Stated(
                    "norm ball inactive beyond init", f"{name}: the columns' {ball.p:g}-norm shrinks along every one "
                    f"of the graph's scaling axes, so the radius {ball.radius:g} clips nothing at large sizes; "
                    "whether it clips at the base sizes once trained (the radius against the tuned base constants) "
                    f"is not determined, {untransferred}", unverifiable=Unverifiable.LIMIT)))
        else:
            shrinking = any(norm.get(a) < 0 for a in axes)
            stated.append(Stated("norm ball clips at most O(1)", f"{name}: the columns' {ball.p:g}-norm is Theta(1) "
                                 f"along some of the graph's scaling axes against the radius {ball.radius:g}, so the "
                                 "ball clips by at most an O(1) factor and the exponents are unchanged; whether it "
                                 "clips (the radius against the tuned base constants) is not determined"
                                 + (f", {untransferred}" if shrinking else ""), unverifiable=Unverifiable.LIMIT))
    return issues, stated


def manifold_issues(graph: Graph, optimizer, geometry: Mapping) -> list[NotDerived]:
    """A ball-bearing parameter on an optimizer's weight manifold: the ball's renormalisation is not composed with the
    manifold's step."""
    return [NotDerived(f"coefficients not derived: {name} has both a norm ball and a weight manifold; the ball's "
                       "forward-time renormalisation is not composed with the manifold's step", (name,))
            for name, param in graph.params.items()
            if param.ball is not None and optimizer.manifold_for(param, geometry[name]) is not None]
