"""Conditional feature-covariance moments of i.i.d. positions through Gaussian maps."""
from __future__ import annotations

from ..closed_forms import gram_moments
from ..graph import DENSE, Tensor
from ..measurable import independent_of_weight
from ..netsor import MatMul


def _linear_map(t: Tensor, sc) -> MatMul | None:
    """A linear producer summing all of its input dims, including a zero-initialised map."""
    from . import of
    from .linear import Linear
    op = t.producer
    if op is None or op.kind != Linear.kind:
        return None
    m = of(op).netsor(op, sc.ctx)
    return m if isinstance(m, MatMul) and m.fan_in_dims == op.inputs[0].dims else None


def _gaussian_map(t: Tensor, sc) -> MatMul | None:
    """A nonzero Gaussian map whose weight is drawn independently of its input."""
    m = _linear_map(t, sc)
    return m if m is not None and m.std != 0 and independent_of_weight(sc.facts, t.producer) else None


def gaussian_widths(t: Tensor, sc, refuse=None) -> tuple[int, ...] | None:
    """Widths of the i.i.d. Gaussian source and each fresh Gaussian map along ``t``'s chain (None or ``refuse``: not
    such a chain)."""
    from ..step_constants import GAUSSIAN_ROWS

    if t.producer is None:
        if t.origin in ("fixed_map", "capped_map"):
            reason = f"{t.name} is a {t.origin} pseudo-input (its features are not engine-drawn i.i.d. Gaussians)"
        elif t.origin == "data" and t.encoding == DENSE and t in sc.graph_inputs:
            x = sc.graph_inputs[t]
            if x.row != GAUSSIAN_ROWS or x.uses is not None or x.rho != 0 or x.rho_across not in (None, 0):
                reason = f"{t.name} lacks the independent Gaussian position statistics required by the Gram law"
            elif t.name in sc.overridden_inputs:
                reason = f"{t.name} is supplied by input_stats (jointly independent Gaussian positions are not derived)"
            else:
                return (sc.ctx.numel(t.dims),)
        else:
            reason = f"{t.name} is not a default dense input of i.i.d. Gaussian entries"
    elif (m := _gaussian_map(t, sc)) is not None:
        inner = gaussian_widths(t.producer.inputs[0], sc, refuse)
        return None if inner is None else (*inner, sc.ctx.numel(m.out_dims))
    else:
        reason = f"{t.name} is not a Gaussian map (its covariance's moments are not derived)"
    if refuse is not None:
        refuse(reason)
    return None


def covariance_moments(widths: tuple[int, ...]) -> tuple[float, float]:
    """(E[(tr Sigma)^2], E tr Sigma^2) / (E tr Sigma)^2 for the per-position covariance Sigma given the maps: isotropic
    Gaussian entries give (1, 1/n), a fresh Gaussian map of d outputs (a + 2 b/d, a/d + (1 + 1/d) b) (Wishart)."""
    a, b = 1.0, 1.0 / widths[0]
    for d in widths[1:]:
        a, b = gram_moments(a, b, d)
    return a, b


def shared_map_input(left: Tensor, right: Tensor, sc, *, linear_right: bool = False) -> Tensor | None:
    """The common input to distinct Gaussian maps, or to a Gaussian and a linear map (possibly zero)."""
    a = _gaussian_map(left, sc)
    b = _linear_map(right, sc) if linear_right else _gaussian_map(right, sc)
    if (a is None or b is None or a.matrix == b.matrix or left.producer.inputs[0] is not right.producer.inputs[0]):
        return None
    return left.producer.inputs[0]


def nearest_map_inputs(t: Tensor) -> set[Tensor]:
    """Inputs to the first linear maps on the operand's branches, regardless of their init law."""
    from .linear import Linear

    found, seen, pending = set(), set(), [t]
    while pending:
        t = pending.pop()
        if t in seen or t.producer is None:
            continue
        seen.add(t)
        if t.producer.kind == Linear.kind:
            found.add(t.producer.inputs[0])
        else:
            pending.extend(t.producer.inputs)
    return found
