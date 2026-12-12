"""A loss boundary's cotangent law, its seed order, and reductions over features, positions and batch.
A field a coefficient reads but nobody declared raises, never a default."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

from .checks import Passed
from .exponents import ONE, Mono

LAWS = ("cross_entropy", "mse", "value")
ATTAINED_SEED_LAWS = ("cross_entropy", "value")      # derivative Theta(1) per entry at init (`seed_attained`)
REDUCTIONS = ("sum", "mean")


@dataclass(frozen=True)
class Objective:
    """``law``: "cross_entropy" (class targets; RMS under uniform independent targets), "mse" (squared error
    against real targets), "value" (the boundary's entries are the loss terms, derivative one), or a
    supplied cotangent law ``law(y, targets)`` -> the derivative per entry. ``features``, ``positions``, ``batch``:
    "sum" or "mean" over each. None: undeclared. A weighted or sparse reduction is not declarable."""
    law: str | Callable | None = None
    features: str | None = None
    positions: str | None = None
    batch: str | None = None

    def __post_init__(self):
        if self.law is not None and not callable(self.law) and self.law not in LAWS:
            raise ValueError(f"objective law {self.law!r} is not one of {LAWS} or a cotangent law")
        for axis in ("features", "positions", "batch"):
            if getattr(self, axis) not in (None, *REDUCTIONS):
                raise ValueError(f"objective {axis} reduction {getattr(self, axis)!r} is not 'sum' or 'mean'")


CROSS_ENTROPY = Objective("cross_entropy", "sum", "mean", "mean")     # torch's F.cross_entropy
MSE = Objective("mse", "mean", "mean", "mean")                        # torch's MSELoss()


def law(graph, t) -> str | Callable:
    """Loss input ``t``'s declared law; undeclared raises (never cross-entropy by default)."""
    found = graph.objectives[t].law
    if found is None:
        raise ValueError(f"{t.name}: its objective's law is undeclared: declare it, Graph.loss(t, Objective(law=...)) "
                         "or trace(objective=), e.g. CROSS_ENTROPY or MSE")
    return found


def ce_axis(t) -> int | None:
    """CE class axis in the physical layout, or None if the executor does not support it."""
    from .lipschitz import layout_of
    from .primitives.base import key_axis, laid_out_pairwise
    keys = key_axis(t)
    layout = layout_of(t)
    if layout is not None and t.dims and layout[-len(t.dims):] != t.dims:
        return None
    if keys is True and laid_out_pairwise(t):
        return 2 if layout is None or len(layout) == 3 + len(t.dims) else None
    if keys is False and len(t.dims) == 1:
        return -1 if layout is None or len(layout) in (2, 3) else None
    return None


def _ce_count(t) -> Mono | None:
    """The active class count. Pairwise backward sums run over visible pairs, not all physical keys."""
    from .errors import DerivationError
    from .graph import Dim
    from .primitives.base import key_axis, loss_key_count
    axis = ce_axis(t)
    if axis == -1:
        d = t.dims[0]
        extent, scale = d.extent, d.size
    elif axis == 2:
        extent, keys = loss_key_count(t)
        if isinstance(extent, Dim):
            extent = extent.extent
        if len(keys) != 1 and extent != 1:
            raise DerivationError(f"{t.name}: visible class count for pairwise cross-entropy is not derived")
        scale = keys[0] if keys else None
    elif key_axis(t) is True:
        raise DerivationError(f"{t.name}: physical key axis for pairwise cross-entropy is not derived")
    elif all(dim.extent == 1 for dim in t.dims):
        extent, scale = 1, None
    else:
        return None
    if extent == 1:
        raise DerivationError(f"{t.name}: one-class cross-entropy has an identically zero cotangent")
    return scale


def seed_premise(graph, t):
    """The premise of a growing boundary's per-entry RMS, if any."""
    from .assumptions import SPREAD_CE_TARGETS, UNIT_LOSS_GRADIENT
    kind = graph.objectives[t].law
    if kind != "cross_entropy":
        return UNIT_LOSS_GRADIENT if any(dim.size.powers for dim in t.dims) or not seed_attained(graph, t) else None
    count = _ce_count(t)
    if count is not None:
        return SPREAD_CE_TARGETS if count.powers else None
    return UNIT_LOSS_GRADIENT if any(dim.size.powers for dim in t.dims) else None


def seed_attained(graph, t) -> Passed:
    """Whether loss input ``t``'s derivative per entry is Theta(1) at init by its law: a traced value's one, and
    cross-entropy's p - onehot over more than one class, its keys where it reads keys (`loss_key_count`: a count not
    capped at one that does not grow, as `solve._auxiliary_loss_premises` reads it), else its dims; mse's vanishes as
    the output nears its target (P452 Ex Z), an undeclared or supplied law's is not known."""
    from .graph import Dim
    from .primitives.base import loss_key_count, pairwise_contractions     # cycle: primitives import objectives
    law = graph.objectives[t].law
    if law != "cross_entropy":
        return law in ATTAINED_SEED_LAWS
    count, keys = loss_key_count(t)
    if keys or count is not None or pairwise_contractions(t):
        return (count.extent if isinstance(count, Dim) else count) != 1 and bool(keys) and all(k.le(ONE) for k in keys)
    return not all(dim.base_size == 1 and not dim.size.powers for dim in t.dims)


class Seed(NamedTuple):
    """Orders per active coordinate: the backward reads RMS, stability also reads the largest entry."""
    rms: Mono
    peak: Mono


def seed_orders(graph, t) -> Seed:
    """Uniform independent labels: E||p-e_y||² ∈ [1-1/d, 2-2/d] but E|1-p_y| = 1-1/d."""
    count = _ce_count(t) if graph.objectives[t].law == "cross_entropy" else None
    scale = reduction(graph, t)
    return Seed(scale if count is None else scale - count / 2, scale)


def seed(graph, t) -> Mono:
    """Per-entry cotangent RMS relative to the base, including the declared reductions."""
    return seed_orders(graph, t).rms


def peak_ratios(graph):
    """Bound the peak/RMS ratio on parameter axes retaining a concentrated class index. A matrix contraction
    back to its input sums that index away; a tied parameter must meet the largest bound of its uses."""
    from .primitives import of
    from .primitives.base import backward_cuts, linked_slots
    from .provenance import broadcast_axes

    ratios = {}
    for t in graph.loss_inputs:
        rms, peak = seed_orders(graph, t)
        if rms == peak or ce_axis(t) != -1:
            continue
        pending, seen = [(t, 0)], set()
        while pending:
            x, axis = pending.pop()
            op = x.producer
            if op is None or (x, axis) in seen:
                continue
            seen.add((x, axis))
            linked = linked_slots(op, of(op).axis_links(op))
            slots = linked.get(("out", axis), ())
            cuts, detached = backward_cuts(op)
            indexed = op.param is not None and axis not in broadcast_axes(op, linked)
            if indexed and not detached:
                name = op.param.name
                ratios[name] = ratios.get(name, ONE).max(peak - rms)
            inputs = [s[1:] for s in slots if s[0] == "in"]
            if not inputs and not indexed:
                # A regroup can hide the class axis without mixing its entries. Retain the bound on unplaced axes.
                inputs = [(i, j) for i, t_in in enumerate(op.inputs) for j in range(len(t_in.dims))
                          if ("in", i, j) not in linked]
            pending.extend((op.inputs[i], j) for i, j in inputs if not cuts[i])
    return ratios


def reduction(graph, t) -> Mono:
    """The reduction alone: finite executors already evaluate the law's derivative."""
    from .counts import absolute, position_counts
    objective = graph.objectives[t]
    features = _count(objective.features, sum((dim.size for dim in t.dims), ONE), t, "feature entries")
    count = absolute(position_counts(graph)[t.name])
    positions = _count(objective.positions, None if count is None or count.source is not None else count.scale, t,
                       "positions per example")
    return (-features if objective.features == "mean" else ONE) + (positions if objective.positions == "sum" else ONE)


def reduction_at_shape(graph, t, features: int, positions: int, batch: int) -> float:
    """The reduction multiplier in absolute counts; the finite law supplies the cotangent's mean square."""
    objective = graph.objectives[t]
    for axis in ("features", "positions", "batch") if t.dims else ("positions", "batch"):
        if getattr(objective, axis) is None:
            raise ValueError(f"{t.name}: its objective's {axis} reduction is undeclared: a count at a shape reads it")
    return ((1 / features if objective.features == "mean" else 1.0) * (positions if objective.positions == "sum" else 1)
            * (batch if objective.batch == "sum" else 1))


def batch_scale(graph, t, batch: int) -> int:
    """The executed loss's factor over a batch mean (an executor's seed, as `sde` reads the reduction): ``batch`` under
    a batch sum, one under a mean; undeclared raises."""
    reduction = graph.objectives[t].batch
    if reduction is None:
        raise ValueError(f"{t.name}: its objective's batch reduction is undeclared: an executed loss reads it")
    return batch if reduction == "sum" else 1


def _count(reduction: str | None, count: Mono | None, t, what: str) -> Mono:
    """The count a reduction reads (None: not derived, so no coefficient reads its growth): a growing one must be
    declared, and a sum over an underived one is refused."""
    if count is None:
        if reduction == "sum":
            raise ValueError(f"{t.name}: a sum over its {what}, whose count is not derived")
        return ONE
    if count.powers and reduction is None:
        raise ValueError(f"{t.name}'s {what} grow as {count}: declare how its objective reduces them, Graph.loss(t, "
                         "Objective(...)) or trace(objective=), e.g. CROSS_ENTROPY or MSE")
    return count if count.powers else ONE
