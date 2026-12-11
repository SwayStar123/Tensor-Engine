"""A loss boundary's cotangent law, its seed order, and reductions over features, positions and batch.
A field a coefficient reads but nobody declared raises, never a default."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .exponents import ONE, Mono

LAWS = ("cross_entropy", "mse", "value")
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


def ce_axis(t, rank: int | None = None) -> int | None:
    """CE axis in the executor's (batch, positions[, keys], *features) order."""
    from .primitives.base import key_axis, laid_out_pairwise
    if rank is not None:
        if rank == 3 + len(t.dims):
            return 2
    else:
        keys = key_axis(t)
        if keys is not False:
            return 2 if keys and laid_out_pairwise(t) else None
    return -1 if len(t.dims) == 1 else None


def _ce_count(t) -> Mono | None:
    """The count of classes when uniform targets range over the whole class axis."""
    from .graph import Dim
    from .primitives.base import loss_key_count, visible_keys
    axis = ce_axis(t)
    if axis == -1:
        return None if t.dims[0].extent == 1 else t.dims[0].size
    if axis == 2 and visible_keys(t) is None:
        extent, keys = loss_key_count(t)
        if isinstance(extent, Dim):
            extent = extent.extent
        if extent != 1 and len(keys) == 1:
            return keys[0]
    return None


def stated_entry_rms(graph, t) -> bool:
    """Whether the unit order still rests on a premise, rather than the objective law."""
    kind = graph.objectives[t].law
    if kind == "cross_entropy":
        return _ce_count(t) is None
    return kind != "value" and any(dim.size.powers for dim in t.dims)


def _entry_rms(graph, t) -> Mono:
    # For uniform independent targets, 1 - 1/L <= E||p - e_y||² <= 2.
    count = _ce_count(t) if graph.objectives[t].law == "cross_entropy" else None
    return ONE if count is None else -count / 2


def seed(graph, t) -> Mono:
    """Per-entry cotangent RMS relative to the base, including the declared reductions."""
    return reduction(graph, t) + _entry_rms(graph, t)


def reduction(graph, t) -> Mono:
    """The reduction alone: finite executors already evaluate the law's derivative."""
    from .counts import absolute, position_counts
    objective = graph.objectives[t]
    features = _count(objective.features, sum((dim.size for dim in t.dims), ONE), t, "feature entries")
    count = absolute(position_counts(graph)[t.name])
    positions = _count(objective.positions, None if count is None or count.source is not None else count.scale, t,
                       "positions per example")
    return (-features if objective.features == "mean" else ONE) + (positions if objective.positions == "sum" else ONE)


def at_shape(graph, t, features: int, positions: int, batch: int) -> float:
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
