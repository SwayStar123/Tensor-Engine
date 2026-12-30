"""The objective at a loss boundary (`Graph.loss`): the law of its derivative per entry and its reduction over the
boundary's feature entries, its positions per example and the batch. Readers bind the law (`law`) and the backward seed
the reductions give (`seed`); a field a coefficient reads but nobody declared raises, never a default."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .checks import Passed
from .exponents import ONE, Mono

LAWS = ("cross_entropy", "mse", "value")
ATTAINED_SEED_LAWS = ("cross_entropy", "value")      # derivative Theta(1) per entry at init (`seed_attained`)
REDUCTIONS = ("sum", "mean")


@dataclass(frozen=True)
class Objective:
    """``law``: "cross_entropy" (over the boundary's one class dim, against class targets), "mse" (the squared error
    against real targets), "value" (the boundary's entries are the loss terms, a traced objective: derivative one) or a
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


def seed_attained(graph, t) -> Passed:
    """Whether loss input ``t``'s derivative per entry is Theta(1) at init by its law: a traced value's one, and
    cross-entropy's p - onehot over more than one class (`cross_entropy_classes`); mse's vanishes as the output nears its
    target (P452 Ex Z), an undeclared or supplied law's is not known."""
    law = graph.objectives[t].law
    if law != "cross_entropy":
        return law in ATTAINED_SEED_LAWS
    classes = cross_entropy_classes(t)
    return classes is None or classes > 1


def cross_entropy_classes(t) -> int | None:
    """The classes of each row cross-entropy's p - onehot runs over at loss input ``t`` (None: growing dims, read as many):
    its visible keys where it reads keys (`loss_key_count`, as `solve._auxiliary_loss_premises` reads them; 0 without a
    fixed key set, 2 for a fixed one of unknown count: read as more than one class), else its dims' base sizes (2 for an
    undeclared size)."""
    import math

    from .graph import Dim
    from .primitives.base import loss_key_count, pairwise_contractions     # cycle: primitives import objectives
    count, keys = loss_key_count(t)
    if keys or count is not None or pairwise_contractions(t):
        if not keys or not all(k.le(ONE) for k in keys):
            return 0
        extent = count.extent if isinstance(count, Dim) else count
        return extent if isinstance(extent, int) else 2
    if any(dim.size.powers for dim in t.dims):
        return None
    return math.prod(2 if dim.base_size is None else dim.base_size for dim in t.dims)


def seed(graph, t) -> Mono:
    """Loss input ``t``'s backward seed per entry, one at the base, relative to the solver's convention (a sum over its
    feature entries, a mean over its positions and the batch): the inverse of the feature count under a feature mean,
    times the position count under a position sum. Exponents and transfer ratios read it relative to the base (base
    constants absorb the base counts); first-step constants read absolute counts (`at_shape`). The batch's reduction
    is read by `sde` and the executors (`batch_scale`), not here (a fixed batch)."""
    from .counts import absolute, position_counts
    objective = graph.objectives[t]
    features = _count(objective.features, sum((dim.size for dim in t.dims), ONE), t, "feature entries")
    count = absolute(position_counts(graph)[t.name])
    positions = _count(objective.positions, None if count is None or count.source is not None else count.scale, t,
                       "positions per example")
    return (-features if objective.features == "mean" else ONE) + (positions if objective.positions == "sum" else ONE)


def at_shape(graph, t, features: int, positions: int, batch: int) -> float:
    """Loss input ``t``'s seed per entry in absolute counts at a concrete shape (a finite prediction compared with
    measurement): over its ``features`` entries under a feature mean, times its ``positions`` under a position sum and
    its ``batch`` under a batch sum. A reduction over more than one entry must be declared (over one, sum = mean)."""
    objective = graph.objectives[t]
    for axis, count in (("features", features if t.dims else 1), ("positions", positions), ("batch", batch)):
        if getattr(objective, axis) is None and count != 1:
            raise ValueError(f"{t.name}: its objective's {axis} reduction over {count} entries is undeclared: a count "
                             "at a shape reads it")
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
