"""A loss boundary's cotangent law, its seed order, and reductions over features, positions and batch.
A field a coefficient reads but nobody declared raises, never a default."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import NamedTuple

from .checks import Passed
from .exponents import ONE, Mono

LAWS = ("cross_entropy", "mse", "value")
ATTAINED_SEED_LAWS = ("cross_entropy", "value")      # fixed-count seed attained at init (`seed_attained`)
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
    # A traced fixed head may lack a positional proof. The canonical layout is checked at execution;
    # do not infer a growing class count on that evidence alone.
    if len(t.dims) == 1 and (keys is False or keys is None and not t.dims[0].size.powers):
        return -1 if layout is None or len(layout) in (2, 3) else None
    return None


def _score_classes(boundary) -> Mono | None:
    """Growing keys require an uncapped pointwise score grid. Fixed grids retain the nondegeneracy premise;
    use only a single fixed restriction declared on the grid, never infer a composed support count."""
    from .graph import exact_count
    from .primitives import of
    from .primitives.base import loss_key_count, own_counts
    t, pointwise, restriction = boundary, True, None
    while (op := t.producer) is not None:
        prim = of(op)
        cap = prim.visible_key_extent(op)
        if exact_count(cap) == 1:
            return None
        if prim.contracts_pairs:
            keys = own_counts(op).keys
            if keys == ONE:
                return ONE
            if not pointwise or cap is not None or (restriction is not None and restriction is not boundary):
                return None
            return keys if restriction is None else ONE
        if prim.pair_restriction(op) is not None:
            _, counts = loss_key_count(t)
            if restriction is not None or counts != (ONE,):
                return None
            restriction = t
            t = op.inputs[0]
            continue
        # A fixed grid can be the sole key-carrying operand, even when other inputs supply weights.
        carried = prim.pairwise_key_inputs(op)
        if len(carried) != 1:
            return None
        (i,) = carried
        m = prim.index_map(op)
        pointwise &= (len(op.inputs) == 1 and m.rows == 1 and m.inputs[i].kind == m.inputs[i].keys == "identity"
                      and (prim.elementwise and op.param is None or prim.applies_matrix(op)))
        t = op.inputs[i]
    return None


def _ce_count(t) -> Mono | None:
    """Class count for the RMS law; no extrapolation of restricted key support."""
    from .errors import DerivationError
    from .primitives.base import key_axis
    axis = ce_axis(t)
    if axis == 2 and (keys := _score_classes(t)) is not None:
        return keys
    if key_axis(t) is True:
        raise DerivationError(f"{t.name}: non-singleton visible class count not established for pairwise "
                              "cross-entropy; the key grid or its visible support is uncertified")
    if all(dim.extent == 1 for dim in t.dims):
        raise DerivationError(f"{t.name}: one-class cross-entropy has an identically zero cotangent")
    return t.dims[0].size if axis == -1 else None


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
    """Whether the seed's RMS is attained without a target-error premise at fixed counts. Growing classes also
    require target spread (`seed_premise`); a regression may vanish as the output nears its target (P452 Ex Z)."""
    from .errors import DerivationError
    law = graph.objectives[t].law
    if law != "cross_entropy":
        return law in ATTAINED_SEED_LAWS
    try:
        count = _ce_count(t)
    except DerivationError:
        return False
    return count == ONE or count is None and not any(d.size.powers for d in t.dims)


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


# An unplaced axis needs a cap valid for every placement. A group is stepped per member.
UNPLACED = -2
GROUP = -1


def carry_peaks(op, peaks, parameter, sent):
    """Transport absolute peaks by VJP gains. Only an explicit matrix contraction removes a class index.
    Parameter slots are stored axes: a transposed readout writes its in_dims."""
    from .errors import UnlinkedAxes
    from .primitives import of
    from .primitives.base import linked_slots
    prim = of(op)
    try:
        linked = linked_slots(op, prim.axis_links(op))
    except UnlinkedAxes:
        linked = {}
    for axis, value in peaks[op.output].items():
        slots = linked.get(("out", axis), ())
        weight = [s[1:] for s in slots if s[0] == "param"]
        if op.param is not None:
            for side, j in weight:
                k = GROUP if side == "group_dims" else j + (len(op.param.out_dims) if side == "in_dims" else 0)
                join_peak(parameter, op.output, k, value)
            if not weight:
                join_peak(parameter, op.output, UNPLACED, value)
        for i, gain in sent.items():
            kept = [s[2] for s in slots if s[:2] == ("in", i)]
            if not kept and weight and prim.applies_matrix(op):
                output = "in_dims" if prim.param_transposed(op) else "out_dims"
                if any(side == output for side, _ in weight):
                    continue
            for j in kept or [UNPLACED]:
                join_peak(peaks, op.inputs[i], j, value + gain)


def join_peak(table, key, axis, value):
    by_axis = table.setdefault(key, {})
    by_axis[axis] = value if axis not in by_axis else by_axis[axis].max(value)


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
