"""The scale certificates of a Gaussian source's backward product W0^T g (`PRODUCT_SCALE_COEFFICIENT`; P60b, P60c):
from its shape alone at a tall use, else within a query budget. `budgets` decides each use at a gradient scale,
`reading` swaps a certified use's backward regime for the coefficient. `width_threshold` is the premise and `band` the
constant, each the one place a later result changes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .assumptions import (PRODUCT_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                          TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Decided, Decision, GradientScale, Stated)
from .errors import DerivationError
from .claims.schedules import SDE_STEPS
from .exponents import ONE, Mono

REGIMES = {GradientScale.INIT: RANDOM_BACKWARD_INDEPENDENCE,
           GradientScale.TRAINING: TRAINED_RANDOM_BACKWARD_INDEPENDENCE}
CONSTRAINT = "a constraint projects or retracts it"      # from its registration (Stiefel): at init too
TINY = 1e-12            # below it a computed lower end is round-off, and its bound is read (`band`)


def width_threshold(queries: int) -> int:
    """The least d* = min(fan_in, fan_out) at which ``queries`` vector queries per orientation have a finite-width
    certificate (P60b: d* >= 4Q - 2)."""
    return 4 * queries - 2


def band(p: int, aspect: float) -> tuple[float, float]:
    """log10 of the width limit's sharp ends of ||W0^T g||^2 over its CLT size at span rank p and fan_out / fan_in
    ``aspect`` >= 1 (P60c Y (8)). The lower end below `TINY` is read at its bound 1 / (p^2 aspect^(p - 1))."""
    from scipy.linalg import eigvalsh_tridiagonal
    if aspect < 1:
        raise ValueError(f"aspect {aspect} < 1: a tall matrix needs no band (`_tall`)")
    if p == 1:
        return 0.0, math.log10(1 + aspect)
    upper = math.log10(1 + aspect + 2 * math.sqrt(aspect) * math.cos(math.pi / (p + 1)))
    if aspect == 1:
        return math.log10(4 * math.sin(math.pi / (4 * p + 2)) ** 2), upper
    diagonal = [1.0] + [1 + aspect] * (p - 1)       # (I + sqrt(aspect) S)^T (I + sqrt(aspect) S): tridiagonal
    lowest = float(eigvalsh_tridiagonal(diagonal, [math.sqrt(aspect)] * (p - 1), select="i", select_range=(0, 0))[0])
    if lowest >= TINY:
        return math.log10(lowest), upper
    return -2 * math.log10(p) - (p - 1) * math.log10(aspect), upper


@dataclass(frozen=True)
class Budget:
    """A use's certificate at one gradient scale: ``certified`` (its backward scale is), and the derivation or the
    reason."""
    certified: bool
    reason: str


def weight_read(optimizer, param, geometry) -> str | None:
    """Why ``optimizer``'s executed step reads ``param``'s weight other than through products (None: it does not)."""
    if optimizer.manifold_for(param, geometry) is not None:
        return CONSTRAINT
    transform = optimizer.transform_for(param, geometry)
    if transform.weight_relative:
        return "its step is a multiple of its own scale (a trust ratio)"
    if optimizer.gradient_coupled_l2_for(param, geometry) and not transform.linear:
        return "L2 coupled into a step not linear in the gradient reads it entrywise"
    return None


def _grows(m: Mono) -> set[str]:
    return {axis for axis, power in m.powers if power > 0}


def _shrinks(m: Mono) -> set[str]:
    return {axis for axis, power in m.powers if power < 0}


def _base(dims) -> int | None:
    sizes = [dim.base_size for dim in dims]
    return None if None in sizes else math.prod(sizes)


def oriented(op, stacked: bool) -> tuple[tuple[int, Mono], tuple[int, Mono]] | None:
    """(base, scale) of the fan-out and of the fan-in of the matrix ``op`` applies (its parameter's transposed at a
    transposed use; one member, or ``stacked`` over its group: a broadcast stack's backward is the stacked matrix's,
    a bound for a batched one's); None: a base size is unknown."""
    from .primitives import of
    p = op.param
    rows, columns = (p.in_dims, p.out_dims) if of(op).param_transposed(op) else (p.out_dims, p.in_dims)
    rows = p.group_dims + rows if stacked else rows
    if None in (_base(rows), _base(columns)):
        return None
    return ((_base(rows), sum((dim.size for dim in rows), ONE)),
            (_base(columns), sum((dim.size for dim in columns), ONE)))


def _tall(op) -> str | None:
    """Why ``op``'s (stacked) matrix is tall, fan_out / fan_in < 1, on the whole family (None: it is not): its
    backward then keeps its scale for every g, at any training (P60c)."""
    if (sizes := oriented(op, True)) is None:
        return None
    (k, out), (d, inp) = sizes
    if k < d and not _grows(out - inp) and _grows(inp):
        return f"tall, fan_out / fan_in = {k}/{d} at the base build, its fan-in growing along {', '.join(sorted(_grows(inp)))} and the ratio not: every g"
    return None


def _refusal(p, ops) -> str | None:
    """Why the source ``p`` is outside the query class whatever its sizes and counts (None: it is not)."""
    from .primitives import of
    from .primitives.linear import drawn
    if p.pretrained or not drawn(p):
        return "its init is not a Gaussian draw"
    if p.ball is not None:
        return "a norm ball renormalises its columns in place"
    for op in ops:
        if not of(op).applies_matrix:
            return f"read other than through a product ({op.kind} {op.output.name})"
        if op.attrs.get("parameter_map") is not None:
            return f"its use {op.output.name} reads a mapped view of it"
        if op.attrs.get("kernel") is not None:
            return f"its use {op.output.name} is a convolution, whose patch extraction and scatter are not products"
    if len({op.attrs.get("batched") for op in ops}) > 1:
        return "read both batched and broadcast"
    return None


def _uncounted(ops, tied: bool) -> str | None:
    """Why the source's vector queries are not all in its `ParamGeometry` counts (None: they are)."""
    if tied:
        return "depth-tied: each layer's transpose query is not counted"
    detached = next((op for op in ops if op.attrs.get("parameter_detached")), None)
    return None if detached is None else f"a detached use ({detached.output.name}) whose queries are not counted"


def _steps_clock() -> Mono:
    """The optimizer steps T = D / B of a duration or batch transfer (`sde.SDE_STEPS`)."""
    return SDE_STEPS.exponent(tokens=Mono.of(tokens=1), batch=Mono.of(batch=1))[0]


def _queries(ops, geometry, snapshots: int | None, read: str | None, tied: bool, moving: set[str]) -> int | str:
    """The source's vector queries per orientation, or why they are not bounded; ``moving``: the scaling axes the
    steps T grow along (training only)."""
    if (why := read or _uncounted(ops, tied)) is not None:
        return why
    if growing := _grows(geometry.uses) | moving:
        return f"query budget exceeded: its queries grow along {', '.join(sorted(growing))}"
    if not geometry.base_uses:
        return "its per-step uses at the base build are unknown"
    if snapshots is None:
        return "no horizon stated (`Assumptions.steps`), so its query count is unknown"
    return geometry.base_uses * snapshots


def _budget(op, queries: int | str, uses: int | None) -> Budget:
    """``op``'s backward certificate given its source's ``queries`` (or why unbounded) and per-step ``uses``."""
    name = f"{op.param.name} at {op.output.name}"
    if (why := _tall(op)) is not None:
        return Budget(True, f"{name}: {why}")
    (k, out), (d, inp) = oriented(op, True)
    (member, rows), _ = oriented(op, False)
    if widening := _grows(out - inp):
        return Budget(False, f"{name}: its aspect fan_out / fan_in grows along {', '.join(sorted(widening))}")
    if shrinking := _shrinks(rows) | _shrinks(inp):
        return Budget(False, f"{name}: a fan shrinks along {', '.join(sorted(shrinking))}")
    if not _grows(rows) & _grows(inp):
        return Budget(False, f"{name}: d* grows along no axis, and the certificate is a width limit")
    if isinstance(queries, str):
        return Budget(False, f"{name}: {queries}")
    d_star = min(member, d)
    count = f"Q = {uses} uses per step x {queries // uses} snapshot(s) = {queries}"
    if d_star < (threshold := width_threshold(queries)):
        return Budget(False, f"{name}: query budget exceeded, {count}: d* = {d_star} < 4Q - 2 = {threshold}")
    low, high = band(queries, k / d)
    return Budget(True, f"{name}: {count}, d* = {d_star} >= 4Q - 2 = {threshold}: within about "
                        f"[10^{low:.2f}, 10^{high:.2f}] of the CLT size in the width limit")


def budgets(graph, assumptions) -> dict[str, Budget]:
    """Each random matrix use's backward certificate (by its output's name) at ``assumptions.gradient_scale`` (one
    snapshot at init, the stated ``steps`` + 1 in training), cached per graph."""
    from .provenance import cached
    training = assumptions.gradient_scale == GradientScale.TRAINING
    snapshots = (None if assumptions.steps is None else assumptions.steps + 1) if training else 1
    reads = None if assumptions.weight_reads is None else {
        name: why for name, why in assumptions.weight_reads if training or why == CONSTRAINT}
    key = ("backward budgets", snapshots, None if reads is None else tuple(sorted(reads.items())), training)
    return cached(key, graph, lambda: _budgets(graph, snapshots, reads, training))     # per graph and zero set


def _budgets(graph, snapshots, reads, training) -> dict[str, Budget]:
    from .param_geometry import param_geometry
    from .primitives import of
    from .provenance import zero_at_init
    uses: dict[str, list] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    sources = {name: ops for name, ops in uses.items()
               if not zero_at_init(ops[0].param) and any(of(op).applies_matrix for op in ops)}
    if not sources:
        return {}
    try:
        geometry = param_geometry(graph)
    except DerivationError as error:
        return {op.output.name: Budget(False, f"{name}: its geometry is not read ({error})")
                for name, ops in sources.items() for op in ops}

    def read(name):
        if reads is not None:
            return reads.get(name)
        return "no optimizer, so its step's reads are not known" if training and graph.params[name].trainable else None
    moving = _grows(_steps_clock()) & graph.scaling_axes if training else set()
    out = {}
    for name, ops in sources.items():
        if (why := _refusal(ops[0].param, ops)) is not None:
            out.update({op.output.name: Budget(False, f"{name}: {why}") for op in ops})
            continue
        if reads is not None and (why := read(name)) is not None:     # W_t is not c W0 + Delta: even a tall readout
            out.update({op.output.name: Budget(False, f"{name} at {op.output.name}: {why}") for op in ops})
            continue
        queries = _queries(ops, geometry[name], snapshots, read(name), name in graph.depth_tied, moving)
        out.update({op.output.name: (Budget(False, f"{name}: its fans at the base build are unknown")
                                     if oriented(op, True) is None else _budget(op, queries, geometry[name].base_uses))
                    for op in ops})
    return out


def reading(regime: Stated, use: str | None, certified: dict[str, Budget]) -> Stated:
    """What the backward of ``use`` reading ``regime`` states: the coefficient alone where it certifies it."""
    if regime in REGIMES.values() and use in certified and certified[use].certified:
        return PRODUCT_SCALE_COEFFICIENT
    return regime


def decided(graph, assumptions) -> tuple[Decided, ...]:
    """Both scales' certificates of the uses whose input depends on a trained parameter, one per outcome (failed:
    their regime stays stated)."""
    from .provenance import trainable_upstream
    upstream = trainable_upstream(graph)
    read = {op.output.name for op in graph.ops if op.param is not None and upstream[op.inputs[0].name]}
    out = []
    for scale, regime in REGIMES.items():
        found = budgets(graph, replace(assumptions, gradient_scale=scale))
        for outcome, certified in ((Decision.DERIVED, True), (Decision.FAILED, False)):
            if reasons := list(dict.fromkeys(b.reason for use, b in found.items()
                                             if use in read and b.certified == certified)):
                tail = " (Gaussian draws; `init_law.stated` restates the regime under another law)" if certified else ""
                out.append(Decided(regime.name, outcome, "; ".join(reasons) + tail))
    return tuple(out)
