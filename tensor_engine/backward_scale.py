"""The scale certificates of a Gaussian source's products (`PRODUCT_SCALE_COEFFICIENT`; P60b, P60c): from its shape
alone, the backward W0^T g of a tall use and the forward W0 x of a wide one; else the backward within a query budget.
`budgets` decides each use at a gradient scale, `reading` swaps a certified use's backward regime for the coefficient.
`width_threshold` is the premise and `band` the constant, each the one place a later result changes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .assumptions import (PRODUCT_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                          TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Decided, Decision, GradientScale, Stated)
from .errors import DerivationError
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
    """log10 of the width limit's sharp ends of ||W0^T g||^2 over its CLT size (RMS norms, P60c Y (8)) at span rank
    p = min(q, r + 1) and fan_out / fan_in ``aspect``: s_min^2(I_p + sqrt(aspect) S_p) and 1 + aspect + 2 sqrt(aspect)
    cos(pi / (p + 1)). The lower end is polynomial in 1 / p only at aspect <= 1 (4 sin^2(pi / (4p + 2)) at 1); above,
    exponential, read at its bound 1 / (sum_(j < p) aspect^(j/2))^2 where it is below `TINY`."""
    from scipy.linalg import eigvalsh_tridiagonal
    upper = math.log10(1 + aspect + 2 * math.sqrt(aspect) * math.cos(math.pi / (p + 1)))
    if aspect == 1:
        return math.log10(4 * math.sin(math.pi / (4 * p + 2)) ** 2), upper
    if p == 1:
        return 0.0, upper
    diagonal = [1.0] + [1 + aspect] * (p - 1)       # (I + sqrt(aspect) S)^T (I + sqrt(aspect) S): tridiagonal
    lowest = float(eigvalsh_tridiagonal(diagonal, [math.sqrt(aspect)] * (p - 1), select="i", select_range=(0, 0))[0])
    if aspect < 1 or lowest >= TINY:
        return math.log10(lowest), upper
    root = math.sqrt(aspect)            # sum_(j < p) root^j = (root^p - 1) / (root - 1)
    return -2 * (p * math.log10(root) + math.log10(1 - root ** -p) - math.log10(root - 1)), upper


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
    if _relative(transform):
        return "its step is a multiple of its own scale (a trust ratio)"
    if optimizer.gradient_coupled_l2_for(param, geometry) and not transform.linear:
        return "L2 coupled into a step not linear in the gradient reads it entrywise"
    return None


def _relative(transform) -> bool:
    """Whether ``transform`` or one it wraps is weight-relative (`Transform.weight_relative`)."""
    from .calculus import Transform
    inner = [value for value in vars(transform).values() if isinstance(value, Transform)]
    return transform.weight_relative or any(map(_relative, inner))


def _grows(m: Mono) -> set[str]:
    return {axis for axis, power in m.powers if power > 0}


def _shrinks(m: Mono) -> set[str]:
    return {axis for axis, power in m.powers if power < 0}


def _base(dims) -> int | None:
    sizes = [dim.base_size for dim in dims]
    return None if None in sizes else math.prod(sizes)


def _drawn(p) -> bool:
    from .primitives.linear import drawn
    return not p.pretrained and drawn(p)


def oriented(op, stacked: bool) -> tuple[tuple[int, Mono], tuple[int, Mono]] | None:
    """(base, scale) of the fan-out and of the fan-in of the matrix ``op`` applies (its parameter's transposed at a
    transposed use; one member, or ``stacked`` over its group: a broadcast stack's backward is the stacked matrix's);
    None: a base size is unknown."""
    from .primitives import of
    p = op.param
    rows, columns = (p.in_dims, p.out_dims) if of(op).param_transposed(op) else (p.out_dims, p.in_dims)
    rows = p.group_dims + rows if stacked else rows
    if None in (_base(rows), _base(columns)):
        return None
    return ((_base(rows), sum((dim.size for dim in rows), ONE)),
            (_base(columns), sum((dim.size for dim in columns), ONE)))


def _shape(op, wide: bool) -> str | None:
    """Why ``op``'s matrix is ``wide`` (each member's fan_out / fan_in > 1: its forward certified) or tall (the stacked
    one's < 1: its backward) on the whole family from its shape alone, at any training (P60c); None: it is not."""
    if (sizes := oriented(op, not wide)) is None:
        return None
    (k, out), (d, inp) = sizes
    if (k > d if wide else k < d) and not _grows(inp - out if wide else out - inp):
        return f"{'wide' if wide else 'tall'}, fan_out / fan_in = {k}/{d} at the base build, not moving toward 1"
    return None


def wide(op) -> str | None:
    """Why ``op``'s forward W0 x keeps its CLT scale for every x from its shape (None: it does not): a Gaussian draw,
    read whole, wide on the whole family."""
    if not _drawn(op.param) or op.attrs.get("parameter_map") is not None:
        return None
    return _shape(op, True)


def _refusal(p, ops) -> str | None:
    """Why the source ``p`` is outside the query class whatever its sizes and counts (None: it is not)."""
    from .primitives import of
    if not _drawn(p):
        return "its init is not a Gaussian draw"
    if p.ball is not None:
        return "a norm ball renormalises its columns in place"
    for op in ops:
        if not of(op).applies_matrix:
            return f"read other than through a product ({op.kind} {op.output.name})"
        if op.attrs.get("parameter_map") is not None:
            return f"its use {op.output.name} reads a mapped view of it"
    return None


def _uncounted(ops, tied: bool) -> str | None:
    """Why the source's vector queries are not all in its `ParamGeometry` counts (None: they are)."""
    if tied:
        return "depth-tied: each layer's transpose query is not counted"
    detached = next((op for op in ops if op.attrs.get("parameter_detached")), None)
    return None if detached is None else f"a detached use ({detached.output.name}) whose queries are not counted"


def _queries(ops, geometry, snapshots: int | None, read: str | None, tied: bool) -> int | str:
    """The source's vector queries per orientation, or why they are not bounded."""
    if (why := read or _uncounted(ops, tied)) is not None:
        return why
    if growing := _grows(geometry.uses):
        return f"query budget exceeded: its queries grow along {', '.join(sorted(growing))}"
    if geometry.base_uses is None:
        return "its per-step uses at the base build are unknown"
    if snapshots is None:
        return "no horizon stated (`Assumptions.steps`), so its query count is unknown"
    return geometry.base_uses * snapshots


def _budget(op, queries: int | str, uses: int | None) -> Budget:
    """``op``'s backward certificate given its source's ``queries`` (or why unbounded) and per-step ``uses``."""
    name = f"{op.param.name} at {op.output.name}"
    if (why := _shape(op, False)) is not None:
        return Budget(True, f"{name}: {why}: every g")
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
    interval = f"[10^{math.floor(low * 100) / 100}, 10^{math.ceil(high * 100) / 100}]"      # rounded outward
    return Budget(True, f"{name}: {count}, d* = {d_star} >= 4Q - 2 = {threshold}: within {interval} of the CLT size "
                        "as d* grows")


def budgets(graph, assumptions) -> dict[str, Budget]:
    """Each random matrix use's backward certificate (by its output's name) at ``assumptions.gradient_scale`` (one
    snapshot at init, the stated ``steps`` + 1 in training), cached per graph."""
    from .provenance import cached
    training = assumptions.gradient_scale == GradientScale.TRAINING
    snapshots = (None if assumptions.steps is None else assumptions.steps + 1) if training else 1
    reads = None if assumptions.weight_reads is None else {
        name: why for name, why in assumptions.weight_reads if training or why == CONSTRAINT}
    key = ("backward budgets", snapshots, None if reads is None else tuple(sorted(reads.items())), training)
    return cached(key, graph, lambda: _budgets(graph, snapshots, reads, training))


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
    out = {}
    for name, ops in sources.items():
        if (why := _refusal(ops[0].param, ops)) is not None:
            out.update({op.output.name: Budget(False, f"{name}: {why}") for op in ops})
            continue
        queries = _queries(ops, geometry[name], snapshots, read(name), name in graph.depth_tied)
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
                out.append(Decided(regime.name, outcome, "; ".join(reasons)))
    return tuple(out)
