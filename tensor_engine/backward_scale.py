"""P60b's per-source certificate of a Gaussian source's backward scale (`BACKWARD_SCALE_COEFFICIENT`): `budgets` decides
each source at a gradient scale, `reading` swaps a certified source's backward regime for the coefficient alone.
`width_threshold` is the premise and `band` the constant, each the one place a later result changes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

from .assumptions import (BACKWARD_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                          TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Decided, Decision, GradientScale, Stated)
from .errors import DerivationError
from .exponents import Mono

REGIMES = {GradientScale.INIT: RANDOM_BACKWARD_INDEPENDENCE,
           GradientScale.TRAINING: TRAINED_RANDOM_BACKWARD_INDEPENDENCE}


def width_threshold(queries: int) -> int:
    """The least d* = min(fan_in, fan_out) at which ``queries`` vector queries per orientation keep the scale."""
    return 4 * queries - 2


def band(queries: int, aspect: float) -> tuple[float, float]:
    """log10 of the lower and upper constants on ||W0^T g||^2 over its CLT size (RMS norms) at ``queries`` and largest
    fan_out / fan_in ``aspect``: c_Q = 4^-Q K*^-2(Q-1) and K*^2 = 8 ((1 + aspect) ln 9 + 1)."""
    upper = math.log10(8 * ((1 + aspect) * math.log(9) + 1))
    return -queries * math.log10(4) - (queries - 1) * upper, upper


@dataclass(frozen=True)
class Budget:
    """A source's certificate at one gradient scale: ``certified`` (its scale is), and the derivation or the reason."""
    certified: bool
    reason: str


CONSTRAINT = "a constraint projects or retracts it"      # from its registration (Stiefel): at init too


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


def _refusal(p, ops) -> str | None:
    """Why the source ``p`` is outside P60b's query class whatever its sizes and counts (None: it is not)."""
    from .primitives import of
    from .primitives.linear import drawn
    if p.pretrained or not drawn(p):
        return "its init is not a Gaussian draw"
    if p.ball is not None:
        return "a norm ball renormalises its columns in place"
    for op in ops:
        if not of(op).applies_matrix:
            return f"read other than through a product ({op.kind} {op.output.name})"
        if of(op).param_transposed(op):
            return (f"its use {op.output.name} reads it transposed, whose backward is a forward product W0 g "
                    "(P60b's corollary, not written out)")
        if op.attrs.get("parameter_map") is not None:
            return f"its use {op.output.name} reads a mapped view of it"
    return None


def _uncounted(ops, tied: bool) -> str | None:
    """Why the source's vector queries are not all in its `ParamGeometry` counts (None: they are)."""
    if tied:
        return "depth-tied: each layer's transpose query is not counted"
    detached = next((op for op in ops if op.attrs.get("parameter_detached")), None)
    return None if detached is None else f"a detached use ({detached.output.name}) whose queries are not counted"


def _budget(name: str, ops, geometry, snapshots: int | None, read: str | None, tied: bool) -> Budget:
    """``name``'s certificate from its uses ``ops`` and `ParamGeometry` at ``snapshots`` (None: no horizon stated);
    ``read``: why its executed step reads it other than through products (None: it does not); ``tied``: depth-tied."""
    p = ops[0].param
    if (why := _refusal(p, ops)) is not None:
        return Budget(False, f"{name}: {why}")
    members = [dim.base_size for dim in p.group_dims]       # a stack's backward is the stacked matrix's at worst
    if (k := geometry.base_fan_out) is None or (d := geometry.base_fan_in) is None or None in members:
        return Budget(False, f"{name}: its fans at the base build are unknown")
    stacked, out = k * math.prod(members), sum((dim.size for dim in p.group_dims), p.fan_out)
    if widening := _grows(out - p.fan_in):
        return Budget(False, f"{name}: its aspect fan_out / fan_in grows along {', '.join(sorted(widening))}")
    if stacked < d:
        return Budget(True, f"{name}: tall, fan_out / fan_in = {stacked}/{d} < 1 at the base build and not growing: "
                            "every g")
    if shrinking := _shrinks(p.fan_in) | _shrinks(p.fan_out):
        return Budget(False, f"{name}: a fan shrinks along {', '.join(sorted(shrinking))}")
    if not _grows(p.fan_in) & _grows(p.fan_out):
        return Budget(False, f"{name}: d* grows along no axis, and the certificate is a width limit")
    if (why := read or _uncounted(ops, tied)) is not None:
        return Budget(False, f"{name}: {why}")
    if growing := _grows(geometry.uses):
        return Budget(False, f"{name}: its queries grow along {', '.join(sorted(growing))}")
    if geometry.base_uses is None:
        return Budget(False, f"{name}: its per-step uses at the base build are unknown")
    if snapshots is None:
        return Budget(False, f"{name}: no horizon stated (`Assumptions.steps`), so its query count is unknown")
    queries, d_star = geometry.base_uses * snapshots, min(k, d)
    count = f"Q = {geometry.base_uses} uses per step x {snapshots} snapshot(s) = {queries}"
    if d_star < (threshold := width_threshold(queries)):
        return Budget(False, f"{name}: query budget exceeded, {count}: d* = {d_star} < 4Q - 2 = {threshold}")
    low, high = band(queries, stacked / d)
    interval = f"[10^{math.floor(low * 10) / 10}, 10^{math.ceil(high * 100) / 100}]"       # rounded outward
    return Budget(True, f"{name}: {count}, d* = {d_star} >= 4Q - 2 = {threshold}: within {interval} of the CLT size "
                        "as d* grows")


def budgets(graph, assumptions) -> dict[str, Budget]:
    """Each random matrix source's certificate at ``assumptions.gradient_scale`` (one snapshot at init, the stated
    ``steps`` + 1 in training), cached per graph."""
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
    sources = [name for name, ops in uses.items()
               if not zero_at_init(ops[0].param) and any(of(op).applies_matrix for op in ops)]
    if not sources:
        return {}
    try:
        geometry = param_geometry(graph)
    except DerivationError as error:
        return {name: Budget(False, f"{name}: its geometry is not read ({error})") for name in sources}

    def read(name):
        if reads is not None:
            return reads.get(name)
        return "no optimizer, so its step's reads are not known" if training and graph.params[name].trainable else None
    return {name: _budget(name, uses[name], geometry[name], snapshots, read(name), name in graph.depth_tied)
            for name in sources}


def reading(regime: Stated, source: str | None, certified: dict[str, Budget]) -> Stated:
    """What a backward use of ``source`` reading ``regime`` states: the coefficient alone where it certifies it."""
    if regime in REGIMES.values() and source in certified and certified[source].certified:
        return BACKWARD_SCALE_COEFFICIENT
    return regime


def decided(graph, assumptions) -> tuple[Decided, ...]:
    """Both scales' certificates of the sources whose input depends on a trained parameter, one per outcome (failed:
    their regime stays stated)."""
    from .provenance import trainable_upstream
    upstream = trainable_upstream(graph)
    read = {op.param.name for op in graph.ops if op.param is not None and upstream[op.inputs[0].name]}
    out = []
    for scale, regime in REGIMES.items():
        found = budgets(graph, replace(assumptions, gradient_scale=scale))
        for outcome, certified in ((Decision.DERIVED, True), (Decision.FAILED, False)):
            if reasons := [b.reason for name, b in found.items() if name in read and b.certified == certified]:
                out.append(Decided(regime.name, outcome, "; ".join(reasons)))
    return tuple(out)
