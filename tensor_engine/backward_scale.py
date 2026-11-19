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

REGIMES = {GradientScale.INIT: RANDOM_BACKWARD_INDEPENDENCE, GradientScale.TRAINING: TRAINED_RANDOM_BACKWARD_INDEPENDENCE}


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


def weight_read(optimizer, param, geometry) -> str | None:
    """Why ``optimizer``'s executed step reads ``param``'s weight other than through products (None: it does not)."""
    if optimizer.manifold_for(param, geometry) is not None:
        return "a constraint retracts it"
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


def _budget(name: str, ops, geometry, snapshots: int | None, read: str | None) -> Budget:
    """``name``'s certificate from its uses ``ops`` and `ParamGeometry` at ``snapshots`` (None: no horizon stated);
    ``read``: why its executed step reads it other than through products (None: it does not)."""
    from .primitives import of
    from .primitives.linear import drawn
    p = ops[0].param
    if p.pretrained or not drawn(p):
        return Budget(False, f"{name}: its init is not a Gaussian draw")
    if transposed := next((op for op in ops if of(op).param_transposed(op)), None):
        return Budget(False, f"{name}: its use {transposed.output.name} reads it transposed, whose backward is a "
                             "forward product W0 g (P60b's corollary, not written out)")
    if (k := geometry.base_fan_out) is None or (d := geometry.base_fan_in) is None:
        return Budget(False, f"{name}: its fans at the base build are unknown")
    if widening := _grows(p.fan_out - p.fan_in):
        return Budget(False, f"{name}: its aspect fan_out / fan_in grows along {', '.join(sorted(widening))}")
    if k < d:
        return Budget(True, f"{name}: tall, fan_out / fan_in = {k}/{d} < 1 at the base build and not growing: every g")
    if shrinking := _shrinks(p.fan_in) | _shrinks(p.fan_out):
        return Budget(False, f"{name}: a fan shrinks along {', '.join(sorted(shrinking))}")
    if not _grows(p.fan_in) & _grows(p.fan_out):
        return Budget(False, f"{name}: d* grows along no axis, and the certificate is a width limit")
    if other := next((op for op in ops if not of(op).applies_matrix), None):
        return Budget(False, f"{name}: read other than through a product ({other.kind} {other.output.name})")
    if detached := next((op for op in ops if op.attrs.get("parameter_detached")), None):
        return Budget(False, f"{name}: a detached use ({detached.output.name}) whose queries are not counted")
    if read is not None:
        return Budget(False, f"{name}: {read}")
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
    low, high = band(queries, k / d)
    return Budget(True, f"{name}: {count}, d* = {d_star} >= 4Q - 2 = {threshold}: within [10^{low:.1f}, "
                        f"10^{high:.2f}] of the CLT size as d* grows")


def budgets(graph, assumptions) -> dict[str, Budget]:
    """Each random matrix source's certificate at ``assumptions.gradient_scale`` (one snapshot at init, the stated
    ``steps`` + 1 in training), cached per graph."""
    from .provenance import cached
    training = assumptions.gradient_scale == GradientScale.TRAINING
    snapshots = (None if assumptions.steps is None else assumptions.steps + 1) if training else 1
    reads = None if not training or assumptions.weight_reads is None else dict(assumptions.weight_reads)
    key = ("backward budgets", snapshots, None if reads is None else tuple(sorted(reads.items())), training)
    return cached(key, graph, lambda: _budgets(graph, snapshots, reads, training))


def _budgets(graph, snapshots, reads, training) -> dict[str, Budget]:
    from .param_geometry import param_geometry
    from .primitives import of
    uses: dict[str, list] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    sources = [name for name, ops in uses.items()
               if not ops[0].param.zero_init and any(of(op).applies_matrix for op in ops)]
    if not sources:
        return {}
    try:
        geometry = param_geometry(graph)
    except DerivationError as error:
        return {name: Budget(False, f"{name}: its geometry is not read ({error})") for name in sources}

    def read(name):
        if not training or not graph.params[name].trainable:
            return None
        return "no optimizer, so its step's reads of it are not known" if reads is None else reads.get(name)
    return {name: _budget(name, uses[name], geometry[name], snapshots, read(name)) for name in sources}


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
