"""The scale certificates of a Gaussian source's backward product W0^T g (`PRODUCT_SCALE_COEFFICIENT`; P60b, P60c):
from its shape alone at a tall use, else within a query budget, else at init per token where its one use's downstream
is token-separable (`claims.PER_TOKEN_STEP0_BACKWARD`). `budgets` decides each use at a gradient scale,
`reading` swaps a certified use's backward regime for the coefficient. `width_threshold` is the premise and `band` the
constant, each the one place a later result changes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial

from .assumptions import (PRODUCT_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE,
                          TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Decided, Decision, GradientScale, Stated)
from .claims import FRESH_GAUSSIAN_INNOVATION, PER_TOKEN_STEP0_BACKWARD
from .claims.transpose_bounds import band_eps, per_token_u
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
        grown = ", ".join(sorted(_grows(inp)))
        return (f"tall, fan_out / fan_in = {k}/{d} at the base build, its fan-in growing along {grown} "
                f"and the ratio not: every g")
    return None


def _refusal(p, ops) -> str | None:
    """Why the source ``p`` is outside the query class whatever its sizes and counts (None: it is not)."""
    from .primitives import of
    from .provenance import drawn
    if p.pretrained or not drawn(p):
        return "its init is not a Gaussian draw"
    if p.ball is not None:
        return "a norm ball renormalises its columns in place"
    for op in ops:
        if not of(op).applies_matrix(op):
            return f"read other than through a product ({op.kind} {op.output.name})"
        if op.attrs.get("parameter_map") is not None:
            return f"its use {op.output.name} reads a mapped view of it"
        if op.attrs.get("kernel") is not None:
            return f"its use {op.output.name} is a convolution, whose patch extraction and scatter are not products"
    if len({op.attrs.get("batched") for op in ops}) > 1:
        return "read both batched and broadcast"
    return None


def innovation(graph, op) -> Budget:
    """Whether the backward of ``op`` into its input t is a fresh Gaussian innovation
    (`FRESH_GAUSSIAN_INNOVATION`), and the derivation or why not: its parameter a Gaussian draw (`_refusal`)
    applied straight to t (one input: identity Jacobian), read by this op alone, untransposed, not depth-tied or
    stacked, its Q = per-step uses below its fan-in at the base build, Q fixed and the fan-in not shrinking along every
    axis (Q at the derivation's batch: a batch transfer is the SDE layer's)."""
    from .param_geometry import step_count
    from .primitives import of
    p = op.param
    if p is None or len(op.inputs) != 1:
        return Budget(False, f"{op.output.name}: not one input read through a parameter")
    name = f"{p.name} at {op.output.name}"
    if (users := sum(o.param is p for o in graph.ops)) != 1:
        return Budget(False, f"{name}: read by {users} ops")
    if (why := _refusal(p, [op])) is not None:
        return Budget(False, f"{name}: {why}")
    if of(op).param_transposed(op) or p.depth_tied or p.group_dims:
        return Budget(False, f"{name}: read transposed, depth-tied or stacked")
    q = step_count(graph, graph.base_uses.get(op.output.name), op.output.name)
    if (sizes := oriented(op, False)) is None or q is None:
        return Budget(False, f"{name}: its fan-in or per-step uses at the base build are unknown")
    _, (n, fan_in) = sizes
    if moving := _grows(op.attrs.get("uses", ONE)) | _shrinks(fan_in):
        return Budget(False, f"{name}: its per-step uses grow or its fan-in shrinks along {', '.join(sorted(moving))}")
    if q >= n:
        return Budget(False, f"{name}: Q = {q} per-step uses >= its fan-in {n} at the base build")
    return Budget(True, f"{name}: a fresh Gaussian innovation ({FRESH_GAUSSIAN_INNOVATION.name}), Q = {q} per-step "
                        f"uses < its fan-in {n} at the base build, Q fixed and the fan-in not shrinking along every "
                        "axis (Q at the derivation's batch)")


def _uncounted(ops, tied: bool) -> str | None:
    """Why the source's vector queries are not all in its `ParamGeometry` counts (None: they are)."""
    if tied:
        return "depth-tied: each layer's transpose query is not counted"
    detached = next((op for op in ops if op.attrs.get("parameter_detached")), None)
    return None if detached is None else f"a detached use ({detached.output.name}) whose queries are not counted"


def _queries(ops, geometry, per_step: int | None, snapshots: int | None, read: str | None, tied: bool) -> int | str:
    """The source's vector queries per orientation (``per_step`` uses at the base build, `param_geometry.step_count`),
    or why they are not bounded."""
    if (why := read or _uncounted(ops, tied)) is not None:
        return why
    if growing := _grows(geometry.uses):
        return f"query budget exceeded: its queries grow along {', '.join(sorted(growing))}"
    if not per_step:
        return "its per-step uses at the base build are unknown"
    if snapshots is None:
        return "no horizon stated (`Assumptions.steps`), so its query count is unknown"
    return per_step * snapshots


def _per_token(graph, ops, training: bool, tokens: int | None) -> tuple[float, float] | str:
    """(the base build's eps, `PER_TOKEN_STEP0_BACKWARD.evaluate`; `_family_eps`, its bound at every build from the base
    up) where the source's backward at init (not ``training``) is inside the claim's hypotheses, else why not: its
    Gaussian draw read through products (`_refusal`), one use, not depth-tied or detached, reading each token's input
    alone through the whole matrix (no prefix, no group, its input at its own token), every loss boundary's law a
    declared per-entry law (`objectives.LAWS`: a supplied cotangent law sees the whole boundary; all boundaries, not
    only those reached), ln(3Q / delta) over each fan nonincreasing along every family axis (`_outgrown`), the family
    eps < 1 at the base build's ``tokens`` per step (its batch's: a batch transfer at fixed width is not checked), and
    a token-separable downstream (`separable.separable`)."""
    from . import core
    from .objectives import LAWS
    from .primitives.linear import use_axes
    from .separable import own, separable
    if training:
        return "its band holds at init only"
    if "any_token_count" not in PER_TOKEN_STEP0_BACKWARD.facts:
        return "PER_TOKEN_STEP0_BACKWARD states no band at every token count"
    if len(ops) != 1:
        return f"used {len(ops)} times per layer"
    (op,) = ops
    if op.param.depth_tied:
        return "depth-tied: one matrix read by every layer"
    if op.attrs.get("parameter_detached"):
        return "a detached use"
    if op.param.group_dims:
        return "a grouped matrix: its stack's members share tokens"
    if use_axes(op)[0]:
        return "its use keeps a prefix of its input, read by several output entries"
    if not core.available():
        return "the verified core is unavailable, so token separability is not decided"
    if not all(own(op)):
        return "its use reads its input off its own token"
    for t in graph.loss_inputs:
        if (law := graph.objectives[t].law) not in LAWS:
            return (f"loss {t.name}'s objective law is "
                    f"{'undeclared' if law is None else 'a supplied cotangent law, which can mix tokens'}")
    if not tokens:
        return "its tokens per step at the base build are unknown"
    (k, out), (d, inp) = oriented(op, True)
    delta = PER_TOKEN_STEP0_BACKWARD.value("delta")
    u = per_token_u(tokens, delta)
    if (why := _outgrown(op, u, out, inp)) is not None:
        return why
    eps = float(PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=d, n_out=k, tokens=tokens, delta=delta))
    family = _family_eps(u, d, k)
    if family >= 1:
        return (f"eps = {family:.2f} >= 1 from the base build up (n_in = {d}, Q = {tokens}): the band bounds nothing "
                "there")
    if not separable(graph, op.output.name):
        return "an op downstream reads a tensor it reaches off its own token (`separable.separable`)"
    return eps, family


def _outgrown(op, u: float, out: Mono, inp: Mono) -> str | None:
    """Why ln(3Q / delta) / n does not stay at most its base value u / n0 for each fan n along the family, read from
    the base build up (None: it does). With Q ~ s^a (tokens per example; the batch is the stated premise) and n ~ s^b
    per axis, u + sum a_i t_i <= u (1 + sum b_i t_i) <= u e^(sum b_i t_i) for all t >= 0 exactly when every
    a_i <= b_i u; a shrinking fan (b_i < 0) is refused too (`_family_eps` needs n_in not to shrink)."""
    from .param_geometry import sequence_uses
    tokens = dict(sequence_uses(op).powers)
    fans = (("fan-in", dict(inp.powers)), ("fan-out", dict(out.powers)))
    for axis in sorted(set(tokens).union(*(fan for _, fan in fans))):
        a = tokens.get(axis, 0)
        for side, fan in fans:
            if (b := fan.get(axis, 0)) < 0:
                return f"its {side} shrinks along {axis}"
            if a > b * Fraction(u):
                return (f"its tokens per example grow along {axis} as {axis}^{a}, faster than ln(3Q / delta) = "
                        f"{u:.2f} times its {side}'s exponent {b}: eps grows along it")
    return None


def _family_eps(u: float, n_in: int, n_out: int) -> float:
    """An upper bound on `PER_TOKEN_STEP0_BACKWARD.evaluate` at every build from the base up while u / n does not
    grow (`_outgrown`): its three deviations with -1/n_in dropped and sqrt((n_in - 1) / n_in) <= 1, each then
    increasing in u / n and in 1 / n_in (the base eps alone does not bound the family: -1/n_in rises toward 0)."""
    return band_eps(u, n_in, n_out, family=True)


def _budget(op, queries: int | str, uses: int | None, per_token) -> Budget:
    """``op``'s backward certificate given its source's ``queries`` (or why unbounded) and per-step ``uses``, else
    per token where ``per_token()`` returns its eps (at init, `_per_token`)."""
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
        return _token_band(name, k / d, uses, queries, per_token())
    d_star = min(member, d)
    count = f"Q = {uses} uses per step x {queries // uses} snapshot(s) = {queries}"
    if d_star < (threshold := width_threshold(queries)):
        return _token_band(name, k / d, uses,
                           f"query budget exceeded, {count}: d* = {d_star} < 4Q - 2 = {threshold}", per_token())
    low, high = band(queries, k / d)
    return Budget(True, f"{name}: {count}, d* = {d_star} >= 4Q - 2 = {threshold}: within about "
                        f"[10^{low:.2f}, 10^{high:.2f}] of the CLT size in the width limit")


def _token_band(name: str, aspect: float, tokens: int | None, failed: str,
                eps: tuple[float, float] | str) -> Budget:
    """The per-token certificate at ``eps`` (the base build's, the family's), else the query budget's ``failed``
    reason and why not."""
    if isinstance(eps, str):
        return Budget(False, f"{name}: {failed}; per token: {eps}")
    base, family = eps
    low, high = band(1, aspect)
    return Budget(True, f"{name}: used once, no op downstream mixes tokens: per token, eps = {family:.3f} at every "
                        f"build from the base up (Q = {tokens}, base eps {base:.3f}; ln(3Q / delta) / fan "
                        f"nonincreasing along the family), within [{1 - family:.3f}, "
                        f"{(1 + family) * (1 + aspect):.3f}] of the CLT size and about [10^{low:.2f}, 10^{high:.2f}] in the width limit; Q at the base build's "
                        "batch: a batch transfer at fixed width is not checked, eps grows like sqrt(log B / d*) "
                        "(claims.PER_TOKEN_STEP0_BACKWARD)")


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
    from .param_geometry import param_geometry, step_count
    from .primitives import of
    from .provenance import zero_at_init
    uses: dict[str, list] = {}
    for op in graph.ops:
        if op.param is not None:
            uses.setdefault(op.param.name, []).append(op)
    sources = {name: ops for name, ops in uses.items()
               if not zero_at_init(ops[0].param) and any(of(op).applies_matrix(op) for op in ops)}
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
        if (why := read(name)) is not None:     # W_t may not be c W0 + Delta: not even a tall readout
            out.update({op.output.name: Budget(False, f"{name} at {op.output.name}: {why}") for op in ops})
            continue
        try:
            per_step = step_count(graph, geometry[name].base_uses, name)
        except DerivationError as error:
            out.update({op.output.name: Budget(False, str(error)) for op in ops})
            continue
        queries = _queries(ops, geometry[name], per_step, snapshots, read(name), graph.params[name].depth_tied)
        per_token = partial(_per_token, graph, ops, training, per_step)
        out.update({op.output.name: (Budget(False, f"{name}: its fans at the base build are unknown")
                                     if oriented(op, True) is None else
                                     _budget(op, queries, per_step, per_token))
                    for op in ops})
    return out


def reading(regime: Stated, use: str | None, certified: dict[str, Budget]) -> Stated:
    """What the backward of ``use`` reading ``regime`` states: the coefficient alone where it certifies it."""
    if regime in REGIMES.values() and use in certified and certified[use].certified:
        return PRODUCT_SCALE_COEFFICIENT
    return regime


def decided(graph, assumptions) -> tuple[Decided, ...]:
    """Both scales' certificates of the uses whose input depends on a trained parameter, one per outcome (undecided:
    their regime stays stated)."""
    from .provenance import trainable_upstream
    upstream = trainable_upstream(graph)
    read = {op.output.name for op in graph.ops if op.param is not None and upstream[op.inputs[0].name]}
    out = []
    for scale, regime in REGIMES.items():
        found = budgets(graph, replace(assumptions, gradient_scale=scale))
        for outcome, certified in ((Decision.DERIVED, True), (Decision.UNDECIDED, False)):
            if reasons := list(dict.fromkeys(b.reason for use, b in found.items()
                                             if use in read and b.certified == certified)):
                tail = " (Gaussian draws; `init_law.stated` restates the regime under another law)" if certified else ""
                out.append(Decided(regime.name, outcome, "; ".join(reasons) + tail))
    return tuple(out)
