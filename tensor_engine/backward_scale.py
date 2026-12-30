"""The scale certificates of a Gaussian source's backward product W0^T g (`PRODUCT_SCALE_COEFFICIENT`):
from its shape alone at a tall use (`claims.TALL_BACKWARD_SCALE`), else within a query budget (on paper), else at init
per token where its one use's downstream is token-separable (`claims.PER_TOKEN_STEP0_BACKWARD`). `budgets` decides each use at
a gradient scale, `reading` swaps a certified use's backward regime for the coefficient. `width_threshold` is the
premise and `band` the constant, each the one place a later result changes."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import partial

from .assumptions import (PRODUCT_SCALE_COEFFICIENT, RANDOM_BACKWARD_INDEPENDENCE, TOKEN_PULLBACK,
                          TRAINED_RANDOM_BACKWARD_INDEPENDENCE, Decided, Decision, GradientScale, Stated)
from .claims import PER_TOKEN_STEP0_BACKWARD
from .claims.transpose_bounds import band_eps, per_token_u
from .errors import DerivationError
from .exponents import ONE, Mono

REGIMES = {GradientScale.INIT: RANDOM_BACKWARD_INDEPENDENCE,
           GradientScale.TRAINING: TRAINED_RANDOM_BACKWARD_INDEPENDENCE}
CONSTRAINT = "a constraint projects or retracts it"      # from its registration (Stiefel): at init too
TINY = 1e-12            # below it a computed lower end is round-off, and its bound is read (`band`)


def width_threshold(queries: int) -> int:
    """The least d* = min(fan_in, fan_out) at which ``queries`` vector queries per orientation have a finite-width
    certificate (d* >= 4Q - 2, on paper)."""
    return 4 * queries - 2


def band(p: int, aspect: float) -> tuple[float, float]:
    """log10 of the width limit's sharp ends of ||W0^T g||^2 over its CLT size at span rank p and fan_out / fan_in
    ``aspect`` >= 1 (on paper). The lower end below `TINY` is read at its bound 1 / (p^2 aspect^(p - 1))."""
    from scipy.linalg import eigvalsh_tridiagonal
    if aspect < 1:
        raise ValueError(f"aspect {aspect} < 1: a tall matrix needs no query band")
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
    premises: tuple[Stated, ...] = ()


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


def _sides(op, stacked: bool):
    """The matrix as used, with broadcast members stacked into one matrix when requested."""
    from .primitives import of
    p = op.param
    rows, columns = (p.in_dims, p.out_dims) if of(op).param_transposed(op) else (p.out_dims, p.in_dims)
    return (p.group_dims + rows if stacked else rows), columns


def oriented(op, stacked: bool) -> tuple[tuple[int, Mono], tuple[int, Mono]] | None:
    """(base, scale) of the matrix use's fan-out and fan-in; None if a base is unknown."""
    rows, columns = _sides(op, stacked)
    if None in (_base(rows), _base(columns)):
        return None
    return ((_base(rows), sum((dim.size for dim in rows), ONE)),
            (_base(columns), sum((dim.size for dim in columns), ONE)))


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


def _loss_refusal(graph) -> str | None:
    from .objectives import LAWS
    for t in graph.loss_inputs:
        if (law := graph.objectives[t].law) not in LAWS:
            return (f"loss {t.name}'s objective law is "
                    f"{'undeclared' if law is None else 'a supplied cotangent law, which can mix tokens'}")
    return None


def _per_token(batch, loss_refusal, ops, training: bool, tokens: int | None, axes) -> tuple[float, float] | str:
    """Initial use only. Check the quantitative family before the public
    index-map oracle. Strict replay separately checks the bound valued terms."""
    from . import core
    from .param_geometry import sequence_uses
    from .primitives.linear import use_axes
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
    if loss_refusal is not None:
        return loss_refusal
    if not tokens:
        return "its tokens per step at the base build are unknown"
    (k, out), (d, inp) = oriented(op, True)
    delta = PER_TOKEN_STEP0_BACKWARD.value("delta")
    u = per_token_u(tokens, delta)
    if not core.token_band(*_sides(op, True), tokens, sequence_uses(op), axes):
        # Explain a refusal; the floating-point figures never grant a band.
        if (why := _outgrown(op, u, out, inp)) is not None:
            return why
        family = _family_eps(u, d, k)
        if family >= 1:
            return (f"eps = {family:.2f} >= 1 from the base build up (n_in = {d}, Q = {tokens}): the band bounds "
                    "nothing there")
        return "the token band lacks a certified margin or growing fans on every scaling ray"
    inputs, downstream = batch.flags
    if not inputs[op.output.name]:
        return "its use reads its input off its own token"
    if not downstream[op.output.name]:
        return "an op downstream reads a tensor it reaches off its own token (`separable.separable`)"
    return float(PER_TOKEN_STEP0_BACKWARD.evaluate(n_in=d, n_out=k, tokens=tokens, delta=delta)), _family_eps(u, d, k)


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
    """An upper bound on `PER_TOKEN_STEP0_BACKWARD.evaluate` within the monomial envelope while u / n does not
    grow (`_outgrown`): its three deviations with -1/n_in dropped and sqrt((n_in - 1) / n_in) <= 1, each then
    increasing in u / n and in 1 / n_in (the base eps alone does not bound the family: -1/n_in rises toward 0)."""
    return band_eps(u, n_in, n_out, family=True)


def _budget(op, axes, queries: int | str, uses: int | None, per_token) -> Budget:
    """``op``'s backward certificate given its source's ``queries`` (or why unbounded) and per-step ``uses``, else
    per token where ``per_token()`` returns its eps (at init, `_per_token`)."""
    from . import core
    name = f"{op.param.name} at {op.output.name}"
    sides = _sides(op, True)
    shape = core.spectral(*sides, axes)
    if shape == "partial":
        return Budget(False, f"{name}: the Gaussian band needs growing fan-in, fixed on some scaling rays")
    if shape == "invalid":
        shrinking = {axis for dims in sides for dim in dims for axis in _shrinks(dim.size)}
        return Budget(False, f"{name}: a fan shrinks along {', '.join(sorted(shrinking))}")
    (k, out), (d, inp) = oriented(op, True)
    if shape == "tall":
        grown = ", ".join(sorted(_grows(inp)))
        return Budget(True, f"{name}: tall, fan_out / fan_in = {k}/{d} at the base build, its fan-in growing "
                            f"along {grown} and the limiting ratio below one: every g")
    (member, rows), _ = oriented(op, False)
    if widening := _grows(out - inp):
        return Budget(False, f"{name}: its aspect fan_out / fan_in grows along {', '.join(sorted(widening))}")
    if not _grows(rows) & _grows(inp):
        return Budget(False, f"{name}: d* grows along no axis, and the certificate is a width limit")
    if isinstance(queries, str):
        return _token_band(name, k / d, uses, queries, per_token())
    d_star = min(member, d)
    count = f"Q = {uses} uses per step x {queries // uses} snapshot(s) = {queries}"
    if d_star < (threshold := width_threshold(queries)):
        return _token_band(name, k / d, uses,
                           f"query budget exceeded, {count}: d* = {d_star} < 4Q - 2 = {threshold}", per_token())
    if shape is None:
        return Budget(False, f"{name}: the verified core is unavailable, so fan growth is not decided")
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
    return Budget(True, f"{name}: used once, no op downstream mixes tokens: per token, eps ≈ {family:.3f} within "
                        f"the declared monomial envelope (Q = {tokens}, base eps {base:.3f}; ln(3Q / delta) / fan "
                        "at most its base value inside the envelope), within [1 - eps, (1 + eps)(1 + rho)] of the CLT size "
                        "(rho = this build's fan-out / fan-in) and about "
                        f"[10^{low:.2f}, 10^{high:.2f}] in the width limit; Q at the base build's "
                        "batch: a batch transfer at fixed width is not checked, eps grows like sqrt(log B / d*) "
                        "(claims.PER_TOKEN_STEP0_BACKWARD)", (TOKEN_PULLBACK,))


def budgets(graph, assumptions, *, solve_axes=frozenset()) -> dict[str, Budget]:
    """Each random matrix use's backward certificate (by its output's name) at ``assumptions.gradient_scale`` (one
    snapshot at init, the stated ``steps`` + 1 in training). A shape certificate must cover the graph axes
    and any extra axes of the solve: the rendered premise set is not scoped to a ray."""
    from .provenance import cached
    training = assumptions.gradient_scale == GradientScale.TRAINING
    snapshots = (None if assumptions.steps is None else assumptions.steps + 1) if training else 1
    reads = None if assumptions.weight_reads is None else {
        name: why for name, why in assumptions.weight_reads if training or why == CONSTRAINT}
    solve_axes = frozenset(solve_axes)
    key = ("backward budgets", snapshots, None if reads is None else tuple(sorted(reads.items())), training, solve_axes)
    return cached(key, graph, lambda: _budgets(graph, snapshots, reads, training, solve_axes))     # per graph and zero set


def _budgets(graph, snapshots, reads, training, solve_axes) -> dict[str, Budget]:
    from .param_geometry import param_geometry, step_count
    from .separable import Batch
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
    axes = sorted(graph.scaling_axes | solve_axes)
    batch, loss_refusal = Batch(graph), _loss_refusal(graph) if not training else None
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
        per_token = partial(_per_token, batch, loss_refusal, ops, training, per_step, axes)
        out.update({op.output.name: (Budget(False, f"{name}: its fans at the base build are unknown")
                                     if oriented(op, True) is None else
                                     _budget(op, axes, queries, per_step, per_token))
                    for op in ops})
    return out


def reading(regime: Stated, use: str | None, certified: dict[str, Budget]) -> Stated:
    """What the backward of ``use`` reading ``regime`` states: the coefficient at a certified use, alongside its route premises."""
    if regime in REGIMES.values() and use in certified and certified[use].certified:
        return PRODUCT_SCALE_COEFFICIENT
    return regime


def _consumed(graph, assumptions, scales, solve_axes, routes) -> dict[str, tuple[Stated, ...]]:
    """Route premises actually read by the backward pass, as in `solve._op_rows_logging`. A forward dependency
    can end at a gradient stop. Only the existence of an upstream consumer matters, not its identity."""
    from .provenance import _gradient_flow
    if not routes:
        return {}
    flows, _, _, live, consumers = _gradient_flow(graph, assumptions, scales, solve_axes=solve_axes,
                                                 upstream_key=lambda _: True)
    out = {}
    for op, edges in flows.items():
        use = op.output.name
        if use in routes and use in live:
            logged = {r for t, readings in edges if consumers[t] for r in readings}
            if held := tuple(r for r in routes[use] if r in logged):
                out[use] = held
    return out


def records(graph, assumptions, scales, *, solve_axes=frozenset()
            ) -> tuple[tuple[Decided, ...], dict[str, tuple[Stated, ...]]]:
    """Both scales' certificates, one per outcome (undecided: their regime stays stated). Charge route premises
    only at live reads, including the auxiliary init pass of a training solve. Each scope contains the uses that
    scale certifies: a step-0 band never swaps a training regime."""
    from .provenance import trainable_upstream
    upstream = trainable_upstream(graph)
    candidates = {op.output.name for op in graph.ops
                  if op.param is not None and any(upstream[t.name] for t in op.inputs)}
    out, premises = [], {}
    for scale, regime in REGIMES.items():
        at_scale = replace(assumptions, gradient_scale=scale)
        found = budgets(graph, at_scale, solve_axes=solve_axes)
        routes = {use: b.premises for use, b in found.items() if b.premises}
        consumed = _consumed(graph, at_scale, scales, solve_axes, routes)
        for use, held in consumed.items():
            premises[use] = tuple(dict.fromkeys(premises.get(use, ()) + held))
        read = (candidates - routes.keys()) | consumed.keys()
        swapped = tuple(sorted(use for use, budget in found.items() if budget.certified))
        for outcome, certified in ((Decision.DERIVED, True), (Decision.UNDECIDED, False)):
            if reasons := list(dict.fromkeys(b.reason for use, b in found.items()
                                             if use in read and b.certified == certified)):
                tail = " (Gaussian draws; `init_law.stated` restates the regime under another law)" if certified else ""
                out.append(Decided(regime.name, outcome, "; ".join(reasons) + tail, at=swapped if certified else ()))
    return tuple(out), premises
