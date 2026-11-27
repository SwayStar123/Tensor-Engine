"""Propagate deviations from copy symmetry and their centered gradients."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

from . import rules
from .assumptions import EXACT_COPIES, Stated
from .exponents import Mono, message, mono_max, mono_min
from .errors import DerivationError
from .graph import Graph, Op, Tensor
from .primitives import differs_at_init, of
from .rules import Channel, ParamScales

COPY_DEVIATION = Stated(
    "copy deviation",
    "Copy-axis deviations at init propagate through each primitive's forward rule where it is linear in the deviating "
    "operand, its change rule elsewhere, a per-copy random parameter's draws read as a noise; a deviation at init "
    "then moves by at most twice its tensor's change, one exact at init is the change rules run on the deviations and "
    "per-copy updates, and every deviation is capped at its tensor's trained scale. Centered gradients use each "
    "primitive's "
    "Jacobian rule, and an op without one bounds them by the whole gradient (sound, loose where the copies' symmetry "
    "would make them smaller). Bounds are exact for affine and bilinear ops; activation-kink crossings assume bounded "
    "input density at each kink.")


@dataclass(frozen=True)
class Flow:
    """Copy-symmetry flow for one graph axis."""
    axis: str
    tensors: frozenset[str]
    derived: frozenset[str]
    exact: frozenset[str]
    per_copy: dict[str, bool]


def shared(op: Op, zero: bool = False) -> bool:
    """Whether op's parameter (if any) is identical along every axis at init: ``zero`` (zero there) or not drawn per
    entry (`primitives.differs_at_init`)."""
    return op.param is None or zero or not differs_at_init(op)


def exact_axes(graph: Graph) -> dict[str, frozenset[int]]:
    """The axes (positions) along which each tensor's slices are structurally exact copies in the first block at init,
    the graph's zero-init parameters zero (`Primitive.copy_flow`; `onset._blocks` also reads derive-time zeros)."""
    exact: dict[str, frozenset[int]] = {}
    for op in graph.ops:
        exact[op.output.name] = of(op).copy_flow(op, [exact.get(t.name, frozenset()) for t in op.inputs], shared(op))
    return exact


def computed(graph: Graph) -> dict[str, frozenset[int]]:
    """The exact copy axes of each tensor an op computed from copies, not created (an expand's new axes are a broadcast:
    bitwise identical whatever the arithmetic, `assumptions.EXACT_COPIES`)."""
    exact = exact_axes(graph)
    out = {}
    for op in graph.ops:
        axes = exact[op.output.name] - set(of(op).copy_axes(op, repeated=True))
        if axes:
            out[op.output.name] = axes
    return out


def exact_copies(graph: Graph) -> tuple[Stated, ...]:
    """The exact-arithmetic assumption on copies computed from copies (`computed`). Cancellations (`onset.cancelled`)
    are stated per parameter by `solve.derive_for`, where the optimizer says whether a residue acts."""
    return (EXACT_COPIES,) if computed(graph) else ()


def flows(graph: Graph) -> tuple[Flow, ...]:
    """The flows of the graph's copy axes with a tensor off the exact copies (nothing to propagate otherwise). Keyed by
    dim name, unlike the init copy sets (`exact_axes`): a mix with targets carries one stream's deviation from block
    l's index space into block l+1's, so index spaces would split it; every axis of the name joins the flow
    (docs/todo.md, task 99). Only equivariant ops derive a flow tensor (the deviation rules are theirs)."""
    names = dict.fromkeys(op.output.dims[j].name for op in graph.ops for j in of(op).copy_axes(op))
    streams: dict[str, list[str]] = {}       # stream start -> its update ops' outputs (the typical layer carries them)
    for op in graph.ops:
        if of(op).stream_role == "update":
            streams.setdefault(Graph.stream_of(op.output).name, []).append(op.output.name)
    out = []
    for axis in names:
        tensors = frozenset(name for name, t in graph.tensors.items() if any(d.name == axis for d in t.dims))
        per_copy, derived, sources = {}, set(), {}
        for op in graph.ops:
            near = op.output.name in tensors or any(t.name in tensors for t in op.inputs)
            if op.param is not None and near and any(d.name == axis for d in op.param.shape):
                per_copy[op.param.name] = per_copy.get(op.param.name, False) or differs_at_init(op)
        for op in graph.ops:
            name = op.output.name
            carried = any(t.name in tensors for t in op.inputs) or axis in {op.output.dims[j].name
                                                                             for j in of(op).copy_axes(op)}
            if name in tensors and of(op).equivariant_at(op) and carried:
                derived.add(name)
                sources[name] = [t.name for t in op.inputs if t.name in tensors] + streams.get(name, [])
        # the largest set closed under: exact sources, no per-copy parameter (one not indexed by the axis is shared)
        exact = set(derived)
        while broken := {name for name in exact if any(s not in exact for s in sources[name])
                         or ((p := graph.tensors[name].producer.param) is not None and per_copy.get(p.name, False))}:
            exact -= broken
        if tensors - exact:
            out.append(Flow(axis, tensors, frozenset(derived), frozenset(exact), per_copy))
    return tuple(out)


def inputs(graph: Graph, flow: Flow) -> list[Tensor]:
    """The graph inputs on the flow: no op derived them from the copies, so they deviate fully (their own scale)."""
    return [t for t in graph.tensors.values() if t.producer is None and t.name in flow.tensors]


def stream_updates(graph: Graph) -> dict[str, list[Tensor]]:
    """The residual-update outputs added to each stream."""
    residuals: dict[str, list[Tensor]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            residuals.setdefault(Graph.stream_of(op.output).name, []).append(op.output)
    return residuals


def deviation_dependencies(graph: Graph, flow: Flow, name: str,
                           residuals: dict[str, list[Tensor]]) -> tuple[frozenset[str], frozenset[str]]:
    """Trained tensor values and parameter updates read to establish one deviation in ``flow`` (``residuals``:
    `stream_updates`)."""
    values, params = set(), set()
    seen = set()
    pending = [graph.tensors[name]]
    while pending:
        tensor = pending.pop()
        if tensor.name in seen:
            continue
        seen.add(tensor.name)
        values.add(tensor.name)
        if tensor.name not in flow.derived or tensor.producer is None:
            continue
        op = tensor.producer
        values.update(t.name for t in op.inputs)
        pending.extend(t for t in op.inputs if t.name in flow.tensors)
        pending.extend(residuals.get(tensor.name, ()))
        if op.param is not None and op.param.name in flow.per_copy:
            params.add(op.param.name)
    return frozenset(values), frozenset(params)


def _rule_run(op: Op, xs: list, ins: list, q: ParamScales | None, ctx, flow: Flow, noise=None) -> list:
    """op's change rule run on the deviations ``ins`` (and q's ``mu``: a parameter deviation) along the flow's axis,
    under ``ctx``'s assumptions or a noise channel's (`rules.noise_assumptions`)."""
    from .solve import rule_delta     # cycle: solve imports this module
    ctx.assumptions = ctx.assumptions if noise is None else rules.noise_assumptions(ctx.assumptions, noise)
    ctx.channel, ctx.deviation_axis = Channel.DEVIATION, flow.axis
    ctx.emitted = {c: [] for c in Channel}
    return rule_delta(op, xs, ins, q, ctx) + ctx.emitted[Channel.DEVIATION]


@contextmanager
def _deviation_rule(op: Op, ctx, flow: Flow):
    """The deviation rules run: their claim readings kept apart and counted as op's change rule's
    (`solve._crossovers`), ``ctx``'s channel state restored after."""
    saved = (ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted, ctx.checking)
    try:
        with ctx.rule(op, "delta", kept_as=deviation_row(flow.axis)):
            yield
    finally:
        ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted, ctx.checking = saved


def linear_in(op: Op) -> frozenset:
    """The operands whose deviation op's forward rule carries: those op is linear in, the rest fixed
    (`Primitive.linear_inputs`: f(x_b) - f(x_bar) = f(x_b - x_bar)), and the one operand of a parameter-free affine op
    (`Primitive.affine`: f(x_b) - f(x_bar) = f(x_b - x_bar) - f(0), within f's forward scale at x_b - x_bar)."""
    single = of(op).affine and op.param is None and len(rules.operands(op)) == 1
    return frozenset(of(op).linear_inputs(op)) | ({0} if single else set())


def init_terms(op: Op, xs: list, inits: list, p: ParamScales | None, ctx, flow: Flow) -> list:
    """Terms of op's output deviation at init along the flow's axis, from the operands' init scales ``xs`` and init
    deviations ``inits`` (None: exact): a per-copy random parameter's draws, read as a noise (independent through every
    sum), and each operand's deviation through op's forward rule where `linear_in` (read as the forward pass reads its
    input), through its change rule elsewhere (first order)."""
    from .solve import rule_forward   # cycle: solve imports this module
    linear = linear_in(op)
    init = None if p is None else ParamScales(p.sigma, None, p.grown if p.mu is None else None)
    terms = []
    with _deviation_rule(op, ctx, flow):
        if op.param is not None and flow.per_copy.get(op.param.name, False):
            terms += _rule_run(op, xs, [None] * len(xs), ParamScales(p.sigma, p.sigma, init.grown), ctx, flow,
                               Channel.NOISE)
        curved = [None if i in linear else d for i, d in enumerate(inits)]
        if any(d is not None for d in curved):
            terms += _rule_run(op, xs, curved, init, ctx, flow)
        ctx.checking = False        # op's forward requirements are its own forward's, at the whole operands
        for i, d in enumerate(inits):
            if d is not None and i in linear:
                terms += rule_forward(op, [d if j == i else x for j, x in enumerate(xs)], p, ctx)
    return terms


def trained_terms(op: Op, xs: list, devs: list, p: ParamScales | None, update, ctx, flow: Flow) -> list:
    """Terms of the trained deviation of op's output, exact at init, along the flow's axis: op's change rule run on
    the operands' trained deviations ``devs`` and a per-copy parameter's ``update``."""
    per_copy = op.param is not None and op.param.name in flow.per_copy
    if all(d is None for d in devs) and (update is None or not per_copy):
        return []
    with _deviation_rule(op, ctx, flow):
        return _rule_run(op, xs, devs, None if p is None else ParamScales(p.sigma, update if per_copy else None,
                                                                          p.grown), ctx, flow)


DEVIATION_ROW = "deviation@"


def deviation_row(axis: str) -> str:
    """The quantity a deviation run along copy axis ``axis`` keeps its claim readings under (`solve._crossovers`)."""
    return DEVIATION_ROW + axis


def _swept(graph: Graph, flow: Flow, one_pass, ctx, sweeps: int | None, what: str) -> dict:
    """``one_pass(previous)`` iterated to its fixed point (a stream's deviation feeds its own blocks) within ``sweeps``
    (default `solve.MAX_STREAM_ITERATIONS`); one that does not settle unsettles ``ctx``."""
    from .solve import MAX_STREAM_ITERATIONS
    sweeps = MAX_STREAM_ITERATIONS if sweeps is None else sweeps
    dev: dict[Tensor, Mono | None] = {}
    for _ in range(sweeps):
        previous = dev
        dev = one_pass(previous)
        if dev == previous:
            return dev
    with message():
        ctx.unsettle(f"{what} along {flow.axis} did not reach a fixed point within {sweeps} sweeps; last state: {dev}")
    return dev


def _with_stream(op: Op, value, previous: dict, starts: dict):
    """op's deviation joined with its stream's updates' at the last sweep (None: exact)."""
    values = [v for v in (value, *(previous.get(r) for r in starts.get(op.output.name, ()))) if v is not None]
    return mono_max(values) if values else None


def init_deviations(graph: Graph, flow: Flow, fwd: dict, scales: dict, ctx, sweeps: int | None = None) -> dict:
    """Every flow tensor's deviation at init (`init_terms` at the init scales ``fwd``; None: exact): a graph input and a
    tensor no equivariant op derived deviate fully."""
    starts = stream_updates(graph)

    def one_pass(previous):
        dev: dict[Tensor, Mono | None] = {t: fwd[t] for t in inputs(graph, flow)}
        for op in graph.ops:
            out = op.output
            if out.name not in flow.tensors:
                continue
            if out.name in flow.exact:
                dev[out] = None
                continue
            if out.name not in flow.derived:
                dev[out] = fwd[out]
                continue
            operands = rules.operands(op)
            terms = init_terms(op, [fwd[t] for t in operands], [dev.get(t) for t in operands],
                               scales.get(op.param.name) if op.param else None, ctx, flow)
            dev[out] = _with_stream(op, mono_max(terms) if terms else None, previous, starts)
        return dev

    return _swept(graph, flow, one_pass, ctx, sweeps, "init copy deviations")


def deviation_of(op: Op, change, init, xs: list, devs: list, p, update, ctx, flow: Flow):
    """The trained deviation of op's output along the flow's axis (None: exact copies): one deviating at init
    (``init``) is that plus its change ``change`` since (|dx_b - dx_bar| <= 2 max_b |dx_b|); one exact at init is
    `trained_terms`'s."""
    if op.output.name not in flow.exact:
        return mono_max([v for v in (init, change) if v is not None])
    return mono_max(trained_terms(op, xs, devs, p, update, ctx, flow))


def deviations(graph: Graph, flow: Flow, trained: dict, change: dict, init: dict, scales: dict, updates: dict, ctx,
               sweeps: int | None = None) -> dict:
    """Tensor trained deviations along one copy flow at the trained scales ``trained``, changes ``change`` (None: none)
    and init deviations ``init`` (`init_deviations`), iterated to their fixed point within ``sweeps``."""
    return _swept(graph, flow, lambda previous: deviation_pass(graph, flow, trained, change, init, scales, updates, ctx,
                                                               previous), ctx, sweeps, "copy deviations")


def deviation_pass(graph: Graph, flow: Flow, trained: dict, change: dict, init: dict, scales: dict, updates: dict, ctx,
                   previous: dict) -> dict:
    """One sweep of `deviations`: each stream's deviation read at ``previous`` (the last sweep's)."""
    starts = stream_updates(graph)
    dev: dict[Tensor, Mono | None] = {t: trained[t] for t in inputs(graph, flow)}
    for op in graph.ops:
        if op.output.name not in flow.tensors:
            continue
        p = scales.get(op.param.name) if op.param else None
        operands = rules.operands(op)
        value = deviation_of(op, change.get(op.output), init.get(op.output),
                             [trained[t] for t in operands], [dev.get(t) for t in operands], p,
                             updates.get(op.param.name) if op.param else None, ctx, flow)
        value = _with_stream(op, value, previous, starts)
        # below the trained scale: |x_b - x_bar| <= 2 max_b |x_b|
        dev[op.output] = None if value is None else mono_min([value, trained[op.output]])
    return dev


# ----- gradients ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OpSymmetry:
    """Copy-axis state for one primitive's backward rule."""
    axes: tuple[frozenset[str], ...]
    devs: tuple[dict, ...]
    out_axes: frozenset[str]
    out_dev: dict
    out_scale: Mono
    centered: dict
    param_relative: dict
    invariance: frozenset


@dataclass(frozen=True)
class Symmetry:
    """Copy-axis state read by a backward pass."""
    flows: tuple[Flow, ...]
    deviations: dict
    relative: dict
    invariance: dict[str, frozenset]

    def axes(self, t: Tensor) -> frozenset[str]:
        return frozenset(f.axis for f in self.flows if t.name in f.tensors)

    def at(self, op: Op, out_scale: Mono, centered_part: dict) -> OpSymmetry:
        def devs(t):
            return {a: self.deviations[(t, a)] for a in self.axes(t)}
        name = op.param.name if op.param else None
        return OpSymmetry(tuple(self.axes(t) for t in op.inputs), tuple(devs(t) for t in op.inputs),
                          self.axes(op.output), devs(op.output), out_scale, centered_part,
                          {a: r for (p, a), r in self.relative.items() if p == name},
                          self.invariance.get(op.output.name, frozenset()))


def centered(primitive, op: Op, xs: list, grads: list, p, factor, a, sym: OpSymmetry) -> list[dict]:
    """Return the default centered VJPs for a primitive."""
    out = [{} for _ in op.inputs]
    for axis in sym.out_axes:
        part = sym.centered.get(axis)
        passed = None if part is None else rules.backward(op, xs, part, p, factor, a)
        dev = sym.out_dev.get(axis)
        rho = sym.param_relative.get(axis) if primitive.affine else (None if dev is None else dev - sym.out_scale)
        if (primitive.affine and rho is None and op.param is not None and op.param.zero_init
                and op.param.is_matrix and axis in sym.param_relative):
            raise DerivationError(f"{op.kind} {op.output.name}: centered gradient of zero-initialized per-copy weight "
                               f"{op.param.name} is undetermined before that weight has grown")
        for i, g in enumerate(grads):
            if axis in sym.axes[i] and g is not None:
                terms = ([] if passed is None else [passed[i]]) + ([] if rho is None else [g + rho])
                out[i][axis] = mono_max(terms) if terms else None
    for i, g in enumerate(grads):
        for axis in sym.axes[i] - sym.out_axes:
            out[i][axis] = g
    return out


def bilinear_centered(primitive, op: Op, xs: list, g, p, factor, a, sym: OpSymmetry):
    """Centered VJPs for a bilinear map: ``d(J_i(other) g) = J_i(other) dg + J_i(dother) g``."""
    grads = rules.backward(op, xs, g, p, factor, a)
    out = [{}, {}]
    for i, other in ((0, 1), (1, 0)):
        for axis in sym.axes[i]:
            part = sym.centered.get(axis)
            terms = [] if part is None else [rules.backward(op, xs, part, p, factor, a)[i]]
            dev = sym.devs[other].get(axis)
            if dev is not None:
                terms.append(grads[i] + dev - xs[other])
            out[i][axis] = mono_max(terms) if terms else None
    return grads, out
