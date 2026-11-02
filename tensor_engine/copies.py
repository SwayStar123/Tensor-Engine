"""Propagate deviations from copy symmetry and their centered gradients."""
from __future__ import annotations

from dataclasses import dataclass, field

from . import rules
from .assumptions import EXACT_COPIES, Stated
from .exponents import Mono, mono_max
from .errors import DerivationError
from .graph import Graph, Op, Tensor
from .primitives import of
from .rules import Channel, ParamScales

COPY_DEVIATION = Stated(
    "copy deviation",
    "Copy-axis deviations propagate through primitive deviation rules; centered gradients use each primitive's "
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


def exact_axes(graph: Graph) -> dict[str, frozenset[str]]:
    """Copy axes that are structurally exact at each tensor in the given graph prefix."""
    exact: dict[str, frozenset[str]] = {}
    for op in graph.ops:
        exact[op.output.name] = of(op).copy_flow(
            op, [exact.get(t.name, frozenset()) for t in op.inputs])
    return exact


def computed(graph: Graph) -> dict[str, frozenset[str]]:
    """The exact copy axes of each tensor an op computed from copies, not created (an expand's new axes are a broadcast:
    bitwise identical whatever the arithmetic, `assumptions.EXACT_COPIES`)."""
    exact = exact_axes(graph)
    out = {}
    for op in graph.ops:
        axes = exact[op.output.name] - {op.output.dims[j].name for j in of(op).copy_axes(op)}
        if axes:
            out[op.output.name] = axes
    return out


def exact_copies(graph: Graph) -> tuple[Stated, ...]:
    """The exact-arithmetic assumption on copies computed from copies (`computed`). Cancellations (`onset.cancelled`)
    are stated per parameter by `solve.derive_for`, where the optimizer says whether a residue acts."""
    return (EXACT_COPIES,) if computed(graph) else ()


def flows(graph: Graph) -> tuple[Flow, ...]:
    """The flows of the graph's copy axes with a tensor off the exact copies (nothing to propagate otherwise)."""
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
                random = not op.param.zero_init and not of(op).constant_param
                per_copy[op.param.name] = per_copy.get(op.param.name, False) or random
        for op in graph.ops:
            name = op.output.name
            carried = any(t.name in tensors for t in op.inputs) or axis in {op.output.dims[j].name
                                                                             for j in of(op).copy_axes(op)}
            if name in tensors and of(op).equivariant_at(op) and carried:
                derived.add(name)
                sources[name] = [t.name for t in op.inputs if t.name in tensors] + streams.get(name, [])
        exact = set(derived)            # the largest set closed under: exact sources, no per-copy parameter
        while broken := {name for name in exact if any(s not in exact for s in sources[name])
                         or ((p := graph.tensors[name].producer.param) is not None and per_copy[p.name])}:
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


def deviation_terms(op: Op, xs: list, devs: list, p: ParamScales | None, update, ctx, flow: Flow) -> list:
    """Return primitive deviation terms for one copy flow."""
    per_copy = op.param is not None and op.param.name in flow.per_copy
    none = [None] * len(devs)
    parts = [(ctx.assumptions, devs, update if per_copy else None),
             (rules.noise_assumptions(ctx.assumptions, Channel.NOISE), none,
              p.sigma if per_copy and flow.per_copy[op.param.name] else None)]
    saved, terms = (ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted), []
    try:
        for assumptions, ins, deviation in parts:
            if deviation is None and all(d is None for d in ins):
                continue
            ctx.assumptions, ctx.channel, ctx.deviation_axis = assumptions, Channel.DEVIATION, flow.axis
            ctx.emitted = {c: [] for c in Channel}
            q = None if p is None else ParamScales(p.sigma, deviation, p.grown)
            terms += rules.delta(op, xs, ins, q, ctx) + ctx.emitted[Channel.DEVIATION]
    finally:
        ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted = saved
    return terms


def deviation_of(op: Op, out_scale, xs: list, devs: list, p, update, ctx, flow: Flow):
    """The deviation of op's output along the flow's axis (None: exact copies); a fully deviating tensor's is its own
    ``out_scale``."""
    # ``flow.exact`` describes initialization.  A deterministic parameter can
    # subsequently acquire a per-copy update, and an init-exact downstream op
    # can receive a deviation produced that way.
    per_copy_update = op.param is not None and op.param.name in flow.per_copy and update is not None
    if op.output.name in flow.exact and not per_copy_update and all(d is None for d in devs):
        return None
    if op.output.name not in flow.derived:
        return out_scale
    return mono_max(deviation_terms(op, xs, devs, p, update, ctx, flow))


def deviations(graph: Graph, flow: Flow, scale: dict, scales: dict, updates: dict, ctx) -> dict:
    """Return tensor deviations along one copy flow."""
    starts: dict[str, list[Tensor]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            starts.setdefault(Graph.stream_of(op.output).name, []).append(op.output)
    from .solve import MAX_STREAM_ITERATIONS
    dev: dict[Tensor, Mono | None] = {t: scale[t] for t in inputs(graph, flow)}
    for _ in range(MAX_STREAM_ITERATIONS):
        previous = dict(dev)
        for op in graph.ops:
            if op.output.name not in flow.tensors:
                continue
            p = scales.get(op.param.name) if op.param else None
            value = deviation_of(op, scale[op.output], [scale[t] for t in op.inputs], [dev.get(t) for t in op.inputs],
                                 p, updates.get(op.param.name) if op.param else None, ctx, flow)
            values = [v for v in (value, *(previous.get(r) for r in starts.get(op.output.name, ()))) if v is not None]
            dev[op.output] = mono_max(values) if values else None
        if dev == previous:
            return dev
    ctx.issues.append(f"copy deviations along {flow.axis} did not reach a fixed point within "
                      f"{MAX_STREAM_ITERATIONS} sweeps; last state: {dev}")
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
    attained: bool = False          # `Symmetry.attained`
    # an update of a `Symmetry.radial` stream: the later streams' write terms its radial sum adds (None: not radial)
    radial: tuple[Mono, ...] | None = None


@dataclass(frozen=True)
class Symmetry:
    """Copy-axis state read by a backward pass. ``attained``: the attained reading, which leaves out the terms copy
    backprop keeps only as stated upper bounds (a mixing's marginal defects, contracting in its iteration count:
    `MixingBound.contracting`) and the centered contributions of the ``distant`` edges ((consumer output, input index):
    readers of a stream outside its block, whose gradient deviation the stream's updates forget geometrically,
    `distant_reads`). ``radial``: the streams read only through scale-invariant readers,
    each with the streams it continues into (`radial_streams`)."""
    flows: tuple[Flow, ...]
    deviations: dict
    relative: dict
    invariance: dict[str, frozenset]
    radial: dict[str, tuple[str, ...]] = field(default_factory=dict)
    distant: frozenset[tuple[str, int]] = frozenset()
    attained: bool = False

    def axes(self, t: Tensor) -> frozenset[str]:
        return frozenset(f.axis for f in self.flows if t.name in f.tensors)

    def at(self, op: Op, out_scale: Mono, centered_part: dict, radial: tuple[Mono, ...] | None = None) -> OpSymmetry:
        def devs(t):
            return {a: self.deviations[(t, a)] for a in self.axes(t)}
        name = op.param.name if op.param else None
        return OpSymmetry(tuple(self.axes(t) for t in op.inputs), tuple(devs(t) for t in op.inputs),
                          self.axes(op.output), devs(op.output), out_scale, centered_part,
                          {a: r for (p, a), r in self.relative.items() if p == name},
                          self.invariance.get(op.output.name, frozenset()), self.attained, radial)


def radial_streams(graph: Graph, kinds: dict[str, frozenset]) -> dict[str, tuple[str, ...]]:
    """The streams (start names) whose every update is a linear transport plus a write (`Primitive.radial_terms`) and
    whose every reader other than their updates' stream slot is scale-invariant for it (`SCALE` among its operand's
    invariances, ``kinds``: `onset.invariances`) or starts another such stream from its final state, each with every
    stream it continues into (forks included, once each). A start op is a step of the chain (identity transport, no
    write; a fork is the map x -> (x, x) onto the product state), so scaling the chain from a block on with every later
    write leaves the loss unchanged, and the gradient's radial part is minus all later writes' terms
    (claims.RADIAL_STREAM_GRADIENT). Exact for exactly scale-invariant readers; a norm with eps > 0 is so only up to its
    relative eps (eps / mean square). A loss input or a returned output reads its scale."""
    from .primitives.base import ANY, SCALE
    updates = stream_updates(graph)
    readers: dict[str, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            readers.setdefault(t.name, []).append((op, i))
    outputs = {t.name for t in (*graph.loss_inputs, *graph.return_inputs)}
    radial: dict[str, tuple[str, ...]] = {}
    for start in reversed(list(updates)):
        own = {u.name for u in updates[start]}
        final = updates[start][-1].name
        ok = (all(of(u.producer).radial_terms(u.producer) is not None for u in updates[start])
              and not outputs & {start, *own})
        after: dict[str, None] = {}
        for tensor in [start, *own]:
            for op, i in readers.get(tensor, ()):
                if op.output.name in own and i == 0:
                    continue
                if of(op).stream_role == "start":
                    ok = ok and tensor == final and op.output.name in radial
                    if ok:
                        after.update(dict.fromkeys((op.output.name, *radial[op.output.name])))
                    continue
                kinds_in = of(op).invariance(op, kinds[op.output.name], [frozenset()] * len(op.inputs))[i]
                ok = ok and bool(kinds_in & {ANY, SCALE})
        if ok:
            radial[start] = tuple(after)
    return radial


def distant_reads(graph: Graph) -> frozenset[tuple[str, int]]:
    """The (consumer output, input index) edges reading a stream tensor outside the stream's block, for streams whose
    every update forgets copy deviations: it transports the stream by a mixing that contracts them geometrically per
    block (its `Primitive.mixing_bound` over one of its axes is `MixingBound.contracting`), so a deviation entering
    the stream away from a block (its final readers' gradient deviation) is forgotten at a typical block."""
    from .roles import blocks
    out = set()
    updates = stream_updates(graph)
    for block in blocks(graph).values():
        own = updates.get(block.stream.name, [])
        if not own or not all(any((bound := of(u.producer).mixing_bound(u.producer, d.name)) is not None
                                      and bound.contracting for d in u.dims) for u in own):
            continue
        tensors = {block.stream.name} | {u.name for u in own}
        inside = {op.output.name for op in block.ops}
        out |= {(op.output.name, i) for op in graph.ops if op.output.name not in inside
                for i, t in enumerate(op.inputs) if t.name in tensors}
    return frozenset(out)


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
