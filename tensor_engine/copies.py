"""Propagate deviations from copy symmetry and their centered gradients."""
from __future__ import annotations

from dataclasses import dataclass

from . import rules
from .assumptions import EXACT_COPIES, Stated
from .exponents import Mono, message, mono_max
from .errors import DerivationError
from .graph import Graph, Op, Tensor
from .primitives import differs_at_init, of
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


@dataclass(frozen=True)
class Written:
    """`scale_free`'s entry of a stream."""
    after: tuple[str, ...]      # the starts whose updates write into it afterwards: itself, then those continuing it
    per_copy: bool              # every read of them ignores each copy's scale (none only the streams' joint scale)


def scale_free(graph: Graph, flow: Flow) -> dict[str, Written]:
    """By stream start derived on ``flow`` whose scale no read outside the blocks sees along the flow's axis, its
    `Written`. No loss reads its tensors, and every op reading them but its updates' own (input 0) continues the stream
    (a stream start keeping its input's value, of such a stream), ignores a rescaling of each copy
    (`_ignores_copy_scales`), or ignores the stream's scale (`SCALE`) and sends the loss a gradient through those
    updates' other inputs alone (a read inside a block). To first order in the copies' deviation."""
    from . import rule_memo
    from .onset import eps_dominated, invariances       # cycle: onset imports this module
    from .primitives.base import SCALE

    def compute():
        updates = stream_updates(graph)
        streams = {start: (start, *(t.name for t in outputs)) for start, outputs in updates.items()
                   if all(name in flow.derived for name in (start, *(t.name for t in outputs)))}
        of_stream = {name: start for start, names in streams.items() for name in names}
        along = {name: frozenset(k for k, d in enumerate(graph.tensors[name].dims) if d.name == flow.axis)
                 for name in of_stream}
        dominated = frozenset(eps_dominated(graph))
        kinds = invariances(graph, along, dominated).kinds
        reads = [(op, i, of_stream[t.name]) for op in graph.ops for i, t in enumerate(op.inputs)
                 if t.name in of_stream and not (i == 0 and of(op).stream_role == "update")]
        continues = {(id(op), i) for op, i, _ in reads
                     if of(op).stream_role == "start" and i in of(op).value_preserving_inputs(op)}
        after = {start: sorted(op.output.name for op, i, s in reads if s == start and (id(op), i) in continues)
                 for start in streams}

        def chain(start):
            return (start, *(later for name in after[start] for later in chain(name)))
        seen = {of_stream[t.name] for t in graph.loss_inputs if t.name in of_stream}      # a loss on the stream itself
        free = {start for start in streams if start not in seen and all(later in streams for later in chain(start))}
        joint = set()               # the streams with a read admitted by their joint scale alone
        for op, i, start in reads:
            if start not in free or (id(op), i) in continues:
                continue
            copied = [along.get(t.name, frozenset()) for t in op.inputs]
            read = of(op).operand_invariances(op, kinds[op.output.name], copied)
            if _ignores_copy_scales(op, i, copied, read, dominated):
                continue
            gates = {id(t.producer) for later in chain(start) for t in updates[later]}
            if SCALE in read[i] and _reaches_loss_through(graph, op, gates):
                joint.add(start)
            else:
                free.discard(start)
        return {start: Written(chain(start), not joint & set(chain(start)))
                for start in free if all(later in free for later in chain(start))}
    return rule_memo.once(("scale free streams", graph, flow.axis), graph, compute)


def written_after(graph: Graph, op: Op, axis: str) -> tuple[Written, tuple[Op, ...]] | None:
    """For a stream update ``op`` of a stream `scale_free` along ``axis``: its `Written` and the updates writing into
    the stream afterwards (None: not such a stream). What `Symmetry.writes` holds, at the sweep's scales."""
    flow = next((flow for flow in flows(graph) if flow.axis == axis), None)
    found = None if flow is None else scale_free(graph, flow).get(Graph.stream_of(op.output).name)
    if found is None:
        return None
    updates = stream_updates(graph)
    return found, tuple(t.producer for later in found.after for t in updates[later])


def _ignores_copy_scales(op: Op, index: int, copied: list[frozenset[int]], read: list[frozenset],
                         dominated: frozenset[str]) -> bool:
    """Whether the loss ignores, through ``op``'s read of input ``index``, a rescaling of each of its slices along the
    axes ``copied[index]`` (``read``: the operands' invariances there): it ignores the input (`ANY`); or the op acts
    slice by slice along them and its output ignores the input's scale (`Primitive.local_along`, its own `SCALE`: a
    norm per copy); or the input multiplies a factor indexed by them (`Primitive.multiplicative_inputs`,
    `axis_links`), of which the rescaling is a change, and the loss ignores that factor (`ANY`: a mix of copies read up
    to a rescaling)."""
    from .primitives.base import ANY, SCALE, linked_slots
    primitive, t = of(op), op.inputs[index]
    if ANY in read[index]:
        return True
    own = primitive.operand_invariances(op, frozenset(), [frozenset()] * len(op.inputs))[index]
    if (op.output.name not in dominated and SCALE in own
            and all(primitive.local_along(op, t.dims[k], index) is True for k in copied[index])):
        return True
    linked = linked_slots(op, primitive.axis_links(op))
    return any(value == index and ANY in read[factor]
               and all(any(slot[:2] == ("in", factor) for slot in linked.get(("in", index, k), ()))
                       for k in copied[index])
               for value, factor in primitive.multiplicative_inputs(op))


def _reaches_loss_through(graph: Graph, op: Op, gates: set[int]) -> bool:
    """Whether every path from ``op``'s output to a loss that carries a gradient (`backward_cuts`) passes one of the
    ops ``gates`` (by id)."""
    from .primitives.base import backward_cuts
    losses = {t.name for t in graph.loss_inputs}
    seen, pending = {op.output.name}, [op.output.name]
    while pending:
        name = pending.pop()
        if name in losses:
            return False
        for user in graph.ops:
            cuts = backward_cuts(user)[0]
            carried = any(t.name == name and not cut for t, cut in zip(user.inputs, cuts))
            if carried and id(user) not in gates and user.output.name not in seen:
                seen.add(user.output.name)
                pending.append(user.output.name)
    return True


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
    from .solve import rule_delta     # cycle: solve imports this module
    per_copy = op.param is not None and op.param.name in flow.per_copy
    none = [None] * len(devs)
    # (the noise channel whose assumptions the part reads, or None for the context's own)
    parts = [(None, devs, update if per_copy else None),
             (Channel.NOISE, none, p.sigma if per_copy and flow.per_copy[op.param.name] else None)]
    saved, terms = (ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted), []
    # the change rule run on the deviations: its requirements are op's change rule's, its claim readings kept apart and
    # counted as that rule's (`solve._crossovers`)
    try:
        with ctx.rule(op, "delta", kept_as=deviation_row(flow.axis)):
            for noise, ins, deviation in parts:
                if deviation is None and all(d is None for d in ins):
                    continue
                assumptions = saved[0] if noise is None else rules.noise_assumptions(saved[0], noise)
                ctx.assumptions, ctx.channel, ctx.deviation_axis = assumptions, Channel.DEVIATION, flow.axis
                ctx.emitted = {c: [] for c in Channel}
                q = None if p is None else ParamScales(p.sigma, deviation, p.grown)
                terms += rule_delta(op, xs, ins, q, ctx) + ctx.emitted[Channel.DEVIATION]
    finally:
        ctx.assumptions, ctx.channel, ctx.deviation_axis, ctx.emitted = saved
    return terms


DEVIATION_ROW = "deviation@"


def deviation_row(axis: str) -> str:
    """The quantity a deviation run along copy axis ``axis`` keeps its claim readings under (`solve._crossovers`)."""
    return DEVIATION_ROW + axis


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


def deviations(graph: Graph, flow: Flow, scale: dict, scales: dict, updates: dict, ctx,
               sweeps: int | None = None) -> dict:
    """Return tensor deviations along one copy flow, iterated to their fixed point (a stream's deviation feeds its own
    blocks) within ``sweeps`` (default `solve.MAX_STREAM_ITERATIONS`); one that does not settle unsettles ``ctx``."""
    from .solve import MAX_STREAM_ITERATIONS
    sweeps = MAX_STREAM_ITERATIONS if sweeps is None else sweeps
    dev: dict[Tensor, Mono | None] = {}
    for _ in range(sweeps):
        previous = dev
        dev = deviation_pass(graph, flow, scale, scales, updates, ctx, previous)
        if dev == previous:
            return dev
    with message():
        ctx.unsettle(f"copy deviations along {flow.axis} did not reach a fixed point within {sweeps} sweeps; last "
                     f"state: {dev}")
    return dev


def deviation_pass(graph: Graph, flow: Flow, scale: dict, scales: dict, updates: dict, ctx, previous: dict) -> dict:
    """One sweep of `deviations`: each stream's deviation read at ``previous`` (the last sweep's)."""
    starts: dict[str, list[Tensor]] = {}
    for op in graph.ops:
        if of(op).stream_role == "update":
            starts.setdefault(Graph.stream_of(op.output).name, []).append(op.output)
    dev: dict[Tensor, Mono | None] = {t: scale[t] for t in inputs(graph, flow)}
    for op in graph.ops:
        if op.output.name not in flow.tensors:
            continue
        p = scales.get(op.param.name) if op.param else None
        operands = rules.operands(op)
        value = deviation_of(op, scale[op.output], [scale[t] for t in operands], [dev.get(t) for t in operands],
                             p, updates.get(op.param.name) if op.param else None, ctx, flow)
        values = [v for v in (value, *(previous.get(r) for r in starts.get(op.output.name, ()))) if v is not None]
        dev[op.output] = mono_max(values) if values else None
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
    writes: dict        # a stream update's: by axis its stream is `scale_free` along, `Symmetry.writes`' entry


@dataclass(frozen=True)
class Symmetry:
    """Copy-axis state read by a backward pass."""
    flows: tuple[Flow, ...]
    deviations: dict
    relative: dict
    invariance: dict[str, frozenset]
    writes: dict[tuple[str, str], tuple]    # (`scale_free` stream start, axis) -> the updates writing into it
                                            # afterwards (`Written.after`), as (op, its inputs' scales, its factor)

    def axes(self, t: Tensor) -> frozenset[str]:
        return frozenset(f.axis for f in self.flows if t.name in f.tensors)

    def at(self, op: Op, out_scale: Mono, centered_part: dict) -> OpSymmetry:
        def devs(t):
            return {a: self.deviations[(t, a)] for a in self.axes(t)}
        name = op.param.name if op.param else None
        start = Graph.stream_of(op.output).name if of(op).stream_role == "update" else None
        return OpSymmetry(tuple(self.axes(t) for t in op.inputs), tuple(devs(t) for t in op.inputs),
                          self.axes(op.output), devs(op.output), out_scale, centered_part,
                          {a: r for (p, a), r in self.relative.items() if p == name},
                          self.invariance.get(op.output.name, frozenset()),
                          {a: found for (s, a), found in self.writes.items() if s == start})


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
