"""Exchangeable copies: their deviation from the symmetric point, and the coefficient gradients that only it carries.

An ``expand`` copies a vector along new axes (`Primitive.copy_axes`). Each such axis has its own flow: the tensors whose
dims carry it (by name). At the axis' symmetric point, where every parameter indexed by it (a per-copy parameter, e.g. a
per-stream gate) is equal over its copies, every op of the flow that permutes with the copies (`Primitive.equivariant`)
gives equal slices, so each tensor on the flow is a copy-constant part plus a deviation that is first order in the
per-copy parameters' deviations: a perturbation, propagated by the ops' own change rules in `Channel.DEVIATION`
(`deviation_terms`). A per-copy parameter's random init part deviates as a fresh draw (`rules.noise_assumptions`), its
updates as updates; a tensor on the flow that no equivariant op derived from the copies (a slice of a projection, a
non-equivariant op's output) is taken fully deviating. The copies stay exact where nothing breaks the symmetry
(`Flow.exact`).

A loss gradient on the flow splits the same way (`Primitive.copy_backward`, `centered`): its centered part along the
axis. Where an op's backward annihilates the copy-constant part (a weighted read feeding a normalisation, a Sinkhorn
projection) the coefficient gradient is that centered part: first order in the values' deviation for a weighted read,
second order (the values' and the output gradient's) for a doubly-stochastic mixing. `onset` follows the per-copy
parameters' deviations over optimizer steps.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import rules
from .assumptions import GradientScale, Stated
from .exponents import Mono, mono_max
from .graph import Graph, Op, Tensor
from .primitives import of
from .rules import Channel, ParamScales

COPY_DEVIATION = Stated(
    "copy deviation",
    "copies (an expand's new axes, matched by name) deviate from their symmetric point only through the parameters "
    "indexed by the axis and the tensors along it that no equivariant op derived from the copies (taken fully "
    "deviating); the deviation is read to first order, by the change rules, and a gradient's centered part as the output "
    "gradient's centered part passed back plus the gradient times the relative deviation of what the op's Jacobian reads "
    "(the parameter of an affine op, else the output): an upper bound, exact for affine and bilinear ops")

UNDAMPED_STEPS = Stated(
    "undamped copy-breaking steps",
    "`copies.onset` takes a scale-invariant update (sign, Adam, Muon) at its full size whatever its gradient's size (its "
    "damping below the gradient, within reach): a gradient that is all deviation then gives an update that deviates "
    "fully. An update that shrinks with its gradient (SGD, or Adam with its damping at the gradient's scale) keeps the "
    "deviations at their init order")


@dataclass(frozen=True)
class Flow:
    """One copy axis (``axis``): the tensors carrying it, those whose deviation propagates from inputs on the flow or
    the copies themselves (``derived``), those that stay copies whatever the parameters (``exact``), and the parameters
    indexed by it (``per_copy``: name -> drawn at random at init)."""
    axis: str
    tensors: frozenset[str]
    derived: frozenset[str]
    exact: frozenset[str]
    per_copy: dict[str, bool]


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
                         or ((p := graph.tensors[name].producer.param) is not None and p.name in per_copy)}:
            exact -= broken
        if tensors - exact:
            out.append(Flow(axis, tensors, frozenset(derived), frozenset(exact), per_copy))
    return tuple(out)


def inputs(graph: Graph, flow: Flow) -> list[Tensor]:
    """The graph inputs on the flow: no op derived them from the copies, so they deviate fully (their own scale)."""
    return [t for t in graph.tensors.values() if t.producer is None and t.name in flow.tensors]


def deviation_terms(op: Op, xs: list, devs: list, p: ParamScales | None, update, ctx, flow: Flow) -> list:
    """Terms of the deviation of op's output along ``flow``'s axis: its change rule in `Channel.DEVIATION` (the axis in
    ``ctx.deviation_axis``) on the inputs' deviations ``devs`` (None: exact copies or off the flow) at the input scales
    ``xs``, with a per-copy parameter deviating by its random part (a fresh draw: `rules.noise_assumptions`) and by
    ``update`` (its updates' deviation, read with the update's own structure; None: none)."""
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
    if op.output.name in flow.exact:
        return None
    if op.output.name not in flow.derived:
        return out_scale
    return mono_max(deviation_terms(op, xs, devs, p, update, ctx, flow))


def deviations(graph: Graph, flow: Flow, scale: dict, scales: dict, updates: dict, ctx) -> dict:
    """Every tensor's deviation along the flow's axis (None: exact copies) at the tensor scales ``scale``, with the
    per-copy parameters' update deviations ``updates``, the streams' iterated to their fixed point (a stream start carries
    its blocks' outputs, as its change does)."""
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
    ctx.issues.append(f"copy deviations along {flow.axis} did not reach a fixed point within {MAX_STREAM_ITERATIONS} "
                      "sweeps")
    return dev


# ----- gradients ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OpSymmetry:
    """What `Primitive.copy_backward` reads for one op, per copy axis: the axes each input and the output carry, their
    deviations (axis -> scale, None: exact copies), the output's scale, the centered part of its gradient (axis -> scale,
    None: copy-constant), the per-copy parameter's deviation relative to its scale, and the loss's invariances of the
    output."""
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
    """The copies' state a backward pass reads (`solve._copy_symmetry`): the flows, every (tensor, axis) deviation, each
    (per-copy parameter, axis) relative deviation and every tensor's invariances (`onset.invariances`)."""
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

    def param_centered(self, op: Op, xs: list, g: Mono, centered_out: dict, activation: Mono, a) -> dict:
        """Per copy axis indexing a per-copy parameter, the centered part of its gradient (the output gradient times its
        activation): the output gradient's centered part, and the gradient times the relative deviation of an input on
        the flow that the activation reads (`rules.param_activation` probed)."""
        out = {}
        probe = Mono.of(probe=1)
        for f in self.flows:
            if op.param.name not in f.per_copy:
                continue
            part = centered_out.get(f.axis)
            terms = [] if part is None else [part + activation]
            for i, t in enumerate(op.inputs):
                dev = self.deviations.get((t, f.axis))
                moved = [x + probe if j == i else x for j, x in enumerate(xs)]
                if dev is not None and rules.param_activation(op, moved, a).get("probe"):
                    terms.append(g + activation + dev - xs[i])
            out[f.axis] = mono_max(terms) if terms else None
        return out


def centered(primitive, op: Op, xs: list, grads: list, p, factor, a, sym: OpSymmetry) -> list[dict]:
    """The generic centered parts of the gradients an op sends, per input and axis it carries (`Primitive.copy_backward`'s
    default; None: copy-constant): a reduction over the axis is taken fully deviating; else the output gradient's
    centered part passed back, plus the gradient times the relative deviation of the Jacobian (the per-copy parameter's
    for an affine op, else the output's: first order, `COPY_DEVIATION`)."""
    out = [{} for _ in op.inputs]
    for axis in sym.out_axes:
        part = sym.centered.get(axis)
        passed = None if part is None else primitive.backward(op, xs, part, p, factor, a)
        dev = sym.out_dev.get(axis)
        rho = sym.param_relative.get(axis) if primitive.affine else (None if dev is None else dev - sym.out_scale)
        for i, g in enumerate(grads):
            if axis in sym.axes[i] and g is not None:
                terms = ([] if passed is None else [passed[i]]) + ([] if rho is None else [g + rho])
                out[i][axis] = mono_max(terms) if terms else None
    for i, g in enumerate(grads):
        for axis in sym.axes[i] - sym.out_axes:
            out[i][axis] = g
    return out


# ----- over optimizer steps -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class CopyOnset:
    """Per parameter whose gradient the copies' deviation reduces, for optimizer steps k = 1, 2, ... until the deviations
    stop changing: ``grad[p]``, its gradient at theta_{k-1} read at init scale (the sums the steps align are not
    followed; None: identically zero), and ``deficit[p]``, how far that lies below the same reading with the copies fully
    deviating (``Mono`` 1: not below; None: zero). ``damped``: every update shrinks with its gradient (else a scale-invariant one does not,
    `UNDAMPED_STEPS`)."""
    grad: dict[str, tuple[Mono, ...]]
    deficit: dict[str, tuple[Mono, ...]]
    damped: bool


def onset(graph: Graph, derivation, optimizer, damped: bool = False) -> CopyOnset | None:
    """The per-copy parameters' deviations over optimizer steps from the init (random parts only): step k's update of a
    per-copy parameter deviates by its size times its gradient's relative centered part to the step's power
    (`Transform.copy_power`: 1/2 for a sign step), the size being the step's for a scale-invariant update and shrunk by
    the gradient's deficit below the derivation's (training scale, which its lr or damping is sized by) for one linear
    in the gradient (every one, with ``damped``, whose steps are then linear too). Each state's gradients are
    `solve.evaluate`'s with those deviations."""
    from . import solve
    from .param_geometry import param_geometry
    fs = flows(graph)
    if not fs:
        return None
    geometry = param_geometry(graph)
    full = {(name, f.axis): derivation.scales[name].mu for f in fs for name in f.per_copy}
    state: dict[tuple[str, str], Mono | None] = {key: None for key in full}
    a = replace(derivation.assumptions, gradient_scale=GradientScale.INIT)
    reference = solve.evaluate(graph, derivation.scales, a, derivation.evaluated_factors, copy_updates=full)
    readings = []
    for _ in range(solve.MAX_STREAM_ITERATIONS):
        d = solve.evaluate(graph, derivation.scales, a, derivation.evaluated_factors, copy_updates=state)
        readings.append(d)
        moved = dict(state)
        for (name, axis), part in d.param_centered.items():
            r = d.params.get(name)
            if r is None or part is None or not graph.params[name].trainable:
                continue
            param = graph.params[name]
            linear = damped or optimizer.noise_powers(param, geometry[name])[0]
            size = r.mu + (r.grad - derivation.params[name].grad if linear else Mono())
            power = 1 if damped else optimizer.transform_for(param, geometry[name]).copy_power(len(readings) == 1)
            step = size + (part - r.grad) * power
            moved[(name, axis)] = step if state[(name, axis)] is None else state[(name, axis)].max(step)
        if moved == state:
            break
        state = moved
    else:
        raise RuntimeError(f"copies.onset: the per-copy deviations did not reach a fixed point: {state}")
    def grad(d, name):
        r = d.params.get(name)
        return None if r is None else r.grad
    names = [name for name, r in reference.params.items() if any(grad(d, name) != r.grad for d in readings)]
    return CopyOnset({name: tuple(grad(d, name) for d in readings) for name in names},
                     {name: tuple(None if grad(d, name) is None else grad(d, name) - reference.params[name].grad
                                  for d in readings) for name in names}, damped)
