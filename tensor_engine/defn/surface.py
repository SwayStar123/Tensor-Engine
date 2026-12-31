"""The torch function a model calls for a primitive (`Primitive.surface`) and the trace of a call to it
(`Primitive.trace`): its arguments bound by name to the kind's graph builder, the op checked against its Defn term."""
from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any

from ..activations import resolve
from ..exponents import same_type
from . import term
from .memo import term_for

ROLES = {term.BATCH: "batch", term.POSITION: "pos", term.KEY: "pos", term.ENTRIES: "pos", term.FEATURE: "feat"}


@dataclass(frozen=True)
class Surface:
    """A torch function bound to its kind's builder; every argument not named below is passed by its name, one value
    in every build."""
    function: str                                   # its dotted path
    tensors: tuple[str, ...] = ()                   # the op's inputs (one defaulting to None optional)
    param: tuple[str, str] | None = None            # (argument, builder argument) of the parameter it reads directly
    dims: tuple[tuple[str, int], ...] = ()          # (builder argument, axis) of a dim off that parameter's shape
    axes: tuple[tuple[str, str, int], ...] = ()     # (builder argument, tensor, axis) of a dim off a feature axis
    fixed: tuple[tuple[str, Any], ...] = ()         # builder arguments the call fixes
    leading: tuple[str, ...] = ()                   # roles the function hard-codes on its tensors' first axes
    trailing: tuple[str, ...] = ()                  # ... and on their last axes
    numeric: tuple[str, ...] = ()                   # read through their law over the builds (`_Builder.numeric`)
    held: tuple[str, ...] = ()                      # held at their default: a call changing one is refused
    sizes: tuple[str, ...] = ()                     # ints read as the dim of their values over the builds
    counts: tuple[str, ...] = ()                    # ints kept where constant over the builds, else as `sizes`
    pairs: str | None = None                        # pairwise tensor whose pair counts are the builder's keys, queries
    mask: str | None = None                         # argument naming the mask law of those pairs (None: "none")
    spans: tuple[int, ...] = ()                     # output axes one use of the parameter spans beside its features
    keeps: str | None = None                        # tensor whose traced axes the output keeps (read in storage order)

    def resolve(self):
        return resolve(self.function)

    @property
    def traced(self) -> tuple[str, ...]:
        """The arguments read as traced values: its tensors and its parameter."""
        return self.tensors + (() if self.param is None else self.param[:1])


def numeric_args(primitive):
    """Position, keyword and default of each scalable constant in the executed signature."""
    surface = primitive.surface if primitive is not None else None
    if not surface or not surface.numeric:
        return {}
    params = _signature(surface.resolve()).parameters
    return {name: (tuple(params).index(name), name, params[name].default) for name in surface.numeric}


def trace(primitive, builder, node):
    """The frontend's `Value` of traced call ``node`` of ``primitive.surface``'s function."""
    from ..errors import FrontendError
    from ..frontend import Value
    from ..primitives.base import MASKED, PairCounts, visible_counts
    surface = primitive.surface
    function = surface.resolve()
    signature = _signature(function)
    parameters = signature.parameters
    arguments = signature.bind(*node.args, **node.kwargs)
    arguments.apply_defaults()
    read = {name: builder.val(arguments.arguments[name]) for name in surface.traced}
    kwargs, values = dict(surface.fixed), {}
    for name in surface.tensors:
        value = read[name]
        if value is None and parameters[name].default is None:
            kwargs[name] = None
            continue
        if not isinstance(value, Value) or value.tensor is None:
            raise FrontendError(f"{node.name}: {function.__name__}'s {name} must be a traced tensor")
        kwargs[name], values[name] = value.tensor, value
    if surface.param is not None:
        name, into = surface.param
        weight = read[name]
        if not (isinstance(weight, Value) and weight.kind == "param" and weight.parameter_map is None):
            raise FrontendError(f"{node.name}: {function.__name__}'s {name} must be a parameter used directly")
        builder.record_param(weight.param, builder.params[0][weight.param])
        kwargs[into] = weight.param
        kwargs["zero_init"] = builder.is_zero(weight.param)
        shapes = [tuple(params[weight.param].shape) for params in builder.params]
        kwargs |= {into: builder.dim(*(shape[axis] for shape in shapes)) for into, axis in surface.dims}
    for into, name, axis in surface.axes:
        found = values[name].axes[axis] if -len(values[name].axes) <= axis < len(values[name].axes) else None
        if found is None or found.role != "feat":
            raise FrontendError(f"{node.name}: {function.__name__}'s {name} must have a feature axis at {axis}")
        kwargs[into] = found.dim
    for index, (name, parameter) in enumerate(parameters.items()):
        if name in surface.numeric:
            kwargs[name] = builder.numeric(node, name)
        elif name not in surface.traced:
            position = None if parameter.kind == parameter.KEYWORD_ONLY else index
            found = builder.literal(node, position, name, parameter.default)
            constant = all(same_type(v, found[0]) and v == found[0] for v in found[1:])
            if name in surface.sizes + surface.counts and any(v is not None for v in found):
                if not all(type(v) is int and v > 0 for v in found):
                    raise FrontendError(f"{node.name}: {function.__name__}'s {name} must be positive integers, not "
                                        f"{found}")
                if name in surface.sizes or not constant:
                    kwargs[name] = builder.dim(*found)
                    continue
            if not constant:
                raise FrontendError(f"{node.name}: {function.__name__}'s {name} differs between builds")
            if name not in surface.held:
                kwargs[name] = found[0]
            elif found[0] != parameter.default:
                raise FrontendError(f"{node.name}: {function.__name__}'s {name} is held at {parameter.default!r}")
    if surface.pairs is not None:
        # the masked pairs' visible counts, else every query (the first key's column) and the mask law's longest row
        source = arguments.arguments[surface.pairs]
        query_sizes, key_sizes = builder.sizes(source, -2), builder.sizes(source, -1)
        mask = "none" if surface.mask is None else kwargs[surface.mask]
        shown = visible_counts(values[surface.pairs].tensor, MASKED) or PairCounts(
            builder.visible_keys(node, mask, query_sizes, key_sizes), builder.factor(*query_sizes))
        kwargs |= {"keys": shown.keys, "queries": shown.queries}
    kwargs.setdefault("name", node.name)
    op = getattr(builder.g, primitive.kind)(**kwargs).producer
    reads = _reads(primitive, op, node, values)
    if op.param is not None:
        _check_param(builder, node, op, shapes)
    axes = _axes(term_for(primitive, op), reads, node.name) if surface.keeps is None else _kept(
        primitive, op, node, values[surface.keeps])
    if op.param is not None:        # the traced use count replaces the builder's estimate from the graph
        spans = {k % len(axes) for k in surface.spans}
        counts = builder.use_counts(node.name, tuple(k for k, a in enumerate(axes) if a.role == "feat" or k in spans))
        op.attrs["uses"] = builder.factor(*counts)
        builder.g.base_uses[op.output.name] = counts[0]
    return Value(op.output, axes)


def _signature(function) -> inspect.Signature:
    signature = inspect.signature(function)
    if any(p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD) for p in signature.parameters.values()):
        raise TypeError(f"{function.__name__}: a surface binds named arguments only")
    return signature


def _reads(primitive, op, node, values) -> list:
    """(term labels, traced axes) of each traced argument at every Input of the op's term reading its tensor, in the
    surface's argument order, each traced as the term reads it."""
    from ..errors import FrontendError
    leaves = [leaf for leaf in term.walk(term_for(primitive, op).out) if isinstance(leaf, term.Input)]
    surface, reads = primitive.surface, []
    for name, value in values.items():
        roles = tuple(axis.role for axis in value.axes)
        if roles[:len(surface.leading)] != surface.leading or roles[len(roles) - len(surface.trailing):] != surface.trailing:
            raise FrontendError(f"{node.name}: {surface.resolve().__name__}'s {name} must lead with {surface.leading} "
                                f"and end with {surface.trailing}, not {roles}")
        for leaf in leaves:
            if op.inputs[leaf.index] is not value.tensor:
                continue
            # a position bound from the executed layout (`term.positions`' later axes) is no position the term reads
            wanted = tuple(None if label == term.UNPLACED or label.sort == term.POSITION and label.width is not None
                           else ROLES.get(label.sort) for label in leaf.labels)
            traced = roles if surface.keeps is None else value.storage_axes
            if wanted != traced:
                raise FrontendError(f"{node.name}: {primitive.kind} reads its {name} as {wanted}, not the traced "
                                    f"{traced}")
            reads.append((leaf.labels, value.axes))
    return reads


def _kept(primitive, op, node, value) -> list:
    """The kept tensor's axes, where the output's labels are those of the term's every read of it."""
    from ..errors import FrontendError
    defn = term_for(primitive, op)
    leaves = {leaf.labels for leaf in term.walk(defn.out)
              if isinstance(leaf, term.Input) and op.inputs[leaf.index] is value.tensor}
    if leaves != {defn.out.labels}:
        raise FrontendError(f"{node.name}: {primitive.kind}'s output is not laid out as its {primitive.surface.keeps}")
    return list(value.axes)


def _axes(defn, reads, node: str) -> list:
    """The output's axis per out label: the axis of the first argument carrying it (its lineage); a label no leaf of
    the term reads is the op's own (a broadcast, a parameter's dim), a fresh axis of its sort."""
    from ..errors import FrontendError
    from ..frontend import Axis
    read = {label for leaf in term.walk(defn.out) if isinstance(leaf, term.Input) for label in leaf.labels}
    axes = []
    for out in defn.out.labels:
        found = next((traced[j] for labels, traced in reads for j, label in enumerate(labels) if label == out), None)
        if found is None and out not in read and out.sort in ROLES:
            found = Axis(ROLES[out.sort], out.dim if out.sort == term.FEATURE else None)
        if found is None:
            raise FrontendError(f"{node}: its output's {out.name} is no traced argument's axis")
        axes.append(found)
    return axes


def _check_param(builder, node, op, shapes) -> None:
    from ..errors import FrontendError
    sizes = {dim: built for built, dim in builder.dims.items()}
    expected = [tuple(sizes[d][k] if d in sizes else d.base_size for d in op.param.shape) for k in range(len(shapes))]
    if expected != shapes:
        raise FrontendError(f"{node.name}: {op.kind}'s parameter has shape {shapes[0]}, not its definition's "
                            f"{expected[0]}")
