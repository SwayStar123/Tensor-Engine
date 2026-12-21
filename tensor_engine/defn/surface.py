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
    """``function``: the torch function's dotted path. Its arguments named in ``tensors`` are the op's inputs (one
    defaulting to None optional); ``param``: (argument, builder argument) of the parameter it reads directly; ``dims``:
    (builder argument, axis) of a dim read off that parameter's shape; ``axes``: (builder argument, tensor, axis) of a
    dim read off a traced tensor's feature axis; ``fixed``: builder arguments the call fixes;
    ``leading``: the roles the function hard-codes on its tensors' first axes (a term reading the recorded layout
    does not); ``numeric``: arguments read through their law over the builds (`_Builder.numeric`);
    every other argument is passed to the builder by its name, one value in every build."""
    function: str
    tensors: tuple[str, ...] = ()
    param: tuple[str, str] | None = None
    dims: tuple[tuple[str, int], ...] = ()
    axes: tuple[tuple[str, str, int], ...] = ()
    fixed: tuple[tuple[str, Any], ...] = ()
    leading: tuple[str, ...] = ()
    numeric: tuple[str, ...] = ()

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
            if any(not same_type(v, found[0]) or v != found[0] for v in found[1:]):
                raise FrontendError(f"{node.name}: {function.__name__}'s {name} differs between builds")
            kwargs[name] = found[0]
    kwargs.setdefault("name", node.name)
    op = getattr(builder.g, primitive.kind)(**kwargs).producer
    reads = _reads(primitive, op, node, values)
    if op.param is not None:
        _check_param(builder, node, op, shapes)
    axes = _axes(term_for(primitive, op).out.labels, reads, node.name)
    if op.param is not None:        # the traced use count replaces the builder's estimate from the graph
        op.attrs["uses"] = builder.parameter_uses(node.name, tuple(k for k, a in enumerate(axes) if a.role == "feat"))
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
    reads, fixed = [], primitive.surface.leading
    for name, value in values.items():
        if tuple(axis.role for axis in value.axes[:len(fixed)]) != fixed:
            raise FrontendError(f"{node.name}: {primitive.surface.resolve().__name__}'s {name} must lead with "
                                f"{fixed}, not {tuple(axis.role for axis in value.axes)}")
        for leaf in leaves:
            if op.inputs[leaf.index] is not value.tensor:
                continue
            # a position bound from the executed layout (`term.positions`' later axes) is no position the term reads
            wanted = tuple(None if label == term.UNPLACED or label.sort == term.POSITION and label.width is not None
                           else ROLES.get(label.sort) for label in leaf.labels)
            traced = tuple(axis.role for axis in value.axes)
            if wanted != traced:
                raise FrontendError(f"{node.name}: {primitive.kind} reads its {name} as {wanted}, not the traced "
                                    f"{traced}")
            reads.append((leaf.labels, value.axes))
    return reads


def _axes(labels, reads, node: str) -> list:
    """The output's axis per out label: the axis of the first argument carrying it (its lineage)."""
    from ..errors import FrontendError
    axes = []
    for out in labels:
        found = next((traced[j] for read, traced in reads for j, label in enumerate(read) if label == out), None)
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
