"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math

from .. import rules
from ..capture import Law
from ..claims import RESHAPE_FORWARD
from ..graph import Dim, Graph, Tensor, total_size
from .base import POSITION, Primitive, passes


class Reshape(Primitive):
    kind = "reshape"
    affine = True

    claims = ("RESHAPE_FORWARD",)

    builders = ("reshape", "slice")

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape of {x.name}: size {total_size(dims)} != {x.size}")
        attrs = {} if order is None else {"order": tuple(order)}
        return graph._op(Reshape.kind, (x,), dims, name, **attrs)

    @staticmethod
    def slice(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, select: dict | None = None,
              position_index=None) -> Tensor:
        """Select fractional feature ranges or positions, then regroup into the output dimensions."""
        attrs = {} if select is None else {"select": dict(select)}
        if position_index is not None:
            attrs["position_index"] = position_index
        return graph._op(Reshape.kind, (x,), dims, name, slice=True, **attrs)

    # ----- theory: the same entries, regrouped -----------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return RESHAPE_FORWARD.exponent(x=xs[0])

    def delta(self, op, xs, dxs, p, ctx):
        return rules._present(RESHAPE_FORWARD, x=dxs[0])

    def backward(self, op, xs, g, p, factor, a):
        return RESHAPE_FORWARD.exponent(x=g)

    def keeps_entries(self, op):
        return not op.attrs.get("slice")

    def value_preserving_inputs(self, op):
        return (0,) if self.keeps_entries(op) else ()

    def homogeneous(self, op):
        return (0,)

    def coordinate_scale_input(self, op, dims):
        return 0 if not op.attrs else None

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def capture_law(self, op, laws, scales):
        return Law.UNKNOWN if "position_index" in op.attrs else laws[0]

    def invariance(self, op, out, copies):
        return [passes(out, () if op.attrs.get("slice") else {POSITION})]     # a slice may fold positions into features

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def run(self, op, xs, w, ctx):
        if op.attrs.get("physical_identity"):
            return xs[0]
        sizes = [ctx.size(d) for d in op.output.dims]
        if "order" in op.attrs:
            return xs[0].permute(op.attrs["order"])
        if "physical_shape" in op.attrs:
            def runtime_extent(value):
                if isinstance(value, Dim):
                    return ctx.size(value)
                if not isinstance(value, tuple):
                    return value
                if value[0] == "input":
                    return ctx.runtime_size(value[1], value[2])
                operands = [runtime_extent(operand) for operand in value[1:]]
                if value[0] == "mul":
                    return math.prod(operands)
                if value[0] == "floordiv":
                    return operands[0] // operands[1]
                if value[0] == "add":
                    return sum(operands)
                if value[0] == "conv":
                    source, kernel, stride, padding, dilation = operands
                    return (source + 2 * padding - dilation * (kernel - 1) - 1) // stride + 1
                if value[0] == "pool":
                    source, kernel, stride, padding, dilation, ceil_mode = operands
                    numerator = source + 2 * padding - dilation * (kernel - 1) - 1
                    output = (numerator + (stride - 1 if ceil_mode else 0)) // stride + 1
                    if ceil_mode and (output - 1) * stride >= source + padding:
                        output -= 1
                    return output
                if value[0] == "slice":
                    source, start, stop, step = operands
                    return len(range(*slice(start, stop, step).indices(source)))
                raise ValueError(f"{op.output.name}: unknown runtime extent expression {value[0]!r}")

            shape = [-1 if value == "infer" else ctx.size(value) if isinstance(value, Dim)
                     else runtime_extent(value) for value in op.attrs["physical_shape"]]
            if "batch" in shape:
                batch = shape.index("batch")
                shape[batch] = xs[0].shape[op.attrs["source_batch_axis"]]
            known_size = math.prod(value for value in shape if value != -1)
            if -1 not in shape and known_size != xs[0].numel():
                raise ValueError(
                    f"{op.output.name}: input has {xs[0].numel()} elements, but traced reshape requires {known_size}")
            return xs[0].reshape(*shape)
        value = xs[0]
        if "physical_index" in op.attrs:
            axis, index = op.attrs["physical_index"]
            return value.select(axis, index)
        select = op.attrs.get("select")
        if select:
            # Feature indices are recorded in the original executor layout; slice them before an integer
            # position selector can remove an axis and shift those indices.
            kept = [slice(round(select[k][0] * n), round(select[k][1] * n)) if k in select else slice(None)
                    for k, n in enumerate(value.shape[2:])]
            value = value[(slice(None), slice(None), *kept)]
        if "position_index" in op.attrs:
            axis, index = op.attrs["position_index"]
            kept = [slice(None)] * value.ndim
            kept[axis] = index
            value = value[tuple(kept)]
        if "position_index" in op.attrs or select:
            shape = (*value.shape[:-len(sizes)], *sizes)
            if math.prod(shape) != value.numel():
                raise ValueError(f"{op.output.name}: sliced feature reshape requires {shape}, "
                                 f"but the input has {value.numel()} elements")
            return value.reshape(*shape)
        if op.attrs.get("slice") and math.prod(sizes) != math.prod(xs[0].shape[2:]):
            # which features it keeps (or which positions it folds in) is not recorded
            raise NotImplementedError(f"slice {op.output.name} changes the number of features "
                                      f"({math.prod(xs[0].shape[2:])} -> {math.prod(sizes)}): not executed")
        return xs[0].reshape(*xs[0].shape[:2], *sizes)

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        if op.attrs.get("slice") or "physical_index" in op.attrs or "position_index" in op.attrs:
            raise NotImplementedError(
                f"{op.output.name}: non-bijective selection requires first-step gradient statistics")
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)     # a regrouping keeps every entry

    def limit(self, op, model, xs, layer, name):
        input_growing = [d for d in xs[0].axes if isinstance(d, Dim) and model.layout.grows(d)]
        output_axes = model.act_axes(op.output.dims)
        output_growing = [d for d in output_axes if isinstance(d, Dim) and model.layout.grows(d)]
        if {d.name for d in input_growing} == {d.name for d in output_growing}:
            forward = {d.name: d.name for d in input_growing}
        elif len(input_growing) == len(output_growing) == 1:
            forward = {input_growing[0].name: output_growing[0].name}
        else:
            raise NotImplementedError(
                f"{name}: reshape coordinate action is ambiguous from axes {input_growing} to {output_growing}")
        transpose = {target: source for source, target in forward.items()}
        if "physical_shape" in op.attrs:
            return model.tape.linear_map(xs[0], lambda value: value, output_axes, name,
                                         forward_map=forward, transpose_map=transpose)
        return model.tape.linear_map(xs[0], model.fn(op), output_axes, name,
                                     forward_map=forward, transpose_map=transpose)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
