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
        if "position_index" in op.attrs:
            from dataclasses import replace
            import numpy as np
            from ..step_constants import StepRule
            from ..use_kernels import Uses, mean_offdiagonal
            source = xs[0]
            axis, index = op.attrs["position_index"]
            if source.positions is None:
                raise NotImplementedError(
                    f"{op.output.name}: position selection requires first-step gradient statistics with a concrete extent")
            if axis not in (0, 1):
                raise NotImplementedError(f"{op.output.name}: selection on non-position axis {axis}")
            selected = np.arange(source.positions)[index]
            selected = np.atleast_1d(selected)
            uses = sc.uses_of(source)

            def subset(u):
                return Uses(u.within[np.ix_(selected, selected)], u.across_matrix[np.ix_(selected, selected)])

            out_uses = subset(uses)

            def backward(g):
                if g.rms == 0:
                    return (replace(g, positions=source.positions),)
                chosen = sc.uses_of(g)
                selection = np.zeros((len(selected), source.positions))
                selection[np.arange(len(selected)), selected] = 1.0
                raw_within = selection.T @ chosen.within @ selection
                raw_across = selection.T @ chosen.across_matrix @ selection
                mean_square = float(np.trace(raw_within)) / source.positions
                if mean_square <= 0:
                    raise ValueError(f"{op.output.name}: selected gradient has non-positive mean square")
                scale = 1 / mean_square
                within = scale * raw_within
                across = scale * raw_across
                gram = None
                if g.gram is not None:
                    gram_within = selection.T @ g.gram.within @ selection
                    gram_across = selection.T @ g.gram.across_matrix @ selection
                    gram_factor = float(np.trace(gram_within)) / source.positions
                    if gram_factor <= 0:
                        raise ValueError(f"{op.output.name}: selected Jacobian Gram has non-positive mean diagonal")
                    gram_within = gram_within / gram_factor
                    gram_across = gram_across / gram_factor
                    gram = Uses(gram_within, gram_across)
                loss_kernel = None
                if g.loss_kernel is not None:
                    kernel_within = scale * selection.T @ g.loss_kernel.within @ selection
                    kernel_across = scale * selection.T @ g.loss_kernel.across_matrix @ selection
                    loss_kernel = Uses(kernel_within, kernel_across)
                u = Uses(within, across)
                return (replace(g, rms=g.rms * mean_square ** 0.5, rho=mean_offdiagonal(within),
                                rho_across=float(across.mean()), uses=u, gram=gram, loss_kernel=loss_kernel,
                                positions=source.positions),)
            return StepRule(backward, abs_mean=source.abs, kurt=source.kurt, uses=out_uses,
                            positions=len(selected))
        if op.attrs.get("slice") or "physical_index" in op.attrs:
            raise NotImplementedError(
                f"{op.output.name}: non-bijective selection requires first-step gradient statistics")
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)     # a regrouping keeps every entry

    def limit(self, op, model, xs, layer, name):
        if "physical_shape" in op.attrs:
            return model.tape.linear_map(xs[0], lambda value: value, model.act_axes(op.output.dims), name)
        return model.tape.linear_map(xs[0], model.fn(op), model.act_axes(op.output.dims), name)   # a fixed linear map

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
