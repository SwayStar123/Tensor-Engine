"""reshape: regroup feature dims (same entries, new dims); also a slice of the features (``slice=True``)."""
from __future__ import annotations

import math

from .. import provenance, rules
from ..claims import RESHAPE_FORWARD
from ..graph import Dim, Graph, Tensor, total_size
from ..exponents import ONE
from .base import POSITION, Primitive, passes


class Reshape(Primitive):
    kind = "reshape"

    claims = ("RESHAPE_FORWARD",)

    builders = ("reshape", "slice")

    @staticmethod
    def reshape(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, order=None, source_axes=None) -> Tensor:
        """Regroup feature dims, e.g. ``(heads, head_dim) -> (d_model,)``; sizes must match."""
        if total_size(dims) != x.size:
            raise ValueError(f"reshape {name}: size {total_size(dims)} != {x.size}")
        if order is None:
            return graph._op(Reshape.kind, (x,), dims, name)
        canonical = ["batch"] + ["pos"] * x.position_axes + ["feat"] * len(x.dims)
        roles = canonical if source_axes is None else list(source_axes)
        if sorted(order) != list(range(len(canonical))) or sorted(roles) != sorted(canonical):
            raise ValueError(f"reshape {name}: permutation does not match the input layout")
        if source_axes is None and [roles[k] for k in order] != canonical:
            raise ValueError(f"reshape {name}: permutation requires an explicit physical layout")
        features = [k for k, role in enumerate(roles) if role == "feat"]
        if tuple(x.dims[features.index(k)] for k in order if roles[k] == "feat") != dims:
            raise ValueError(f"reshape {name}: permutation does not match output feature dims")
        positions = [k for k, role in enumerate(roles) if role == "pos"]
        position_order = tuple(positions.index(k) for k in order if roles[k] == "pos")
        return graph._op(Reshape.kind, (x,), dims, name, order=tuple(order), position_order=position_order,
                         position_sizes=tuple(x.position_sizes[k] for k in position_order))

    @staticmethod
    def slice(graph: Graph, x: Tensor, dims: tuple[Dim, ...], name: str, select: dict | None = None,
              position_index=None) -> Tensor:
        """Select fractional feature ranges or positions, then regroup into the output dimensions."""
        attrs = {} if select is None else {"select": dict(select)}
        for axis, (start, stop) in (select or {}).items():
            if (start >= 0 and stop >= 0 or start < 0 and stop < 0) and start >= stop:
                raise ValueError(f"{name}: feature selector axis {axis} is provably empty")
        if position_index is not None:
            attrs["position_index"] = position_index
        positions = list(x.position_sizes)
        if position_index is not None:
            axis, index = position_index
            if not 1 <= axis <= x.position_axes:
                raise ValueError(f"{name}: position selector axis {axis} is not a position axis")
            if x.position_sizes[axis - 1] != ONE:
                raise NotImplementedError(
                    f"{name}: indexing selection from a growing position axis is not supported"
                )
            empty = isinstance(index, (list, tuple)) and not index
            if isinstance(index, slice):
                step = 1 if index.step is None else index.step
                if step == 0:
                    raise ValueError(f"{name}: position selector slice step cannot be zero")
                if step < 0:
                    raise ValueError(f"{name}: position selector slice has an unsupported negative step")
                start = 0 if index.start is None else index.start
                stop = index.stop
                if stop is not None and (start >= 0 and stop >= 0 or start < 0 and stop < 0):
                    empty = not range(start, stop, step)
            if empty:
                raise ValueError(f"{name}: position selector is provably empty")
            if isinstance(index, int):
                positions.pop(axis - 1)
        return graph._op(Reshape.kind, (x,), dims, name, slice=True,
                         position_axes=len(positions), position_sizes=tuple(positions), **attrs)

    def position_lengths(self, op, inputs, ctx):
        if "position_lengths" in op.attrs:
            return op.attrs["position_lengths"]
        if "physical_shape" in op.attrs:
            return tuple(axis for axis in op.attrs["physical_shape"] if isinstance(axis, int))
        if "position_order" in op.attrs:
            return tuple(inputs[0][k] for k in op.attrs["position_order"])
        lengths = list(inputs[0])
        if "position_index" in op.attrs:
            axis, index = op.attrs["position_index"]
            if isinstance(index, int):
                lengths.pop(axis - 1)
            elif isinstance(index, slice):
                lengths[axis - 1] = len(range(*index.indices(lengths[axis - 1])))
            else:
                lengths[axis - 1] = len(index)
        return tuple(lengths)

    def position_layout(self, op, inputs):
        if "position_lengths" in op.attrs:
            return tuple(op.attrs["position_lengths"])
        if "physical_shape" in op.attrs:
            return tuple(axis for axis in op.attrs["physical_shape"] if isinstance(axis, int))
        if "position_order" in op.attrs:
            return tuple(inputs[0][k] for k in op.attrs["position_order"])
        lengths = list(inputs[0])
        if "position_index" in op.attrs:
            axis, index = op.attrs["position_index"]
            if isinstance(index, int):
                lengths.pop(axis - 1)
            elif isinstance(index, (list, tuple)):
                lengths[axis - 1] = len(index)
            else:
                start = 0 if index.start is None else index.start
                step = 1 if index.step is None else index.step
                if index.stop is not None and start >= 0 and index.stop >= 0:
                    lengths[axis - 1] = len(range(start, index.stop, step))
                elif start == 0 and index.stop is None and step == 1:
                    pass
                else:
                    lengths[axis - 1] = ("slice", lengths[axis - 1], index.start, index.stop, index.step)
        return tuple(lengths)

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

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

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
            shape = [ctx.size(value) if isinstance(value, Dim) else value for value in op.attrs["physical_shape"]]
            batch = shape.index("batch")
            shape[batch] = xs[0].shape[op.attrs["source_batch_axis"]]
            return xs[0].reshape(*shape)
        value = xs[0]
        if "physical_index" in op.attrs:
            axis, index = op.attrs["physical_index"]
            return value.select(axis, index)
        prefix_axes = 1 + op.inputs[0].position_axes
        select = op.attrs.get("select")
        if select:
            # Feature indices are recorded in the original executor layout; slice them before an integer
            # position selector can remove an axis and shift those indices.
            kept = [slice(round(select[k][0] * n), round(select[k][1] * n)) if k in select else slice(None)
                    for k, n in enumerate(value.shape[prefix_axes:])]
            value = value[(*([slice(None)] * prefix_axes), *kept)]
        if "position_index" in op.attrs:
            axis, index = op.attrs["position_index"]
            kept = [slice(None)] * value.ndim
            kept[axis] = index
            value = value[tuple(kept)]
        if "position_index" in op.attrs or select:
            prefix = value.shape[:1 + op.output.position_axes]
            return value.reshape(*prefix, *sizes)
        if op.attrs.get("slice") and math.prod(sizes) != math.prod(xs[0].shape[prefix_axes:]):
            # which features it keeps (or which positions it folds in) is not recorded
            raise NotImplementedError(f"slice {op.output.name} changes the number of features "
                                      f"({math.prod(xs[0].shape[prefix_axes:])} -> {math.prod(sizes)}): not executed")
        return xs[0].reshape(*xs[0].shape[:prefix_axes], *sizes)

    def predict(self, op, xs, ctx):
        return xs[0]

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        if op.attrs.get("slice") or "physical_index" in op.attrs or "position_index" in op.attrs:
            raise NotImplementedError(f"{op.output.name}: reshape selection requires sparse first-step gradient statistics")
        from ..step_constants import StepRule
        return StepRule(lambda g: (g,), abs_mean=xs[0].abs, kurt=xs[0].kurt, inherit=True)     # a regrouping keeps every entry

    def limit(self, op, model, xs, layer, name):
        axes = model.act_axes(op.output)
        return model.tape.linear_map(xs[0], model.fn(op), axes, name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef
