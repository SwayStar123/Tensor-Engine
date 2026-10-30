"""rope: rotary position embedding, rotating pairs of the last dim by position-dependent angles."""
from __future__ import annotations

import math

from .. import rulelang
from ..capture import Law
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import DX, G, X, claim, present
from .base import Primitive


def rotary(x, inverse: bool = False, position_scale: float = 1, base: float = 10000.0, frequency_dtype=None):
    """Torch-level RoPE marker used by models that trace through the engine; ``frequency_dtype`` is the dtype the
    inverse frequencies are computed in (`torch_ops.rope_angles`)."""
    from ..torch_ops import rope
    return rope(x, x.dim() - 3, base, inverse, position_scale, frequency_dtype)


class Rope(Primitive):
    kind = "rope"

    builders = ("rope",)

    def local_along(self, op, dim, index):
        return dim != op.attrs["over"]          # rotates pairs within ``over``

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    @staticmethod
    def rope(graph: Graph, x: Tensor, name: str, over: Dim, inverse: bool = False,
             position_scale: float = 1, base: float = 10000.0, frequency_dtype: str | None = None) -> Tensor:
        """Rotary position embedding: rotate pairs of ``over`` (a suffix dim, e.g. head_dim) by
        position-dependent angles. Orthogonal at every position, so scales, changes and gradients
        pass through unchanged."""
        graph._suffix(x, (over,))
        attrs = {"over": over}
        if x.physical_layout is not None:
            positions = [index for index, axis in enumerate(x.physical_layout)
                         if axis != "batch" and not isinstance(axis, Dim)]
            if len(positions) != 1:
                raise ValueError(f"{name}: rope requires exactly one verified position axis, got {positions}")
            attrs["position_axis"] = positions[0]
        if inverse:
            attrs["inverse"] = True
        if position_scale != 1:
            attrs["position_scale"] = position_scale
        if base != 10000.0:
            attrs["base"] = base
        if frequency_dtype is not None:
            attrs["frequency_dtype"] = frequency_dtype
        return graph._op(Rope.kind, (x,), x.dims, name, **attrs)

    def traced(self):
        return (rotary,)

    def validate_shape(self, op, ctx) -> None:
        size = ctx.size(op.attrs["over"])
        if size % 2:
            raise ValueError(f"rope {op.output.name!r}: rotary feature dimension must be even, got {size}")

    def trace(self, builder, node, args):
        from ..frontend import FrontendError, Value
        x = args[0]
        sizes = builder.sizes(node, -1)
        odd = next((size for size in sizes if size % 2), None)
        if odd is not None:
            raise ValueError(f"rope: rotary feature dimension must be even, got {odd}")
        if len(x.axes) < 3 or x.axes[1].role != "pos":
            raise FrontendError(f"rope {node.name}: rotary rotates (batch, position, ..., features) with positions at "
                                f"axis 1, got roles {[axis.role for axis in x.axes]}")
        options = {}
        for index, key, default in ((1, "inverse", False), (2, "position_scale", 1), (3, "base", 10000.0),
                                    (4, "frequency_dtype", None)):
            values = builder.literal(node, index, key, default)
            if len(set(values)) != 1:
                raise FrontendError(f"rope {node.name}: {key} differs between builds")
            options[key] = values[0]
        if options["frequency_dtype"] is not None:
            options["frequency_dtype"] = str(options["frequency_dtype"]).removeprefix("torch.")
        return Value(builder.g.rope(x.tensor, node.name, x.tensor.dims[-1], **options), list(x.axes))

    def capture_law(self, op, laws, scales):
        # a rotation that differs per position: a centred law stays centred, a shared mean does not stay shared
        return Law.DIFFUSE if laws[0] is Law.DIFFUSE else Law.UNKNOWN

    # ----- theory: a fixed rotation per position, linear and norm-preserving ---------------------------------------
    rule_set = rulelang.RuleSet(
        "rope", forward=claim("ROPE_ROTATION", x=X), delta=present("ROPE_ROTATION", x=DX), backward=(G,))
    claims = rule_set.claims()

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        from .. import rules

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        rotary_axis = op.attrs["over"].name
        for axis in sym.axes[0]:
            if axis == rotary_axis or axis not in sym.out_axes:
                centered[0][axis] = grads[0]
            else:
                part = sym.centered.get(axis)
                centered[0][axis] = None if part is None else rules.backward(
                    op, xs, part, p, factor, a)[0]
        return grads, centered

    def homogeneous(self, op):
        return (0,)  # a rotation

    def coordinate_scale_input(self, op, dims):
        return 0 if op.attrs["over"] not in dims else None

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0]

    def forward_zero(self, op, z, pz):
        return z[0]

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def init_parity(self, op, xs, sweep):
        return xs[0]

    def lipschitz(self, op, xs, weight, ctx):
        # a fixed rotation of feature pairs at each position: linear and orthogonal per slot (an entry is at most its
        # pair's l2 norm, sqrt(2) max)
        x = xs[0]
        return OpBound(("rms",), (const(1.0),), x.size_in("rms"), also={"max": math.sqrt(2) * x.size_in("max")})

    def constants(self, op, step):
        import torch
        from .dependence import zero_unless
        first, second = (step.constants[0] != 0).chunk(2, -1)
        pair = first | second
        return zero_unless(torch.cat([pair, pair], -1), step.out_shape)

    def demand(self, op, step, out):
        # each pair (i, i + d/2) is rotated: a coordinate reads its partner where the angle's sine is not zero
        import torch
        from ..torch_ops import rope_angles
        shape = step.shapes[0]
        lead = len(shape) - 3
        angles = rope_angles(shape[1], shape[-1], **_options(op))
        cos, sin = (f.reshape(1, shape[1], *[1] * lead, -1) != 0 for f in (angles.cos(), angles.sin()))
        first, second = out.chunk(2, -1)
        return [torch.cat([first & cos | second & sin, first & sin | second & cos], -1)], None

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        position_axis = op.attrs.get("position_axis", 1)
        value = xs[0].movedim(position_axis, 1)
        value = torch_ops.rope(value, value.dim() - 3, inverse=op.attrs.get("inverse", False), **_options(op))
        return value.movedim(1, position_axis)

    def predict(self, op, xs, ctx):
        return xs[0][0], 0.0                # a different rotation at every position

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule
        # a rotation preserves the sum of squares; it differs between positions, so a shared gradient does not stay shared
        return StepRule(lambda g: (replace(g, abs_mean=None, kurt=3.0, share=0.0),))

    def limit(self, op, model, xs, layer, name):
        return model.linear_map(op, xs[0], model.fn(op), name)

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef


def _options(op) -> dict:
    """The op's angle law (`torch_ops.rope_angles`): base, position scale and frequency dtype."""
    import torch
    dtype = op.attrs.get("frequency_dtype")
    return {"base": op.attrs.get("base", 10000.0), "position_scale": op.attrs.get("position_scale", 1),
            "frequency_dtype": None if dtype is None else getattr(torch, dtype)}
