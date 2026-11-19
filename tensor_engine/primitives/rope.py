"""rope: rotary position embedding, rotating pairs of the last dim by position-dependent angles."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .. import lineage, rulelang
from ..capture import Law
from ..errors import DerivationError, KernelRefused
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import DX, G, X, claim, present
from .base import MAPS, Dependence, Primitive, Sums, UnsupportedFirstStepError, own_first, rescaled, same_axes


ROPE_BASE = 10000.0       # RoPE's conventional frequency base


def rotary(x, inverse: bool = False, position_scale: float = 1, base: float = ROPE_BASE, frequencies=None):
    """Torch-level RoPE marker used by models that trace through the engine; ``frequencies`` is a buffer of inverse
    frequencies replacing base^(-2i/d) (`torch_ops.rope`)."""
    from ..torch_ops import rope
    return rope(x, x.dim() - 3, base, inverse, position_scale, frequencies)


class Rope(Primitive):
    kind = "rope"
    first_step_profile = MAPS  # `Stat.profile`: carried where each rotated pair has one scale

    builders = ("rope",)

    def vanishing_order(self, op, orders, n):
        return orders.of(op.inputs[0], n)     # rotates pairs: |y_S| over whole pairs is |x_S|, a split pair is stated

    def axis_links(self, op):
        return same_axes(op, [0])

    sums = Sums.NONE  # rotates pairs: two-term sums

    def local_along(self, op, dim, index):
        return dim != op.attrs["over"]          # rotates pairs within ``over``

    def output_layout(self, op):
        return op.inputs[0].physical_layout

    @staticmethod
    def rope(graph: Graph, x: Tensor, name: str, over: Dim, inverse: bool = False,
             position_scale: float = 1, base: float = ROPE_BASE, buffer: str | None = None,
             frequencies: tuple[float, ...] | None = None) -> Tensor:
        """Rotary position embedding: rotate pairs of ``over`` (a suffix dim, e.g. head_dim) by
        position-dependent angles, at frequencies base^(-2i/d), fixed ``frequencies``, or those of the module's
        ``buffer`` (loaded at each scale). Orthogonal at every position whatever the frequencies, so scales, changes
        and gradients pass through unchanged."""
        if buffer is not None and frequencies is not None:
            raise ValueError("rotary frequencies must come from either a buffer or recorded values")
        graph._suffix(x, (over,))
        attrs = {"over": over}
        if x.physical_layout is not None:
            positions = [index for index, axis in enumerate(x.physical_layout)
                         if axis != "batch" and not isinstance(axis, Dim)]
            if len(positions) != 1:
                raise DerivationError(f"{name}: rope requires exactly one verified position axis, got {positions}")
            attrs["position_axis"] = positions[0]
        if inverse:
            attrs["inverse"] = True
        if position_scale != 1:
            attrs["position_scale"] = position_scale
        if base != ROPE_BASE:
            attrs["base"] = base
        if buffer is not None:
            attrs["buffer"] = buffer
        if frequencies is not None:
            attrs["frequencies"] = frequencies
        return graph._op(Rope.kind, (x,), x.dims, name, **attrs)

    def traced(self):
        return (rotary,)

    def validate_shape(self, op, ctx) -> None:
        size = ctx.size(op.attrs["over"])
        if size % 2:
            raise ValueError(f"rope {op.output.name!r}: rotary feature dimension must be even, got {size}")

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        from ..frontend import Value
        from ..fx_ops import node_argument
        x = args[0]
        sizes = builder.sizes(node, -1)
        odd = next((size for size in sizes if size % 2), None)
        if odd is not None:
            raise ValueError(f"rope: rotary feature dimension must be even, got {odd}")
        if len(x.axes) < 3 or x.axes[1].role != "pos":
            raise FrontendError(f"rope {node.name}: rotary rotates (batch, position, ..., features), got roles "
                                f"{[axis.role for axis in x.axes]}")
        options = {}
        frequencies = node_argument(node, "frequencies", 4)
        keys = ((1, "inverse", False), (2, "position_scale", 1), (3, "base", ROPE_BASE))
        for index, key, default in keys[:2] if frequencies is not None else keys:      # frequencies replace the base
            values = builder.literal(node, index, key, default)
            if len(set(values)) != 1:
                raise FrontendError(f"rope {node.name}: {key} differs between builds")
            options[key] = values[0]
        if frequencies is not None:
            options.update(builder.frequency_options(node, frequencies, sizes))
        return Value(builder.rope_tensor(x, node.args[0], node.name, options), list(x.axes))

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

    def rescaling(self, op):
        return rescaled(op, {0: 1})  # a rotation

    def linear_inputs(self, op):
        return (0,)

    def coordinate_scale_input(self, op, dims):
        return 0 if op.attrs["over"] not in dims else None

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # an orthogonal map of its one input at each position

    def lineage(self, op, ins, sweep):
        return lineage.paired(ins[0], len(op.output.dims) - 1)     # i reads i +- d/2 of ``over`` (the last axis)

    def own_gains(self, op):
        return own_first("a rotation mixes its coordinate pairs")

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
        shape = step.shapes[0]
        lead = len(shape) - 3
        angles = _angles(op, shape[1], shape[-1], step.ctx)
        cos, sin = (f.reshape(1, shape[1], *[1] * lead, -1) != 0 for f in (angles.cos(), angles.sin()))
        first, second = out.chunk(2, -1)
        return [torch.cat([first & cos | second & sin, first & sin | second & cos], -1)], None

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        position_axis = op.attrs.get("position_axis", 1)
        value = xs[0].movedim(position_axis, 1)
        value = torch_ops.rope(value, value.dim() - 3, op.attrs.get("base", ROPE_BASE), op.attrs.get("inverse", False),
                               op.attrs.get("position_scale", 1), _frequencies(op, ctx))
        return value.movedim(1, position_axis)

    def predict(self, op, xs, ctx):
        return xs[0][0], 0.0                # a different rotation at every position

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from dataclasses import replace

        from ..step_constants import StepRule, gaussian_read
        # a rotation preserves the sum of squares; it differs between positions, so a shared gradient does not stay shared
        def backward(g):
            # a pair (i, i + d/2) of one scale rotates into that scale exactly; two scales mix by position-dependent
            # angles, no fixed profile
            pairs = None if g.profile is None else g.profile.reshape(-1, 2, sc.ctx.size(op.attrs["over"]) // 2)
            if pairs is not None and not np.allclose(pairs[:, 0], pairs[:, 1]):
                raise UnsupportedFirstStepError(self.kind, op, "rotated pairs of different gradient scales "
                                                               "(`Stat.profile`): their mix varies with the position")
            return (gaussian_read(sc, op.inputs[0], replace(g, share=0.0)),)
        return StepRule(backward)

    def limit(self, op, model, xs, layer, name):
        frequencies = _frequencies(op, model.context(op))
        if frequencies is not None:
            width = model.ctx.size(op.attrs["over"])
            if frequencies.shape != (width // 2,):
                raise ValueError(f"rope {op.output.name}: expected {width // 2} frequencies, got {frequencies.shape}")
            model.check_table(op, frequencies, (op.attrs["over"],), (width // 2,))
        else:
            from ..assumptions import buffer_law
            from ..buffers import RotaryFrequencies
            model.rests_on(name, buffer_law(RotaryFrequencies(op.attrs.get("base", ROPE_BASE)).law))
        return model.linear_map(op, xs[0], model.fn(op), name)

    def kernel(self, op, model, xs, layer, name):
        return _rotated(op, model, xs[0], name, transpose=False)

    def kernel_backward(self, op, model, xs, g, layer):
        """The transposed rotation (the opposite angles)."""
        return [_rotated(op, model, g, f"{op.output.name}@{layer}", transpose=True)]

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef


def _rotated(op, model, law, name: str, transpose: bool):
    """``law`` through the op's rotation (or its transpose), the same per-position orthogonal matrix on the rows of the
    rotated fixed axis: a centred Gaussian's image is the Gaussian with its coefficient matrices mixed; a deterministic
    tensor's is its values mixed; anything else is refused (a mix of rows is not a term)."""
    axes, over = model.axes(op.output), op.attrs["over"]
    if "buffer" in op.attrs or axes[:2] != ("B", "P") or op.attrs.get("position_axis", 1) != 1:
        raise KernelRefused(f"{name}: rope with a module buffer for frequencies or off the canonical (batch, position) "
                            "axes: no kernel map")
    if model.grows(over):
        raise KernelRefused(f"{name}: rope rotating pairs of the growing axis {over.name}: its angle varies with the "
                            "pair index, so the rotated coordinates are not identically distributed")
    if law.exp is None:
        return model.zero(axes)
    if law.grow is None and model.shaped(axes)[0] is not None:
        raise KernelRefused(f"{name}: a deterministic tensor over a growing axis: no kernel map")
    from ..tp.law import IDENTITY, Gauss, Num, Term
    rotation = Num.of(_rotation(op, model, law))
    if transpose:
        rotation = rotation.T
    if law.constant_terms:
        values = rotation @ law.values().map(lambda v: v.reshape(-1))
        return replace(law, terms=(Term(values),))
    gauss = law.gaussian
    if gauss is None:
        raise KernelRefused(f"{name}: rope of a non-Gaussian law: a rotation mixes rows, which is not a term of the "
                            "law")
    mixed = Gauss({f: rotation @ a for f, a in gauss.parts.items()})
    return replace(law, terms=(Term(Num.of(np.ones(law.rows)), ((IDENTITY, mixed),)),))


def _rotation(op, model, law) -> np.ndarray:
    """The rotation's matrix over ``law``'s rows (output row, input row): at each position, the pairs (i, i + d/2) turned
    by that position's angle (`torch_ops.rope`)."""
    import torch

    from ..torch_ops import rope_angles
    over = op.attrs["over"]
    d, position = model.size(over), law.row_axes.index("P")
    frequencies = op.attrs.get("frequencies")
    angles = rope_angles(model.size("P"), d, op.attrs.get("base", ROPE_BASE), op.attrs.get("position_scale", 1),
                         frequencies=None if frequencies is None else torch.tensor(frequencies, dtype=torch.float64))
    cos, sin = np.cos(angles.numpy()), np.sin(angles.numpy())
    sign = -1.0 if op.attrs.get("inverse") else 1.0
    feature = law.row_axes.index(over)
    index = np.indices(law.sizes).reshape(len(law.sizes), -1)
    p, f = index[position], index[feature]
    pair, second = f % (d // 2), f >= d // 2
    other = index.copy()
    other[feature] = (f + d // 2) % d
    partner = np.ravel_multi_index(tuple(other), law.sizes)
    matrix = np.zeros((law.rows, law.rows))
    rows = np.arange(law.rows)
    matrix[rows, rows] = cos[p, pair]
    matrix[rows, partner] = np.where(second, sign, -sign) * sin[p, pair]
    return matrix


def _frequencies(op, ctx):
    """The op's recorded frequencies, or its module buffer's at the current scale, if it has either."""
    import torch
    if "frequencies" in op.attrs:
        return torch.tensor(op.attrs["frequencies"], dtype=torch.float64)
    return ctx.buffer(op.attrs["buffer"]) if "buffer" in op.attrs else None


def _angles(op, positions: int, width: int, ctx):
    """The op's (positions, width / 2) rotation angles (`torch_ops.rope_angles`)."""
    from ..torch_ops import rope_angles
    return rope_angles(positions, width, op.attrs.get("base", ROPE_BASE), op.attrs.get("position_scale", 1),
                       frequencies=_frequencies(op, ctx))
