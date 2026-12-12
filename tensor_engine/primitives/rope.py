"""rope: rotary position embedding, rotating pairs of the last dim by position-dependent angles."""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

from ..defn import term
from .. import lineage, rulelang
from ..capture import Law
from ..errors import DerivationError
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const
from ..rulelang import DX, G, X, claim, present
from ..index_maps import IndexMap, Map
from .base import first_order, MAPS, Dependence, Primitive, Sums, UnsupportedFirstStepError, own_first, rescaled


ROPE_BASE = 10000.0       # RoPE's conventional frequency base


def rotary(x, inverse: bool = False, position_scale: float = 1, base: float = ROPE_BASE, frequencies=None):
    """Torch-level RoPE marker used by models that trace through the engine; ``frequencies`` is a buffer of inverse
    frequencies replacing base^(-2i/d) (`torch_ops.rope`)."""
    from ..torch_ops import rope
    return rope(x, x.dim() - 3, base, inverse, position_scale, frequencies)


class Rope(Primitive):
    kind = "rope"
    assumes = ()
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = MAPS  # `Stat.profile`: carried where each rotated pair has one scale

    builders = ("rope",)

    def keeps_entries(self, op):
        return False

    def index_map(self, op):
        # a rotation by each position's angle: each feature and its pair partner, the identity at the first position
        over, rotates = op.attrs["over"], op.attrs.get("position_scale", 1) != 0
        return IndexMap((Map(passes=True, features=(("rotate", over, over, Fraction(0), Fraction(1)),) if rotates
                             else ()),), None)

    def vanishing_order(self, op, orders, n):
        return orders.of(op.inputs[0], n)     # rotates pairs: |y_S| over whole pairs is |x_S|, a split pair is stated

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

    def defn(self, op):
        def execute(xs, w, ctx):
            from .. import torch_ops
            position_axis = op.attrs.get("position_axis", 1)
            value = xs[0].movedim(position_axis, 1)
            value = torch_ops.rope(value, value.dim() - 3, op.attrs.get("base", ROPE_BASE), op.attrs.get("inverse", False),
                                   op.attrs.get("position_scale", 1), _frequencies(op, ctx))
            return value.movedim(1, position_axis)

        attrs = op.attrs
        labels = term.laid_out(op.inputs[0], term.features(op.inputs[0].dims))
        x = term.Input(labels, 0)
        position = labels[attrs.get("position_axis", 1)]
        d = next(lab for lab in reversed(labels) if lab != position)
        half = ("floordiv", d, 2)
        pair = term.Label("pair", term.FEATURE, extent=half)
        if "buffer" in attrs:
            freq = term.Buf((pair,), lambda ctx: ctx.buffer(attrs["buffer"]))
        elif "frequencies" in attrs:
            freq = term.Const((pair,), attrs["frequencies"])
        else:
            power = term.co("div", term.co("neg", term.coord(pair)), term.size(pair))
            freq = term.co("pow", term.Const((), attrs.get("base", ROPE_BASE)), power)
        tiled = term.move((d,), term.Mod(pair, d, extent=d), freq)
        time = term.co("mul", term.coord(position), term.Const((), attrs.get("position_scale", 1)))
        angle = term.co("mul", time, tiled)
        sine = term.co("sin", angle)
        first = term.pred(("<", d, ("floordiv", ("size", d), 2)))
        signed = term.co("where", first, term.co("neg", sine), sine)
        other = term.move(labels, term.Mod(d, d, shift=half), x)
        out = term.co("sub" if attrs.get("inverse") else "add",
                      term.co("mul", x, term.co("cos", angle)), term.co("mul", other, signed))
        return term.Defn(out, execute)

    def predict(self, op, xs, ctx):
        # a copy two positions share (ids' collisions, a shared mean) keeps each plane's energy and turns by the planes'
        # angle difference, so rho (a mean over position pairs) is carried times the mean cosine over pairs and planes,
        # each plane weighted by its energy: equal, as the pass's (rms, rho) gives every feature one mean square.
        # Exact for a rho equal across pairs; one varying with the lag (causal attention's) is read at its mean
        rms, rho = xs[0]
        T = ctx.seq_len
        if T == 1 or rho == 0:
            return rms, rho
        from .. import torch_ops
        frequencies = _frequencies(op, ctx)
        angles = torch_ops.rope_angles(T, ctx.size(op.attrs["over"]), op.attrs.get("base", ROPE_BASE),
                                       op.attrs.get("position_scale", 1), frequencies=frequencies).numpy()
        turns = np.exp(1j * angles)
        return rms, rho * float(((np.abs(turns.sum(0)) ** 2 - T) / (T * (T - 1))).mean())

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

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        return exponent, coef


def _frequencies(op, ctx):
    """The op's recorded frequencies, or its module buffer's at the current scale, if it has either."""
    import torch
    if "frequencies" in op.attrs:
        return torch.tensor(op.attrs["frequencies"], dtype=torch.float64)
    return ctx.buffer(op.attrs["buffer"]) if "buffer" in op.attrs else None

