"""norm: RMSNorm / unit-L2 norm over ``over`` (``norm_kind``), optionally times a learned gain."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import rules
from ..assumptions import LAYER_NORM_IID, NORM_EPS_DOMINANCE, Stated
from ..capture import Law
from ..claims import GAIN_PARAM_GRADIENT, L2_NORM_BACKWARD, L2_NORM_OUTPUT, RMS_NORM_BACKWARD, RMS_NORM_OUTPUT
from ..exponents import ONE, Mono, mono_max
from ..graph import Dim, Graph, Tensor, total_size
from ..lipschitz import OpBound, const, feature_axes, no_rule, normaliser, trailing
from .base import SCALE, Primitive, RegimeRead, mapped_parameter, passes

STATS = ("features", "batch_positions")     # what a statistic is computed over (`Graph.norm`)


def _statistic_axes(op, shape) -> tuple[int, ...]:
    """The executed axes one statistic of the norm is computed over (`torch_ops.norm`)."""
    n = len(shape)
    over = tuple(range(n - len(op.attrs["over"]), n))
    if op.attrs.get("stats") != "batch_positions":
        return over
    features = over if op.attrs.get("channel_axis") is None else (op.attrs["channel_axis"] % n,)
    return tuple(a for a in range(n) if a not in features)


def _centred_single(op, shape) -> bool:
    """A layer norm over one entry: x - mean(x) is the constant 0."""
    import math
    return op.attrs.get("norm_kind") == "layer" and math.prod(shape[a] for a in _statistic_axes(op, shape)) == 1


def _eps(op, ctx):
    if op.attrs.get("default_eps"):
        import torch
        return torch.finfo(ctx.dtype).eps
    return op.attrs.get("eps", 1e-12)


class Norm(Primitive):
    kind = "norm"
    layout_preserving = True
    equivariant = True
    constant_param = True                   # starts at ones
    assumes = (NORM_EPS_DOMINANCE,       # every norm variant (rms, l2, with or without a gain)
               Stated("bounded radial share",
                      "a norm's input gradient is the output gradient times the gain over the input's RMS: exact in "
                      "exponent while the gradient's radial share cos^2(g, x) stays below a constant < 1"))

    claims = ("RMS_NORM_OUTPUT", "L2_NORM_OUTPUT", "RMS_NORM_BACKWARD", "L2_NORM_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("norm",)

    def stated(self, op, assumptions=None):
        return self.assumes + ((LAYER_NORM_IID,) if op.attrs.get("norm_kind", "rms") == "layer" else ())

    @staticmethod
    def norm(graph: Graph, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: str = "rms", stats: str = "features",
             eps: float = 1e-12, constant_gain: float = 1.0, default_eps: bool = False) -> Tensor:
        """Normalise over a feature suffix, optionally with a shared gain."""
        over = graph._suffix(x, over)
        if kind not in ("rms", "l2", "layer"):
            raise ValueError(f"unknown norm kind {kind!r}")
        if stats not in STATS:
            raise ValueError(f"unknown norm statistics {stats!r}; one of {STATS}")
        if kind == "l2" and stats == "batch_positions":
            raise NotImplementedError(f"norm {name} with batch_positions statistics: "
                                      "L2 reduction-size rules are unsupported")
        p = graph._param(name, graph._suffix(x, gain_dims)) if gain else None
        attrs = {} if stats == "features" else {"stats": stats}
        if default_eps:
            attrs["default_eps"] = True
        if constant_gain != 1.0:
            attrs["constant_gain"] = constant_gain
        if p is not None:
            attrs["uses"] = graph._parameter_uses(x, p.out_dims, name=name)
        return graph._op(Norm.kind, (x,), x.dims, name, param=p, over=over, norm_kind=kind, eps=eps, **attrs)

    # ----- theory --------------------------------------------------------------------------------------------------
    def regime_reads(self, op):
        length = total_size(op.attrs["over"]) / 2 if op.attrs.get("norm_kind") == "l2" else ONE
        return (RegimeRead(0, "input", False, length, divisor=True),)

    def forward(self, op, xs, p, ctx):
        # x / sqrt(ms + eps) (l2: n ms + eps): linear once eps dominates
        return [_output(op, p)]

    def delta(self, op, xs, dxs, p, ctx):
        # A norm divides by its input's scale, so it passes on the *relative* change; its output lies on a sphere, so
        # the change saturates at a full rotation (the gain also bounds any change, claims.RMS_NORM_OUTPUT). The input
        # is read negatively: the LP takes its exact scale where it has one (`_LPContext.saturate`).
        gain = _output(op, p)
        change = None if dxs[0] is None else ctx.saturate(op, gain + dxs[0] - xs[0], gain)
        return rules._keep(change, p.mu if p else None)

    def backward(self, op, xs, g, p, factor, a):
        # the gradient times the gain over the input RMS (claims.RMS_NORM_BACKWARD / L2_NORM_BACKWARD); exact in
        # exponent while the radial share cos^2(u, x) stays below a constant < 1 (assumed)
        gain = p.sigma if p else ONE
        if op.attrs.get("norm_kind") == "l2":
            return L2_NORM_BACKWARD.exponent(g=g, gain=gain, size=total_size(op.attrs["over"]), x=xs[0])
        return RMS_NORM_BACKWARD.exponent(g=g, gain=gain, x=xs[0])

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre ``J(x)g`` to first order: ``J(x) dg + dJ(x)[dx] g`` (and ``dgain * J(x)g``)."""

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}]
        for axis in sym.axes[0]:
            terms = []
            part = sym.centered.get(axis)
            if part is not None:
                terms.extend(rules.backward(op, xs, part, p, factor, a))
            dev = sym.devs[0].get(axis)
            if dev is not None:
                # RMS normalization is degree zero, hence its Jacobian is degree -1 and dJ/J = dx/x.
                terms.append(grads[0] + dev - xs[0])
            gain_dev = sym.param_relative.get(axis)
            if gain_dev is not None:
                terms.append(grads[0] + gain_dev)
            centered[0][axis] = mono_max(terms) if terms else None
        return grads, centered

    def param_activation(self, op, xs, a, factor=ONE):      # claims.GAIN_PARAM_GRADIENT, x = the normalised entries
        return rules._pick(GAIN_PARAM_GRADIENT.exponent(copies=rules._broadcast(op), x=l2_shift(op), mean=ONE,
                                                        noise=ONE), a, op)

    def capture_law(self, op, laws, scales):
        # a per-position rescale keeps a frame or a mean; centring removes the mean's component along all-ones
        if op.attrs.get("norm_kind", "rms") == "layer" and laws[0] is Law.MEAN:
            return Law.UNKNOWN
        return laws[0]

    def local_along(self, op, dim, index):
        if op.attrs.get("stats", "features") != "features":
            return None             # the statistics' gradient adds a small dense part at every position: not derived
        return dim not in op.attrs["over"]

    def invariance(self, op, out, copies):
        # x / rms(x): degree 0 in x (the gain scales the output, not the input's scale)
        return [passes(out) | {SCALE}] + [passes(out)] * (op.param is not None)

    def parameter_multiplied_inputs(self, op):
        return (0,) if op.param is not None else ()      # the learned weight multiplies the normalised output

    def homogeneous(self, op):
        return ("param",) if op.param is not None else ()  # degree 0 in x; its gain scales it

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # the gain multiplies the normalised entries

    def carried(self, op):
        return op.inputs

    def own_through(self, op, ins, fwd, scales, ctx):
        return ins[0] - fwd[op.inputs[0]] + fwd[op.output]          # divides by its input's scale

    # ----- structural zeros: eps > 0, so a zero input gives a zero output and a finite Jacobian -------------------
    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], (z[0] if op.param is not None else None)   # dx: the gain times a Jacobian nonzero at 0

    def changes(self, op, d, z0, z1, dp, pz0):
        if op.param is None:                # a fixed map of its input
            return d[0]
        return (dp and not z1[0]) or (not pz0 and d[0])

    def eps_dominated(self, op, z):
        return z[0]

    def eps_moment(self, op, ins):
        if not op.attrs.get("default_eps") and op.attrs.get("eps", 1e-12) == 0:
            return None
        moment = ins[0] * 2                 # the second moment; an L2 norm sums it over its dims
        return moment + total_size(op.attrs["over"]) if op.attrs.get("norm_kind", "rms") == "l2" else moment

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # x / rms(x) is odd; gains are deterministic

    def constants(self, op, step):
        import torch
        zero = _statistic_axes(op, step.shapes[0])
        zero = (step.constants[0] == 0).all(zero, keepdim=True) | _centred_single(op, step.shapes[0])
        return torch.where(zero, 0.0, float("nan")).expand(step.out_shape).to(torch.float64)

    def demand(self, op, step, out):
        from .dependence import reduce_to
        axes = _statistic_axes(op, step.shapes[0])
        # each entry moves its statistic, which the whole group reads (a centred single entry is the constant 0)
        read = out.any(axes, keepdim=True) & (not _centred_single(op, step.shapes[0]))
        x = [read.expand(out.shape).clone()]
        if op.param is None:
            return x, None
        gain = out & read & ~(step.constants[0] == 0).all(axes, keepdim=True)
        if op.attrs.get("stats") == "batch_positions" and op.attrs.get("channel_axis") is not None:
            channel = op.attrs["channel_axis"] % out.dim()
            gain = gain.movedim(channel, -1).reshape(-1, out.shape[channel]).any(0).reshape(step.w_shape)
        else:
            gain = reduce_to(gain, step.w_shape)
        return x, gain

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # checks its layout: it keeps its input's

    def lipschitz(self, op, xs, weight, ctx):
        if op.attrs.get("stats") == "batch_positions":
            return no_rule(op, "no bound derived: batch statistics couple the slots, whose count is not in the shape")
        if feature_axes(op.inputs[0]) != trailing(op.inputs[0]):
            return no_rule(op, "no bound derived: it normalises the trailing axes, which do not hold its features")
        # the normaliser (`lipschitz.normaliser`; mean removal first for layer, a projection) per normalised group,
        # output RMS at most 1 (l2: n^-1/2); the gain then multiplies entrywise
        c = abs(op.attrs.get("constant_gain", 1.0))
        unit = 1 / math.sqrt(ctx.numel(op.attrs["over"])) if op.attrs["norm_kind"] == "l2" else 1.0
        g = const(1.0) if weight is None else weight
        return OpBound(("rms",), (c * g * normaliser(op, _eps(op, ctx)),), c * g * unit,
                       weight=None if weight is None else const(c * unit))

    def normalised_rms(self, op, xs, w, ctx):
        dims = tuple(range(-len(op.attrs["over"]), 0))
        x = xs[0] - xs[0].mean(dims, keepdim=True) if op.attrs["norm_kind"] == "layer" else xs[0]
        return x.pow(2).mean(dims).sqrt()

    def weight_norm(self, op, w, ctx):
        return w.abs().max().item()

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.norm(xs[0], len(op.attrs["over"]), w, eps=_eps(op, ctx),
                              kind=op.attrs.get("norm_kind", "rms"),
                              batch_positions=op.attrs.get("stats") == "batch_positions",
                              feature_axis=op.attrs.get("channel_axis")) \
            * op.attrs.get("constant_gain", 1.0)

    def predict(self, op, xs, ctx):
        _feature_statistics(op)
        kind = op.attrs.get("norm_kind", "rms")
        n = ctx.numel(op.attrs["over"])
        ms = xs[0][0] ** 2 * (1 - 1 / n) if kind == "layer" else xs[0][0] ** 2
        denominator = n * ms + _eps(op, ctx) if kind == "l2" else ms + _eps(op, ctx)
        attenuation = math.sqrt(ms / denominator) if ms else 0.0
        parameter_gain = ctx.init_scale(op) if op.param is not None else 1.0
        if parameter_gain is not None and op.param is not None:
            parameter_gain *= ctx.multiplier(op)
        if op.param is not None and "parameter_map" in op.attrs:
            parameter_gain, _ = mapped_parameter(op.attrs["parameter_map"], parameter_gain)
        parameter_gain = 0.0 if parameter_gain is None else parameter_gain
        gain = attenuation * abs(parameter_gain * op.attrs.get("constant_gain", 1.0))
        return gain, xs[0][1]

    def init(self, op, shape, scale, ctx):
        import torch
        return torch.ones(shape) * scale        # gains start at their scale

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..step_constants import GradientLaw, StepRule, Stat, dense_columns, scaled
        kind = op.attrs.get("norm_kind", "rms")
        if kind == "l2":
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: an L2 norm")
        _feature_statistics(op)
        ctx, x = sc.ctx, xs[0]
        n, eps = ctx.numel(op.attrs["over"]), _eps(op, ctx)
        # LayerNorm centres n iid coordinates, so its expected centred second
        # moment is E[x^2](1 - 1/n); RMSNorm uses the uncentred moment.
        ms = x.rms ** 2 * (1 - 1 / n) if kind == "layer" else x.rms ** 2
        r = ms / (ms + eps)
        fixed_gain = abs(op.attrs.get("constant_gain", 1.0))
        parameter_map = op.attrs.get("parameter_map")
        init_gain = ctx.init_scale(op) if op.param is not None else 1.0
        if init_gain is not None and op.param is not None:
            init_gain *= ctx.multiplier(op)
        init_gain = 0.0 if init_gain is None else init_gain
        mapped_gain, map_derivative = (mapped_parameter(parameter_map, init_gain)
                                       if parameter_map is not None else (init_gain, 1.0))
        mapped_gain = abs(mapped_gain)
        # y includes epsilon attenuation.  The input Jacobian needs the gains,
        # not that attenuation a second time.
        gain = fixed_gain * mapped_gain
        # RMSNorm removes r(2-r)/n of an independent gradient's energy.  LayerNorm
        # additionally projects out the constant direction, giving
        # (1 + r(2-r))/n.  Here r = ms/(ms+eps), with centred ms for LayerNorm.

        def backward(g):
            removed = (1 + r * (2 - r)) / n if kind == "layer" else r * (2 - r) / n
            return (scaled(g, abs(gain) / math.sqrt(ms + eps) * math.sqrt(1 - removed)),)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            xhat = Stat(math.sqrt(r), kurt=x.kurt)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(x), coherence=sc.coherence(x, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=x.kurt, inherit=True)

    def limit(self, op, model, xs, layer, name):
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm over growing
        dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        axes = model.act_axes(op.output)

        def normalise(a):
            return self.run(op, [a], None, model.ctx)
        grows = [d for d in op.attrs["over"] if model.layout.grows(d)]
        if op.attrs.get("norm_kind", "rms") == "l2" and grows:     # eps against the particles' sum, not the true one
            coef, power = model.layout.sum_factor(grows)
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2))
        elif op.attrs.get("stats", "features") == "features":     # its exact input gradient (`Tape.smooth`'s radial)
            over = tuple(range(len(axes) - len(op.attrs["over"]), len(axes)))
            out = model.smooth(normalise, op, xs[0], axes, name, radial=(lambda a: radial_share(op, a, model.ctx), over))
        else:
            out = model.smooth(normalise, op, xs[0], axes, name)
        if op.param is not None:
            from .. import torch_ops
            out = model.tape.bilinear(torch_ops.gain, out, model.param(op, layer), axes, name=name)
        return out


def radial_share(op, x, ctx):
    """share = eps / (ms + eps), kept over the normalised dims: x . J^T g = share f(x) . g (J x = share f(x))."""
    dims = tuple(range(x.dim() - len(op.attrs["over"]), x.dim()))
    kind = op.attrs.get("norm_kind", "rms")
    if kind == "layer":
        x = x - x.mean(dims, keepdim=True)
    ms = x.pow(2).sum(dims, keepdim=True) if kind == "l2" else x.pow(2).mean(dims, keepdim=True)
    eps = _eps(op, ctx)
    return eps / (ms + eps)


def _feature_statistics(op) -> None:
    """Prediction and first-step coefficients currently require feature statistics."""
    if op.attrs.get("stats", "features") != "features":
        raise NotImplementedError(f"norm {op.output.name} with {op.attrs['stats']} statistics")


def l2_shift(op) -> Mono:
    """A unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1). (Also read as `rules._l2_shift`.)"""
    if op.attrs.get("norm_kind") == "l2":       # claims.L2_NORM_OUTPUT
        (shift,) = L2_NORM_OUTPUT.exponent(gain=ONE, size=total_size(op.attrs["over"]))
        return shift
    return ONE


def _output(op, p):
    """Output scale of a norm: its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2 conversion for
    an "l2" norm."""
    (out,) = RMS_NORM_OUTPUT.exponent(gain=p.sigma if p else ONE)
    return out + l2_shift(op)
