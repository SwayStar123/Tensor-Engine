"""norm: RMSNorm / unit-L2 norm over ``over`` (``norm_kind``), optionally times a learned gain."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import provenance, rules
from ..assumptions import NORM_EPS_DOMINANCE, Stated
from ..claims import GAIN_PARAM_GRADIENT, L2_NORM_BACKWARD, L2_NORM_OUTPUT, RMS_NORM_BACKWARD, RMS_NORM_OUTPUT
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Tensor, total_size
from .base import SCALE, Primitive, passes

STATS = ("features", "batch_positions")     # what a statistic is computed over (`Graph.norm`)


class Norm(Primitive):
    kind = "norm"
    equivariant = True
    assumes = (NORM_EPS_DOMINANCE,       # every norm variant (rms, l2, with or without a gain)
               Stated("bounded radial share",
                      "a norm's input gradient is the output gradient times the gain over the input's RMS: exact in "
                      "exponent while the gradient's radial share cos^2(g, x) stays below a constant < 1"))

    claims = ("RMS_NORM_OUTPUT", "L2_NORM_OUTPUT", "RMS_NORM_BACKWARD", "L2_NORM_BACKWARD", "GAIN_PARAM_GRADIENT")

    builders = ("norm",)

    @staticmethod
    def norm(graph: Graph, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: str = "rms", stats: str = "features",
             eps: float = 1e-12, constant_gain: float = 1.0) -> Tensor:
        """RMSNorm/LayerNorm over ``over`` (default: all dims), optionally times a learned gain.

        ``gain_dims`` (a suffix of x.dims) shares the gain, e.g. QK-norm gains shared across heads.
        ``stats``: what each normalising statistic is computed over. "features" (default): each position's
        entries over ``over``. "batch_positions": each feature of ``over`` over the batch and the positions
        (BatchNorm, in training mode). The scale rules are the same for both (output entries O(1) times the
        gain, invariant to the input's scale, gradient g * gain / x, a change passed on relative to the
        input's scale): only the number of entries a statistic averages differs, and it is fixed for
        "batch_positions" (batch and positions do not scale), so its normaliser is an O(1)-relative noisy
        estimate rather than a law-of-large-numbers one. Recorded for the executor (default: not recorded).
        """
        over = graph._suffix(x, over)
        if kind not in ("rms", "l2", "layer"):
            raise ValueError(f"unknown norm kind {kind!r}")
        if stats not in STATS:
            raise ValueError(f"unknown norm statistics {stats!r}; one of {STATS}")
        p = graph._param(name, graph._suffix(x, gain_dims)) if gain else None
        attrs = {} if stats == "features" else {"stats": stats}
        if constant_gain != 1.0:
            attrs["constant_gain"] = constant_gain
        return graph._op(Norm.kind, (x,), x.dims, name, param=p, over=over, norm_kind=kind, eps=eps, **attrs)

    # ----- theory --------------------------------------------------------------------------------------------------
    def forward(self, op, xs, p, ctx):
        return [_output(op, p)]

    def delta(self, op, xs, dxs, p, ctx):
        # A norm divides by its input's scale, so it passes on the *relative* change.
        # Using that needs the input scale exactly, not just an upper bound.
        # Its output lies on a sphere, so the change saturates at a full rotation.
        dx = dxs[0]
        x_exact = ctx.exact(op, xs[0])
        gain = _output(op, p)            # also bounds any change of the output (claims.RMS_NORM_OUTPUT)
        if dx is None:
            change = None
        elif isinstance(dx, Mono):
            relative = gain + dx - x_exact
            # the min of two power laws is a power law only when they are ordered on every axis; otherwise read
            # the saturated bound (a componentwise min would under-estimate on rays where both axes grow)
            change = relative if relative.le(gain) else gain
        elif x_exact == ONE:
            change = gain + dx
        else:
            change = gain   # LP with an input not at unit scale: use the saturated bound
        return rules._keep(change, p.mu if p else None)

    def backward(self, op, xs, g, p, factor, a):
        # the gradient times the gain over the input RMS (claims.RMS_NORM_BACKWARD / L2_NORM_BACKWARD); exact in
        # exponent while the radial share cos^2(u, x) stays below a constant < 1 (assumed)
        gain = p.sigma if p else ONE
        if op.attrs.get("norm_kind") == "l2":
            return L2_NORM_BACKWARD.exponent(g=g, gain=gain, size=total_size(op.attrs["over"]), x=xs[0])
        return RMS_NORM_BACKWARD.exponent(g=g, gain=gain, x=xs[0])

    def param_activation(self, op, xs, a, factor=ONE):      # claims.GAIN_PARAM_GRADIENT, x = the normalised entries
        return rules._pick(GAIN_PARAM_GRADIENT.exponent(copies=rules._broadcast(op), x=l2_shift(op), mean=ONE,
                                                        noise=ONE), a)

    def invariance(self, op, out, copies):
        # x / rms(x): degree 0 in x (the gain scales the output, not the input's scale)
        return [passes(out) | {SCALE}] + [passes(out)] * (op.param is not None)

    def homogeneous(self, op):
        return ("param",) if op.param is not None else ()  # degree 0 in x; its gain scales it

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

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # x / rms(x) is odd; gains are deterministic

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        _feature_statistics(op)
        return torch_ops.norm(xs[0], len(op.attrs["over"]), w, eps=op.attrs.get("eps", 1e-12),
                              kind=op.attrs.get("norm_kind", "rms")) * op.attrs.get("constant_gain", 1.0)

    def predict(self, op, xs, ctx):
        _feature_statistics(op)
        kind = op.attrs.get("norm_kind", "rms")
        if kind == "layer" and not provenance.centred_mean(op.inputs[0]):
            raise NotImplementedError(f"LayerNorm {op.output.name}: centred moments require a zero-mean input law")
        n = ctx.numel(op.attrs["over"])
        ms = xs[0][0] ** 2 * (1 - 1 / n) if kind == "layer" else xs[0][0] ** 2
        attenuation = math.sqrt(ms / (ms + op.attrs.get("eps", 1e-12))) if ms else 0.0
        parameter_gain = (op.attrs["parameter_map"].value if "parameter_map" in op.attrs
                          else ctx.init_scale(op)) if op.param is not None else 1.0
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
        if kind == "layer" and not provenance.centred_mean(op.inputs[0]):
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: centred moments require a "
                                      "zero-mean input law")
        _feature_statistics(op)
        ctx, x = sc.ctx, xs[0]
        n, eps = ctx.numel(op.attrs["over"]), op.attrs["eps"]
        # LayerNorm centres n iid coordinates, so its expected centred second
        # moment is E[x^2](1 - 1/n); RMSNorm uses the uncentred moment.
        ms = x.rms ** 2 * (1 - 1 / n) if kind == "layer" else x.rms ** 2
        r = ms / (ms + eps)
        fixed_gain = abs(op.attrs.get("constant_gain", 1.0))
        parameter_map = op.attrs.get("parameter_map")
        mapped_gain = abs(parameter_map.value) if parameter_map is not None else (
            ctx.init_scale(op) if op.param is not None else 1.0)
        # y includes epsilon attenuation.  The input Jacobian needs the gains,
        # not that attenuation a second time.
        gain = fixed_gain * mapped_gain
        if op.param is not None and ctx.multiplier(op) != 1.0:
            raise NotImplementedError(f"first-step coefficients of {op.output.name}: a gain with a forward multiplier")
        # RMSNorm removes r(2-r)/n of an independent gradient's energy.  LayerNorm
        # additionally projects out the constant direction, giving
        # (1 + r(2-r))/n.  Here r = ms/(ms+eps), with centred ms for LayerNorm.

        def backward(g):
            removed = (1 + r * (2 - r)) / n if kind == "layer" else r * (2 - r) / n
            return (scaled(g, abs(gain) / math.sqrt(ms + eps) * math.sqrt(1 - removed)),)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op) * ctx.numel(op.output.dims) / rows     # claims.GAIN_PARAM_GRADIENT: sum over the copies too
            xhat = Stat(math.sqrt(r), kurt=x.kurt)
            derivative = parameter_map.derivative if parameter_map is not None else 1.0
            multiplier = ctx.multiplier(op) * fixed_gain * derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(x), coherence=sc.coherence(x, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=x.kurt, inherit=True)

    def limit(self, op, model, xs, layer, name):
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm over growing
        dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        axes = model.act_axes(op.output.dims)

        def normalise(a):
            return self.run(op, [a], None, model.ctx)
        grows = [d for d in op.attrs["over"] if model.layout.grows(d)]
        if op.attrs.get("norm_kind", "rms") == "l2" and grows:
            coef, power = model.layout.sum_factor(grows)
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2))
        else:
            out = model.smooth(normalise, op, xs[0], axes, name)
        if op.param is not None:
            from .. import torch_ops
            out = model.tape.bilinear(torch_ops.gain, out, model.param(op, layer), axes, name=name)
        return out



def _feature_statistics(op) -> None:
    """The executor normalises each position over features; a norm with other statistics (BatchNorm's batch x
    positions, `Graph.norm(stats=...)`) is not executed rather than run as the wrong normalisation."""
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
