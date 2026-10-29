"""norm: RMSNorm / LayerNorm / unit-L2 norm over ``over`` (``norm_kind``, a `Reduction`), optionally times a learned
gain."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import rules
from ..assumptions import LAYER_NORM_IID, NORM_EPS_DOMINANCE, SHARED_BATCH_MEAN, Coherence, Stated
from ..capture import Law
from ..claims import GAIN_PARAM_GRADIENT, L2_NORM_BACKWARD, L2_NORM_OUTPUT, RMS_NORM_BACKWARD, RMS_NORM_OUTPUT
from ..exponents import ONE, Mono, mono_max
from ..graph import Count, Dim, Graph, Reduction, Tensor
from ..lipschitz import OpBound, const, feature_axes, no_rule, normaliser, trailing
from .base import (SCALE, Accumulation, Primitive, RegimeRead, Sums, backward_coherence, mapped_parameter, passes,
                   weight_gradient)


def _statistic_axes(op, shape) -> tuple[int, ...]:
    """The executed axes one statistic of the norm is computed over (`_normalise`)."""
    reduction, n = op.attrs["over"], len(shape)
    return tuple(range(n - len(reduction.extents), n)) if reduction.axes is None else reduction.axes


def couples_slots(op) -> bool:
    """Whether the statistic sums over batch or position entries (BatchNorm), so every slot reads every other."""
    return any(isinstance(extent, Count) for extent in op.attrs["over"].extents)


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
    sums = Sums.DECLARED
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
    def norm(graph: Graph, x: Tensor, name: str, gain: bool = True, over: tuple[Dim, ...] | Reduction | None = None,
             gain_dims: tuple[Dim, ...] | None = None, kind: str = "rms", eps: float = 1e-12,
             constant_gain: float = 1.0, default_eps: bool = False, clamp: bool = False) -> Tensor:
        """Normalise over a feature suffix ``over`` or an explicit `Reduction` over executed axes (BatchNorm's batch and
        positions, `F.normalize` over any axis). ``clamp``: an l2 norm clamped below at its eps (`F.normalize`) instead
        of eps added to its square."""
        if kind not in ("rms", "l2", "layer"):
            raise ValueError(f"unknown norm kind {kind!r}")
        if clamp and kind != "l2":
            raise ValueError(f"norm {name}: a clamped epsilon is defined for l2 norms only")
        if not isinstance(over, Reduction):
            over = Reduction.of(graph, graph._suffix(x, over), f"norm {name}")
        p = graph._param(name, graph._suffix(x, gain_dims)) if gain else None
        attrs = {"clamp": True} if clamp else {}
        if default_eps:
            attrs["default_eps"] = True
        if constant_gain != 1.0:
            attrs["constant_gain"] = constant_gain
        if p is not None:
            attrs["uses"] = graph._parameter_uses(x, p.out_dims, name=name)
        return graph._op(Norm.kind, (x,), x.dims, name, param=p, over=over, norm_kind=kind, eps=eps, **attrs)

    # ----- theory --------------------------------------------------------------------------------------------------
    def regime_reads(self, op):
        length = op.attrs["over"].size / 2 if op.attrs.get("norm_kind") == "l2" else ONE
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
            return L2_NORM_BACKWARD.exponent(g=g, gain=gain, size=op.attrs["over"].size, x=xs[0])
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
        if couples_slots(op):
            return None             # the statistics' gradient adds a small dense part at every position: not derived
        return dim not in op.attrs["over"].extents

    def invariance(self, op, out, copies):
        # x / rms(x): degree 0 in x (the gain scales the output, not the input's scale)
        return [passes(out) | {SCALE}] + [passes(out)] * (op.param is not None)

    def parameter_multiplied_inputs(self, op):
        return (0,) if op.param is not None else ()      # the learned weight multiplies the normalised output

    def homogeneous(self, op):
        return ("param",) if op.param is not None else ()  # degree 0 in x; its gain scales it

    def sum_rule(self, op, d):
        """The statistics over ``over`` (`Reduction.size`: feature dims and BatchNorm's batch / position counts): a mean
        square of nonnegative terms (aligned), a LayerNorm's mean of zero-mean iid features (`LAYER_NORM_IID`) or of
        batch entries sharing a mean (`SHARED_BATCH_MEAN`: aligned, an upper bound); backward, the radial projection
        sum_i x_i (gain g)_i (and a LayerNorm's mean of gain g) at `backward_coherence` (its aligned reading bounds any
        sum; its init one is `weight_gradient`'s over batch entries); a gain's weight gradient."""
        size, layer = op.attrs["over"].size, op.attrs.get("norm_kind", "rms") == "layer"
        aligned = rules.aligned_gain(size, Coherence.ALIGNED)
        mean = (Accumulation("mean", size, aligned, (SHARED_BATCH_MEAN,), True) if couples_slots(op) else
                Accumulation("mean", size, rules.init_gain(size), (LAYER_NORM_IID,)))
        sums = (mean,) if layer else ()
        sums += (Accumulation("mean square", size, aligned),)
        x = op.inputs[0]
        if x.producer is not None and d.grad.get(x.name) is not None:     # a graph input's gradient is not formed
            how, stated = backward_coherence(d)
            gradient = (("mean gradient",) if layer else ()) + ("radial gradient",)
            sums += tuple(Accumulation(what, size, rules.aligned_gain(size, how), stated, bool(stated))
                          for what in gradient)
        if op.param is not None and op.param.trainable:
            gradient = weight_gradient(op, d, d.graph.positions)
            slots = sum((e.scale for e in op.attrs["over"].extents if isinstance(e, Count)), Mono())
            if not slots.le(gradient.length):     # the gain multiplies every slot its statistic sums over
                raise ValueError(f"{op.output.name}: the gain's weight gradient sums {gradient.length} terms, fewer "
                                 f"than the {slots} batch / position slots its statistic spans; declare the uses")
            sums += (gradient,)
        return sums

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
        # a clamp at eps binds where ||x||^2 ~ eps^2: the same exponent test as an added eps (both are constants)
        if not op.attrs.get("default_eps") and op.attrs.get("eps", 1e-12) == 0:
            return None
        moment = ins[0] * 2                 # the second moment; an L2 norm sums it over its dims
        return moment + op.attrs["over"].size if op.attrs.get("norm_kind", "rms") == "l2" else moment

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
        if op.attrs.get("channel_axis") is not None:
            channel = op.attrs["channel_axis"] % out.dim()
            gain = gain.movedim(channel, -1).reshape(-1, out.shape[channel]).any(0).reshape(step.w_shape)
        else:
            gain = reduce_to(gain, step.w_shape)
        return x, gain

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # checks its layout: it keeps its input's

    def lipschitz(self, op, xs, weight, ctx):
        if couples_slots(op):
            return no_rule(op, "no bound derived: batch statistics couple the slots, whose count is not in the shape")
        if op.attrs["over"].axes is None and feature_axes(op.inputs[0]) != trailing(op.inputs[0]):
            return no_rule(op, "no bound derived: it normalises the trailing axes, which do not hold its features")
        # the normaliser (`lipschitz.normaliser`; mean removal first for layer, a projection) per normalised group,
        # output RMS at most 1 (l2: n^-1/2); the gain then multiplies entrywise
        c = abs(op.attrs.get("constant_gain", 1.0))
        # (its groups are feature entries of one slot: the reduction holds no count)
        unit = 1 / math.sqrt(ctx.numel(op.attrs["over"].extents)) if op.attrs["norm_kind"] == "l2" else 1.0
        g = const(1.0) if weight is None else weight
        return OpBound(("rms",), (c * g * normaliser(op, _eps(op, ctx)),), c * g * unit,
                       weight=None if weight is None else const(c * unit))

    def normalised_rms(self, op, xs, w, ctx):
        dims = _statistic_axes(op, xs[0].shape)
        x = xs[0] - xs[0].mean(dims, keepdim=True) if op.attrs["norm_kind"] == "layer" else xs[0]
        return x.pow(2).mean(dims).sqrt()

    def run(self, op, xs, w, ctx):
        return _normalise(op, xs[0], w, ctx)

    def predict(self, op, xs, ctx):
        kind = op.attrs.get("norm_kind", "rms")
        if kind != "l2":
            _feature_statistics(op)
        n = reduction_count(op, ctx)
        ms = xs[0][0] ** 2 * (1 - 1 / n) if kind == "layer" else xs[0][0] ** 2
        eps = _eps(op, ctx)
        if op.attrs.get("clamp"):      # x / max(||x||, eps): ||x||^2 = n ms
            attenuation = math.sqrt(ms) / max(math.sqrt(n * ms), eps) if ms else 0.0
        else:
            denominator = n * ms + eps if kind == "l2" else ms + eps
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
        n, eps = reduction_count(op, ctx), _eps(op, ctx)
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
            xhat = Stat(math.sqrt(r), x.rho, kurt=x.kurt, rho_across=x.rho_across,
                        uses=x.uses, positions=x.positions)
            multiplier = ctx.multiplier(op) * fixed_gain * map_derivative
            return GradientLaw(rows, dense_columns(1, uses, xhat), multiplier, g, uses, False, xhat,
                               corr=sc.pair_correlation(xhat), coherence=sc.coherence(op, xhat, g))
        return StepRule(backward, gradient=None if op.param is None else gradient, kurt=x.kurt, inherit=True)

    def limit(self, op, model, xs, layer, name):
        """The normalisation (the executor's, without its gain), then the gain as a product. An L2 norm over growing
        dims divides by a sum over them: true sum = r^power x coef x the particles' sum."""
        axes = model.act_axes(op.output)
        _feature_statistics(op)
        over, clamp = op.attrs["over"].extents, op.attrs.get("clamp", False)
        grows = [d for d in over if model.layout.grows(d)]
        coef, power = model.layout.sum_factor(grows)
        # the norm grows like r^(lead + power/2) past the fixed eps: the clamp never binds (eps = 0). Dominant term
        # only: a row whose leading coefficient vanishes (structurally zero, masked) could still clamp.
        lead = xs[0].value.lead
        if clamp and (lead is None or lead + Fraction(power, 2) <= 0):
            raise NotImplementedError(f"{name}: the TP limit of a clamped l2 norm whose clamp may bind (the norm is "
                                      "Theta(1) or smaller: not smooth at its threshold)")

        def normalise(a):
            return _normalise(op, a, None, model.ctx, 0.0 if clamp else None)
        if op.attrs.get("norm_kind", "rms") == "l2" and grows:     # eps against the particles' sum, not the true one
            out = model.smooth(lambda a: normalise(a) / math.sqrt(coef), op, xs[0], axes, name,
                               shift=Fraction(-power, 2))
        else:       # its exact input gradient (`Tape.smooth`'s radial; none for a clamp, which needs lead > 0)
            dims = tuple(range(len(axes) - len(over), len(axes)))
            out = model.smooth(normalise, op, xs[0], axes, name,
                               radial=None if clamp else (lambda a: radial_share(op, a, model.ctx), dims))
        if op.param is not None:
            from .. import torch_ops
            out = model.tape.bilinear(torch_ops.gain, out, model.param(op, layer), axes, name=name)
        return out


def radial_share(op, x, ctx):
    """share = eps / (ms + eps), kept over the normalised dims: x . J^T g = share f(x) . g (J x = share f(x))."""
    dims = tuple(range(x.dim() - len(op.attrs["over"].extents), x.dim()))
    kind = op.attrs.get("norm_kind", "rms")
    if kind == "layer":
        x = x - x.mean(dims, keepdim=True)
    ms = x.pow(2).sum(dims, keepdim=True) if kind == "l2" else x.pow(2).mean(dims, keepdim=True)
    eps = _eps(op, ctx)
    return eps / (ms + eps)


def _feature_statistics(op) -> None:
    """Rules that read the statistic as one over the trailing feature dims (init prediction of rms / layer norms,
    first-step coefficients, the TP limit)."""
    if op.attrs["over"].axes is not None:
        raise NotImplementedError(f"norm {op.output.name} reduces executed axes {op.attrs['over']}, not its trailing "
                                  "feature dims")


def _normalise(op, x, w, ctx, eps=None):
    """The executor's normalisation of ``x`` (without its gain unless ``w``); ``eps``: instead of the op's."""
    from .. import torch_ops
    reduction = op.attrs["over"]
    dims = tuple(range(-len(reduction.extents), 0)) if reduction.axes is None else reduction.axes
    return torch_ops.norm(x, dims, w, eps=_eps(op, ctx) if eps is None else eps,
                          kind=op.attrs.get("norm_kind", "rms"), clamp=op.attrs.get("clamp", False),
                          channel_axis=op.attrs.get("channel_axis")) * op.attrs.get("constant_gain", 1.0)


def l2_shift(op) -> Mono:
    """A unit-L2 norm over D entries makes each entry D^-1/2 (unit-RMS: 1). (Also read as `rules._l2_shift`.)"""
    if op.attrs.get("norm_kind") == "l2":       # claims.L2_NORM_OUTPUT
        (shift,) = L2_NORM_OUTPUT.exponent(gain=ONE, size=op.attrs["over"].size)
        return shift
    return ONE


def reduction_count(op, ctx) -> int:
    """The number of entries the op's statistic sums over at ``ctx``'s shape (exact position counts)."""
    extents = op.attrs["over"].extents
    return ctx.numel([e for e in extents if isinstance(e, Dim)]) \
        * math.prod(ctx.position_count(e.expr) for e in extents if not isinstance(e, Dim))


def _output(op, p):
    """Output scale of a norm: its gain's (claims.RMS_NORM_OUTPUT, for any input), then the unit-L2 conversion for
    an "l2" norm."""
    (out,) = RMS_NORM_OUTPUT.exponent(gain=p.sigma if p else ONE)
    return out + l2_shift(op)
