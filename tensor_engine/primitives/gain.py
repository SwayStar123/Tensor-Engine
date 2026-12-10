"""gain: x * w with a learned parameter w broadcast over x (e.g. a per-head temperature)."""
from __future__ import annotations

from dataclasses import replace

from .. import rulelang
from ..assumptions import MULTIPLIER_SCALE_BOUNDS, PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Dim, Graph, Tensor, parameter_axes
from ..lipschitz import OpBound
from ..rulelang import COPIES, DX, G, ONE_, SIGMA, X, Acting, Var, broadcast_pick, claim, present
from ..index_maps import position_wise
from .base import (first_order, CARRIES, KEPT, PARAM, POSITION, SUBGAUSSIAN, ZERO, BaseValue, Dependence, OwnGains,
                   Primitive, Sums, Tail, bounded, constant_start, derived_scale_tail, init_value,
                   init_value_and_derivative, param_along, passes, per_entry_support, refuse_unknown_gain, rescaled,
                   same_axes, sign_symmetric_draw, unit_start, unknown_value, use_positions, weight_gradient,
                   NONNEGATIVE, multiplied_ceiling)


def aligned(op, w):
    """The parameter ``w`` (its dims in order) laid out against the trailing feature dims of the op's output, size 1
    where it does not vary: a per-head gain of a (heads, features) tensor is not a suffix of it."""
    own = list(op.param.out_dims) + list(op.param.in_dims)
    dims = list(op.output.dims)
    if own == dims[len(dims) - len(own):]:
        return w
    axes = parameter_axes(tuple(dims), tuple(own), op.output.name)
    sizes = iter(w.shape)
    indexed = set(axes)
    return w.reshape([next(sizes) if axis in indexed else 1 for axis in range(len(dims))])


def _map_sign(op) -> int | None:
    """The sign of the gain's parameter map at every parameter value (`frontend.ParameterMap.sign`; none: unsigned)."""
    parameter_map = op.attrs.get("parameter_map")
    return None if parameter_map is None else parameter_map.sign


class Gain(BaseValue, Primitive):
    kind = "gain"
    reads_moments = True
    keeps_span = True         # a diagonal map (`linear.span_rank`)
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise
    sums = Sums.DECLARED
    assumes = (PRODUCT_CHANGE_MOMENTS, MULTIPLIER_SCALE_BOUNDS)
    elementwise = True
    layout_preserving = True
    equivariant = True
    affine = True
    constant_param = True                   # starts at ones

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        axes = parameter_axes(op.inputs[0].dims, op.param.out_dims, op.output.name)     # as executed (`aligned`)
        return same_axes(op, [0]) + [[("param", "out_dims", j), ("in", 0, k)] for j, k in enumerate(axes)]

    builders = ("gain",)

    def index_map(self, op):
        return position_wise(op)

    @staticmethod
    def gain(graph: Graph, x: Tensor, name: str, dims: tuple[Dim, ...], param_name: str | None = None) -> Tensor:
        """Multiply by a learned parameter broadcast over x (e.g. a per-head temperature); ``dims``
        are the dims of x the parameter varies along (any subset, possibly empty for a scalar)."""
        p = graph._param(param_name or name, dims, shared=param_name is not None)
        return graph._op(Gain.kind, (x,), x.dims, name, param=p,
                         uses=graph._parameter_uses(x, dims, name=name), fixed_coefficients=p.fan_out == ONE)

    def forward_sums(self, op):
        return ()                           # its parameter's gradient sums; the forward multiplies

    def sum_rule(self, op, d):
        """The weight gradient over its uses (`weight_gradient`), P_eff the graph's positions."""
        return (weight_gradient(op, d, use_positions(op, d.graph)),) if op.param.trainable else ()

    def capture_law(self, op, laws, scales):
        return laws[0]

    def entry_tail(self, op, tails):
        # x * w, w at init a constant times a derived scale (`init`, a traced "const": `derived_scale_tail`) or a
        # Gaussian draw: a bounded x times Gaussian entries is sub-Gaussian (|x w| <= M |w|, whatever x's dependence
        # on w), its entries independent along the dims w varies along only (one w entry multiplies all its copies;
        # none if tied: `param_along`); a sub-Gaussian x times them is sub-exponential only. A pretrained or kept
        # module w has no init law
        law = op.param.init_law
        if op.param.pretrained is not None or law == "rescaled":
            return None
        if sign_symmetric_draw(op):
            return Tail(SUBGAUSSIAN, param_along(op, op.param.shape)) if bounded(tails[0]) else None
        return derived_scale_tail(tails[0])

    def entry_floor(self, op, floors):
        # x f(w) >= 0 for x >= 0 through a parameter map f >= 0 at every parameter value (exp(w), `ParameterMap.sign`)
        return NONNEGATIVE if _map_sign(op) == 1 and floors[0] is not None else None

    def entry_ceiling(self, op, floors, ceilings):
        # x f(w) <= 0 through a parameter map of one sign at every parameter value (-exp(w) <= 0)
        return multiplied_ceiling(_map_sign(op), floors[0], ceilings[0])

    def parameter_multiplied_inputs(self, op):
        return (0,)

    def base_value(self, op, bases, graph):
        """Its input's at a unit start; a drawn gain varies along its own dims, so no mean over them is kept."""
        if not unit_start(op) or bases[0] is None:
            return None
        drawn = unknown_value(op) is not None
        return bases[0]._replace(mean_over=bases[0].mean_over - set(op.param.out_dims)) if drawn else bases[0]
    def updates_forward_direction(self, op):
        if "fixed_coefficients" not in op.attrs:     # set by `gain` from the gain's fan-out
            raise DerivationError(f"{op.output.name}: a gain op without `fixed_coefficients`, so whether its step only "
                                  "rescales fixed init vectors is unknown")
        return op.attrs["fixed_coefficients"]

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "gain", forward=claim("GAIN_FORWARD", sigma=SIGMA, x=X),
        # the constant init gain (term 0) and the grown gain (term 2) acting on the input's change
        delta=Acting(present("GAIN_DELTA", sigma=Var("sigma"), dx=DX, mu=Var("mu"), x=X, grown=Var("grown")),
                     init=(0,), grown=(2,), decorrelates=False),
        backward=(claim("GAIN_BACKWARD", g=G, sigma=SIGMA),),
        param_activation=broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES, x=X, mean=ONE_, noise=ONE_),
                                        (UNCORRELATED_COPY_GRADIENTS,)))
    claims = rule_set.claims()

    def rescaling(self, op):
        return rescaled(op, {0: 1, PARAM: 1})  # x * w

    def linear_inputs(self, op):
        return (0,) if op.value_mapped else (0, "param")    # x * f(w): linear in w only for the identity map

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # x * w: one scalar map per entry

    def gradient_support(self, op):
        return per_entry_support(op, frozenset({"fixed_coefficients"}))

    def hidden_after(self, op, hidden):
        return KEPT if hidden == ZERO else None     # 0 g = 0 for a finite gain; -inf g has g's (either) sign

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        return Dependence()     # its input times a parameter independent of it at init

    def own_gains(self, op):
        return OwnGains(lambda xs, y, a: (a.param(op),))

    # ----- structural zeros: x * w ---------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        return [passes(out, {POSITION})] + [passes(out)] * (op.param is not None)

    def forward_zero(self, op, z, pz):
        return z[0] or bool(pz)

    def backward_zero(self, op, z, pz):
        return [bool(pz)], z[0]

    def changes(self, op, d, z0, z1, dp, pz0):
        return (dp and not z1[0]) or (not pz0 and d[0])        # dw x1 + w0 dx

    def init_parity(self, op, xs, sweep):
        return xs[0]                        # w multiplies, independent of x: x's oddness holds

    def constants(self, op, step):
        return step.constants[0].where(step.constants[0] == 0, float("nan"))

    # ----- execution -----------------------------------------------------------------------------------------------
    def lipschitz_layouts(self, op):
        return True                    # entrywise

    def lipschitz(self, op, xs, weight, ctx):
        (x,) = xs
        norm = "max" if x.norm == "max" else "rms"            # entrywise products hold in either
        return OpBound((norm,), (weight,), weight * x.size_in(norm), norm, weight=x.size_in(norm),
                       also={"max": weight * x.size_in("max")})

    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        if "channel_axis" in op.attrs:            # one feature axis, at that executed axis
            shape = [1] * xs[0].dim()
            shape[op.attrs["channel_axis"]] = w.numel()
            return torch_ops.gain(xs[0], w.reshape(shape))
        return torch_ops.gain(xs[0], aligned(op, w))

    def predict(self, op, xs, ctx):
        return xs[0][0] * abs(init_value(op, ctx)), xs[0][1]

    def init(self, op, shape, scale, ctx):
        return constant_start(op, shape, scale, ctx)

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        from ..along import structured
        from ..step_constants import (GAUSSIAN_ROWS, GradientLaw, StepRule, broadcast_gain_probe, dense_columns,
                                      gain_population, scaled)
        refuse_unknown_gain(op)
        ctx, x = sc.ctx, xs[0]
        w, derivative = init_value_and_derivative(op, ctx)

        def gradient(g):
            broadcast_gain_probe(op, g)
            rows = ctx.numel(op.param.shape)
            uses = sc.uses(op, x) * ctx.numel(op.output.dims) / rows
            multiplier = ctx.multiplier(op) * derivative
            gaussian = x.row == GAUSSIAN_ROWS and rows == ctx.numel(op.output.dims) and not structured(x.along)
            mean, spread, g = gain_population(sc, op, g, x, uses * w * x.rms ** 2, multiplier, None,
                                              gaussian=gaussian)
            return GradientLaw(rows, dense_columns(1, uses, x), multiplier, g, uses, False, x,
                               corr=sc.pair_correlation(x), coherence=sc.coherence(op, x, g), mean=mean,
                               mean_sd=spread, output_signal=rows == ctx.numel(op.output.dims))
        along = replace(x.along, mean=-x.along.mean) if w < 0 and x.along is not None and x.along.mean else x.along
        def backward(g):
            return (scaled(g, w if g.lost is not None and g.lost.stored else abs(w)),)

        return StepRule(backward, gradient=gradient, kurt=x.kurt, inherit=True,     # claims.GAIN_BACKWARD
                        structured=True, fixed_directions=True, along=along, row=x.row,     # w x: x's row law scaled
                        value=None if x.value is None else w * x.value, energy_scale=w ** 2)

    def limit(self, op, model, xs, layer, name):
        return model.tape.bilinear(model.fn(op), xs[0], model.param(op, layer), model.act_axes(op.output),
                                   name=name, weighted=1)       # one weight per output entry

    def limit_fluctuation(self, op, model, layer, exponent, coef):
        w = model.param(op, layer).value
        if w.is_zero:
            return None
        return exponent + w.lead, coef * w.terms[w.lead].coef.abs().mean().item()
