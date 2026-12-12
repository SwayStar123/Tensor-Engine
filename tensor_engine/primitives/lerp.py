"""lerp: a + w (b - a) with a learned (O(1)) interpolation weight w, e.g. hourglass skips. The weight is a vector
parameter of dims ``dims`` (a suffix of the operands' dims, or one scalar)."""
from __future__ import annotations

import math
from dataclasses import replace
from fractions import Fraction

from .. import provenance, rulelang
from ..assumptions import PRODUCT_CHANGE_MOMENTS, UNCORRELATED_COPY_GRADIENTS
from ..capture import join_scaled, leading_indices
from ..errors import DerivationError
from ..exponents import mono_max
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound
from ..rulelang import (COPIES, DX, G, ONE_, SIGMA, X, Acting, Cat, Change, Input, MaxOf, Term, Var, broadcast_pick,
                        claim, present)
from ..index_maps import position_wise
from .base import (first_order, CARRIES, Dependence, Primitive, Sums, equal, own_sum, rescaled, weight_gradient, weight_std,
                   param_axes, same_axes, suffix_axes, per_entry_support, use_positions)


# the gradient to the end: claims.LERP_BACKWARD (g + sigma); to the start: dy (1 - w), at most max(g, g + sigma)
TO_END = Term(claim("LERP_BACKWARD", g=G, sigma=SIGMA), 0, 1)


def _root_mean(ma: float, mb: float, s: float) -> float:
    """E sqrt(m(w)), m(w) = (1 - w)^2 ma + w^2 mb, w ~ N(0, s^2): closed where one of ma, mb, s is 0, else the midpoint of the
    core's certified enclosure (`gauss_quad.expectations`), refused beyond `MOMENT_TOLERANCE`."""
    from ..constants import MOMENT_TOLERANCE
    from ..errors import FirstStepRefused
    from ..gauss_quad import Program, expectations
    from ..step_constants import folded_mean
    if ma + mb == 0:
        return 0.0
    if s == 0:
        return math.sqrt(ma)
    if mb == 0:
        return math.sqrt(ma) * folded_mean(1.0, s)
    if ma == 0:
        return math.sqrt(mb) * folded_mean(0.0, s)
    q = Fraction(mb) / Fraction(ma)         # sqrt(ma) E sqrt((1 - s Z)^2 + q s^2 Z^2): positive, scaled to O(1)
    b = Program()
    z = b.scaled(Fraction(s), b.var())
    out = b.sqrt(b.add(b.sq(b.sub(b.rat(1), z)), b.scaled(q, b.sq(z))))
    try:
        (low, high), = expectations(b, [out], s * math.sqrt(1 + float(q)), tolerance=MOMENT_TOLERANCE)
    except DerivationError as error:
        raise FirstStepRefused(f"a lerp's E|out| at ma {ma:g}, mb {mb:g}, s {s:g}: {error}") from error
    if high - low > MOMENT_TOLERANCE * max(abs(low), abs(high)):
        raise FirstStepRefused(f"a lerp's E|out| at ma {ma:g}, mb {mb:g}, s {s:g} is certified only to "
                               f"[{float(low):.9g}, {float(high):.9g}], wider than {MOMENT_TOLERANCE:g} relative")
    return math.sqrt(ma) * float((low + high) / 2)


class Lerp(Primitive):
    kind = "lerp"
    unit_constant = False
    gradient_order = first_order
    first_step_profile = CARRIES  # `Stat.profile`: elementwise
    sums = Sums.DECLARED
    assumes = (PRODUCT_CHANGE_MOMENTS,)     # its change w (b - a): claims.LERP_DELTA
    elementwise = True
    layout_preserving = True
    affine = True
    sums_operands = True

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        # the executor broadcasts the weight against a's trailing axes
        return same_axes(op, [0, 1]) + suffix_axes(len(op.inputs[0].dims), param_axes(op, "out_dims"))

    builders = ("lerp",)

    def index_map(self, op):
        return position_wise(op)

    def forward_sums(self, op):
        return ()                           # its parameter's gradient sums; the forward adds two terms

    def sum_rule(self, op, d):
        """Two operands (no growing sum); the weight gradient over its uses, P_eff the graph's positions."""
        return (weight_gradient(op, d, use_positions(op, d.graph)),) if op.param.trainable else ()

    @staticmethod
    def lerp(graph: Graph, a: Tensor, b: Tensor, name: str, param_name: str, dims: tuple[Dim, ...] = ()) -> Tensor:
        """``a + w * (b - a)`` with a learned (O(1)) interpolation weight w, e.g. hourglass skips."""
        graph._same(a, b)
        dims = graph._suffix(a, dims) if dims else ()        # broadcast against a's trailing axes when executed
        p = graph._param(param_name, dims, shared=True)
        return graph._op(Lerp.kind, (a, b), a.dims, name, param=p,
                         uses=graph._parameter_uses(a, dims, name=param_name))

    def capture_law(self, op, laws, scales):
        return join_scaled(laws, [scales[t.name] for t in op.inputs])

    def parameter_multiplied_inputs(self, op):
        return (0, 1)

    def capture_inputs(self, op, laws, scales):
        return leading_indices([scales[t.name] for t in op.inputs])

    # ----- theory --------------------------------------------------------------------------------------------------
    rule_set = rulelang.RuleSet(
        "lerp", forward=claim("LERP_FORWARD", a=X, b=Input(1), sigma=SIGMA),
        # the mean-zero random weight's init part (terms 1, 2) and its grown part (5, 6) acting on the changes
        delta=Acting(present("LERP_DELTA", da=DX, db=Change(1), sigma=Var("sigma"), mu=Var("mu"), a=X, b=Input(1),
                             grown=Var("grown")), init=(1, 2), grown=(5, 6), decorrelates=True),
        backward=(MaxOf(Cat(G, TO_END)), TO_END),
        param_activation=broadcast_pick(claim("GAIN_PARAM_GRADIENT", copies=COPIES, x=MaxOf(Cat(X, Input(1))), mean=ONE_,
                                              noise=ONE_), (UNCORRELATED_COPY_GRADIENTS,)))
    claims = rule_set.claims()

    def copy_backward(self, op, xs, g, p, factor, a, numeric_scales, sym):
        """Centre ``(1 - w) g`` and ``w g`` without losing the cancellation in the first Jacobian."""
        from .. import rules

        grads = rules.backward(op, xs, g, p, factor, a)
        centered = [{}, {}]
        for i in range(2):
            for axis in sym.axes[i]:
                if axis not in sym.out_axes:
                    centered[i][axis] = grads[i]
                    continue
                part = sym.centered.get(axis)
                terms = [] if part is None else [rules.backward(op, xs, part, p, factor, a)[i]]
                relative = sym.param_relative.get(axis)
                if relative is not None:
                    terms.append(grads[1] + relative)
                centered[i][axis] = mono_max(terms) if terms else None
        return grads, centered

    def param_roles(self, op):
        return ("diag",) * len(op.param.shape)              # w (b - a): one scalar map per entry

    def gradient_support(self, op):
        return per_entry_support(op)

    def rescaling(self, op):
        return rescaled(op, {0: 1, 1: 0}, equal(0, 1))     # a + w (b - a): w pinned

    def carried(self, op):
        return op.inputs

    def dependence(self, op):
        # claims.LERP_FORWARD's orthogonal ends, `predict`, the first step's sum_kurtosis
        return Dependence(((0, 1),), sum=True)

    def own_gains(self, op):
        return own_sum("its interpolation weights' coefficients are not derived")

    # ----- structural zeros: (1 - w) a + w b -----------------------------------------------------------------------
    def forward_zero(self, op, z, pz):
        return z[0] and (z[1] or pz)

    def backward_zero(self, op, z, pz):
        return [False, bool(pz)], z[0] and z[1]                 # d a = (1 - w) g, d b = w g, d w = g (b - a)

    def changes(self, op, d, z0, z1, dp, pz0):
        return d[0] or (dp and not (z1[0] and z1[1])) or (not pz0 and d[1])   # da + dw (b1 - a1) + w0 (db - da)

    def init_parity(self, op, xs, sweep):
        return provenance.par_merge(xs[0], xs[1])

    def constants(self, op, step):
        a, b = step.constants
        return a.where((a == 0) & (b == 0), float("nan"))

    # ----- execution -------------------------------------------------------------------------------------------------
    def lipschitz(self, op, xs, weight, ctx):
        # y - y' = (1 - w)(a - a') + w (b - b') + (w - w')(b' - a') entrywise, with |w| <= W (its largest entry)
        a, b = xs
        norm = "max" if a.norm == b.norm == "max" else "rms"

        def size(n):
            return (1 + weight) * a.size_in(n) + weight * b.size_in(n)
        return OpBound((norm, norm), (1 + weight, weight), size(norm), norm,
                       weight=a.size_in(norm) + b.size_in(norm), also={"max": size("max")})

    def run(self, op, xs, w, ctx):
        return xs[0] + w * (xs[1] - xs[0])

    def predict(self, op, xs, ctx):
        """(1 - w) a + w b with a random weight of std s independent of a and b, and a and b uncorrelated at a position
        (an approximation): E[out^2] = (1 + s^2) a^2 + s^2 b^2."""
        (ra, pa), (rb, pb) = xs
        s2 = weight_std(op, ctx) ** 2
        power = (1 + s2) * ra * ra + s2 * rb * rb
        return math.sqrt(power), ((1 + s2) * ra * ra * pa + s2 * rb * rb * pb) / power

    def first_step(self, op, xs, y, sc):
        from ..use_kernels import mean_offdiagonal
        from ..step_constants import (GradientLaw, Stat, StepRule, affine_gaussian_moments, dense_columns,
                                      gaussian_moment, mix_uses, population_gradient, scaled, sum_flags, sum_kurtosis)
        a, b = xs
        ctx = sc.ctx
        s = weight_std(op, ctx)                                           # the weight's init std (`predict`)
        ma, mb = a.rms ** 2, b.rms ** 2
        # a + w (b - a) with w independent of a, b: E out^2 = (1 + s^2) ma + s^2 mb (as `predict`); the gradient to a is
        # (1 - w) g, to b is w g (claim LERP_BACKWARD), the weight's is Sum g (b - a) (claim GAIN_PARAM_GRADIENT)
        uses = mix_uses(sc, [(a, (1 + s * s) * ma), (b, s * s * mb)]) if ma + mb > 0 else None
        # given w, an output entry is Gaussian of mean square m(w) = (1 - w)^2 ma + w^2 mb (a, b independent Gaussians), w
        # Gaussian over the entries: E|out| = sqrt(2/pi) E sqrt(m(w)), E out^4 = 3 E m(w)^2 (a scale mixture, not a Gaussian)
        abs_mean = math.sqrt(2 / math.pi) * _root_mean(ma, mb, s)
        # m(w) = ma - 2 ma w + (ma + mb) w^2, squared and averaged by the Gaussian moments of w
        m_w = (ma, -2 * ma, ma + mb)
        m2 = sum(ci * cj * gaussian_moment(i + j, s) for i, ci in enumerate(m_w) for j, cj in enumerate(m_w))
        kurt = 3.0 * m2 / ((1 + s * s) * ma + s * s * mb) ** 2 if ma + mb > 0 else 3.0
        diff_uses = mix_uses(sc, [(a, ma), (b, mb)]) if ma + mb > 0 else None
        diff = Stat(math.sqrt(ma + mb), mean_offdiagonal(diff_uses.within) if diff_uses else 0.0, None, sum_kurtosis(a, b),
                    diff_uses.across_mean if diff_uses else 0.0, diff_uses, positions=a.positions)

        def gradient(g):
            rows = ctx.numel(op.param.shape)
            n = sc.uses(op, xs[0]) * ctx.numel(op.output.dims) / rows
            # the population gradient (`step_constants.population_gradient`): the output y = a + w (b - a) has
            # d Sum |y|^2 / dw / 2 = Sum <a, b - a> + w Sum |b - a|^2, i.e. per output coordinate and use it scales -ms(a) + w (ms(a)
            # + ms(b)) (a, b independent): the skip path's own energy, summed coherently over the n terms of the weight, and a
            # part with the sign of the weight's init value w ~ N(0, s^2) (its spread)
            mean = population_gradient(sc, g, -n * ma, ctx.multiplier(op))
            spread = abs(population_gradient(sc, g, n * s * (ma + mb), ctx.multiplier(op)))
            return GradientLaw(rows, dense_columns(1, n, diff), ctx.multiplier(op), g, n, False, diff,
                               corr=sc.pair_correlation(diff), coherence=sc.coherence(op, diff, g), mean=mean,
                               mean_sd=spread)

        def through(g, alpha, beta):
            """g times the factor f = alpha + beta w of the Gaussian weight (the gradient to one end, claim LERP_BACKWARD): a
            scale mixture, with the second moment E f^2, E|f g| = E|f| E|g| and the kurtosis kurt_g E f^4 / (E f^2)^2."""
            m2, m1, m4 = affine_gaussian_moments(alpha, beta, s)
            return replace(g, rms=g.rms * math.sqrt(m2), abs_mean=g.abs * m1, kurt=g.kurt * m4 / m2 ** 2)
        return StepRule(lambda g: (through(g, 1, -1), through(g, 0, 1)), gradient=gradient,
                        abs_mean=abs_mean, kurt=kurt, uses=uses,      # (1 - w) a + w b
                        **sum_flags([scaled(a, math.sqrt(1 + s * s)), scaled(b, s)]))

    def limit(self, op, model, xs, layer, name):
        """a + w (b - a): the difference (linear), its product with the weight (bilinear, the weight broadcast over the
        operands' other dims: its backward sums over them), the sum."""
        from ..tp.series import Scalar
        tape = model.tape
        a, b = xs
        axes = model.act_axes(op.output)
        step = tape.bilinear(lambda w, diff: w * diff, model.param(op, layer),
                             tape.add(b, tape.scale(a, Scalar(-1.0))), axes)
        return tape.add(a, step, name)
