"""feature_softmax: a softmax over an explicit trailing feature dim ``over`` of N entries, p = softmax(x) along it (e.g.
router probabilities over N experts, which a `route` then selects from); or over the groups of a fixed index table
along a position axis (``groups``: each entry normalised over the entries of its group, e.g. a graph's edge softmax
over each node's incoming edges), a fixed N.

Theory: a softmax over n slots (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE, the claims of `pool`'s
weights), read with n = N: each weight is ~1/N under spread logits (`SPREAD_MEMBERS`), and the weights' change from a
logit change and the logits' gradient are dp = p (ds - <p, ds>): v - N. N may grow along any scaling axis on which
every sum computing its logits adds a fixed number of terms (validated along the experts, stacked routers included);
a sum whose terms grow with it is refused (`joint_growth`). Unlike `softmax` (attention weights over the implicit key
positions), the normalised entries are a tensor dim, so the op mixes that dim's coordinates and keeps the positions.

First step (`first_step`, feature dim only): the weights' and the backward map's moments over Gaussian logits of the
predicted RMS (`LOGIT_LAW`), by quadrature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache

import numpy as np

from .. import provenance, rulelang
from ..assumptions import SPREAD_MEMBERS, Stated
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import is_mono
from ..graph import SUMMED, Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Require, Var, claim
from ..rulelang import semantics
from ..index_maps import IndexMap, Map, position_wise
from .base import (first_order, ANY, FEATURES, NONNEGATIVE, POSITION, SCALE, Dependence, Primitive, Sums,
                   attr_axes, coupled_examples, gradient_formed, own_first, passes, same_axes, unmasked)
from ..constants import MOMENT_TOLERANCE, correlation_midpoint
from ..softmax_moments import KEY, SCORE_RMS_LIMIT, expect, interpolated_pairs, mean_root_energy, pair_estimate
from .softmax import mean_sum_p2, softmax_forward, softmax_sums

OVER = Var("over_size")


class FeatureSoftmax(Primitive):
    kind = "feature_softmax"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    layout_preserving = True
    equivariant = True                  # equal logits along any dim give equal weights along it
    first_step_excluded = (
        "a softmax over the groups of a position axis mixes positions: the weights' law over each group and their "
        "covariance across positions are not derived")
    assumes = (SPREAD_MEMBERS,)
    normalises = (OVER, (0,))

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        links = same_axes(op, [0])
        if "groups" not in op.attrs:                     # a grouped softmax normalises over a position axis
            links[-1].append(("attr", "over", 0))        # the last axis
        return links

    builders = ("feature_softmax", "group_softmax")

    sums = Sums.DECLARED

    def index_map(self, op):
        # a group softmax normalises over the groups of a position axis, on the position axis or another
        if "groups" not in op.attrs:
            return position_wise(op)
        return IndexMap((Map(("window", True)) if op.attrs["axis"] == 1 else Map(keys="all"),), None)

    def own_stated(self, op, assumptions=None):
        # fixed group sizes: 1/N is Theta(1), only `coupled_examples`
        if "groups" in op.attrs:
            return coupled_examples(op)
        return super().own_stated(op, assumptions)

    def own_gains(self, op):
        return own_first("it mixes positions, which hold other rows") if "groups" in op.attrs else None

    def logits(self, op):
        return op.inputs[0]

    @staticmethod
    def feature_softmax(graph: Graph, x: Tensor, over: Dim, name: str) -> Tensor:
        """Softmax of ``x`` along its last dim ``over``, executed along the last axis."""
        if not x.dims or x.dims[-1] != over:
            raise ValueError(f"feature_softmax {name}: {x.name}'s last dim must be {over}, not "
                             f"{x.dims[-1] if x.dims else 'absent'}")
        layout = x.physical_layout
        if layout is not None and layout[-1] != over:
            raise DerivationError(f"feature_softmax {name}: {x.name} is executed with {layout[-1]} last, not {over}")
        joint = joint_growth(x, over)
        if joint:
            raise DerivationError(f"feature_softmax {name}: a softmax over {over} is not validated: {joint}")
        return graph._op(FeatureSoftmax.kind, (x,), x.dims, name, over=over)

    @staticmethod
    def group_softmax(graph: Graph, x: Tensor, axis: int, groups: tuple[int, ...], name: str) -> Tensor:
        """Softmax of ``x`` over the entries of position axis ``axis`` (physical) with equal ``groups`` ids (a fixed
        index table, one id per entry), each group a fixed number of entries."""
        layout = x.physical_layout
        if layout is None or not -len(layout) <= axis < len(layout):
            raise ValueError(f"group_softmax {name}: axis {axis} outside {x.name}'s verified physical layout")
        extent = layout[axis]
        if not is_mono(extent) or extent.powers:
            raise ValueError(f"group_softmax {name}: {x.name}'s axis {axis} ({extent}) is not a position axis of "
                             "fixed extent")
        return graph._op(FeatureSoftmax.kind, (x,), x.dims, name, over=(), axis=axis % len(layout),
                         groups=tuple(groups))

    # ----- theory --------------------------------------------------------------------------------------------------
    def invariance(self, op, out, copies):
        # softmax(x + c) = softmax(x) for c constant along ``over`` (one entry: always 1); over a group of positions,
        # for c the same at every position (a bias)
        if "groups" in op.attrs:
            return [passes(out) | {POSITION}]
        return [passes(out) | {FEATURES} | ({ANY} if op.attrs["over"].extent == 1 else set())]

    def local_along(self, op, dim, index):
        # dx_e = p_e (g_e - <p, g>): <p, g> is the loss's derivative along a common scale of the row's weights, which
        # is a `SCALE` (one factor along every feature dim) only when ``over`` is the output's one feature dim
        if dim != op.attrs["over"]:
            return True
        return SCALE if op.output.dims == (dim,) else False

    def order_preserving(self, op, dim):
        return dim == op.attrs["over"]          # e^x_e over one normaliser per position

    def sum_rule(self, op, d):
        return softmax_sums(op, d, gradient_formed(op, d, 0))

    def forward_sums(self, op):
        axes = None if "groups" in op.attrs else (("attr", "over", 0),)
        logits = None if "groups" in op.attrs else op.inputs[0]
        denominator, = softmax_forward(semantics.quantity(OVER, op), axes)
        return (replace(denominator, fixed_sums_of=logits),)

    def count_dims(self, op):
        return (Dim(SUMMED, semantics.quantity(OVER, op)),) if "groups" in op.attrs else ()

    rule_set = rulelang.RuleSet(
        "feature_softmax",
        # N weights summing to 1, each within e^{+-2M}/N for a logit range <= 2M (spread: assumed)
        forward=Do(rulelang.Regime(0, "input"), claim("BLOCK_SOFTMAX_WEIGHTS", size=OVER)),
        # dp = p (ds - <p, ds>), and the logits' gradient the same map of the weights' gradient
        delta=If(Absent(DX), NOTHING, Do(Require(DX, BOUNDED_CHANGE), claim("BLOCK_SOFTMAX_DERIVATIVE", v=DX,
                                                                              size=OVER))),
        backward=(claim("BLOCK_SOFTMAX_DERIVATIVE", v=G, size=OVER),))
    claims = rule_set.claims()

    def carried(self, op):
        return ()                           # weights over the entries, not the logits' coordinates

    def dependence(self, op):
        # `predict` reads the N logits along ``over`` as i.i.d. (`mean_sum_p2`, `correlation_map`)
        if "groups" in op.attrs:
            return Dependence()
        return Dependence(along=tuple((0, a) for a in attr_axes(self, op, 0, "over")))

    # ----- structural zeros: weights summing to 1 -------------------------------------------------------------------
    def divisor_nonzero(self, op, z, step=None):
        """A row's (or group's) sum of exponentials: nonzero unless all its logits are masked (-inf; an unknown one
        is taken finite)."""
        if step is None:
            return unmasked(op.inputs[0])
        finite = step.constants[0] != float("-inf")
        return _in_groups(op, finite) >= 1 if "groups" in op.attrs else finite.any(-1, keepdim=True)

    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def entry_floor(self, op, floors):
        return NONNEGATIVE                  # exponentials over their sum (a masked entry exactly 0)

    def init_parity(self, op, xs, sweep):
        return provenance.par_generic(xs[0])

    def lipschitz(self, op, xs, weight, ctx):
        if "groups" in op.attrs:
            # the Jacobian diag(p) - p p^T has l_inf row sums 2 p_e (1 - p_e) <= 1/2, and every weight is at most 1
            return OpBound(("max",), (const(0.5),), const(1.0), "max")
        # per row of N entries ||dp||_2 <= ||dp||_1 <= max |ds| (softmax's l1 bound) and ||p||_2 <= 1: over a slot's
        # numel / N rows the RMS change is at most max |ds| / sqrt(N) and the RMS at most 1 / sqrt(N)
        n = extent(ctx, (op.attrs["over"],))
        unit = n ** -0.5
        return OpBound(("max",), (unit,), unit, also={"max": const(1.0), "l1": extent(ctx, op.output.dims) / n})

    # ----- execution -----------------------------------------------------------------------------------------------
    def constants(self, op, step):
        import torch

        from .dependence import softmax_constants
        finite = step.constants[0] != float("-inf")
        if "groups" in op.attrs:
            out = torch.where(finite, float("nan"), 0.0).to(torch.float64)
            out[finite & (_in_groups(op, finite) == 1)] = 1.0       # a group's lone finite logit
        else:
            out = softmax_constants(finite, -1)
        return out.where(torch.as_tensor(self.divisor_nonzero(op, [False], step)), float("nan"))

    def run(self, op, xs, w, ctx):
        import torch
        if "groups" not in op.attrs:
            return torch.softmax(xs[0], dim=-1)
        x = xs[0].movedim(op.attrs["axis"], -1)
        same = _same_group(op, x.device)
        shift = torch.where(same, x[..., None, :], float("-inf")).amax(-1)       # each entry's group max
        e = torch.exp(x - shift)
        return (e / (e @ same.to(e.dtype).T)).movedim(-1, op.attrs["axis"])

    def predict(self, op, xs, ctx):
        if "groups" in op.attrs:
            raise FirstStepRefused(f"{op.output.name}: grouped softmax moments require position covariance "
                                   "statistics")
        (x, rho), n = xs[0], ctx.size(op.attrs["over"])
        return math.sqrt(mean_sum_p2(n, x) / n), float(correlation_map(n, x)(rho))

    limit_masked = True

    def first_step(self, op, xs, y, sc):
        if not isinstance(op.attrs.get("over"), Dim):       # over a position axis's groups (`first_step_excluded`)
            return super().first_step(op, xs, y, sc)
        from ..step_constants import StepRule, mapped_signal, mapped_uses, sign_mean
        sc.state(LOGIT_LAW)
        n, rms = sc.ctx.size(op.attrs["over"]), xs[0].rms
        m = member_moments(n, rms)
        z = sc.uses_of(xs[0])

        def backward(g):
            # dx_e = p_e (g_e - <p, g>): given the weights, Gaussian of variance sigma^2 w_e (claim
            # `softmax_backward_second_moment`, w_e its energy per entry) over the logits' law
            if m.energy == 0.0:                                 # one entry: p = 1, so dx = g - g
                return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0),)
            return (mapped_signal(sc, g, z, correlation_map(n, rms, backward=True), math.sqrt(m.energy / n),
                                  sign_mean() * g.rms * m.root / n, 3.0 * n * m.energy_sq / m.energy ** 2),)
        # every weight is positive with mean 1/N (N exchangeable weights summing to 1, claims.BLOCK_SOFTMAX_WEIGHTS)
        return StepRule(backward, abs_mean=1.0 / n, kurt=n * m.sum_p4 / m.sum_p2 ** 2,
                        uses=mapped_uses(z, correlation_map(n, rms)))

    def limit(self, op, model, xs, layer, name):
        x, fn = xs[0], model.fn(op)
        if x.mask is not None:
            visible = ~x.mask.expand(x.shape)
            counts = _in_groups(op, visible) if "groups" in op.attrs else visible.sum(-1, keepdim=True)
            if bool((counts == 0).any()):
                raise LimitRefusal(f"{name}: an empty masked softmax group produces NaNs in execution")
            plain = fn
            fn = lambda value: plain(value.masked_fill(x.mask, float("-inf")))
        return model.smooth(fn, op, x, model.act_axes(op.output), name)

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..calculus import ADAM, FLAT_SPECTRUM
        from ..validate import SMALL_SIZES, ConformanceCase, Deviation, powered_seeds
        from .depth_read import final_gain_mean
        from .route import MOE_BASE, ROUTER_RANK, ROUTER_RANK_CAP, moe_block
        predicted = (("forward", "routed"), ("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                     *((q, name) for q in ("grad", "param") for name in ("W_gate", "W_up", "W_down")))
        along = (("delta", "routed", ROUTED_CHANGE), ("delta", "scores", WEIGHTS_CHANGE),
                 ("param", "W_router", ROUTER_SUM), *((q, name, SELECTED_WEIGHTS) for q, name in predicted))
        kwargs = (("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", powered_seeds(46)),
                  ("gradient_scale", "init"))   # 46 needed: the experts' damped W_gate along experts

        def graph():
            return moe_block("softmax", shared_act="softplus", normalize=False)

        def deviations():
            return (*(Deviation(q, name, "lower", why, axis="experts") for q, name, why in along),
                    Deviation("delta", "W_router", "lower", ROUTER_RANK, axis="experts", rests_on=FLAT_SPECTRUM,
                              cap=ROUTER_RANK_CAP),
                    *final_gain_mean(graph(), ADAM, dict(kwargs)))
        return ConformanceCase(graph=graph, allowance=SMALL_SIZES, axes=("width", "experts"),
                               optimizers=("adam", "muon"), kwargs=kwargs, deviations=cache(deviations))


# deviations of the case from the rules (measured in docs/findings_log.md, "A raw top-k of softmax router weights")
SELECTED_WEIGHTS = "`SPREAD_MEMBERS`: the selected weights carry the order-statistic factor of the Gaussian logit law"
ROUTER_SUM = "the logit gradient's law summed over positions; above the law, not derived"
ROUTED_CHANGE = ("`SPREAD_MEMBERS`' order-statistic factor (about +0.5, as on the routed output) and a rest not "
                 "derived; not selection switching: the measured passes hold the selection")
WEIGHTS_CHANGE = "the weights' change: Adam matches -1 + sigma / sqrt(2 ln N); Muon has no law; not derived"


def _same_group(op, device=None):
    """The (entries, entries) mask of a grouped softmax's entries sharing a group."""
    import torch
    ids = torch.tensor(op.attrs["groups"], device=device)
    return ids[:, None] == ids[None, :]


def _in_groups(op, mask):
    """For each entry along the op's axis, how many entries of its group ``mask`` sets."""
    import torch
    axis = op.attrs["axis"]
    counts = mask.movedim(axis, -1).to(torch.float64) @ _same_group(op, mask.device).to(torch.float64).T
    return counts.movedim(-1, axis)


def joint_growth(x: Tensor, over: Dim) -> str | None:
    """Why a softmax over ``over`` of the logits ``x`` is not validated, or None: an op computing them declares no
    forward sums, or adds one (`Primitive.forward_sums`, a bounded normaliser aside) growing on an axis ``over``'s
    size changes on, given it grows on one. A dim merely carried is not a sum."""
    from ..ray_domain import violations
    from ..solve import _sum_ray_limits
    for limit, op, source in _sum_ray_limits(x, over.size, x.name, "denominator", "feature_softmax", builder=True):
        for axis, _ in over.size.powers:
            if violations((limit,), {axis: Fraction(1)}).excluded is not False:
                if source is None:
                    return f"{op.kind} {op.output.name} computes its logits and declares no forward sums"
                return (f"a sum of {source.length} terms computing its logits "
                        f"({op.kind} {op.output.name}'s {source.what}) grows along {axis}, on which its size changes")
    return None


LOGIT_LAW = Stated(
    "feature softmax logit law",
    "first-step feature softmax: each position's N logits i.i.d. N(0, sigma^2) at their predicted RMS, two uses' logits "
    "correlated entry by entry as their predicted correlation; the weights' gradient independent of the weights, its "
    "entries uncorrelated at one variance (claim `softmax_backward_second_moment`) and read Gaussian given the weights. "
    "One- and two-row moments by bounded quadrature (softmax_moments; E Sum sqrt(w) includes a bounded series). "
    "Quadrature, Taylor and interpolation bounds (classical facts, cited, not formalised) exclude float roundoff; "
    "refused when wider than tolerance.")


@dataclass(frozen=True)
class MemberMoments:
    """Sums over the N entries of one row of weights p and backward energies w_e = p_e^2 (1 - 2 p_e + Sum p^2) (claim
    `softmax_backward_second_moment`), in expectation over the logits' law: E Sum p^2, E Sum p^4, E Sum w, E Sum
    sqrt(w), E Sum w^2."""
    sum_p2: float
    sum_p4: float
    energy: float
    root: float
    energy_sq: float


@lru_cache(maxsize=None)
def member_moments(n: int, logit_rms: float) -> MemberMoments:
    """One row under LOGIT_LAW, including the mean Jacobian row norms (`mean_root_energy`)."""
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from ..claims.step_constants import softmax_backward_energies
    from ..step_constants import enclosed_midpoint

    def exact(poly):
        return expect(poly, n, 0, logit_rms)[0]
    p = KEY
    w = softmax_backward_energies(p)
    second = exact((p ** 2).sum())  # checks the score range before constructing the root grid
    root, error = mean_root_energy(n, logit_rms)
    midpoint = enclosed_midpoint(f"E Sum sqrt(w) of {n} logits at RMS {logit_rms:g}", root - error, root + error)
    return MemberMoments(second, exact((p ** 4).sum()), exact(SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p)),
                         midpoint, exact((w ** 2).sum()))


SHARP_FORWARD = ("the engine's predicted weights' RMS (`GraphModel.predicted_rms`: `SPREAD_MEMBERS`' factor over "
                 "Gaussian logits at their predicted RMS) against the exponent's 1 / N, slope over the measured sizes")


def sharpness_deviation(graph, optimizer, softmax: str, axis: str, *, base: dict, ratios, batch: int, seq: int,
                        base_depth=None, init_independent_of=("depth",)) -> tuple:
    """Feature softmax ``softmax``'s forward row's derived offset along ``axis`` for a `validate.measure` run with these
    settings and its defaults otherwise (gauge, init law, fixed positions, rules unedited; any other setting is no
    argument): the least-squares slope over ``ratios`` of its predicted RMS over its exponent's value, the RMS pooled
    over its layers as the measurement pools them. Empty where that correction does not move (beyond roundoff); refused
    where a ratio rounds a count, whose rounding the correction would read as sharpness."""
    from ..parameterization import parameterize
    from ..solve import derive_for
    from ..torch_model import GraphModel, Shape
    from ..validate import LOWER, UPPER, Deviation, _ratios, _unrefused, at_measurement
    base_depth = base_depth or {}
    d = derive_for(at_measurement(graph, base, base_depth, batch=batch, seq=seq), optimizer,
                   init_independent_of=init_independent_of)
    rules, exponent = _unrefused(parameterize(d, optimizer)), d.forward[softmax]
    correction = []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(axis, r), base_depth))
        rounded = [dim.name for dim in d.graph.dims.values()
                   if model.ctx.size(dim) != base[dim.name] * dim.size.value(_ratios(axis, r))]
        if rounded:
            raise DerivationError(f"sharpness_deviation: ratio {r} along {axis} rounds the counts of {rounded}: only "
                                  "an exact-count sweep separates the weights' sharpness from count rounding")
        pooled = math.sqrt(np.mean(np.square(model.predicted_rms(seq, batch=batch)[softmax])))
        correction.append(pooled / exponent.value(_ratios(axis, r)))
    if math.isclose(max(correction), min(correction), rel_tol=1e-12):     # roundoff: uniform or fixed weights
        return ()
    offset = float(np.polyfit(np.log(ratios), np.log(correction), 1)[0])
    return (Deviation("forward", softmax, UPPER if offset < 0 else LOWER, SHARP_FORWARD, axis=axis, offset=offset,
                      derived=True, rests_on=SPREAD_MEMBERS),)


@cache
def _unit(n, sigma, backward):
    from ..claims.step_constants import softmax_row_backward_energy
    return expect(softmax_row_backward_energy(KEY) if backward else (KEY ** 2).sum(), n, 0, sigma)


@cache
def pair_moments(n: int, logit_rms: float, rho: float) -> tuple[float, float]:
    """E <p,q> and E <diag(p)-pp^T, diag(q)-qq^T> for two softmax rows under LOGIT_LAW."""
    if not (n >= 1 and 0 <= logit_rms <= SCORE_RMS_LIMIT and -1 <= rho <= 1):
        raise DerivationError(f"softmax pair outside the quadrature range: {n} keys, RMS {logit_rms}, rho {rho}")
    if n == 1:
        return 1.0, 0.0
    if rho >= 1 or not logit_rms:
        return _unit(n, logit_rms, False)[0], _unit(n, logit_rms, True)[0]
    if not rho:
        # The mean Jacobian is the centering projector times its mean trace / (n-1).
        return 1 / n, (1 - mean_sum_p2(n, logit_rms)) ** 2 / (n - 1)
    return pair_estimate(n, logit_rms, rho)[0]


@cache
def _slope_energy(n, sigma):
    """E ||DJ||², J=diag(p)-ppᵀ. DJ is the third central moment of a categorical draw, hence
    its squared norm is sum_ij p_i p_j (delta_ij - p_i - p_j + sum p²)^3."""
    q, r, s = ((KEY ** k).sum() for k in (2, 3, 4))
    value, error = expect(q + 3 * q ** 2 + 4 * q ** 3 - 6 * r - 12 * q * r + 10 * s, n, 0, sigma)
    if n == 2 and sigma ** 4 / 2 < error:
        # Avoid cancellation: for x ~ N(0, sigma²/2), twice the energy is tanh²(x) sech⁴(x),
        # between x² - (8/3)x⁴ and x² by |x|-|x|³/3 <= |tanh x| <= |x|.
        return sigma ** 2 / 4 - sigma ** 4 / 2, sigma ** 4 / 2
    return value, error


@cache
def _curvature_energy(n, sigma):
    """E ||D²J||². For centred categorical Y, J=E YYᵀ, this is the squared fourth cumulant:
    E <Y,Y'>⁴ - 6 E (YᵀJY)² + 3(tr J²)² + 6 tr J⁴ pointwise (Y' independent). Expand using
    Y_i=e_i-p, Y_iᵀJY_i=p_i-3p_i²+2qp_i+r-q²."""
    q, r, s, t = ((KEY ** k).sum() for k in (2, 3, 4, 5))
    return expect(q + 7 * q ** 2 + 24 * q ** 3 + 36 * q ** 4 - 14 * r - 72 * q * r - 144 * q ** 2 * r
                  + 60 * r ** 2 + 66 * s + 144 * q * s - 108 * t, n, 0, sigma)


def _taylor(n, sigma, rho, backward):
    """Enclose the correlation by Taylor at equal rows. Price's identity (differentiate the Gaussian
    density, integrate by parts): the kth covariance derivative is the overlap of D^k F. It lies
    between zero (condition on the common normal, rho >= 0) and its value at 1 (Cauchy-Schwarz).
    Log-sum-exp generates categorical cumulants. With centred Y, ||Y||² <= 2, M_k = E Y^⊗k,
    ||M_k||² = E <Y,Y'>^k <= 2^(k-2)||J||². D³J is M_5 less ten products of J with DJ, ||J|| <= 1.
    Thus its L² norm is at most sqrt(8 E||J||²) + 10 sqrt(E||DJ||²)."""
    unit, uncertainty = _unit(n, sigma, backward)
    energy, bound = _unit(n, sigma, True)
    third, error = _slope_energy(n, sigma)
    if backward:
        slope, slope_err = third, error
        curvature, curve_err = _curvature_energy(n, sigma)
        limit = (math.sqrt(8 * (energy + bound)) + 10 * math.sqrt(third + error)) ** 2
        if n == 2:
            # Along the sole unit contrast, J = 2p(1-p), J''' = 2(1-12p(1-p)) J'.
            limit = 16 * (third + error)
    else:
        slope, slope_err = energy, bound
        curvature, curve_err = third, error
        # D³p = D²J is M_4 less three products of J with itself.
        limit = 25 * (energy + bound)
    delta = (1 - rho) * sigma ** 2
    remainder = delta ** 3 * limit / 6
    low = delta * (slope - slope_err - delta * (curvature + curve_err) / 2) - (remainder if rho < 0 else 0)
    high = delta * (slope + slope_err - delta * (curvature - curve_err) / 2) + remainder
    # Subtract in rationals so even sub-ulp gaps reach the tolerance gate.
    return 1 - Fraction(high / (unit - uncertainty)), 1 - Fraction(max(0, low) / (unit + uncertainty))


def _taylor_first(n, sigma, rho, backward):
    """Short-circuit both the panel and direct grids when the Taylor bound alone meets the gate."""
    if backward and n == 2:
        rho = abs(rho)
    if n <= 1 or not 0 < sigma <= SCORE_RMS_LIMIT or not -1 <= rho < 1 or not rho:
        return None
    # The remainder alone costs at least 16 delta²/6 times the lower gap bound (limit >= 16 slope).
    if 16 * ((1 - rho) * sigma ** 2) ** 2 > 6 * MOMENT_TOLERANCE:
        return None
    unit, uncertainty = _unit(n, sigma, backward)
    if unit <= uncertainty:
        return None
    low, high = _taylor(n, sigma, rho, backward)
    if 0 < low <= high and high - low <= MOMENT_TOLERANCE * min(low, 1 - high):
        return correlation_midpoint(f"softmax Taylor at rho {rho!r}", low, high)
    return None


@cache
def pair_correlation(n: int, logit_rms: float, rho: float, backward: bool = False) -> float:
    """Normalise the overlap, combining the direct and small-gap enclosures before testing tolerance."""
    early = _taylor_first(n, logit_rms, rho, backward)
    if early is not None:
        return early
    # For two logits reversing their signs swaps the weights but leaves J unchanged.
    if backward and n == 2:
        rho = abs(rho)
    pair = pair_moments(n, logit_rms, rho)
    value = pair[int(backward)]
    unit, uncertainty = _unit(n, logit_rms, backward)
    what = f"softmax {'backward ' if backward else ''}correlation of {n} logits at RMS {logit_rms:g}, rho {rho!r}"
    if unit <= uncertainty:
        raise DerivationError(f"{what}: the normaliser is not certified positive")
    if n == 1 or rho >= 1 or not logit_rms:
        return 1.0
    if not rho:
        second, error = _unit(n, logit_rms, False)
        error = (2 * (1 - second) + error) * error / (n - 1) if backward else 0
    else:
        error = pair_estimate(n, logit_rms, rho)[1][int(backward)]
    low = max(0, (value - error) / (unit + uncertainty))
    high = min(1, (value + error) / (unit - uncertainty))
    if high >= 1 - MOMENT_TOLERANCE:
        left, right = _taylor(n, logit_rms, rho, backward)
        low, high = max(low, left), min(high, right)
    if low > high:
        raise DerivationError(f"{what}: inconsistent direct and Taylor enclosures")
    return correlation_midpoint(what, low, high)


def correlation_map(n: int, logit_rms: float, backward: bool = False):
    """Vectorised correlation of two uses' weights (or their Jacobians)."""
    def mapped(rhos):
        x = np.asarray(rhos, dtype=float)
        inputs, inverse = np.unique(x.ravel(), return_inverse=True)
        early = {r: v for r in inputs if (v := _taylor_first(n, logit_rms, float(r), backward)) is not None}
        pending = [r for r in inputs if r not in early]
        estimates = (interpolated_pairs(n, logit_rms, pending, backward)
                     if n > 1 and 0 < logit_rms <= SCORE_RMS_LIMIT else {})

        def at(rho):
            if rho in early:
                return early[rho]
            if rho in estimates:
                value, error = estimates[rho]
                unit, bound = _unit(n, logit_rms, backward)
                # Reintegrate ill-conditioned ratios directly. With this margin the quotient's
                # width is at most half the gate's allowance on both the value and the gap.
                if 8 * (error + bound) < MOMENT_TOLERANCE * min(value, unit - value):
                    return correlation_midpoint(f"softmax interpolation at rho {rho!r}",
                                                (value - error) / (unit + bound), (value + error) / (unit - bound))
            return pair_correlation(n, logit_rms, rho, backward)
        return np.array([at(float(r)) for r in inputs])[inverse].reshape(x.shape)
    return mapped
