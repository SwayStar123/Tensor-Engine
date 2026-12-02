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

import itertools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache

import numpy as np

from .. import provenance, rulelang
from ..assumptions import SPREAD_MEMBERS, Stated
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import is_envelope, is_mono
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Require, Var, claim
from ..rulelang import semantics
from ..index_maps import IndexMap, Map, position_wise
from .base import (first_order, ANY, FEATURES, NONNEGATIVE, POSITION, SCALE, Dependence, Primitive, Sums,
                   UndeclaredSums, attr_axes, coupled_examples, gradient_formed, own_first, passes, same_axes, unmasked)
from .softmax import SAMPLES, mean_sum_p2, softmax_draws, softmax_forward, softmax_sums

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
        # fixed N: its factor is a constant, so only `coupled_examples` remains
        if "groups" in op.attrs:
            return coupled_examples(op)
        joint = joint_ray(op.inputs[0], op.attrs["over"]) is not None
        return super().own_stated(op, assumptions) + ((JOINT_RAY_READING,) if joint else ())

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
        return softmax_forward(semantics.quantity(OVER, op))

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
        # `predict`'s quadrature draws the N logits along ``over`` i.i.d. (`mean_sum_p2`, `member_overlap`)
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
        same = mean_sum_p2(n, round(x, 3))
        return math.sqrt(same / n), member_overlap(n, round(x, 3), round(rho, 3)) / same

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


def _growing_sums(x: Tensor):
    """(op, its unbounded declared forward sums) for each op computing the logits ``x``; sums None where it declares
    none (`Primitive.forward_sums`)."""
    from . import of
    for op in Graph.upstream_ops((x,)):
        try:
            yield op, [s for s in of(op).forward_sums(op) if not s.bounded]
        except UndeclaredSums:
            yield op, None


def joint_growth(x: Tensor, over: Dim) -> str | None:
    """Why a softmax over ``over`` of the logits ``x`` is not validated, or None: an op computing them declares no
    forward sums, or adds one (`Primitive.forward_sums`, a bounded normaliser aside) growing on an axis ``over``'s
    size changes on, given it grows on one (docs/research/feature_softmax_joint_growth.md). A dim merely carried is
    none; a ray mixing axes no one of which does is `JOINT_RAY_READING`'s."""
    if not any(p > 0 for _, p in over.size.powers):
        return None
    for op, sums in _growing_sums(x):
        if sums is None:
            return f"{op.kind} {op.output.name} computes its logits and declares no forward sums"
        for s in sums:
            axis = next((a for a, p in over.size.powers if p != 0 and any(m.get(a) > 0 for m in _terms(s.length))),
                        None)
            if axis is not None:
                return (f"a sum of {s.length} terms computing its logits ({op.kind} {op.output.name}'s {s.what}) "
                        f"grows along {axis}, on which its size changes")
    return None


def joint_ray(x: Tensor, over: Dim) -> dict | None:
    """A ray (axis -> rate) on which ``over`` grows together with a sum computing the logits ``x``, or None; where
    `joint_growth` passes, one mixing axes."""
    for _, sums in _growing_sums(x):
        for s in sums or ():
            if (ray := _common_ray(over.size, s.length)) is not None:
                return ray
    return None


def _terms(x) -> list:
    """A monomial, or an envelope's every monomial (one grows wherever the envelope does)."""
    return [m for g in x.groups for m in g] if is_envelope(x) else [x]


def _common_ray(a, b) -> dict | None:
    """A ray on which a monomial of ``a`` and one of ``b`` both grow: two strict linear conditions on the nonnegative
    orthant hold on some ray iff on one of at most two axes, so each axis and pair of axes is tried, exactly."""
    for m, n in itertools.product(_terms(a), _terms(b)):
        axes = sorted(m.axes | n.axes)
        for i, first in enumerate(axes):
            for second in axes[i:]:
                low, high = Fraction(0), Fraction(1)       # s on the ray first: s, second: 1 - s
                for x in (m, n):
                    start, slope = x.get(second), x.get(first) - x.get(second)
                    if slope > 0:
                        low = max(low, -start / slope)
                    elif slope < 0:
                        high = min(high, -start / slope)
                    elif start <= 0:
                        low, high = Fraction(1), Fraction(0)
                s = (low + high) / 2
                if low <= high and all(x.get(second) + (x.get(first) - x.get(second)) * s > 0 for x in (m, n)):
                    return {first: s, second: 1 - s} if first != second else {first: Fraction(1)}
    return None


JOINT_RAY_READING = Stated(
    "feature softmax joint-ray reading",
    "on a ray mixing an axis the softmax's size N grows on with one a sum computing its logits grows on (a router's "
    "experts and its fan-in's width), which the derivation's sampled directions read, its rules are read as each "
    "axis's added. Not validated and partly contradicted: that ray is the guard's refusal projected to one axis, "
    "where the measured router departs beyond its N-alone value under Muon (0.17 +- 0.07; Adam within noise; "
    "docs/research/feature_softmax_joint_growth.md)")


LOGIT_LAW = Stated(
    "feature softmax logit law",
    "first-step feature softmax: each position's N logits i.i.d. N(0, sigma^2) at their predicted RMS, two uses' logits "
    "correlated entry by entry as their predicted correlation; the weights' gradient independent of the weights, its "
    "entries uncorrelated at one variance (claim `softmax_backward_second_moment`) and read Gaussian given the weights. "
    "Moments by fixed-seed quadrature over that law (`member_moments`, `pair_moments`)")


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
def member_moments(n: int, logit_rms: float, samples: int = SAMPLES) -> MemberMoments:
    """`MemberMoments` of n i.i.d. N(0, logit_rms^2) logits (fixed-seed quadrature on `softmax.softmax_draws`)."""
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    from ..claims.step_constants import softmax_backward_energies
    p = softmax_draws(n, logit_rms, samples=samples)
    w = softmax_backward_energies(p)
    return MemberMoments(float((p ** 2).sum(1).mean()), float((p ** 4).sum(1).mean()),
                         float(SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p).mean()), float(np.sqrt(w).sum(1).mean()),
                         float((w ** 2).sum(1).mean()))


def sharpness_factors(n: int, logit_rms: float) -> tuple[float, float]:
    """What the change rule reads at 1 (`SPREAD_MEMBERS`) over n i.i.d. N(0, logit_rms^2) logits (fixed-seed
    quadrature): N rms(dp) / rms(ds), dp = p (ds - <p, ds>), for ds of i.i.d. entries independent of p (E Sum w, claim
    `softmax_backward_second_moment`) and for ds = p u, u such. Both tend to sqrt(1 - 1/n) as the logits vanish."""
    from ..claims import SOFTMAX_BACKWARD_SECOND_MOMENT
    p = softmax_draws(n, logit_rms)
    p2, p4 = (p ** 2).sum(1), (p ** 4).sum(1)
    carried = (p4 - 2 * (p ** 5).sum(1) + p2 * p4).mean() / p2.mean()
    return math.sqrt(n * SOFTMAX_BACKWARD_SECOND_MOMENT.formula(p).mean()), n * math.sqrt(carried)


def sharpness_bracket(sizes, logit_rms, ratios) -> tuple[float, float]:
    """The least-squares slope over ``ratios`` of the change's factor, conditional on ds being a sum of the two
    `sharpness_factors` readings' parts in any share whose cross terms vanish in both |ds|^2 and |J_p ds|^2 (each size's
    factor then between the readings): its exact range over that box, each log factor at the end the slope's weight
    picks. A diagnostic of that model only: the softmax's own self term J_p g lies outside it."""
    if not len(sizes) == len(logit_rms) == len(ratios) or not all(0 < r < math.inf for r in ratios) \
            or not all(0 <= r < math.inf for r in logit_rms):
        raise DerivationError(f"sharpness_bracket: sizes {sizes}, RMS {logit_rms}, ratios {ratios}: a slope needs one "
                              "size and finite RMS per finite positive ratio")
    if min(sizes) == 1:
        raise DerivationError("sharpness_bracket: one member's weight is 1, so its change is 0 and has no log-slope")
    x = np.log(ratios)
    spread = ((x - x.mean()) ** 2).sum()
    factors = np.array([sharpness_factors(n, r) for n, r in zip(sizes, logit_rms)])
    if spread == 0 or not np.all((factors > 0) & np.isfinite(factors)):
        raise DerivationError(f"sharpness_bracket: ratios {ratios}, factors {factors.tolist()}: a slope needs distinct "
                              "ratios and finite positive factors")
    factors, weights = np.log(factors), (x - x.mean()) / spread     # the least-squares slope is weights . log factors
    return tuple(float(weights @ np.where((weights > 0) == up, factors.max(1), factors.min(1))) for up in (False, True))


SHARP_FORWARD = ("the engine's predicted weights' RMS (`GraphModel.predicted_rms`: `SPREAD_MEMBERS`' factor over "
                 "Gaussian logits at their predicted RMS) against the exponent's 1 / N, slope over the measured sizes")


SHARP_CHANGE = ("the weights' change's factor over the members at the logits' predicted RMS (`sharpness_bracket`, a "
                "model without the softmax's self term): its slope may reach the bracket's end, not derived")


def _sharpness_models(graph, optimizer, softmax: str, axis: str, *, base: dict, ratios, batch: int, seq: int,
                      base_depth=None, init_independent_of=("depth",)):
    """The derivation of a `validate.measure` run with these settings and its defaults otherwise (gauge, init law, fixed
    positions, rules unedited; any other setting is no argument), its softmax op, and the model at each ratio along
    ``axis``; refused where a ratio rounds a count, whose rounding a sharpness slope would read as sharpness."""
    from ..parameterization import parameterize
    from ..solve import derive_for
    from ..torch_model import GraphModel, Shape
    from ..validate import _ratios, _unrefused, at_measurement
    base_depth = base_depth or {}
    d = derive_for(at_measurement(graph, base, base_depth, batch=batch, seq=seq), optimizer,
                   init_independent_of=init_independent_of)
    rules, models = _unrefused(parameterize(d, optimizer)), []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(axis, r), base_depth))
        rounded = [dim.name for dim in d.graph.dims.values()
                   if model.ctx.size(dim) != base[dim.name] * dim.size.value(_ratios(axis, r))]
        if rounded:
            raise DerivationError(f"sharpness: ratio {r} along {axis} rounds the counts of {rounded}: only an "
                                  "exact-count sweep separates the weights' sharpness from count rounding")
        models.append(model)
    return d, d.graph.tensors[softmax].producer, models


def _pooled_rms(model, tensor: str, seq: int, batch: int) -> float:
    """A tensor's predicted RMS pooled over its layers as the measurement pools them."""
    return math.sqrt(np.mean(np.square(model.predicted_rms(seq, batch=batch)[tensor])))


def sharpness_deviation(graph, optimizer, softmax: str, axis: str, *, ratios, **settings) -> tuple:
    """Feature softmax ``softmax``'s forward row's derived offset along ``axis`` for a run with ``settings`` (base, batch,
    seq, base_depth, init_independent_of: `_sharpness_models`): the least-squares slope over ``ratios`` of its
    predicted RMS over its exponent's value. Empty where that correction does not move (beyond roundoff)."""
    from ..validate import LOWER, UPPER, Deviation, _ratios
    d, _, models = _sharpness_models(graph, optimizer, softmax, axis, ratios=ratios, **settings)
    correction = [_pooled_rms(model, softmax, settings["seq"], settings["batch"])
                  / d.forward[softmax].value(_ratios(axis, r)) for r, model in zip(ratios, models)]
    if math.isclose(max(correction), min(correction), rel_tol=1e-12):     # roundoff: uniform or fixed weights
        return ()
    offset = float(np.polyfit(np.log(ratios), np.log(correction), 1)[0])
    return (Deviation("forward", softmax, UPPER if offset < 0 else LOWER, SHARP_FORWARD, axis=axis, offset=offset,
                      derived=True, rests_on=SPREAD_MEMBERS),)


def sharpness_change_deviation(graph, optimizer, softmax: str, axis: str, *, allowance: float, ratios,
                               **settings) -> tuple:
    """Feature softmax ``softmax``'s change row's open side along ``axis`` for a run with ``settings`` (as
    `sharpness_deviation`'s): where its factor's slope (`sharpness_bracket` over the members and the logits' predicted
    RMS) can leave ``allowance``, capped at that end of the bracket (the model's range, no bound of the true slope);
    refused where both ends leave it."""
    from ..validate import LOWER, UPPER, Deviation
    _, op, models = _sharpness_models(graph, optimizer, softmax, axis, ratios=ratios, **settings)
    low, high = sharpness_bracket([model.ctx.size(op.attrs["over"]) for model in models],
                                  [_pooled_rms(model, op.inputs[0].name, settings["seq"], settings["batch"])
                                   for model in models], ratios)
    if low < -allowance and high > allowance:
        raise DerivationError(f"sharpness_change_deviation: {softmax}'s change factor's slope in "
                              f"[{low:.3f}, {high:.3f}] leaves the allowance {allowance} on both sides: no one-sided "
                              "reading")
    return tuple(Deviation("delta", softmax, side, SHARP_CHANGE, axis=axis, cap=cap)
                 for side, cap in ((UPPER, -low), (LOWER, high)) if cap > allowance)


@lru_cache(maxsize=None)
def pair_moments(n: int, logit_rms: float, rho: float, samples: int = SAMPLES) -> tuple[float, float]:
    """(E Sum_e p_e q_e, E Sum_e p_e q_e (1 - p_e - q_e + <p, q>)) for the weights p, q of two rows of n i.i.d. Gaussian
    logits of RMS ``logit_rms``, correlated ``rho`` entry by entry (fixed-seed quadrature on `softmax.softmax_draws`): the
    forward overlap, and the cross moment of their backward maps for weight gradients correlated alike at every entry
    (E dx_e dx'_e = c sigma^2 p_e q_e (1 - p_e - q_e + <p, q>), dx = p (g - <p, g>))."""
    p = softmax_draws(n, logit_rms, samples=samples)
    # the second row's logits rho s + sqrt(1 - rho^2) z: log p is s up to a per-row constant, which a softmax ignores
    z = np.random.default_rng(1).standard_normal(p.shape) * logit_rms
    t = rho * np.log(p) + np.sqrt(max(1.0 - rho * rho, 0.0)) * z
    q = np.exp(t - t.max(axis=1, keepdims=True))
    q /= q.sum(axis=1, keepdims=True)
    overlap = p * q
    cross = overlap * (1.0 - p - q + overlap.sum(axis=1, keepdims=True))
    return float(overlap.sum(axis=1).mean()), float(cross.sum(axis=1).mean())


def member_overlap(n: int, logit_rms: float, rho: float) -> float:
    """E sum_e p_e p'_e for two rows correlated ``rho`` (`pair_moments`)."""
    return pair_moments(n, logit_rms, rho)[0]


def correlation_map(n: int, logit_rms: float, backward: bool = False):
    """The vectorised map rho -> the correlation of two uses' weights (``backward``: of their backward maps' factors) from
    their logits' correlation rho, each rounded to 3 decimals (`pair_moments` over its value at rho = 1)."""
    i = int(backward)
    unit = pair_moments(n, logit_rms, 1.0)[i]
    return np.vectorize(lambda rho: pair_moments(n, logit_rms, round(float(rho), 3))[i] / unit, otypes=[float])
