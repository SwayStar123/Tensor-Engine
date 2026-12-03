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
predicted RMS (`LOGIT_LAW`), by quadrature. At a sharp base the factors the rules read at 1 move along an axis that
moves the logits' scale: the forward's and the change's offsets (`sharpness_deviation`, `OWN_CHANGE_LAW`).
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cache, lru_cache

import numpy as np

from .. import provenance, rulelang
from ..assumptions import Stated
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

SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "the logits' scale over the N entries is O(1 / sqrt(log N)): each weight is ~1/N, the derivative's exponent v - N "
    "(claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE). At O(1) logits of RMS sigma the rules omit "
    "e^{sigma sqrt(2 ln N)} on the largest weights (effective exponent +sigma / sqrt(2 ln N): 0.5 at N = 8, 0.3 at "
    "N = 256 for sigma = 1), so a sharp softmax is under-estimated. Along an axis that moves sigma or N those factors "
    "move too, derived by `sharpness_deviation`: the forward's, and the change's under the logits' own step "
    "(`OWN_CHANGE_LAW`)")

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


OWN_CHANGE_LAW = Stated(
    "feature softmax own change law",
    "a feature softmax's change dp = J_p ds under the own first step of the matrix use producing its logits: per "
    "distinct input N i.i.d. N(0, sigma^2) logits at their predicted RMS, the positions' ids uniform (`UNIFORM_IDS`), "
    "positions sharing one sharing input and logits; inputs Gaussian of RMS 1, independent across distinct "
    "positions; the weights' cotangent g i.i.d. Gaussian across entries and positions, independent of p and of the "
    "inputs (each reader of p a matrix use W p, the loss none: by structure, `_refusal`; g's law itself is assumed); "
    "the logits' gradient its softmax backward J_p g; the step the transform's executed first step at eps = 0 on "
    "G = Sum a x^T. The propagated part of the change (the input's change through the fixed weight) is not in it: its "
    "share and law against p are not derived, so the change row carries this factor only where nothing upstream of "
    "the logits' input steps. Fixed-seed quadrature (`change_draws`), its standard error carried into the gate")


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


SHARP_FORWARD = ("the engine's predicted weights' RMS (`GraphModel.predicted_rms`: `SPREAD_MEMBERS`' factor over "
                 "Gaussian logits at their predicted RMS) against the exponent's 1 / N, slope over the measured sizes")
SHARP_CHANGE = ("the change factor N rms(dp) / rms(ds) under the logits' own step, here the whole step "
                "(`OWN_CHANGE_LAW`), against the rules' 1, mean over draws of its slope over the measured sizes")


def sharpness_deviation(graph, optimizer, softmax: str, axis: str, *, base: dict, ratios, batch: int, seq: int,
                        base_depth=None, init_independent_of=("depth",)) -> tuple:
    """Feature softmax ``softmax``'s derived offsets along ``axis`` for a `validate.measure` run with these settings
    and its defaults otherwise (gauge, init law, fixed positions, rules unedited; any other setting is no argument):
    its forward row's, the least-squares slope over ``ratios`` of its predicted RMS over its exponent's value, the RMS
    pooled over its layers as the measurement pools them, empty where that correction does not move (beyond
    roundoff); and its change row's (`change_factor`, with its quadrature standard error), only where the logits' own
    step is the whole step (nothing upstream of their input steps: the propagated part is not derived) and moves the
    factor."""
    from ..validate import LOWER, UPPER, Deviation, _ratios
    d, models, predicted = _built(graph, optimizer, axis, base=base, ratios=ratios, batch=batch, seq=seq,
                                  base_depth=base_depth, init_independent_of=init_independent_of)
    exponent = d.forward[softmax]
    correction = [rms / exponent.value(_ratios(axis, r)) for rms, r in zip(_pooled(predicted, softmax), ratios)]
    found = ()
    if not math.isclose(max(correction), min(correction), rel_tol=1e-12):     # roundoff: uniform or fixed weights
        offset = float(np.polyfit(np.log(ratios), np.log(correction), 1)[0])
        found = (Deviation("forward", softmax, UPPER if offset < 0 else LOWER, SHARP_FORWARD, axis=axis, offset=offset,
                           derived=True, rests_on=SPREAD_MEMBERS),)
    op = d.graph.tensors[softmax].producer
    if op.inputs[0].producer is None or _input_steps(d, models[0], op.inputs[0].producer):
        return found
    change = _own_change(d, optimizer, op, models, predicted, axis, ratios)
    if change is not None:
        found += (Deviation("delta", softmax, UPPER if change[0] < 0 else LOWER, SHARP_CHANGE, axis=axis,
                            offset=change[0], offset_se=change[1], derived=True, rests_on=SPREAD_MEMBERS),)
    return found


def _input_steps(d, model, producer) -> list[str]:
    """The stepped parameters upstream of ``producer``'s input: their step moves it (the change's propagated part)."""
    from ..solve import upstream_params
    return sorted(name for name in upstream_params(list(producer.inputs)) if name not in d.unstepped
                  and (rule := model.rules.get(name)) is not None and rule.lr is not None)


def change_factor(graph, optimizer, softmax: str, axis: str, **settings) -> tuple[float, float] | None:
    """The derived slope of feature softmax ``softmax``'s change factor along ``axis`` under its logits' own step and
    its quadrature standard error (`_own_change`), for a `validate.measure` run with these ``settings`` (as
    `sharpness_deviation`'s) stepping the logits' weight alone; None where nothing steps them or the factor is fixed."""
    d, models, predicted = _built(graph, optimizer, axis, **settings)
    return _own_change(d, optimizer, d.graph.tensors[softmax].producer, models, predicted, axis, settings["ratios"])


def _built(graph, optimizer, axis: str, *, base: dict, ratios, batch: int, seq: int, base_depth=None,
           init_independent_of=("depth",)) -> tuple:
    """(the derivation, the model at each ratio, its predicted RMS) of a `validate.measure` run with these settings
    along ``axis``. Refused where a ratio rounds a count, whose rounding a slope over the sizes would read as
    sharpness."""
    from ..parameterization import parameterize
    from ..solve import derive_for
    from ..torch_model import GraphModel, Shape
    from ..validate import _ratios, _unrefused, at_measurement
    base_depth = base_depth or {}
    d = derive_for(at_measurement(graph, base, base_depth, batch=batch, seq=seq), optimizer,
                   init_independent_of=init_independent_of)
    rules = _unrefused(parameterize(d, optimizer))
    models = []
    for r in ratios:
        model = GraphModel(d.graph, d, rules, Shape(base, _ratios(axis, r), base_depth))
        rounded = [dim.name for dim in d.graph.dims.values()
                   if model.ctx.size(dim) != base[dim.name] * dim.size.value(_ratios(axis, r))]
        if rounded:
            raise DerivationError(f"sharpness_deviation: ratio {r} along {axis} rounds the counts of {rounded}: only "
                                  "an exact-count sweep separates the weights' sharpness from count rounding")
        models.append(model)
    return d, models, [model.predicted_rms(seq, batch=batch) for model in models]


def _pooled(predicted, name: str) -> list[float]:
    """``name``'s predicted RMS at each size, pooled over its layers as the measurement pools them."""
    return [math.sqrt(np.mean(np.square(rms[name]))) for rms in predicted]


def _refusal(d, optimizer, op, models, axis: str) -> str | None:
    """Why `OWN_CHANGE_LAW` does not apply to ``op``'s logits (the premises it states), None where it does."""
    from . import of
    from ..effective_positions import read_scope
    from ..provenance import init_provenance
    from ..validate import param_uses
    logits, over = op.inputs[0], op.attrs["over"]
    producer = logits.producer
    param, members = producer.param, [model.ctx.size(over) for model in models]
    others = [o.kind + " " + o.output.name for o in d.graph.ops if logits in o.inputs and o is not op]
    others += ["the loss"] * (logits in d.graph.loss_inputs)
    routes = [o.kind + " " + o.output.name for o in d.graph.ops
              if op.output in o.inputs and not (of(o).applies_matrix(o) and len(o.inputs) == 1)]
    routes += ["the loss"] * (op.output in d.graph.loss_inputs)
    uses = len(param_uses(d.graph, param.name)) if param is not None else 0
    if min(members) == 1:
        return f"one member at {members.count(1)} of its sizes {members}: a fixed weight's change has no log-slope"
    if param is None or len(producer.inputs) != 1 or not of(producer).applies_matrix(producer):
        return f"{producer.kind} {logits.name} is not one matrix use W x"
    if others:
        return (f"its logits {logits.name} are also read by {', '.join(others)}: their gradient is not the softmax's "
                "backward alone")
    if uses != 1:
        return f"its weight {param.name} is read by {uses} uses, whose gradients add"
    if routes:
        return (f"its weights are read by {', '.join(routes)}, no matrix use W p: their cotangent is not derived "
                "independent of them")
    if param.group_dims or param.out_dims != (over,) or len(param.in_dims) != 1 or producer.attrs.get("transpose"):
        return f"its weight {param.name} is not stored ({over.name}, one fan-in dim)"
    why = read_scope(d.graph, producer, {})[1]
    if why is not None:
        return why
    if (law := init_provenance(d.graph, {}).law.get(producer.inputs[0].name)) != "gaussian":
        return f"its input is not Gaussian at init (`Primitive.law` gives {law!r})"
    positions = next(c for c in of(producer).base_counts(producer, d.graph) if c.input == "positions")
    group = _own_group(models[0], optimizer, param)
    if positions.size.get(axis):
        return f"its uses per step ({positions.size}) grow along {axis}"
    if group["step"] != "raw" or group["sphere"]:
        return f"its step is {group['step']}{', on a sphere' if group['sphere'] else ''}, not its transform's raw step"
    return None


def _own_group(model, optimizer, param) -> dict:
    """The step group of ``param`` (a layered weight's copies share their step)."""
    from ..torch_model import _measuring_param_groups
    from ..torch_optim import DEFAULT_BETAS
    from ..validate import BASE_EPS
    return next(g for g in _measuring_param_groups(model, 1.0, BASE_EPS, optimizer=optimizer, base_betas=DEFAULT_BETAS)
                if g["name"].rsplit("__", 1)[0] == param.name)


def _own_change(d, optimizer, op, models, predicted, axis: str, ratios) -> tuple[float, float] | None:
    """The least-squares slope over ``ratios`` of the change factor the rules read at 1 under the own first step of the
    use producing the logits, and its quadrature SE (`change_factor_slope`), at each model's sizes and the logits'
    ``predicted`` RMS. None where nothing stepped produces the logits, the one member's weight is 1 or the factor's
    sizes and RMS are fixed along the sweep (no slope, whatever the premises); refused where `_refusal` finds a premise broken or the SE
    exceeds `CHANGE_SE_BOUND`."""
    from ..effective_positions import read_scope
    producer, over = op.inputs[0].producer, op.attrs["over"]
    members = [model.ctx.size(over) for model in models]
    param = None if producer is None else producer.param
    rule = None if param is None else models[0].rules.get(param.name)
    if producer is None or max(members) == 1 or param is not None and (rule is None or rule.lr is None
                                                                        or param.name in d.unstepped):
        return None
    rms = _pooled(predicted, producer.output.name)
    fan_in = None if param is None else [math.prod(model.ctx.size(dim) for dim in param.in_dims) for model in models]
    if fan_in and len(set(members)) == len(set(fan_in)) == 1 and math.isclose(max(rms), min(rms), rel_tol=1e-12):
        return None
    why = _refusal(d, optimizer, op, models, axis)
    if why is None:
        group, scope = _own_group(models[0], optimizer, param), read_scope(d.graph, producer, {})[0]
        found = change_factor_slope(tuple(members), tuple(rms), tuple(fan_in), scope.uses, scope.ids,
                                    group["transform"], group["betas"], tuple(ratios))
        if found[1] > CHANGE_SE_BOUND:
            why = f"its slope's quadrature SE {found[1]:.3f} exceeds {CHANGE_SE_BOUND}"
    if why is not None:
        raise DerivationError(f"sharpness_deviation: the change of {op.output.name} under its logits' own step is not "
                              f"derived: {why}")
    return found


CHANGE_DRAWS = 400      # fixed-seed draws per size
CHANGE_SE_BOUND = 0.01  # the slope's quadrature SE above which its offset is not derived


def _jacobian(p: np.ndarray, v: np.ndarray) -> np.ndarray:
    """J_p v = p (v - <p, v>) per row: the weights' change from a logit change v (claims.BLOCK_SOFTMAX_DERIVATIVE)."""
    return p * (v - (p * v).sum(-1, keepdims=True))


def _logit_gradient(rng, p: np.ndarray) -> np.ndarray:
    """One draw of the logits' gradient at weights ``p``: the softmax's backward J_p g (J_p symmetric) of a weights'
    gradient g i.i.d. N(0, 1), so it carries p (the self term)."""
    return _jacobian(p, rng.standard_normal(p.shape))


@lru_cache(maxsize=None)
def change_draws(members: int, logit_rms: float, fan_in: int, positions: int, ids: int, transform, betas,
                 draws: int) -> np.ndarray:
    """(|dp|^2, |ds|^2) per draw under `OWN_CHANGE_LAW`, summed over one step's ``positions`` (ids uniform over ``ids``)
    and the ``members`` weights: ds = U x with U ``transform``'s executed first step (`step_constants._executed_first`)
    on G = Sum_t a_t x_t^T, a the logits' gradient (`_logit_gradient`). Draw k is seeded k at every size."""
    from scipy.special import softmax as weights

    from ..step_constants import _executed_first
    out = np.empty((draws, 2))
    for k in range(draws):
        rng = np.random.default_rng(k)
        _, at = np.unique(rng.integers(0, ids, positions), return_inverse=True)
        distinct = at.max() + 1
        p = weights(rng.standard_normal((distinct, members)) * logit_rms, axis=1)[at]
        a = np.zeros((distinct, members))
        np.add.at(a, at, _logit_gradient(rng, p))
        x = rng.standard_normal((distinct, fan_in))
        ds = (x @ _executed_first(transform, a.T @ x, betas).T)[at]
        out[k] = (_jacobian(p, ds) ** 2).sum(), (ds ** 2).sum()
    return out


def change_factor_slope(members, logit_rms, fan_in, positions: int, ids: int, transform, betas,
                        ratios) -> tuple[float, float]:
    """The mean over `change_draws` of each draw's least-squares slope over ``ratios`` of log F, F = N |dp| / |ds| over
    one step's positions, and its standard error: the estimator a measurement's mean over seeds of per-seed slopes
    reads (`validate.seed_slopes`), one draw one seed's positions. Draw k is seeded k at every size (its ids shared,
    its logits and inputs not: their shapes change), so the SE is that of independent draws or smaller."""
    x = np.log(ratios)
    w = (x - x.mean()) / ((x - x.mean()) ** 2).sum()
    slopes = 0.0
    for wi, n, rms, f in zip(w, members, logit_rms, fan_in):
        draws = change_draws(n, rms, f, positions, ids, transform, betas, CHANGE_DRAWS)
        slopes = slopes + wi * (math.log(n) + 0.5 * np.log(draws[:, 0] / draws[:, 1]))
    return float(slopes.mean()), float(slopes.std(ddof=1) / math.sqrt(len(slopes)))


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
