"""feature_softmax: a softmax over an explicit trailing feature dim ``over`` of N entries, p = softmax(x) along it (e.g.
router probabilities over N experts, which a `route` then selects from); or over the groups of a fixed index table
along a position axis (``groups``: each entry normalised over the entries of its group, e.g. a graph's edge softmax
over each node's incoming edges), a fixed N.

Theory: a softmax over n slots (claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE, the claims of `pool`'s
weights), read with n = N: each weight is ~1/N under spread logits (`SPREAD_MEMBERS`), and the weights' change from a
logit change and the logits' gradient are dp = p (ds - <p, ds>): v - N. N may grow along any scaling axis on which
the dims its logits are computed from stay fixed (validated along the experts); growing with them is refused (not
validated: `joint_growth`). Unlike `softmax` (attention weights over the implicit key
positions), the normalised entries are a tensor dim, so the op mixes that dim's coordinates and keeps the positions.

First step (`first_step`, feature dim only): the weights' and the backward map's moments over Gaussian logits of the
predicted RMS (`LOGIT_LAW`), by quadrature.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from functools import cache, lru_cache

import numpy as np

from .. import provenance, rulelang
from ..assumptions import Stated
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import is_mono
from ..graph import Dim, Graph, Tensor
from ..lipschitz import OpBound, const, extent
from ..rulelang import BOUNDED_CHANGE, DX, G, NOTHING, Absent, Do, If, Require, Var, claim
from ..rulelang import semantics
from .base import (ANY, FEATURES, NONNEGATIVE, POSITION, POSITION_WISE, SCALE, Dependence, PositionMap, Primitive, Sums,
                   attr_axes, coupled_examples, gradient_formed, own_first, passes, same_axes)
from .softmax import SAMPLES, mean_sum_p2, softmax_draws, softmax_sums

SPREAD_MEMBERS = Stated(
    "spread feature softmax",
    "the logits' scale over the N entries is O(1 / sqrt(log N)): each weight is ~1/N, the derivative's exponent v - N "
    "(claims.BLOCK_SOFTMAX_WEIGHTS, claims.BLOCK_SOFTMAX_DERIVATIVE). At O(1) logits of RMS sigma the rules omit "
    "e^{sigma sqrt(2 ln N)} on the largest weights (effective exponent +sigma / sqrt(2 ln N): 0.5 at N = 8, 0.3 at "
    "N = 256 for sigma = 1), so a sharp softmax is under-estimated")

OVER = Var("over_size")


class FeatureSoftmax(Primitive):
    kind = "feature_softmax"
    layout_preserving = True
    equivariant = True                  # equal logits along any dim give equal weights along it
    first_step_excluded = (
        "a softmax over the groups of a position axis mixes positions: the weights' law over each group and their "
        "covariance across positions are not derived")
    assumes = (SPREAD_MEMBERS,)
    normalises = (OVER, (0,))

    def axis_links(self, op):
        links = same_axes(op, [0])
        if "groups" not in op.attrs:                     # a grouped softmax normalises over a position axis
            links[-1].append(("attr", "over", 0))        # the last axis
        return links

    builders = ("feature_softmax", "group_softmax")

    sums = Sums.DECLARED

    def position_map(self, op):
        return PositionMap(changes=True) if "groups" in op.attrs else POSITION_WISE

    def own_stated(self, op, assumptions=None):
        # fixed N: its factor is a constant, so only `coupled_examples` remains
        return coupled_examples(op) if "groups" in op.attrs else super().own_stated(op, assumptions)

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
            raise DerivationError(f"feature_softmax {name}: a softmax over {over}, which grows along {joint[0]} with "
                             f"{joint[1]} its logits are computed from, is not validated (its weights' change and "
                             "Tensor Programs limit depart from the rules)")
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
        return softmax_sums(semantics.quantity(OVER, op), d, gradient_formed(op, d, 0))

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
    def forward_zero(self, op, z, pz):
        return False

    def backward_zero(self, op, z, pz):
        return [False], None

    def changes(self, op, d, z0, z1, dp, pz0):
        return any(d)

    def entry_floor(self, op, floors):
        return NONNEGATIVE                  # exponentials over their sum (a masked entry exactly 0)

    def noncancelling(self, op):
        # With finite logits each weight is at least exp(min - max) / N.
        return isinstance(op.attrs.get("over"), Dim)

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
            return out
        return softmax_constants(finite, -1)

    def demand(self, op, step, out):
        from .dependence import softmax_rows
        finite = step.constants[0] != float("-inf")
        if "groups" in op.attrs:
            return [finite & (_in_groups(op, out & finite) > 0) & (_in_groups(op, finite) > 1)], None
        return [softmax_rows(out, finite, -1)], None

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
        from .. import lost
        from ..along import INDEPENDENT, Along, structured
        from ..step_constants import StepRule, mapped_signal, mapped_uses, sign_mean, undeclared_along
        sc.state(LOGIT_LAW)
        n, rms = sc.ctx.size(op.attrs["over"]), xs[0].rms
        m = member_moments(n, rms)
        z = sc.uses_of(xs[0])

        def backward(g):
            # dx_e = p_e (g_e - <p, g>): given the weights, Gaussian of variance sigma^2 w_e (claim
            # `softmax_backward_second_moment`, w_e its energy per entry) over the logits' law
            if m.energy == 0.0:                                 # one entry: p = 1, so dx = g - g
                return (replace(g, rms=0.0, abs_mean=0.0, kurt=0.0, lost=lost.Lost(), lost_reason=None),)
            moments = g.lost
            if (moments is not None and moments.stored and np.all(moments.psi == moments.psi[:, :1])
                    and moments.deficit is not None and np.all(moments.deficit == moments.deficit[0, 0])
                    and g.along is not None):
                # The softmax Jacobian kills constant cotangents, including the entire correction.
                cov = g.along.cov
                ms = 1.0 if cov is None else float(cov[0, 0] - cov[0, 1])
                if cov is None or (np.all(cov.diagonal() == cov[0, 0])
                                   and np.all(cov[~np.eye(n, dtype=bool)] == cov[0, 1])):
                    g = replace(g, rms=math.sqrt(g.base_ms * ms), abs_mean=None, along=INDEPENDENT,
                                lost=lost.Lost(), lost_reason=None)
            out = mapped_signal(sc, g, z, correlation_map(n, rms, backward=True), math.sqrt(m.energy / n),
                                sign_mean() * g.rms * m.root / n, 3.0 * n * m.energy_sq / m.energy ** 2)
            out = replace(out, along=None if structured(g.along) else INDEPENDENT)
            return (out.with_lost(lost.only_if_empty(g.lost), "the feature softmax does not transport these probes"),)
        # every weight is positive with mean 1/N (N exchangeable weights summing to 1, claims.BLOCK_SOFTMAX_WEIGHTS)
        return StepRule(backward, abs_mean=1.0 / n, kurt=n * m.sum_p4 / m.sum_p2 ** 2,
                        uses=mapped_uses(z, correlation_map(n, rms)), structured=True, fixed_directions=True,
                        along=Along(1.0) if rms == 0.0 or n == 1 else undeclared_along(xs))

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
        from .route import MEMBER_CHANGE, MEMBER_CHANGE_CAP, MOE_BASE, ROUTER_RANK, ROUTER_RANK_CAP, moe_block
        predicted = (("forward", "routed"), ("grad", "gate"), ("grad", "glu"), ("grad", "W_router"),
                     *((q, name) for q in ("grad", "param") for name in ("W_gate", "W_up", "W_down")))
        along = (("delta", "routed", ROUTED_CHANGE), ("delta", "scores", WEIGHTS_CHANGE),
                 ("param", "W_router", ROUTER_SUM), *((q, name, SELECTED_WEIGHTS) for q, name in predicted))
        kwargs = (("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", powered_seeds(13)),
                  ("gradient_scale", "init"))   # 13 seeds needed: ln_f's parameter gradient along experts

        def graph():
            return moe_block("softmax", shared_act="softplus", normalize=False)

        def deviations():
            return (*(Deviation(q, name, "lower", why, axis="experts") for q, name, why in along),
                    Deviation("delta", "W_router", "lower", ROUTER_RANK, axis="experts", rests_on=FLAT_SPECTRUM,
                              cap=ROUTER_RANK_CAP),
                    *(Deviation("delta", name, "upper", MEMBER_CHANGE, axis="experts", rests_on=FLAT_SPECTRUM,
                                cap=MEMBER_CHANGE_CAP) for name in ("glu", "W_down")),
                    final_gain_mean(graph(), ADAM, dict(kwargs)))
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


def joint_growth(x: Tensor, over: Dim) -> tuple[str, Dim] | None:
    """(an axis, a dim) along which ``over`` grows together with a dim the logits ``x`` are computed from: their other
    dims and the dims of the inputs of the op that computes them, looking through ops that keep the dims (a bias, a
    softcap, a norm). N growing with the width it is read from is not validated, N growing alone is."""
    from . import of
    sources, pending, seen = list(x.dims[:-1]), [x], set()
    while pending:
        tensor = pending.pop()
        if tensor.producer is None or id(tensor) in seen:
            continue
        seen.add(id(tensor))
        keeps_dims = of(tensor.producer).elementwise or of(tensor.producer).layout_preserving
        if keeps_dims:
            pending.extend(tensor.producer.inputs)
        else:
            sources.extend(d for source in tensor.producer.inputs for d in source.dims)
    for axis, power in over.size.powers:
        for d in sources:
            if power > 0 and d.size.get(axis) > 0:
                return axis, d
    return None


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
