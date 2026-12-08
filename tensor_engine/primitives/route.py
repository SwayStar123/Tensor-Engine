"""route: top-k routing over a group, out = c sum_{e in topk(s + b)} w_e v_e (mixture of experts).

``scores`` (dims (over,)) are the router's affinities after its activation (e.g. a sigmoid or sqrt(softplus) of a
linear map), ``values`` (dims (over, *d)) every member's output (computed densely, e.g. by `Graph.grouped`). Per
position the k = ``top`` members with the largest biased scores s + b are selected (b: a non-gradient balancing bias,
which changes the selection only: a module buffer the graph loads, ``buffer``); their weights are
w_e = s_e / (eps + sum_{selected} s) (``normalize``; ``eps`` a fixed constant, default 0) or s_e, times the scale c
(``factor``: fixed, or None for the engine to derive, e.g. DeepSeek's route_scale).

Theory (claims in `claims/routing.py`):
* forward: the selected members' outputs are uncorrelated at init (independent member weights, the selection fixed
  by the input and the router), so the output's second moment is c^2 sum w^2 E[v^2]: scale + weight + top / 2 + value
  (claims.ROUTE_FORWARD); normalised weights are each ~1/k (claims.ROUTE_NORMALIZER: weight = -top), so the routed
  sum is k^(-1/2) of a member's output;
* change: the weights' change times the values plus the weights times the values' change (claims.MUL_DELTA), summed
  over the k selected members aligned (`Assumptions.activation_alignment`), except, on member-private values
  (`member_values`), the members' own changes (claims.ROUTE_FORWARD) and, at the init reading, the weights' part off the
  output gradient (claims.ROUTE_WEIGHTS_SPLIT), which add as sqrt(k); a normalised weight's change is (score change) / S
  (claims.ROUTE_WEIGHT_CHANGE); a re-selection adds the flip term (claims.ROUTE_FLIP): the routed sum over the
  members that swap, times the root of the fraction that do, min(1, (step / margin)^beta), the step and margin read at
  the ranking tensor (`rules.ranking_tensor`: the selection and that ratio are invariant under the order-preserving maps
  between it and the scores; the margin is its forward scale, stated: `route margin`), none where k = N at every size;
* backward: the values' gradient is c w_e g for the selected members and 0 for the others, so its RMS over the
  members carries their exposure k / N (claims.ROUTE_BACKWARD_VALUES): this is where each member's data exposure
  B k / N enters the members' parameter gradients, Adam's eps and SGD's lr; a sign-like update sums over the positions
  selecting the member (claims.ROUTED_EFFECTIVE_POSITIONS); the scores' gradient is c <g, v_e - u> / (S + eps), u the
  weighted sum of the selected values (normalised weights; the rules read S + eps as S, `NORMALIZER_EPS`), over the
  value coordinates (CLT at init, aligned in training: coefficient-gradient independence) on the selected members
  (claims.SPARSE_RMS over the N members).

`refresh_routed_support` marks the matrix parameters whose output gradient the route supports on its selected members
(derived from the dims, the consumers and each primitive's `local_along`, never names) with the count k, which their
backward sum over the members and their sign-update P_eff read.
"""
from __future__ import annotations

from ..objectives import CROSS_ENTROPY
import dataclasses
import functools
import math
import sys
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, replace
from fractions import Fraction
from types import MappingProxyType

import numpy as np

from .. import certified, claims as claim_set, provenance, rulelang, rules
from ..assumptions import (BALANCED_EXPOSURE, BOUNDARY_AVOIDANCE, LIMITING_MEMBER_TAIL, TAIL_CHANCE,
                           TAIL_SHORTFALL, COEFFICIENT_GRADIENT_INDEPENDENCE, EXPERT_CONTRAST,
                           JOINT_CAPTURE_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, RESONANT_BASE_CONSTANTS, ROUTE_CROSSING,
                           ROUTE_MARGIN, ROUTED_SELECTION, ROUTER_MAXIMALITY, ROUTER_OWN_DESCENT, SUMMED_ROUTER_UPDATE,
                           FIXED_COUNT_ROUTER_UPDATE, RESCALED_ROUTED_UPDATE, TWO_SCALE_SELECTION,
                           UNSPLIT_ROUTED_UPDATE, UNSPLIT_ROUTER_UPDATE, Decided, Decision, GradientScale, JointLaw,
                           NotDerived, Stated, Structure)
from ..capture import Law, averaged
from ..crossover import BaseCount, Crossover
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..exponents import ONE, Mono
from ..graph import Dim, Graph, Op, Tensor
from ..lipschitz import OpBound, extent, factor, no_rule
from ..param_geometry import UNRECORDED, op_share, routed_share, step_uses
from ..rulelang import (COHERENT_AVERAGE, DX, G, K, NOTHING, ONE_, TRAINING, X, And, Attr, Cat, Change, Flag, If, Input,
                        Need, Not, Or, Saturate, Str, Sub, Sum, SumGains, Times, Under, Var, activation_gain, claim,
                        present, present_, str_eq)
from ..rulelang import semantics
from ..sde import Exposure
from ..index_maps import position_wise
from .base import (first_order, ALL, LOCAL, NONNEGATIVE, PARAM, POSITIVE, SCALE, Dependence, Primitive, Sums,
                   backward_sum, derived_factor, entry_floor, gradient_formed, passes, product_sum, rescaled)
from .base import ForwardSum, forward_accumulation

SPREAD_ROUTING = Stated(
    "spread routing weights",
    "the selected members' scores are comparable (their ratio bounded, as for positive router scores of O(1) logits "
    "at init): each normalised weight is Theta(1/k) and an unnormalised one Theta(score) (claims.ROUTE_NORMALIZER's "
    "bounds); a router that has sharpened onto fewer than k members (one weight ~ 1) makes the rules under-estimate "
    "the routed output and its gradients. Stated unless decided (`spreads`): over a fixed N, scores selected "
    "without a bias in a bracket [a, b] of fixed ratio (floored at a positive constant and capped) keep every "
    "selected weight in [a / (k b), b / (k a)] (claims.ROUTE_NORMALIZER); a selection bias may select scores far "
    "below their RMS, signed or zero-able scores' S may cancel or vanish, an uncapped growing part or logits of a "
    "growing signed sum spread the selected ratio with width",
    consequence=("route_normalizer",))


def spreads(op: Op) -> tuple[Stated, ...]:
    """`SPREAD_ROUTING` unless `spread_decided`."""
    return () if spread_decided(op) else (SPREAD_ROUTING,)


def spread_decided(op: Op) -> bool:
    """Whether route ``op``'s members are fixed in number and its scores, selected without a bias, lie in a bracket
    [a, b] of fixed ratio (claims.ROUTE_NORMALIZER's hypothesis): a floor at a positive constant (`base.entry_floor`)
    and a cap (`act.capped`). Each is necessary (tests/test_measurable_breakit.py): an uncapped growing part, and a
    sigmoid of a growing signed sum (no positive floor), spread the selected weights with width."""
    from .act import capped
    scores = op.inputs[0]
    return (not provenance.count_grows(scores.dims[0].size) and not op.attrs["selection_bias"]
            and entry_floor(scores) == POSITIVE and capped(scores))


def _centering(op: Op, size, uses: int, degrees) -> float:
    """`SELECTED_MEAN_CENTERING`'s factor in RMS: the root of the smaller of its proved mean-square factors, (k - 1) / k
    off the output gradient and, where every update upstream of the scores is linear in the gradient (degree 1),
    (k^2 - 1) / (k^2 + 2k) along it; otherwise the along part is not derived and read at 1."""
    top = op.attrs["top_dim"]
    k = size(top) if top is not None else top_base(op) * size(op.attrs["top"])
    along = (k * k - 1) / (k * k + 2 * k) if degrees(op.inputs[0]) == {1} else 1.0
    return math.sqrt(min((k - 1) / k, along))


def selection_constant(op: Op) -> bool:
    """Whether the normalised weights' simplex has dimension k - 1 = 0 at every size: k fixed at one member, whose
    weight s / s is 1 (s / (s + eps) is not)."""
    return op.attrs["top"] == ONE and top_base(op) == 1 and not op.attrs["eps"]


def zero_weights(op: Op) -> bool:
    """Whether zero scores give zero weights: unnormalised ones, and s / (S + eps); s / S is never zero."""
    return not op.attrs["normalize"] or bool(op.attrs["eps"])


def top_base(op: Op) -> Fraction:
    """A route's k at the base build: its exposure constant k / N times N's base size."""
    return op.attrs["exposure_constant"] * op.inputs[0].dims[0].base_size


def _trained_upstream(op: Op, index: int) -> bool:
    """Whether a trained parameter is upstream of the route's input ``index``."""
    from ..solve import upstream_ops
    return any(o.param is not None and o.param.trainable for o in upstream_ops([op.inputs[index]]))


def _trained_router(op: Op) -> bool:
    """Whether a trained parameter is upstream of the route's scores."""
    return _trained_upstream(op, 0)


def _product_read(op: Op) -> bool:
    """Whether the rules read the weights' and values' changes' product (`PRODUCT`) on unnormalised weights: both
    inputs are trained, and the weights are the scores themselves (normalised ones carry the sum-to-one constraint,
    which the measured counts do not cover)."""
    return not op.attrs["normalize"] and _trained_upstream(op, 0) and _trained_upstream(op, 1)


SPLIT_STRUCTURES = {Structure.SIGN, Structure.ALIGNED}       # those `rules.update_gains` splits or sums


def _score_uses(route: Op) -> set[int]:
    """The parameter uses whose outputs reach the route's scores along their member axis (the router's rows)."""
    over, pending, seen, uses = route.inputs[0].dims[0], [route.inputs[0]], set(), set()
    while pending:
        t = pending.pop()
        if id(t) in seen or t.producer is None or over not in t.dims:
            continue
        seen.add(id(t))
        if t.producer.param is not None:
            uses.add(id(t.producer))
        pending += t.producer.inputs
    return uses


def router_use_splits(route: Op, use: Op, structure: Structure | str) -> bool:
    """Whether the use supports the route's split reading of its scores' change: a flat one only where it is not
    the router's (it reaches the scores through the router's rows) or it carries the route's selection on its rows
    (`linear.ROUTED`: read on the selected rows)."""
    if structure != Structure.FLAT:
        return structure in SPLIT_STRUCTURES
    if id(use) not in _score_uses(route):
        return True
    over = route.inputs[0].dims[0]
    rows = use.param.in_dims if use.attrs.get("transpose") else use.param.out_dims
    return use.attrs.get("support_over") == over and over in rows


def _weights_split(op: Op, assumptions) -> bool:
    """Whether the route reads its weights' change split on member-private values at the init reading (`WEIGHTS`)."""
    return op.attrs["member_values"] and (assumptions is None or assumptions.gradient_scale != GradientScale.TRAINING)


def _fixed_selection(op: Op) -> bool:
    """With fixed k and N, the split weights' change reads the coherent sum up to a constant and exposure is fixed."""
    return op.attrs["top"] == ONE and not provenance.count_grows(op.inputs[0].dims[0].size)


RESCALED = " rescaled by the whole step"      # `_trained_uses`: a split structure its executed step does not keep


def _trained_uses(op: Op, index: int, assumptions, routed: bool) -> Iterator[tuple[Op, Structure | str]]:
    """The trained parameters upstream of the route's input ``index`` (``routed``: the routed members' only), by the
    update structure their executed step keeps: a split one (`SPLIT_STRUCTURES`) rescaled by a size of the whole step
    (`Assumptions.fraction_steps`) keeps none, its size read off the whole step while the route reaches only the
    selected members' rows and positions (a flat one's support is its counted rank's, `Manifold.stated_for`)."""
    from ..solve import upstream_ops
    rescaled = set(assumptions.fraction_steps)
    for use in upstream_ops([op.inputs[index]]):
        if use.param is not None and use.param.trainable and (not routed or "support_over" in use.attrs):
            how = rules.param_structure(use, assumptions)
            yield use, f"{how.value}{RESCALED}" if use.param.name in rescaled and how in SPLIT_STRUCTURES else how


def row_keeping_use(op: Op, graph: Graph) -> Op | None:
    """The op whose parameter's never-selected rows the graph keeps at their init (p34 Lemmas 1 and 5), or None: it
    reads each member's own parameter row against a shared input (a use linear in both whose input lacks the member
    axis), only strictly monotone entrywise maps (`Primitive.order_preserving`) lead from it to the route, no other op
    or output reads a tensor on that chain, and no other op or layer (`Param.tied`) uses the parameter. A coupling map (a softmax's shared
    denominator) or another reader gives the unselected rows a gradient."""
    from . import of                    # cycle: the registry imports this module
    readers: dict[int, list[Op]] = {}
    for o in graph.ops:
        for t in o.inputs:
            readers.setdefault(id(t), []).append(o)
    ends = {id(t) for t in (*graph.loss_inputs, *graph.return_inputs)}
    t, reader = rules.ranked(op), op
    while True:
        if readers.get(id(t)) != [reader] or id(t) in ends:
            return None
        p = t.producer
        if p is None or p.param is not None or not of(p).order_preserving(p, t.dims[-1]):
            break
        if of(p).scalar_function(p) is None or len(p.inputs) != 1:
            return None
        t, reader = p.inputs[0], p
    kept = (p is not None and p.param is not None and {0, PARAM} <= set(of(p).linear_inputs(p))
            and t.dims[-1] not in p.inputs[0].dims and not p.param.tied
            and sum(o.param is p.param for o in graph.ops) == 1)
    return p if kept else None


def _update_stated(op: Op, assumptions, split: bool) -> tuple[Stated, ...]:
    """State the members' aligned sum and the router's split or fixed-count reading where supported."""
    refused = _rescaled_members(op, assumptions)
    members = {how for use, how in _trained_uses(op, 1, assumptions, True) if use.param.name not in refused}
    router = [(router_use_splits(op, use, how), how) for use, how in _trained_uses(op, 0, assumptions, False)]
    return (((UNSPLIT_ROUTED_UPDATE,) if members - SPLIT_STRUCTURES else ())
            + ((SUMMED_ROUTER_UPDATE,) if split and any(splits for splits, _ in router) else ())
            + ((FIXED_COUNT_ROUTER_UPDATE,) if _fixed_selection(op) and not all(splits for splits, _ in router) else ()))


def _unsplit(op: Op, assumptions) -> dict[str, Structure | str]:
    """The router updates lacking a derived reading of the weights' change."""
    if assumptions is None or _fixed_selection(op) or _scores_unread(op, assumptions):
        return {}
    return {use.param.name: how for use, how in _trained_uses(op, 0, assumptions, False)
            if not router_use_splits(op, use, how)}


def _scores_unread(op: Op, assumptions) -> bool:
    """Whether the route reads no change of its scores (`Route.invariance`): normalised weights over one selected
    member are identically 1, exactly for small changes (`LOCAL`), and at every change where the selection is held."""
    from . import of
    kinds = of(op).invariance(op, frozenset(), [frozenset(), frozenset()])[0]
    return ALL <= kinds and (LOCAL not in kinds or assumptions.held_selection)


def _unsplit_reason(op: Op, unsplit: dict[str, Structure | str]) -> str:
    reasons = [f"{name} (flat): its output carries the members without the route's selection on its rows, so its "
               "selected-row change is not read" if how == Structure.FLAT else
               f"{name} ({getattr(how, 'value', how)}): no derived bound over a growing selection or member count"
               for name, how in unsplit.items()]
    return f"route {op.output.name}: updates of parameters upstream of its scores " + ", ".join(reasons)


def _unsplit_router(op: Op, assumptions) -> tuple[NotDerived, ...]:
    """`_unsplit`: their coefficients are not derived (`Route.decided` records the failure)."""
    unsplit = _unsplit(op, assumptions)
    return (NotDerived(f"coefficients not derived: {_unsplit_reason(op, unsplit)}", tuple(unsplit)),) if unsplit else ()


def _rescaled_members(op: Op, assumptions) -> dict[str, str]:
    """The routed members whose sign or aligned step is rescaled by the whole step (`_trained_uses`), the selection
    not fixed (`_fixed_selection`; a fixed one fixes the selected share the rescale reads, up to a constant):
    `RESCALED_ROUTED_UPDATE`. The scores' reading (`_scores_unread`) does not enter: the members' change is read."""
    if assumptions is None or _fixed_selection(op):
        return {}
    return {use.param.name: how for use, how in _trained_uses(op, 1, assumptions, True) if str(how).endswith(RESCALED)}


def _rescaled_reason(op: Op, rescaled: dict) -> str:
    names = ", ".join(f"{name} ({how})" for name, how in rescaled.items())
    return (f"route {op.output.name}: its routed members {names} step by a size of the whole step, which reads only "
            "the selected members' positions; neither the coherent / own split nor the aligned sum over the selected "
            "members is shown a bound for it")


def _rescaled_refused(op: Op, assumptions) -> tuple[NotDerived, ...]:
    """`_rescaled_members`: their coefficients are not derived (`Route.decided` records the failure)."""
    rescaled = _rescaled_members(op, assumptions)
    return ((NotDerived(f"coefficients not derived: {_rescaled_reason(op, rescaled)}", tuple(rescaled)),)
            if rescaled else ())


SELECTED_MEAN_CENTERING = Stated(
    "selected-mean centering",
    "normalised weights near uniform 1/k (the selected scores comparable at every member count; a router concentrated "
    "on one member, w ~ 1, breaks the factors below): the weights' change sum_e ds_e (v_e - u) reads only "
    "M ds, M = I - J / k idempotent (claims.ROUTE_WEIGHT_CHANGE), so whatever the update, its part off the output "
    "gradient carries (k - 1) / k of the raw mean square for exchangeable uncorrelated members (claims."
    "ROUTE_WEIGHTS_SPLIT proves it for the per-position descent step); along it an update linear in the gradient "
    "carries (k^2 - 1) / (k^2 + 2k) (proved for that step); another update's along part is not derived (`summed "
    "router update`; any other: not derived). The scores' gradient c <g, v_e - u> / S carries (k - 1) / k. The rules "
    "read 1; the factor recorded is the root of the smaller proved one: where every update upstream of the scores is "
    "linear in the gradient the changes rise toward the rules as k grows by at most it; otherwise only the off part "
    "is bounded and how far the along part rises is not derived",
    consequence=("route_weight_change",), special_cases=("route_weights_split",), rise=_centering)

UNCORRELATED_MEMBERS = Stated(
    "uncorrelated selected members",
    "at init the selected members' outputs are uncorrelated given the input (independent member weights; the "
    "selection and the weights depend on the router only), claims.ROUTE_FORWARD's hypothesis; members that share "
    "weights, or outputs correlated with their scores (in training), add more coherently",
    consequence=("route_forward", "route_flip"))

UNCORRELATED_OWN_CHANGES = Stated(
    "uncorrelated members' own changes",
    "member-private values (`member_values`): each selected member's own change (its init's CLT action; on a "
    "member-private input its update's and grown map's fluctuations, mean zero given what the members share) and, at "
    "the init reading, the weights' terms off the output gradient are uncorrelated across the members, so each adds "
    "as sqrt(k)",
    consequence=("route_forward", "route_weights_split"))

ROUTED_FIRST_STEP = Stated(
    "routed first-step law",
    "a route's first step at init reads its weights' law and the selection's derivatives exactly (`routed_moments`: "
    "P123 §6, P121 §12) on the ranking tensor's entries i.i.d. Gaussian across the members at its predicted RMS (a "
    "random map's own rows on an input without the group, checked), through the executed maps to the scores "
    "(entrywise increasing maps, then at most one softmax over the members). Two uses' factors correlate as a function "
    "of their ranking tensors' correlation, exact at each correlation read. The selection is piecewise constant: its "
    "factors are almost-everywhere derivatives, the distributional (Stein) ones only averaged over the members' "
    "outputs (P123 §6.4); only the selected weights' derivatives reach the router. The selection's dependence on the "
    "members' and the router's input coordinates (O(1 / fan-in) per coordinate) is dropped. A parameter's kept uses "
    "are counted as independent Bernoulli(k / N) (`step_constants.masked_root`): repeated tokens, routed together, "
    "are missed (findings 2026-12-08: Adam's experts -11% at 1 / 32 over 64 ids). The router's score gradient reads "
    "the output gradient independent of the selected member's output, which a following norm projects it off "
    "(findings 2026-12-08: -7% to -25% below 1 / 4)")

GAUSSIAN_EXPERTS = Stated(
    "Gaussian routed experts",
    "at init the members' outputs projected on the output gradient are independent, centred Gaussians of one variance, "
    "independent of the ranking tensor (member-private values, checked; gradient independence): the routed sum's and "
    "the factors' kurtoses and absolute moments are read for them. Another law of variance v and fourth moment mu_4 "
    "changes the routed sum's fourth moment by c^4 (mu_4 - 3 v^2) E Q4 (P123 (6.1)) and the absolute moments; the "
    "second moments hold for any centred law")

ALIGNED_ROUTED_PRODUCT = Stated(
    "aligned routed product",
    "the k selected members' products (weights' change x values' change) are read as adding aligned (gain k, "
    "`route.PRODUCT`), an upper bound: their count 1 + rho (k - 1) lies in [0, k] exactly, k iff they are equal. "
    "Under SGD or any other update only this bound is derived. After one sign step (first Adam step as eps -> 0; "
    "fixed-eps Adam on raw scores is not derived) from Gaussian init, selection held, eta -> 0, i.i.d. tokens and "
    "labels (D the stream width, F the members' hidden width): "
    "attained (count Theta(k)) by a trained stream into scores and values as k grows (P117 Thm 6B; P = 1 proved); "
    "a fraction K / (K + J) T_V of k at fixed k by muP rates, D, F -> inf at fixed F / D (P117 4A/4B; P = 1, frozen); "
    "sqrt(k), count bounded, with a frozen stream as k grows: count -> 1 + C, C in [-1, D T - 1], T tokens (P107); "
    "equal steps at fixed F as D -> inf: rho = c(F) / D, c(F) = F c_1 + O(1), count 1 + O(k F / D) (P106); "
    "c_1 has either sign (c_1 < 0 at V = P = 2, kappa = 1: numerical), so the count may fall below 1; "
    "normalised scores: two experts give rho < 0 exactly (D = P = 1, V = 2, N = 2, frozen; P117 (69)); "
    "sign updates and a trained stream give rho_inf > 0; with fixed-eps Adam rho -> 0 once k eps >> 1, no rate; "
    "finite eta is not controlled (under muP a trained embedding gives the router a sqrt(D) tangent, P117 9.1). "
    "No rule reads rho; where the gain is not attained the coefficients that read the product are conservative",
    consequence=("mul_delta",))

NORMALIZER_EPS = Stated(
    "normaliser eps",
    "a constant eps > 0 in w = s / (S + eps), S the selected scores' sum: the exponents read S + eps = Theta(S), which "
    "holds while S does not vanish (a selected mass shrinking on some ray is refused, `Route.upstream_stated`). No "
    "rule reads the eps-free weights' exact identities: their invariance under a scale of the scores, the constant "
    "weight of one selected member, the centred change (`selected-mean centering`); with eps far below S these hold "
    "up to eps / S, which the exponents do not see",
    consequence=("route_normalizer",))

SELECTION_BIAS = Stated(
    "selection bias",
    "a route selecting on s + b (b a balancing bias without gradient, a buffer loaded from each target) reads its flip "
    "term's margin where the scores' order is formed (`rules.ranking_tensor`), at its scale: the bias's own "
    "differences are not read; a bias updated between steps (aux-free balancing) re-selects with no counterpart in "
    "the graph",
    consequence=("route_flip",))

VALUES, TOP = Input(1), Need(Attr("top"), "attrs[top]")
MEMBERS = Var("input_size")         # inputs[0] has the one dim `over` (checked in `Graph.route`)
NORMALIZE = Flag("normalize")
# S, the sum of the selected scores (claims.ROUTE_NORMALIZER); a normalised weight is s_e / S, else the score itself
NORMALIZER = claim("ROUTE_NORMALIZER", top=TOP, score=X)
WEIGHT = If(NORMALIZE, Sub(X, NORMALIZER), X)
# the weights' change: a normalised one is (score change) / S
DWEIGHT = If(NORMALIZE, present("ROUTE_WEIGHT_CHANGE", dscore=DX, normalizer=NORMALIZER), DX)
# the k selected members are trained by the same output gradient: aligned
GAIN = activation_gain(TOP)
DVALUES, MEMBER_VALUES = Change(1), Flag("member_values")
# MUL_DELTA's terms, each read on its own arguments: da b, a db, da db
DA_B = present("MUL_DELTA", da=DWEIGHT, b=VALUES)
A_DB = present("MUL_DELTA", a=WEIGHT, db=DVALUES)
DA_DB = present("MUL_DELTA", da=DWEIGHT, db=DVALUES)
# a member-private route at the init reading: the weights' part along the output gradient (aligned, D^-1/2 of a
# member's term) and the rest (sqrt(k)), claims.ROUTE_WEIGHTS_SPLIT
WEIGHTS = If(And(MEMBER_VALUES, Not(TRAINING)),
             present("ROUTE_WEIGHTS_SPLIT", term=DA_B, top=TOP, size=Var("output_size")), Sum(DA_B, GAIN))
# a member-private use's own changes (its local channel, `linear.SPLIT_DELTA`) are uncorrelated across the members
OWN = And(MEMBER_VALUES, And(str_eq(Str("channel"), "local"), present_(DVALUES)))
MEMBERS_CHANGE = If(OWN, claim("ROUTE_FORWARD", scale=ONE_, weight=WEIGHT, top=TOP, value=DVALUES), Sum(A_DB, GAIN))
# the routed sum at init: the selected members' outputs uncorrelated (claims.ROUTE_FORWARD), or aligned where the
# average is coherent (the Cauchy-Schwarz bound over the top k, `rules.average_coherence`)
FORWARD = If(COHERENT_AVERAGE, claim("WEIGHTED_SUM_COHERENT", size=TOP, weight=WEIGHT, x=VALUES, factor=K),
             claim("ROUTE_FORWARD", scale=K, weight=WEIGHT, top=TOP, value=VALUES))
# a re-selection (claims.ROUTE_FLIP): the routed sum over the members that swap (the forward's when all do) times the
# root of the fraction that do, min(1, (step / margin)^beta) at the ranking tensor (operand 2: `rules.operands`; beta
# the margin law's, `Assumptions.route_margin_exponent`); none where the step's selections are held
# (`Assumptions.held_selection`) or every member is selected at every size
RANKING, STEP = Input(2), Change(2)
SWAPPED = Saturate(Times(Sub(STEP, RANKING), Str("route_margin_exponent")), ONE_)
FLIP = If(And(present_(STEP), Not(Or(Flag("held_selection"), Flag("selects_all")))),
          claim("ROUTE_FLIP", jump=FORWARD, excess=SWAPPED), NOTHING)
PRODUCT = Sum(DA_DB, GAIN)     # the changes' product, aligned: an upper bound (`ALIGNED_ROUTED_PRODUCT`)
HELD = Sum(Cat(WEIGHTS, MEMBERS_CHANGE, PRODUCT), K)      # the change at the selection held
DELTA = Cat(HELD, FLIP)
# c <g, v_e - u> / S summed over the value coordinates: aligned in training, else independent terms
SUMMED = SumGains(Var("output_size"), Str("gradient_coherence"))
PER_MEMBER = Sum(K, G, VALUES, SUMMED)
D_SCORES = Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), claim(
    "SPARSE_RMS", x=If(NORMALIZE, claim("ROUTE_WEIGHT_CHANGE", dscore=PER_MEMBER, normalizer=NORMALIZER), PER_MEMBER),
    active=TOP, total=MEMBERS), Var("output_size"))
D_VALUES = claim("ROUTE_BACKWARD_VALUES", scale=K, weight=WEIGHT, g=G, top=TOP, over=MEMBERS)


def _flips(op, assumptions) -> bool:
    """Whether ``op``'s rules read a flip term (`FLIP`): it re-selects, and the selection is not held."""
    return not op.attrs["selects_all"] and (assumptions is None or not assumptions.held_selection)


class Route(Primitive):
    kind = "route"
    sums_operands = False
    unit_constant = False
    gradient_order = first_order
    carries_copies = True                   # one selection per position for every slice of the values' axes
    output_factor = True
    assumes = (UNCORRELATED_MEMBERS, BALANCED_EXPOSURE, PRODUCT_CHANGE_MOMENTS)

    def keeps_entries(self, op):
        return False

    def axis_links(self, op):
        # scores (over,), values (over, *d), output (*d)
        return [[("in", 0, 0), ("in", 1, 0)]] + [[("out", k), ("in", 1, k + 1)] for k in range(len(op.output.dims))]

    rule_set = rulelang.RuleSet(
        "route",
        forward=FORWARD,
        delta=DELTA,
        backward=(D_SCORES, D_VALUES),
        ranks=0)
    claims = rule_set.claims()

    builders = ("route",)

    sums = Sums.DECLARED

    def index_map(self, op):
        # selects members per position (the balancing bias is fixed within a step); capacity-based token dropping
        # would not
        return position_wise(op)

    def sum_rule(self, op, d):
        """sum_e w_e v_e over the k selected members (`product_sum`, uncorrelated at init: `UNCORRELATED_MEMBERS`) and
        a normalised weight's denominator, the selected scores' sum S = k s (claims.ROUTE_NORMALIZER, `SPREAD_ROUTING`:
        aligned); backward, a score's <g, v_e> over the value coordinates and, normalised, sum_j s_j dw_j over the
        selected members (`backward_sum`). The values' gradient c w_e g is no sum."""
        top, scores, values = semantics.quantity(TOP, op), op.inputs[0].name, op.inputs[1].name
        term = derived_factor(op, d) + semantics.quantity(WEIGHT, op, [d.trained(scores)]) + d.trained(values)
        sums = (product_sum("forward", term, op, d, (UNCORRELATED_MEMBERS,)),)
        if op.attrs["normalize"]:
            normaliser = semantics.quantity(NORMALIZER, op, [d.forward[scores]])
            sums += (forward_accumulation(op, "normaliser", normaliser - d.forward[scores], spreads(op)),)
        if gradient_formed(op, d, 0):
            sums += (backward_sum("score gradient", op.output.size, d),)
            if op.attrs["normalize"]:
                sums += (backward_sum("normaliser gradient", top, d),)
        return sums

    def decided(self, op, assumptions=None):
        spread = (Decided(SPREAD_ROUTING.name, Decision.DERIVED, f"{op.output.name}: fixed members, positive scores "
                          "selected without a bias"),) if spread_decided(op) else ()
        if unsplit := _unsplit(op, assumptions):       # refused (`_unsplit_router`): a failure, counted unchecked
            spread += (Decided(UNSPLIT_ROUTER_UPDATE.name, Decision.FAILED, _unsplit_reason(op, unsplit)),)
        if rescaled := _rescaled_members(op, assumptions):       # refused (`_rescaled_refused`)
            spread += (Decided(RESCALED_ROUTED_UPDATE.name, Decision.FAILED, _rescaled_reason(op, rescaled)),)
        if not _flips(op, assumptions):
            return spread
        # the flip term's lower sides: route_flip is unattained (`Claim.unattained`), so no rule reads them
        unread = f"{op.output.name}: route_flip reads only its upper side (`Claim.unattained`)"
        return spread + tuple(Decided(s.name, Decision.DERIVED, unread) for s in (ROUTE_CROSSING, EXPERT_CONTRAST))

    def upstream_stated(self, op, d, optimizer):
        """`TWO_SCALE_SELECTION`, with `BOUNDARY_AVOIDANCE` beside it, where the graph keeps never-selected rows at init
        (`row_keeping_use`), the optimizer steps them by no gradient-coupled L2, and their init reading of the shared
        input, at its trained scale, vanishes against the ranking's trained scale on some ray (another reader may move
        that input). Without a selection bias (which decides coarse ties once unequal) boundary avoidance's
        replacement there is recorded failed: p34 Theorem 8 is not formalised."""
        shrinking = self.eps_refused(op, d)
        reader = row_keeping_use(op, d.graph) if rules.reselects(op) else None
        r = None if reader is None else d.params.get(reader.param.name)
        if r is None or optimizer.gradient_coupled_l2_for(r.param, r.geometry):
            return shrinking
        t, x = reader.output.name, reader.inputs[0].name
        if ONE.le(d.forward[t] - d.trained(t) + d.trained(x) - d.forward[x]):
            return shrinking
        replaced = () if op.attrs["selection_bias"] else (Decided(
            BOUNDARY_AVOIDANCE.name, Decision.FAILED, f"{op.output.name}: two-scale selection would order its "
            "vanishing margin's ties (p34 Theorem 8, not formalised)"),)
        return shrinking + (BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION) + replaced

    @staticmethod
    def eps_refused(op, d) -> tuple[NotDerived, ...]:
        """With eps > 0, the refusal where the selected scores' sum S (claims.ROUTE_NORMALIZER) vanishes on some ray,
        at init or trained: there w = s / (S + eps) leaves s / S for s / eps, which no rule reads, so the route's
        output scale the solve read is not derived. It names every parameter upstream of the route or of an op its
        output reaches (those ops' own included): a superset of those whose rows read that scale, since one joining a
        branch the route does not dominate may not. (Stable scores are O(1), so one selected
        member's S is Theta(1) wherever it does not vanish: its weight's change eps ds / (s + eps)^2 has the rules'
        exponent ds / S.)"""
        scores = op.inputs[0].name
        if not op.attrs["eps"] or all(ONE.le(semantics.quantity(NORMALIZER, op, [scale]))
                                      for scale in (d.forward[scores], d.trained(scores))):
            return ()
        from ..solve import upstream_params
        reached, readers = {op.output}, []
        for later in d.graph.ops:
            if reached.intersection(later.inputs):
                reached.add(later.output)
                readers.append(later)
        read = upstream_params([*op.inputs, *(t for r in readers for t in r.inputs)])
        names = tuple(sorted((read | {r.param.name for r in readers if r.param is not None}) & d.params.keys()))
        return (NotDerived(f"coefficients not derived: route {op.output.name}: the selected scores' sum under its "
                           f"normaliser's eps = {op.attrs['eps']} vanishes on some ray: the weights leave s / S for "
                           "s / eps, which no rule reads", names),)

    def own_stated(self, op, assumptions=None):
        # the weights' change splits on member-private values at the init reading (`WEIGHTS`)
        split = _weights_split(op, assumptions)
        flips = _flips(op, assumptions)         # the flip term (`FLIP`): its upper side rests on these, `decided`
        return (spreads(op) + self.assumes
                + ((UNCORRELATED_OWN_CHANGES,) if op.attrs["member_values"] else ())
                + ((ALIGNED_ROUTED_PRODUCT,) if _product_read(op) else ())
                + ((ROUTE_MARGIN,) if flips else ())
                + ((SELECTION_BIAS,) if flips and op.attrs["selection_bias"] else ())
                + ((BOUNDARY_AVOIDANCE, RESONANT_BASE_CONSTANTS) if rules.reselects(op) else ())  # free steps re-select
                + ((ROUTER_MAXIMALITY,) if _trained_router(op) else ())
                + ((ROUTER_OWN_DESCENT,) if split else ())
                + ((SELECTED_MEAN_CENTERING,) if op.attrs["normalize"] and not op.attrs["eps"] else ())
                + ((NORMALIZER_EPS,) if op.attrs["eps"] else ())
                + (() if assumptions is None else _update_stated(op, assumptions, split)))

    def base_counts(self, op, graph):
        over, values = op.inputs[0].dims[0], op.output.dims
        sizes = [d.base_size for d in values]
        top = top_base(op)
        return (BaseCount("top", f"members selected of {over.name}", op.attrs["top"],
                          int(top) if top.denominator == 1 else None),
                BaseCount("size", f"value coordinates {' x '.join(d.name for d in values)}", op.output.size,
                          None if None in sizes else math.prod(sizes)))

    def multiplicative_inputs(self, op):
        return ((1, 0),)

    def linear_inputs(self, op):
        return (1,)  # the scores pick the members (top-k) and weight them: linear in the values only

    @staticmethod
    def route(graph: Graph, scores: Tensor, values: Tensor, over: Dim, top: Dim | Mono, name: str,
              normalize: bool = True, scale: Mono | None = ONE, base_scale: float = 1.0,
              free_axes: tuple[str, ...] | None = None, top_base_size: int | None = None,
              selection_bias: bool = False, eps: float = 0.0, buffer: str | None = None) -> Tensor:
        """Top-k routing: c sum over the ``top`` members of ``over`` with the largest scores of w_e values_e.

        ``top``: the number k of selected members, a `Dim` (its size at the shape is the executed k) or a
        `Mono` (how k grows, with ``top_base_size`` the integer reference k). ``over`` and a ``top``
        Dim need an exact ``base_size``: the exposure is k/N, constant ``top_base/over_base``. ``normalize``: weights
        s_e / sum of the selected scores (else s_e). ``scale``: how the route scale c grows (fixed; None: derived by
        the engine, varying only along ``free_axes``); ``base_scale``: its base value (e.g. 1.5 or 2.5).
        ``selection_bias``: the members are selected on scores + b (b a non-gradient bias; its own differences are not
        read: `SELECTION_BIAS`), b the module buffer ``buffer`` the executor loads, one value per member (None: the
        graph derives but does not execute). ``eps``: a constant added to the normalised weights' denominator
        (`NORMALIZER_EPS`)."""
        if eps and not normalize:
            raise ValueError(f"route {name}: eps is added to the normaliser of normalised weights only")
        if eps < 0:
            raise ValueError(f"route {name}: a negative eps can zero the normaliser of nonnegative scores")
        if buffer is not None and not selection_bias:
            raise ValueError(f"route {name}: a bias buffer is a selection bias")
        if scores.dims != (over,):
            raise ValueError(f"route {name}: scores must have dims ({over},), not {scores.dims}")
        if len(values.dims) < 2 or values.dims[0] != over:
            raise ValueError(f"route {name}: values must have dims ({over}, *d), not {values.dims}")
        top_dim = top if isinstance(top, Dim) else None
        k = top.size if isinstance(top, Dim) else top
        if not k.le(over.size):
            raise ValueError(f"route {name}: k = {k} may outgrow the group {over} = {over.size}")
        if top_dim is None:
            if isinstance(top_base_size, bool) or not isinstance(top_base_size, int) or top_base_size <= 0:
                raise ValueError(f"route {name}: top_base_size must be a positive integer when top is a Mono, "
                                 f"got {top_base_size!r}")
            support_base = top_base_size
        else:
            if top_base_size is not None:
                raise ValueError(f"route {name}: top_base_size is derived from the top Dim")
            support_base = top_dim.base_size
        missing = [dim.name for dim in (over, top_dim) if dim is not None and dim.base_size is None]
        if over.base_size is None or support_base is None:
            if over.base_size is None and over.name not in missing:
                missing.append(over.name)
            raise ValueError(f"route {name}: exact reference size is required for dimensions {', '.join(missing)}")
        out = graph._op(Route.kind, (scores, values), values.dims[1:], name, top=k, top_dim=top_dim,
                        normalize=normalize, factor=scale, base_scale=base_scale, free_axes=free_axes,
                        selection_bias=selection_bias, eps=eps, **({} if buffer is None else {"buffer": buffer}),
                        **_exposure(name, k, over, support_base))
        refresh_routed_support(graph)
        return out

    def issues(self, op, assumptions):
        reference = (f"route {op.output.name}: k = 1 at the reference renormalises the weight to 1, so the router "
                     "gets no gradient there (nor along any axis k does not grow with) and its base constants cannot "
                     "be tuned at the reference; declare a reference k >= 2",)
        exact = op.attrs["normalize"] and not op.attrs["eps"]
        return ((reference if exact and op.attrs["top"] != ONE and top_base(op) == 1 else ())
                + _unsplit_router(op, assumptions) + _rescaled_refused(op, assumptions))

    def local_along(self, op, dim, index):
        return dim != op.inputs[0].dims[0]          # sums over its group's members

    def capture_law(self, op, laws, scales):
        if scales.assumptions.capture_joint_law is JointLaw.UNKNOWN:
            return Law.UNKNOWN
        return averaged(laws[1])

    def capture_inputs(self, op, laws, scales):
        return (1,)

    def capture_stated(self, op, laws, scales):
        return (JOINT_CAPTURE_INDEPENDENCE,) if self.capture_law(op, laws, scales) is not Law.UNKNOWN else ()

    def rescaling(self, op):
        return rescaled(op, {1: 1})        # linear in the values; the scores pinned (a balancing bias may select)

    def invariance(self, op, out, copies):
        # a small change keeps the selection: a per-position factor on the scores leaves normalised weights
        # s_e / sum s unchanged and scales unnormalised ones (so the output), one on the values scales the output.
        # Normalised weights over one selected member are 1: the scores' gradient is identically zero (LOCAL: a finite
        # change re-selects). s_e / (eps + sum s) is neither invariant nor scaled
        if op.attrs["normalize"] and selection_constant(op):
            return [ALL | {LOCAL}, passes(out, {SCALE})]
        if op.attrs["eps"]:
            return [frozenset(), passes(out, {SCALE})]
        return [passes(out, {SCALE}) | ({SCALE} if op.attrs["normalize"] else set()), passes(out, {SCALE})]

    def carried(self, op):
        return op.inputs[1:]                # a weighted sum of the members' output coordinates

    def dependence(self, op):
        # claims.ROUTE_FORWARD: the selection and weights fixed given the members (and the input they share, as
        # attend's), averaged over the top k
        return Dependence(((0, 1),), averaged=op.attrs["top"], given_input=True)

    def forward_sums(self, op):
        # sum_e w_e v_e and a normalised weight's denominator add the k selected members of ``over``
        top = semantics.quantity(TOP, op)
        return (ForwardSum("forward", top, False),) + ((ForwardSum("normaliser", top, False),)
                                                       if op.attrs["normalize"] else ())

    # ----- structural zeros: c sum w v; s / S is never zero, s and s / (S + eps) are where the scores are ----------
    # normalised weights at a zero divisor (S, or S + eps) are 0 / 0, NaN when executed: no zero is claimed there
    def divisor_nonzero(self, op, z, step=None):
        """S (+ eps) of the selected scores (normalised): per position, eps = 0: known scores all of one sign (a known
        row's values win), else scores certified positive (`entry_floor`); eps > 0 (held by the executed dtype): known
        scores all nonnegative, else scores zero or certified nonnegative."""
        import torch
        if not op.attrs["normalize"]:
            return True
        floor = entry_floor(op.inputs[0])
        certified = (z[0] or floor in (POSITIVE, NONNEGATIVE)) if op.attrs["eps"] else not z[0] and floor == POSITIVE
        if step is None:
            return certified
        if op.attrs["eps"] and not torch.tensor(op.attrs["eps"], dtype=step.ctx.dtype) > 0:     # eps underflows
            return torch.zeros(step.constants[0].shape[:-1], dtype=torch.bool, device=step.constants[0].device)
        s = step.constants[0]                   # every member's scores: a sufficient test for the selected ones
        known = (s >= 0).all(-1) if op.attrs["eps"] else (s > 0).all(-1) | (s < 0).all(-1)
        return torch.where(s.isnan().any(-1), certified, known)

    def forward_zero(self, op, z, pz):
        return self.divisor_nonzero(op, z) and (z[1] or (zero_weights(op) and z[0]))

    def backward_zero(self, op, z, pz):
        nonzero = self.divisor_nonzero(op, z)
        return [nonzero and z[1], nonzero and zero_weights(op) and z[0]], None

    def changes(self, op, d, z0, z1, dp, pz0):
        if not (self.divisor_nonzero(op, z0) and self.divisor_nonzero(op, z1)):
            return True
        return (d[0] and not z1[1]) or d[1]                     # dw v1 + w0 dv

    def init_parity(self, op, xs, sweep):
        # the selection and the weights are a generic (non-odd) function of the scores
        return provenance.par_mul(provenance.par_generic(xs[0]), xs[1])

    def lipschitz(self, op, xs, weight, ctx):
        members = extent(ctx, op.inputs[1].dims[:1])
        if executed_k(op, ctx) < members.value:
            return no_rule(op, "no finite bound: the top-k selection jumps where the biased scores tie")
        if op.attrs["normalize"]:
            return no_rule(op, "no finite bound: s / sum(s) is unbounded where the scores sum to 0")
        # every member selected: out = c sum_e s_e v_e, and ||sum_e s_e v_e|| <= ||s|| ||v||_F (Cauchy-Schwarz over the
        # N members): RMS at most |c| N RMS(s) RMS(v); bilinear, so each factor's change times the other's bound
        c = abs(op.attrs["base_scale"]) * factor(ctx, op) * members          # |`executed_scale`| N
        s, v = (x.size_in("rms") for x in xs)
        return OpBound(("rms", "rms"), (c * v, c * s), c * s * v)

    def constants(self, op, step):
        import torch
        from .dependence import zero_unless
        scores, values = step.nonzero(0), step.nonzero(1)
        lead = scores.dim() - 1
        rest = [1] * (values.dim() - lead - 1)
        reached = (scores.reshape(*scores.shape, *rest) & values).any(lead)
        nonzero = torch.as_tensor(self.divisor_nonzero(op, [False, False], step)).expand(scores.shape[:lead])
        reached = reached | ~nonzero.reshape(*scores.shape[:lead], *rest)       # s / sum(s) at a zero sum: 0 / 0
        return zero_unless(reached, step.out_shape)

    # ----- execution -----------------------------------------------------------------------------------------------
    def run(self, op, xs, w, ctx):
        from .. import torch_ops
        return torch_ops.route(xs[0], xs[1], executed_k(op, ctx), op.attrs["normalize"], executed_scale(op, ctx),
                               bias=executed_bias(op, ctx.buffer), eps=op.attrs["eps"])

    def predict(self, op, xs, ctx):
        (s, _), (v, rho) = xs
        k = executed_k(op, ctx)
        # spread weights: normalised ~1/k each (uniform: the stated assumption; s / (k s + eps) over an eps),
        # unnormalised ~ the scores' RMS
        eps = op.attrs["eps"]
        weights = math.sqrt(k) * (s / (k * s + eps) if eps else 1 / k) if op.attrs["normalize"] else math.sqrt(k) * s
        return executed_scale(op, ctx) * weights * v, rho

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op, xs, y, sc):
        """On `routed_law` (`ROUTED_FIRST_STEP`): the routed sum c sum_S w_e v_e (claims.ROUTE_FORWARD, the members'
        outputs uncorrelated: `UNCORRELATED_MEMBERS`), the values' gradient 1[e in S] c w_e g (claims.
        ROUTE_BACKWARD_VALUES: g times a per-(member, position) factor whose mean square carries the exposure k / N,
        `step_constants.Routed`), and the scores' gradient c <g, v_e - u> / S on the selected members (claims.
        ROUTE_WEIGHT_CHANGE; c v_e unnormalised), a sum over the D value coordinates: sqrt(D) RMS(g) RMS(v) times the
        law's derivative of the routed sum, carried to the ranking tensor through the maps' derivatives
        (`Routed.chain`)."""
        from ..step_constants import Routed, StepRule, mapped_uses, product_stat
        values, over = xs[1], op.inputs[0].dims[0]
        if not member_private(op.inputs[1], over):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its values are not each member's own "
                                   "(`member_private`): their correlation across the members is not derived")
        law = routed_law(op, sc)
        for assumption in (ROUTED_FIRST_STEP, GAUSSIAN_EXPERTS, UNCORRELATED_MEMBERS):
            sc.state(assumption)
        ranking = sc.uses_of(sc.forward[law.ranking])
        if ranking.seq != sc.uses_of(values).seq:
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its ranking tensor {law.ranking} and "
                                   "its values have different position extents")

        mapped = {name: mapped_uses(ranking, f.correlation) for name, f in law.factors.items()}
        weights, v_uses = law.factors[VALUES_FACTOR], sc.uses_of(values)
        d = sc.ctx.numel(op.output.dims)

        def path(g, t, chain: dict):
            """The gradient of the scores' path tensor ``t``: sqrt(D) RMS(g) RMS(v) times the law's factor, routed
            where that is zero off the selection."""
            if t.name not in law.factors:   # normalised weights over one member: identically 1
                return replace(g, rms=0.0, abs_mean=0.0, kurt=0.0, uses=None, loss_kernel=None, member=None)
            f = law.factors[t.name]
            x = replace(values, rms=values.rms * math.sqrt(f.ms), abs_mean=values.rms * f.abs,
                        uses=v_uses * mapped[t.name])
            return replace(product_stat(sc, t, g, x, count=d), abs_mean=math.sqrt(d) * g.rms * values.rms * f.abs,
                           kurt=f.kurt, member=Routed(over, None, chain, law.exposure) if f.selected else
                           Routed(None, None, chain))

        def backward(g):
            r = factor_stat(weights, mapped[VALUES_FACTOR], g.positions)
            dv = replace(product_stat(sc, op.inputs[1], g, r),
                         member=Routed(over, (r.kurt, r.abs / r.rms), selected=law.exposure))
            chain: dict = {}
            chain.update({cop.output.name: path(g, cop.inputs[0], chain) for cop in law.chain})
            return path(g, op.inputs[0], chain), dv
        out = law.out
        return StepRule(backward, abs_mean=values.rms * out.abs, kurt=out.kurt, rms=values.rms * math.sqrt(out.ms),
                        uses=v_uses * mapped[VALUES_FACTOR])

    # ----- the infinite-width limit ----------------------------------------------------------------------------------
    def limit(self, op, model, xs, layer, name):
        """The executed routing as a composition of series operations: the selection (the k largest scores per position,
        ranked in the limit's lexicographic order, `tp.select`: scores that tie to leading order, e.g. all of a
        router's at init, are separated by their r^-1/2 fluctuation, which the series carries) is a fixed 0 / 1 array
        within the pass and has no gradient; the selected scores (linear), their weights (s / sum: homogeneous of
        degree 0 without an eps, or the scores themselves), the weighted sum over the members (bilinear, a fixed dim),
        times the route scale."""
        from ..tp.select import TIED, refuse_untracked, topk_mask
        from ..tp.series import Scalar
        scores, values = xs
        tape = model.tape
        if op.attrs["top_dim"] is None and op.attrs["top"].get("width") != 0:
            raise LimitRefusal(f"route {op.output.name}: a width-varying Mono top count needs a "
                               "growing-member limit rule")
        if op.attrs["selection_bias"] and executed_bias(op, model.context(op).buffer).any():
            raise LimitRefusal(f"route {op.output.name}: a nonzero selection bias needs a limit rule for the biased "
                               "ranking")
        refuse_untracked(scores, model.refuse, op.output.name)
        keep, ties = topk_mask(scores.value, executed_k(op, model.ctx), -1, scores.shape)
        if ties:
            model.refuse(f"{op.output.name}: {TIED} at {ties} positions")
        selected = model.fixed_map(scores, lambda a: a * keep, scores.axes, data=(scores,))
        if op.attrs["normalize"]:
            eps = op.attrs["eps"]
            weights = tape.smooth(lambda a: a / (a.sum(-1, keepdim=True) + eps), [selected], [0], scores.axes)
        else:
            weights = selected
        out = tape.bilinear(members_sum, weights, values, model.act_axes(op.output))
        f = model.factor(op)
        return tape.scale(out, Scalar(op.attrs["base_scale"] * f.coef, f.exp), name)

    # ----- frontend ------------------------------------------------------------------------------------------------
    def traced(self):
        return (route,)

    def trace(self, builder, node, args):
        from ..errors import FrontendError
        import torch.fx as fx
        from ..frontend import Value, module_buffer
        from ..fx_ops import identity_root, node_argument, op_key
        configurations = builder.literal(node, 6, "configuration")
        if any(configuration is not None for configuration in configurations):
            names = sorted({type(configuration).__name__ for configuration in configurations
                            if configuration is not None})
            raise FrontendError(
                f"{node.name}: route configuration {', '.join(names)} cannot be lowered exactly; "
                "configured routing selection and state transitions are not represented in the engine graph")
        scores, values = args[0], args[1]
        if len(scores.axes) < 1 or scores.axes[-1].role != "feat":
            raise FrontendError(f"{node.name}: route's scores must end with the group axis")
        over = scores.axes[-1].dim
        if len(values.axes) < 2 or values.axes[-2].dim != over:
            raise FrontendError(f"{node.name}: route's values must have shape (..., N, d) with N the scores' last axis")
        ks = builder.literal(node, 2, "k")
        top = builder.dim(*(int(k) for k in ks))         # a dim: the executed count k, and how it grows
        normalize = builder.literal(node, 3, "normalize", True)
        if len(set(normalize)) != 1:
            raise FrontendError(f"{node.name}: normalize differs between builds")
        scales = builder.literal(node, 4, "scale", 1.0)
        epses = builder.literal(node, 9, "eps", 0.0)
        if len(set(epses)) != 1:
            raise FrontendError(f"{node.name}: the normaliser's eps differs between builds")
        bias = node_argument(node, "bias", 5)
        root = identity_root(bias)
        while isinstance(root, fx.Node) and op_key(root) in ("reshape", "view"):        # one value per member
            root = identity_root(root.args[0])
        record = builder.records[0]
        if bias is not None and not (module_buffer(builder.models[0], root)
                                     and record[root.name].numel() == record[node.args[0].name].shape[-1]):
            raise FrontendError(f"{node.name}: route's selection bias must be a module buffer of one value per member "
                                "(read through casts and reshapes), which the graph loads from each target")
        y = builder.g.route(scores.tensor, values.tensor, over, top, node.name, normalize=bool(normalize[0]),
                            scale=builder.factor(*(float(c) for c in scales)), base_scale=float(scales[0]),
                            selection_bias=bias is not None, eps=float(epses[0]),
                            buffer=None if bias is None else root.target)
        return Value(y, values.axes[:-2] + values.axes[-1:])

    # ----- validation ----------------------------------------------------------------------------------------------
    def conformance_case(self):
        from ..validate import SMALL_SIZES, ConformanceCase, powered_seeds
        kwargs = (("ratios", (1, 2, 4)), ("base", MOE_BASE), ("batch", 2), ("seq", 16), ("seeds", powered_seeds(56)),
                  ("gradient_scale", "init"))
        # 56 seeds: sized for the experts' damped rows under Muon, which at P k / N = 16 the tail bound leaves
        # undetermined (`SelectionTail`; tests/test_routing.py measures them at 512 positions per step)

        def graph():
            return moe_block("sqrt_softplus", shared_act="softplus")
        return ConformanceCase(graph=graph, allowance=SMALL_SIZES, axes=("width", "experts"),
                               optimizers=("adam", "muon"), kwargs=kwargs,
                               deviations=functools.cache(lambda: moe_deviations(graph(), dict(kwargs))))



VALUES_FACTOR = "weights"                   # `RoutedLaw.factors`' key of the values' factor r = c w_e 1[e in S]


@dataclass(frozen=True)
class Factor:
    """A per-(member, position) factor's E f^2, E|f| and kurtosis over members and positions per unit expert variance,
    its correlation between two positions as a function of their ranking tensors' correlation, and whether it is zero
    off the selection (False: a softmax over the members spreads it)."""
    ms: float
    abs: float
    kurt: float
    correlation: Callable | None            # vectorised: correlation -> correlation
    selected: bool = True


@dataclass(frozen=True)
class RoutedLaw:
    """A route's first step at init (`ROUTED_FIRST_STEP`): ``exposure`` k / N; ``out`` the routed sum's moments per
    unit RMS of the values (its correlation unused); ``factors``: the values' factor (`VALUES_FACTOR`) and, by tensor
    name, the derivative of the routed sum (per unit value and output gradient) at the scores and every tensor of the
    path back to ``ranking`` (`rules.ranking_tensor`; none for normalised weights over one member, identically 1),
    whose ops ``chain`` lists from the scores back."""
    exposure: float
    out: Factor
    factors: dict
    chain: tuple
    ranking: str


def factor_stat(f: Factor, uses, positions):
    """``f`` as a `step_constants.Stat` with the uses ``uses``."""
    from ..step_constants import Stat
    return Stat(math.sqrt(f.ms), abs_mean=f.abs, kurt=f.kurt, uses=uses, positions=positions)


DIFFERENCE_STEP = 1e-5      # `_entrywise`'s central-difference step (error O(1e-10) relative, as `constants`)


def _entrywise(ops: list, ctx, n: int, names: list[str]):
    """The composition of the entrywise ``ops`` (from the ranking tensor up) on ranking entries z, executed: z ->
    (its value, {tensor name: its derivative with respect to that tensor}) for the tensors ``names`` along it, each
    op's slope its executed map's central difference."""
    import torch

    from . import of

    def executed(c, y):
        return of(c).run(c, [y], None, ctx)

    @functools.lru_cache(maxsize=8)
    def run(key):
        z = np.frombuffer(key)
        pad = -len(z) % n
        values = [torch.tensor(np.concatenate([z, np.zeros(pad)]), dtype=torch.float64).reshape(-1, 1, n)]
        slopes = []
        for c in ops:
            y = values[-1]
            values.append(executed(c, y))
            slopes.append((executed(c, y + DIFFERENCE_STEP) - executed(c, y - DIFFERENCE_STEP)) / (2 * DIFFERENCE_STEP))
        trim = slice(0, len(z))
        derivatives, along = {}, torch.ones_like(values[-1])
        for i in reversed(range(len(values))):
            derivatives[names[i]] = along.reshape(-1).numpy()[trim]
            along = along * slopes[i - 1] if i else along
        return values[-1].reshape(-1).numpy()[trim], derivatives
    return lambda z: run(np.ascontiguousarray(z, dtype=np.float64).tobytes())


def _shape(op: Op, chain: list, ctx) -> tuple[list, Op | None]:
    """The scores' path split into its entrywise maps (from the ranking tensor up) and a final softmax over the members
    (None: none), else refused."""
    import torch

    from . import of
    over = op.inputs[0].dims[0]
    up = list(reversed(chain))
    last = up[-1] if up and of(up[-1]).normalises is not None else None
    entrywise = up[:-1] if last is not None else up
    if not all(of(c).elementwise for c in entrywise):
        raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its scores are not entrywise "
                               "order-preserving maps of the ranking tensor followed by at most one softmax over the "
                               "members (`routed_moments`)")
    if last is not None:
        size = ctx.size(over)
        probe = torch.linspace(-3.0, 3.0, 3 * size, dtype=torch.float64).reshape(3, 1, size)
        if not torch.allclose(of(last).run(last, [probe], None, ctx), torch.softmax(probe, -1), rtol=0, atol=1e-12):
            raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its normalisation {last.output.name} "
                                   "is not one softmax over the members")
    return entrywise, last


def _scaled(f: Factor, scale: float) -> Factor:
    return replace(f, ms=scale * scale * f.ms, abs=abs(scale) * f.abs)


# `_exact`'s laws by route and maps, shared by the step contexts of a process; bounded (each law's maps hold a context)
_EXACT: OrderedDict = OrderedDict()
EXACT_CACHE = 16


def _exact(n: int, k: int, rms: float, normalize: bool, entrywise: list, softmax: Op | None, ctx, name: str) -> tuple:
    """(values' factor, routed sum, the path factors from the ranking tensor up) per unit route scale."""
    from .. import routed_moments as rm
    names = [str(i) for i in range(len(entrywise) + 1)]
    g = _entrywise(entrywise, ctx, n, names)
    values, slopes = g(np.linspace(-8, 8, 33) * rms)          # the executed maps, as the cache's key
    key = (n, k, rms, normalize, softmax is not None, repr([(c.kind, c.attrs) for c in entrywise]), values.tobytes(),
           b"".join(slopes[x].tobytes() for x in names))
    if key in _EXACT:
        _EXACT.move_to_end(key)
        return _EXACT[key]
    if not np.all(slopes[names[0]] >= 0):
        raise FirstStepRefused(f"first-step coefficients of {name}: its scores' map is not increasing")
    if softmax is None:
        divisor = rm.SELECTED if normalize else None
        u = lambda z: g(z)[0]
        paths = [rm.Path(lambda z, x=x: g(z)[1][x], divisor) for x in names]
    else:
        divisor = rm.SELECTED if normalize else rm.ALL
        u = lambda z: np.exp(g(z)[0])
        paths = [rm.Path(lambda z, x=x: u(z) * g(z)[1][x], divisor) for x in names]
        paths.append(rm.Path(np.ones_like, rm.SELECTED, psi=1) if normalize else rm.Path(np.ones_like, None))
    route = rm.Route(n, k, rms, u, divisor)

    def factor(stats, spec):
        cache = {}

        def correlation(z):
            z = np.asarray(z, dtype=float)
            out = np.empty_like(z)
            for value in np.unique(z):
                if value not in cache:
                    cache[value] = rm.correlation(route, spec, float(value), stats.ms)
                out[z == value] = cache[value]
            return out
        return Factor(stats.ms, stats.abs, stats.kurt, correlation, spec is None or spec.divisor != rm.ALL)
    out = rm.output(route)
    _EXACT[key] = (factor(rm.values(route), None), Factor(out.ms, out.abs, out.kurt, None),
                   *(None if spec.divisor == rm.SELECTED and k == 1 else factor(rm.path(route, spec), spec)
                     for spec in paths))
    if len(_EXACT) > EXACT_CACHE:
        _EXACT.popitem(last=False)
    return _EXACT[key]


def routed_law(op: Op, sc) -> RoutedLaw:
    """`ROUTED_FIRST_STEP`: the ranking tensor's entries i.i.d. N(0, its RMS^2) per member through the executed maps to
    the scores, and the exact moments (`routed_moments`) of the routed sum, the values' factor dout / dY_e =
    c w_e 1[e in S] and the derivatives at the scores' path per unit expert output Y (`GAUSSIAN_EXPERTS`); each
    factor's correlation between two positions exact at each ranking correlation read (Y shared: the derivatives are
    linear in Y, so a correlation rho_Y of the members' projections scales it by rho_Y, which the caller's Hadamard
    product with the signals' and values' correlations supplies). A selection bias equal across the members selects
    as the scores do (the executed buffer, checked); a normaliser eps is not integrated."""
    from . import of
    from ..init_law import InitLaw
    over, ctx = op.inputs[0].dims[0], sc.ctx
    chain, t = [], op.inputs[0]
    while t.producer is not None and of(t.producer).order_preserving(t.producer, over):
        chain.append(t.producer)
        t = t.producer.inputs[0]
    bias = executed_bias(op, sc.buffer)
    refused = f"first-step coefficients of {op.output.name}:"
    if (t.producer is None or not private_rows(t.producer, over) or t.dims != (over,)
            or over in t.producer.inputs[0].dims or ctx.init_law != InitLaw.GAUSSIAN):
        raise FirstStepRefused(f"{refused} the ranking tensor {t.name} is not a random map's own rows per member on "
                               "an input without the group")
    if op.attrs["eps"]:
        raise FirstStepRefused(f"{refused} its normaliser's eps = {op.attrs['eps']} is not integrated "
                               "(`routed_moments` reads s / S)")
    if bias is not None and not bool((bias == bias[0]).all()):
        raise FirstStepRefused(f"{refused} its selection bias differs across the members (a biased ranking's law is "
                               "not derived)")
    n, k, scale = ctx.size(over), executed_k(op, ctx), executed_scale(op, ctx)
    rms = sc.forward[t.name].rms
    key = (id(op), rms, n, k, scale)            # a depth stack's layers at one ranking scale share the law
    if key in sc.routes:
        return sc.routes[key]
    entrywise, softmax = _shape(op, chain, ctx)
    names = [t.name] + [c.output.name for c in entrywise] + ([softmax.output.name] if softmax is not None else [])
    exact = _exact(n, k, rms, op.attrs["normalize"], entrywise, softmax, ctx, op.output.name)
    factors = {VALUES_FACTOR: _scaled(exact[0], scale)} | {name: _scaled(f, scale)
                                                          for name, f in zip(names, exact[2:]) if f is not None}
    law = RoutedLaw(k / n, _scaled(exact[1], scale), factors, tuple(chain), t.name)
    sc.routes[key] = law
    return law


ROUTED_ATTRS = ("support_over", "support", "exposure_scale", "exposure_constant", "support_spreads")
SELECTION_ATTRS = ROUTED_ATTRS + ("private_input",)      # all `refresh_routed_support` marks a member use with


def _exposure(name: str, k: Mono, over: Dim, top_base: int) -> dict:
    """A route's exposure attrs: k / N (growth k / ``over``, constant the reference k over ``over``'s base size) and
    ``selects_all``, k = N at every size (no selection boundary, so no flip term)."""
    if top_base > over.base_size:
        raise ValueError(f"route {name}: reference k = {top_base} exceeds {over} = {over.base_size}")
    exposure = Exposure(k - over.size, Fraction(top_base, over.base_size))
    return dict(exposure_scale=exposure.scale, exposure_constant=exposure.constant, selects_all=exposure == Exposure())


def reference_top(op: Op) -> int:
    """Route ``op``'s reference k: its top Dim's base size, else the k its exposure was built with."""
    top = op.attrs["top_dim"]
    if top is not None:
        return top.base_size
    return routed_share(op.inputs[0].dims[0].base_size, op.attrs["exposure_constant"], f"route {op.output.name}: reference k")


def rebase_routes(graph: Graph, mono_tops: dict[str, int]) -> None:
    """Re-derive every route's exposure at its dims' current base sizes, and its members' (`refresh_routed_support`);
    ``mono_tops``: the reference k of each route (by output name) whose top is a Mono (`reference_top`)."""
    for op in graph.ops:
        if op.kind == Route.kind:
            top = op.attrs["top_dim"]
            op.attrs.update(_exposure(op.output.name, op.attrs["top"], op.inputs[0].dims[0],
                                      top.base_size if top is not None else mono_tops[op.output.name]))
    refresh_routed_support(graph)
DENSE = "dense"


def refresh_routed_support(graph: Graph) -> None:
    """Mark each member parameter (a route's group among its dims) whose output gradient carries one route's selection
    (`carried_selections`) with ``support_over`` = the group, ``support`` = k, the route's exposure, what its weights'
    spread rests on (``support_spreads``: `spreads`) and ``private_input`` (`member_private`), and each route with
    ``member_values`` (`member_values`), from the whole graph (`solve.derive` re-runs it, so a consumer added after the
    route counts). A support declared on a use no route carries keeps its attrs, its spread `SPREAD_ROUTING` unless
    declared."""
    groups = {op.inputs[0].dims[0] for op in graph.ops if op.kind == Route.kind}
    with provenance.refreshing(graph, SELECTION_ATTRS + ("member_values",)):
        for op in graph.ops:
            if op.kind != Route.kind and op.attrs.get("support_over") in groups:
                for attr in SELECTION_ATTRS:
                    op.attrs.pop(attr, None)
        for over in groups:
            carried = carried_selections(graph, over)
            for op in graph.ops:
                route = carried.get(id(op.output))
                if op.param is None or over not in op.param.shape or not isinstance(route, Op):
                    continue
                if "support_over" in op.attrs:
                    raise DerivationError(f"{op.output.name} carries the selections of routes over "
                                          f"{op.attrs['support_over']} and {over}: nested routing is not derived")
                op.attrs.update(zip(ROUTED_ATTRS, (over, route.attrs["top"], route.attrs["exposure_scale"],
                                                   route.attrs["exposure_constant"],
                                                   spreads(route))))   # Mono attrs: `Graph.along` maps them
                op.attrs["private_input"] = bool(op.inputs) and member_private(op.inputs[0], over)
        for op in graph.ops:
            if op.kind == Route.kind:
                op.attrs["member_values"] = member_values(op)
            elif op.attrs.get("support_over") not in (None, *groups):
                # a support declared on the use with no route carrying it: nothing decides its spread
                op.attrs.setdefault("support_spreads", (SPREAD_ROUTING,))


def selects_every_member(op: Op) -> bool:
    """Whether a routed parameter use's route selects every member at every size (exposure exactly one): the routing
    is constant, so the use's output gradient is the unrouted one; not where no exposure is recorded."""
    return op.attrs.get("exposure_scale") == ONE and op.attrs.get("exposure_constant") == 1


def support_stated(op: Op) -> tuple[Stated, ...]:
    """What a parameter use carrying a route's selection rests on: the route's balance (its exposure and routed count),
    its members' selection at every step and spread weights."""
    if "support_over" not in op.attrs:
        return ()
    return (BALANCED_EXPOSURE, ROUTED_SELECTION, *op.attrs["support_spreads"])


def selection_crossovers(op: Op, graph: Graph) -> tuple[Crossover, ...]:
    """Where the members a parameter use's output gradient carries a route's selection for (a member's matrix, the
    router's column) go unselected at some steps (`ROUTED_SELECTION`): along each axis c = P k / N shrinks along (P
    the use's per-step count, `step_uses`), a "below" crossover of its change at c = 1, of the coverage
    P(selected) = 1 - (1 - k / N)^P (each of its P positions selects it independently, `BALANCED_EXPOSURE`), terms 1
    and c; none for an unrecorded exposure (its growth unknown: stated only) or a route selecting every member."""
    if op.param is None or "support_over" not in op.attrs or selects_every_member(op):
        return ()
    uses, base = step_uses(op, graph)
    terms = _selected(op, uses, base)
    if terms is None:
        return ()
    size, selected = terms
    counts = (BaseCount("selected", f"positions per step selecting a member of {op.attrs['support_over'].name} "
                        "(P k / N)", size, None if selected is None else float(selected)),
              BaseCount("positions", "positions per step (P)", uses, base))
    return tuple(Crossover(op.output.name, "delta", axis, ROUTED_SELECTION.name, "coverage", Fraction(0),
                           size.get(axis), counts,          # its power and constant are inert
                           None if selected is None else certified.bound([(Fraction(selected), -1 / size.get(axis))],
                                                                         False),
                           1, Fraction(1), (), False, (ROUTED_SELECTION, BALANCED_EXPOSURE), "below")
                 for axis in sorted(size.axes) if size.get(axis) < 0)


Count = tuple[Fraction | None, tuple[tuple[str, Fraction], ...]]    # a count's base value and its orders by axis
Terms = list[tuple[Fraction, Fraction]]     # a product's factors x^g (`certified`)
# the run's steps T = D / B along each axis: a constant of the selection tail (`Run`), read by no rule of route's
RUN_STEPS = claim_set.SDE_STEPS.terms[0]


@dataclasses.dataclass(frozen=True)
class Run:
    """A run whose trainer executes ``executed`` (math.floor: a partial batch dropped; math.ceil: run) of its D / B,
    ``quotient`` at the reference build (`claims.SDE_STEPS`)."""
    quotient: Fraction
    executed: Callable[[Fraction], int]

    def __post_init__(self):
        if self.executed not in (math.floor, math.ceil):
            raise ValueError(f"a run's executed steps are math.floor or math.ceil of D / B, not {self.executed}")

    def steps(self, ratio: Fraction = Fraction(1)) -> int:
        """The steps it executes at a build whose D / B is ``ratio`` times the reference's."""
        return self.executed(self.quotient * ratio)


Steps = Run | Fraction | tuple[Fraction, Fraction] | None     # `SelectionTail.refusal`'s runs


def _selected(op: Op, uses: Mono, base: int | None) -> tuple[Mono, Fraction | None] | None:
    """A routed use's expected per-step count selecting a member, c = P k / N (rational: a mean count), as (scale, base
    value) from its per-step count ``uses`` (base ``base``); None where its route records no exposure."""
    share = op_share(op)
    if share == UNRECORDED:
        return None
    return uses + share.scale, None if base is None else base * Fraction(share.constant)


def _count(size: Mono, base) -> Count:
    return None if base is None else Fraction(base), tuple((axis, size.get(axis)) for axis in sorted(size.axes))


def _at(count: Count, ratios) -> Terms:
    """``count`` at a build ``ratios`` (to the base build) as a product's factors."""
    return [(count[0], Fraction(1)), *((Fraction(ratios.get(axis, 1)), order) for axis, order in count[1])]


def _moved(reference, target, orders) -> Terms:
    """The factors a quantity of ``orders`` gains from a build ``reference`` to one ``target``."""
    return [factor for axis, order in orders for factor in ((Fraction(target.get(axis, 1)), order),
                                                            (Fraction(reference.get(axis, 1)), -order))]


def _moves(reference, target, orders) -> bool:
    """Whether a quantity of ``orders`` differs between builds ``reference`` and ``target``."""
    return not certified.product_is_one(_moved(reference, target, orders))


@dataclasses.dataclass(frozen=True)
class SelectionTail:
    """The builds where routed use ``tensor``'s eps operand reads its base regime at every step of the run
    (`LIMITING_MEMBER_TAIL`): those where c >= (2 / delta^2) ln(N T / eta), from the base values and orders of
    ``selected`` (c = P k / N), ``positions`` (P) and ``members`` (N), and the run's steps T; or where k = N, every
    member selected at every step. Its eps transfers between two of them (`refusal`). ``why``: what leaves it
    unlocated, transferring only between builds of the same counts. ``blind``: axes with a recorded base whose count
    law no trace read (a runtime-only axis): a build moved along one is refused."""
    tensor: str
    selected: Count
    positions: Count
    members: Count
    why: str | None = None
    blind: tuple[str, ...] = ()

    @property
    def axes(self) -> tuple[str, ...]:
        """The axes a count moves along."""
        return tuple(sorted({axis for _, orders in (self.selected, self.positions, self.members)
                             for axis, order in orders if order} | set(self.blind)))

    @property
    def under(self) -> tuple[Stated, ...]:
        return (BALANCED_EXPOSURE,) + ((LIMITING_MEMBER_TAIL,) if self.why is None else ())

    def _inside(self, ratios, steps: Terms) -> bool:
        """Whether a build at ``ratios`` (to the base build), its run of ``steps``, lies in the region, decided on
        certified intervals (`certified.sign`; on its boundary, which it holds, where undecided)."""
        every = _at(self.selected, ratios) + [(x, -g) for x, g in _at(self.positions, ratios)]
        if certified.product_is_one(every):     # k = N: c = P
            return True
        selected = certified.enclosure(_at(self.selected, ratios))
        union = certified.log_enclosure([*_at(self.members, ratios), *steps, (TAIL_CHANCE, Fraction(-1))])
        gain = 2 / TAIL_SHORTFALL ** 2
        try:
            return certified.sign(lambda a: a.sub(selected(a), a.mul(a.value(gain), union(a)))) > 0
        except ValueError as error:
            if str(error) != certified.UNDECIDED:
                raise
            return True

    def _runs(self, reference, target, steps: Steps) -> tuple[Fraction, Fraction] | str:
        """Each build's executed steps from ``steps`` (`refusal`), or why they are not known."""
        if steps is None:
            return "the run's steps are not declared (base_steps)"
        if isinstance(steps, tuple):
            return Fraction(steps[0]), Fraction(steps[1])
        if per_step := [axis for axis, order in self.positions[1] if order and axis not in dict(RUN_STEPS)
                        and _moves(reference, target, ((axis, Fraction(1)),))]:
            return (f"the run's steps at the target are not derived: its tokens per optimizer step move along "
                    f"{per_step}, not the batch (declare each build's steps)")
        if not isinstance(steps, Run):      # a bare T: the same D / B executes the same steps under any rule
            if _moves(reference, target, RUN_STEPS):
                return ("the run's executed steps at the target are not derived: its trainer's rule for them is not "
                        "declared (declare a Run, the floor or ceil of D / B, or each build's steps)")
            return Fraction(steps), Fraction(steps)
        moved = certified.exact_product(_moved(reference, target, RUN_STEPS))
        runs = Fraction(steps.steps()), Fraction(steps.steps(moved))
        return "a build's run executes no step" if 0 in runs else runs

    def refusal(self, reference, target, steps: Steps) -> str | None:
        """Why its eps does not transfer from a build at ``reference`` to one at ``target`` (ratios to the base build;
        None: it does). ``steps``: a `Run`, each build's executed steps by its trainer's rule; or each build's own
        (T_reference, T_target); a bare T only at the same horizon; None: undeclared. Refused: a move along a
        `blind` axis; else none where the builds read the same counts over the same steps; else an unlocated tail, runs
        whose steps are not known, or a build outside the region."""
        if blind := [axis for axis in self.blind if _moves(reference, target, ((axis, Fraction(1)),))]:
            return f"its counts have no traced law along {blind}"
        counts = not any(_moves(reference, target, orders)
                         for _, orders in (self.selected, self.positions, self.members))
        horizon = (steps[0] == steps[1] if isinstance(steps, tuple)
                   else not _moves(reference, target, RUN_STEPS))
        if counts and horizon:
            return None
        if self.why is not None:
            return f"unlocated: {self.why}"
        runs = self._runs(reference, target, steps)
        if isinstance(runs, str):
            return runs
        outside = [name for name, build, run in zip(("reference", "target"), (reference, target), runs)
                   if not self._inside(build, [(run, Fraction(1))])]
        if not outside:
            return None
        return f"the {' and the '.join(outside)} build{'s lie' if len(outside) > 1 else ' lies'} outside it"

    def crossed_by(self, axis: str, ratios, steps: int, held: Mapping[str, float] = MappingProxyType({})) -> bool:
        """Whether a measurement along ``axis`` at ``ratios`` (to its base build), the other axes at ``held``, each
        build run ``steps`` long, compares builds it does not admit."""
        return any(self.refusal({**held, axis: ratios[0]}, {**held, axis: r}, (steps, steps)) is not None
                   for r in ratios)

    def __str__(self) -> str:
        def base(count: Count) -> str:
            return "unknown" if count[0] is None else format(float(count[0]), ".6g")
        counts = (f"c = P k / N = {base(self.selected)}, P = {base(self.positions)}, N = {base(self.members)} at the "
                  "base build")
        if self.why is not None:
            return f"where {self.tensor}'s selection counts move, unlocated ({self.why}; {counts})"
        return (f"outside {self.tensor}'s selection tail, every member's count at every step within c >= "
                f"{2 / TAIL_SHORTFALL ** 2} ln(N T / {float(TAIL_CHANCE):g}) ({counts})")


def eps_selections(d, optimizer) -> dict[str, tuple[SelectionTail, ...]]:
    """By parameter whose step has an eps (`solve.eps_params`), where its eps operand reads its base regime: a
    `SelectionTail` per use a gradient reaches (`Derivation.trained_uses`), none where one of them carries no route's
    selection or one selecting every member (every unit live at every step). A damped row reads the limiting member
    (`validate.limiting_unit`); unlocated where a base count is unrecorded, or for coupled L2's operand."""
    from ..solve import eps_params
    trained, uses = d.trained_uses, {}
    for op in d.graph.ops:
        if op.param is not None and op.output.name in trained:
            uses.setdefault(op.param.name, []).append(op)
    found = {}
    for name in eps_params(d, optimizer):
        ops = uses.get(name, [])
        if ops and all("support_over" in op.attrs and not selects_every_member(op) for op in ops):
            r = d.params[name]
            coupled = optimizer.gradient_coupled_l2_for(r.param, r.geometry)
            found[name] = tuple(dict.fromkeys(_tail(op, d.graph, coupled) for op in ops))
    return found


def _tail(op: Op, graph: Graph, coupled: bool) -> SelectionTail:
    """``op``'s `SelectionTail`; unlocated under coupled L2 or where its exposure or a base count is unrecorded."""
    over, (uses, base) = op.attrs["support_over"], step_uses(op, graph)
    terms = _selected(op, uses, base)
    size, selected = (uses, None) if terms is None else terms
    counts = _count(size, selected), _count(uses, base), _count(over.size, over.base_size)
    why = ("coupled L2's operand g + lambda W" if coupled else
           "its counts' base values are not recorded" if None in (c[0] for c in counts) else None)
    return SelectionTail(op.output.name, *counts, why, tuple(sorted(graph.blind_axes)))


def member_values(op: Op) -> bool:
    """Whether a route's values are a `private_rows` use carrying its selection (so its change splits,
    `primitives.linear.SPLIT_DELTA`): its local change is then uncorrelated across the members
    (UNCORRELATED_OWN_CHANGES)."""
    producer, over = op.inputs[1].producer, op.inputs[0].dims[0]
    return producer is not None and producer.attrs.get("support_over") == over and private_rows(producer, over)


def private_rows(op: Op, over: Dim) -> bool:
    """Whether ``op`` is a matrix use with a random init whose rows along ``over`` are each member's own (the group is
    among its parameter's dims, not summed, and in its output)."""
    from . import of
    from .linear import summed_side
    p = op.param
    return (p is not None and of(op).applies_matrix(op) and not p.zero_init and over in p.shape
            and over not in summed_side(op) and over in op.output.dims)


def member_private(t: Tensor, over: Dim) -> bool:
    """Whether each member's slice of ``t`` (along ``over``) is a function of that member's own init and of what the
    members share, with no part common to them: the output of `private_rows`, or of a parameter-free op local along
    ``over`` (`Primitive.local_along`) whose inputs all carry ``over`` and are member-private. Conservative: an input
    without the group, or a shared parameter, adds a part common to the members."""
    from . import of
    op = t.producer
    if op is None or over not in t.dims:
        return False
    if private_rows(op, over):
        return True
    return op.param is None and all(of(op).local_along(op, over, i) is True and member_private(x, over)
                                    for i, x in enumerate(op.inputs))


def carried_selections(graph: Graph, over: Dim) -> dict[int, Op | str]:
    """For each tensor whose gradient is reached, the route over ``over`` whose selection that gradient is supported on,
    or DENSE (by tensor id). A route gives its scores and values its selection (whatever reaches its output); an op
    local along the group (`Primitive.local_along`), or mixing it only through a change of its output the loss is
    invariant to (`onset.invariances`), passes on its output's; a loss, a tensor without the group, or a member- or
    position-mixing op makes it dense; dense joined with a selection is dense, two routes' selections (a union) are
    rejected; an op that passes no gradient (`Primitive.backward_zero`) contributes nothing."""
    from . import of
    from ..onset import invariances
    consumers: dict[int, dict] = {}
    for op in graph.ops:
        for t in op.inputs:
            consumers.setdefault(id(t), {})[op] = None
    losses = {id(t) for t in graph.loss_inputs}
    unseen = invariances(graph, exact=True).kinds   # per tensor name: the kinds of its changes the loss ignores exactly
    carried: dict[int, Op | str] = {}
    for op in reversed(graph.ops):
        t = op.output
        reaching = {DENSE} if id(t) in losses else set()
        for user in consumers.get(id(t), ()):
            blocked = of(user).backward_zero(user, [False] * len(user.inputs), None if user.param is None else False)[0]
            out = carried.get(id(user.output))
            for index, x in enumerate(user.inputs):
                if x is not t or blocked[index]:
                    continue
                if user.kind == Route.kind and user.inputs[0].dims[0] == over:
                    reaching.add(user)
                    continue
                if out is None:
                    continue
                local = out is not DENSE and of(user).local_along(user, over, index)
                if isinstance(local, str):
                    local = local in unseen[user.output.name]
                if local is None:
                    raise DerivationError(f"{user.output.name}: {user.kind} does not determine whether its input {index} "
                                          f"keeps route {out.output.name}'s selection along {over} (`Primitive.local_along`)")
                reaching.add(out if local else DENSE)
        routes = sorted((r for r in reaching if r is not DENSE), key=lambda r: r.output.name)
        if len(routes) > 1 and DENSE not in reaching:
            raise DerivationError(f"{t.name} carries the selections of routes {routes[0].output.name} and "
                                  f"{routes[1].output.name} over {over}: the count of a union of selections is not derived")
        if reaching:
            carried[id(t)] = routes[0] if len(reaching) == 1 and routes and over in t.dims else DENSE
    return carried


def members_sum(weights, values):
    """sum_e w_e v_e over the members: weights (..., N), values (..., N, *d) -> (..., *d)."""
    lead = weights.dim() - 1
    return (weights.reshape(*weights.shape, *([1] * (values.dim() - weights.dim()))) * values).sum(lead)


def executed_k(op, ctx) -> int:
    """The selected count at the current shape: a top Dim's size, or a top Mono's reference count times its value,
    which must be an integer within 1..members (never rounded; the float error of the powers is allowed for)."""
    top_dim = op.attrs.get("top_dim")
    if top_dim is not None:
        k = ctx.size(top_dim)
    else:
        top = op.attrs["top"]
        try:
            v = reference_top(op) * top.value(ctx.ratios)
            # each factor ratio**p errs by about (2 + |p| / 2 + |p ln ratio|) eps (pow's ulp, the ratio's and p's rounding)
            tolerance = sys.float_info.epsilon * abs(v) * sum(
                2 + abs(float(p)) * (0.5 + abs(math.log(ctx.ratios[a]))) for a, p in top.powers)
        except KeyError as e:
            raise ValueError(f"route {op.output.name}: the top count's axis {e} has no ratio at this shape") from e
        if abs(v - round(v)) > tolerance:
            raise ValueError(f"route {op.output.name}: the top count is {v}, not an integer, at this shape")
        k = round(v)
    members = ctx.size(op.inputs[0].dims[0])
    if not 0 < k <= members:
        raise ValueError(f"route {op.output.name}: k = {k} must be between 1 and {members} members")
    return k


def executed_bias(op, buffer):
    """The selection bias ``op`` executes, one value per member, read by ``buffer`` (None: it selects on the scores);
    a bias the graph names no buffer for cannot be executed."""
    if not op.attrs["selection_bias"]:
        return None
    if "buffer" not in op.attrs:
        raise ValueError(f"route {op.output.name}: its selection bias names no buffer to execute (`Graph.route`'s "
                         "``buffer``)")
    return buffer(op.attrs["buffer"]).reshape(-1)


def executed_scale(op, ctx) -> float:
    """The executed route scale: the base value times the (fixed or derived) factor relative to the base shape."""
    return op.attrs["base_scale"] * ctx.factor(op)


def route(scores, values, k: int, normalize: bool = True, scale: float = 1.0, bias=None, configuration=None,
          token_ids=None, update_state: bool = False, eps: float = 0.0):
    """Top-k routing: per position, the k members with the largest ``scores + bias`` (``bias``: a non-gradient
    selection bias, e.g. a load-balancing bias; it changes the selection only), weights w = scores of the selected
    (divided by ``eps`` plus their sum if ``normalize``) times ``scale``, and the weighted sum of their ``values``.
    Balancing state is updated only when the caller explicitly passes ``update_state=True`` (normally
    ``update_state=module.training``).
    scores (..., N), values (..., N, d) -> (..., d)."""
    from .. import torch_ops
    experts = scores.shape[-1]
    if isinstance(k, bool) or not isinstance(k, int) or not 0 < k <= experts:
        raise ValueError(f"route: k must be a positive integer no greater than the {experts} experts, got {k!r}")
    if configuration is not None and bias is not None:
        raise ValueError("route: pass either bias or configuration, not both")
    index = None
    if update_state and configuration is None:
        raise ValueError("route: update_state requires a routing configuration")
    if configuration is not None:
        # a selection too (it reads the router's scores and the balancing state), held like the unconfigured draw
        index = torch_ops.select(lambda: configuration.selection(scores, k, token_ids))
    out = torch_ops.route(scores, values, k, normalize, scale, bias=bias, index=index, eps=eps)
    if update_state:
        configuration.observe(index, scores, k)
    return out


# ----- the MoE block the conformance cases measure -------------------------------------------------------------------

# base sizes: ``topk`` is the number of selected experts (it grows along ``granularity``, as the experts do while each
# expert's hidden width shrinks)
MOE_BASE = {"vocab": 64, "d_model": 32, "ff": 32, "experts": 4, "topk": 2, "shared_ff": 32}
# measured deviations (findings) of the MoE block's conformance, Adam and Muon, along width and experts, at batch 2 x
# seq 16, by name; the cases (`Route.conformance_case`, `FeatureSoftmax.conformance_case`) state where each is seen. The
# granularity axis is measured by tests/test_routing.py.
ROUTED_POSITIONS = ("Adam +0.26 above 0: below claims.ROUTED_EFFECTIVE_POSITIONS's crossover along experts (P k / N "
                    "= 16-4 here) a member's P_eff falls with N, so its sign update's coherent part rises faster than "
                    "the engine's P_eff -> 1 reads; that crossover raises the row and W_router's propagation split "
                    "lowers it (`Derivation.crossover_reach`), so the derivation fixes no side. Muon +0.10 conforms. "
                    "Its cap is a regression tripwire at the held-out size, not a bound")
ROUTER_RANK = ("Muon at 32 positions per step measured +0.26 to +0.28 against the former all-row router reading. "
               "The selected-row bound (`polar router rows`) multiplies the gain by sqrt(N / k). The cap is a tripwire "
               "at the held-out size")
# the caps of the measured deviations above (`validate.Deviation`: tripwires): each size at held-out seeds (1000+),
# and at the gate's, rounded up to a tenth
ROUTED_POSITIONS_CAP, ROUTER_RANK_CAP = 0.3, 0.3


def moe_deviations(graph, kwargs: dict):
    """The deviations of `Route`'s case (`validate.Deviation`) on its ``graph`` at its settings ``kwargs``."""
    from ..calculus import ADAM
    from ..validate import Deviation
    from .depth_read import final_gain_mean
    return (Deviation("delta", "routed", "lower", ROUTED_POSITIONS, axis="experts", cap=ROUTED_POSITIONS_CAP),
            *final_gain_mean(graph, ADAM, kwargs))


def moe_block(router: str = "sigmoid", shared_act: str | None = "silu", normalize: bool = True,
              positions: Mono = ONE, fixed_top: bool = False, eps: float = 0.0, every_member: bool = False,
              layers: int = 1):
    """``layers`` pre-norm MoE blocks on a token embedding: router linear -> ``router`` activation (or "softmax" over
    the experts, `Graph.feature_softmax`) -> top-k route over SwiGLU experts (`grouped`: gate and up broadcast, down
    batched), plus a shared expert (``shared_act``; None: none), into a residual add, then an unembedding. Axes: width
    (d_model, expert hidden), experts (N grows, k fixed), granularity (N and k grow, the expert hidden width shrinks:
    fine-grained experts at a fixed active parameter count); ``positions``: the graph's P_eff; ``fixed_top``: k fixed
    along granularity too (the active experts' k x ff rows narrow below their fan-in: the expert inputs are
    contractions); ``eps``: the normaliser's; ``every_member``: k = N at every size (k grows with N on every axis;
    overrides ``fixed_top``). Block l > 0 suffixes its names with l."""
    g = Graph(positions=positions)
    vocab, d = g.dim("vocab"), g.dim("d_model", width=1)
    ff = g.dim("ff", width=1, granularity=-1)
    # the reference point is `MOE_BASE`'s: exposure constant k / N = 2 / 4, and k >= 2 so the renormalised router
    # has a gradient there (`Route.issues`)
    experts = g.dim("experts", base_size=MOE_BASE["experts"], experts=1, granularity=1)
    top, grows = ((MOE_BASE["experts"], {"experts": 1, "granularity": 1}) if every_member
                  else (MOE_BASE["topk"], {} if fixed_top else {"granularity": 1}))
    topk = g.dim("topk", base_size=top, **grows)
    shared_ff = None if shared_act is None else g.dim("shared_ff", width=1)
    h = g.linear(g.input("tokens", vocab), d, "embed")
    for layer in range(layers):
        suffix = str(layer or "")
        x = g.norm(h, f"ln{suffix}")
        logits = g.linear(x, experts, f"W_router{suffix}")
        scores = (g.feature_softmax(logits, experts, f"scores{suffix}") if router == "softmax"
                  else g.act(logits, router, f"scores{suffix}"))
        gate = g.act(g.grouped(x, experts, ff, f"W_gate{suffix}"), "silu", f"gate{suffix}")
        up = g.grouped(x, experts, ff, f"W_up{suffix}")
        y = g.grouped(g.mul(gate, up, f"glu{suffix}"), experts, d, f"W_down{suffix}")
        routed = g.route(scores, y, experts, topk, f"routed{suffix}", normalize=normalize, eps=eps)
        if shared_ff is not None:
            shared = g.linear(g.act(g.linear(x, shared_ff, f"W_shared_up{suffix}"), shared_act, f"shared_h{suffix}"), d,
                              f"W_shared_down{suffix}")
            routed = g.add(routed, shared, f"moe{suffix}")
        h = g.add(h, routed, f"res{suffix}")
    g.loss(g.linear(g.norm(h, "ln_f"), vocab, "unembed"), CROSS_ENTROPY)
    return g
