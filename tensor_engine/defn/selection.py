"""Sum over a detached selection. The VJP holds it fixed; a finite change can also cross its boundary."""
import math
from fractions import Fraction

from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, EXPERT_CONTRAST, RESCALED_ROUTED_UPDATE,
                           ROUTE_CROSSING, ROUTE_MARGIN_EXPONENT, SELECTION_EXPOSURE_AT_INIT, SPREAD_ROUTING,
                           UNSPLIT_ROUTER_UPDATE, Decided, Decision, GradientScale, Stated)
from ..errors import DerivationError
from ..exponents import ONE
from ..rulelang import (COHERENT_AVERAGE, DX, G, K, NOTHING, ONE_, TRAINING, X, And, Attr, Cat, Change, Flag, If, Input,
                        Need, Not, Or, Saturate, Str, Sub, Sum, SumGains, Times, Under, Var, activation_gain, claim,
                        present, present_, str_eq)
from . import term
from .rules import JointCapture, Transfer
from .memo import fact


def selection(t) -> term.Sel | None:
    """The one detached top-k of term ``t`` (None: none, or several), the node every selection fact is read from."""
    found = [x for x in term.walk(t) if isinstance(x, term.Sel)]
    return found[0] if len(found) == 1 else None


def exposure(sel: term.Sel):
    """Each entry's share k / N of ``sel`` (an `sde.Exposure`: growth and base value; `BALANCED_EXPOSURE`)."""
    from ..sde import Exposure      # the solver's: it imports the primitives, which import this module
    members, count = sel.along.dim, sel.executed_k
    top = count if isinstance(count, int) else count.base_size
    if members.base_size is None or top is None or top > members.base_size:
        raise DerivationError(f"a selection along {members.name}: reference k = {top} of N = {members.base_size} "
                              "is not a known share")
    return Exposure(sel.k - members.size, Fraction(top, members.base_size))


@fact
def parts(t):
    """A selected sum over ``t``'s one `selection`, optionally divided by the sum of those same scores."""
    sel = selection(t)
    match t:
        case term.Co(fn="mul", args=(term.Ein(args=(a, v)) as total,
                                    term.Co(fn="mul", args=(term.Const(labels=()) as scale, term.Fac())))) if sel:
            pass
        case _:
            return None
    axis = eps = None
    match a:
        case term.Co(fn="div", args=(w, term.Co(fn="add", args=(
                term.Red(how="sum", over=(axis,), arg=u), term.Const(labels=()) as eps)))) if u is w:
            a = w
    match a:
        case term.Co(fn="mul", args=(s, term.Sel(finite=False) as found)) if found is sel:
            n = sel.along
            if (axis is not None and n != axis or n.sort != term.FEATURE
                    or s.labels[-1:] != (n,) or v.labels[:len(s.labels)] != s.labels
                    or any(lab.sort == term.FEATURE for lab in s.labels[:-1])
                    or total.labels != tuple(lab for lab in v.labels if lab != n)):
                return None
            # the ranking is the scores, or the scores shifted by a fixed per-member bias (order changed only there)
            match sel.arg:
                case term.Co(fn="add", args=(x, term.Buf(labels=(bias,)))) if x is s and bias == n:
                    pass
                case ranking if ranking is not s:
                    return None
            return s, v, sel, axis is not None, eps, scale
    return None


def matches(normalize, parts_):
    return (all(isinstance(a, term.Input) for a in parts_[:2])
            and (normalize is None or normalize == parts_[3]))


def count(op):
    """Route ``op``'s k: a top Dim, or a top Mono at its reference count ``top_base``."""
    return op.attrs["top_dim"] or term.ScaledCount(op.attrs["top"], op.attrs["top_base"])


RECORDED = ("normalize", "top", "top_base", "selects_all", "selection_bias", "eps", "base_scale")


def applies(op, parts_):
    if missing := [a for a in RECORDED if a not in op.attrs]:
        raise DerivationError(f"{op.kind} {op.output.name}: a selected sum records no {', '.join(missing)}")
    scores, _, sel, normalized, floor, scale = parts_
    # Registration is the only boundary where the term is checked against the rule language's recorded attributes;
    # its exposure and `every` are the selection's own, refreshed onto the op (`route.refresh_routed_support`).
    return (matches(op.attrs["normalize"], parts_) and sel.labels == scores.labels
            and op.inputs[scores.index].dims == (sel.along.dim,)
            and sel.executed_k == count(op) and sel.k == op.attrs["top"]
            # A global no-flip certificate must still hold on a ray. A ray alone cannot certify the whole family.
            and (not op.attrs["selects_all"] or sel.every)
            and (sel.arg is not scores) == op.attrs["selection_bias"]
            and (not normalized or floor.value == op.attrs["eps"]) and scale.value == op.attrs["base_scale"])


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
# a member-private use's own changes (its local channel, `matrix.SPLIT_DELTA`) are uncorrelated across the members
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


def _decided(op, assumptions):
    from . import selected_updates as updates
    from .. import rules
    spread = (Decided(SPREAD_ROUTING.name, Decision.DERIVED, f"{op.output.name}: fixed members, positive scores "
                      "selected without a bias"),) if updates.spread_decided(op) else ()
    if unsplit := updates.unsplit(op, assumptions):       # refused (`unsplit_router`): a failure, counted unchecked
        spread += (Decided(UNSPLIT_ROUTER_UPDATE.name, Decision.FAILED, updates.unsplit_reason(op, unsplit)),)
    if rescaled := updates.rescaled_members(op, assumptions):       # refused (`rescaled_refused`)
        spread += (Decided(RESCALED_ROUTED_UPDATE.name, Decision.FAILED, updates.rescaled_reason(op, rescaled)),)
    if not rules.reselects(op) or assumptions is not None and assumptions.held_selection:
        return spread
    # the flip term's lower sides: route_flip is unattained (`Claim.unattained`), so no rule reads them
    unread = f"{op.output.name}: route_flip reads only its upper side (`Claim.unattained`)"
    return spread + tuple(Decided(s.name, Decision.DERIVED, unread) for s in (ROUTE_CROSSING, EXPERT_CONTRAST))


def fresh_rows(op, graph) -> str | None:
    """The parameter whose rows rank ``op``'s unbiased re-selection (`route.private_rows`), a fresh unmapped draw for
    that use (the core's `provenance.core_fresh`); None otherwise."""
    from .. import rules
    from ..primitives.route import private_rows
    from ..provenance import core_fresh
    if not rules.reselects(op) or op.attrs["selection_bias"]:
        return None
    ranked = rules.ranked(op)
    producer = rules.ranking_tensor(ranked).producer
    fresh = producer is not None and core_fresh(graph).get(producer.output.name)
    return fresh if fresh and private_rows(producer, ranked.dims[-1]) else None


def fresh_decided(op, d, optimizer, ordered: bool = False) -> tuple[Decided, ...]:
    """What a fresh read of an unconstrained parameter's rows (`fresh_rows`) proves: each member's chance k / N at init
    through any order-preserving map (`Exposure.linear_rate`) and, at the init reading under the default beta, beta = 1
    (`Gaussian.linear_fresh`, `fresh_margin_one`; reversed by a decreasing map, `Exposure.neg_fresh`); ``ordered``: a
    map orders only within `ORDERED_SCORE_RANGE`, on which both then rest."""
    name = fresh_rows(op, d.graph)
    r = d.params.get(name) if name else None
    if r is None or r.param.ball is not None or optimizer.manifold_for(r.param, r.geometry) is not None:
        return ()
    read = f"{op.output.name}: ranked by {r.param.name}'s Gaussian init rows on a nonzero (trusted) input free of them"
    if ordered:
        read += ", under 'ordered score range'"
    a = d.assumptions
    margin = (Decided(ROUTE_MARGIN_EXPONENT.name, Decision.DERIVED, f"{read}: beta = 1"),) if (
        a.gradient_scale == GradientScale.INIT and a.route_margin_exponent == 1 and not a.held_selection) else ()
    return (Decided(SELECTION_EXPOSURE_AT_INIT.name, Decision.DERIVED, f"{read}: k / N"),) + margin


def selected(s, v):
    def pull(g):
        yield from s.pull(D_SCORES)
        yield from v.pull(D_VALUES)
    return Transfer(FORWARD, DELTA, pull, decided=_decided, ranks=s.value.index, joint=JointCapture.KNOWN)


def issues(op, assumptions, parts_):
    from .selected_updates import rescaled_refused, unsplit_router
    _, _, sel, normalized, floor, _ = parts_
    reference = (f"route {op.output.name}: k = 1 at the reference renormalises the weight to 1, so the router "
                 "gets no gradient there (nor along any axis k does not grow with) and its base constants cannot "
                 "be tuned at the reference; declare a reference k >= 2",)
    exact = normalized and not floor.value
    base = getattr(sel.executed_k, "base_size", sel.executed_k)
    return ((reference if exact and sel.k != ONE and base == 1 else ())
            + unsplit_router(op, assumptions) + rescaled_refused(op, assumptions))


def upstream(op, d, optimizer, parts_):
    """Refuse a vanishing denominator; state the ranking's executed order range; decide what a fresh read proves; test
    two-scale selection at the trained ranking scale."""
    from .. import rules
    from ..assumptions import (BOUNDARY_AVOIDANCE, ORDERED_SCORE_RANGE, TWO_SCALE_SELECTION, Decided, Decision,
                               NotDerived)
    from ..primitives import of
    from .selected_updates import row_keeping_use
    from ..claims import ROUTE_NORMALIZER
    from ..solve import upstream_params

    score, _, sel, _, floor, _ = parts_
    scores = op.inputs[score.index].name
    premises = ()
    if floor is not None and floor.value and any(
            not ONE.le(ROUTE_NORMALIZER.exponent(top=sel.k, score=scale)[0])
            for scale in (d.forward[scores], d.trained(scores))):
        # Include every downstream reader's parameters and all upstream parameters of its operands.
        reached, readers = {op.output}, []
        for later in d.graph.ops:
            if reached.intersection(later.inputs):
                reached.add(later.output)
                readers.append(later)
        read = upstream_params([*op.inputs, *(t for r in readers for t in r.inputs)])
        names = tuple(sorted((read | {r.param.name for r in readers if r.param is not None}) & d.params.keys()))
        premises = (NotDerived(
            f"coefficients not derived: route {op.output.name}: the selected scores' sum under its "
            f"normaliser's eps = {floor.value} vanishes on some ray: the weights leave s / S for "
            "s / eps, which no rule reads", names),)

    ordered = rules.reselects(op) and any(math.isfinite(of(p).ordered_below(p))
                                          for p in rules.ranking_maps(rules.ranked(op)))
    premises += (ORDERED_SCORE_RANGE,) * ordered + fresh_decided(op, d, optimizer, ordered)

    reader = row_keeping_use(op, d.graph) if rules.reselects(op) else None
    r = None if reader is None else d.params.get(reader.param.name)
    if r is None or optimizer.gradient_coupled_l2_for(r.param, r.geometry):
        return premises
    source, = reader.inputs
    t, x = reader.output.name, source.name
    if ONE.le(d.forward[t] - d.trained(t) + d.trained(x) - d.forward[x]):
        return premises
    replaced = () if sel.arg is not score else (Decided(
        BOUNDARY_AVOIDANCE.name, Decision.UNDECIDED, f"{op.output.name}: two-scale selection would order its "
        "vanishing margin's ties (not formalised)"),)
    return premises + (BOUNDARY_AVOIDANCE, TWO_SCALE_SELECTION) + replaced


RESELECTION_UPPER_BOUND = Stated(
    "re-selection bounded by the held change",
    "The re-selection path takes convex combinations over fixed counts, and the held change reaches the values' scale.")
RESELECTION_VALUE_SCALE = Stated(
    "re-selection values at tensor scale",
    "Rows and keys are exchangeable for selection: the selected row values have the post-step values tensor's RMS "
    "scale. The diameter is at most 2 sqrt(K) times the row RMS over the K slots in the old and new supports, "
    "including the zero-valued sink.")

def _selection_readers(scores, readers, roots):
    """Follow all paths from the scores to their first weighted sum."""
    from ..primitives import of

    pending, seen, sums = [(scores, False)], set(), []
    while pending:
        t, weights = pending.pop()
        if (t, weights) in seen:
            continue
        seen.add((t, weights))
        consumers = readers.get(t, ())
        if t in roots or not consumers:
            return (), f"{t.name} reaches an output or has no reader before a weighted sum"
        for op in consumers:
            read = of(op).convex_read(op, t, weights)
            if read is None:
                return (), (f"{op.output.name} ({op.kind}) reads {t.name} outside a convex-combination path "
                            "with a guaranteed finite slot")
            for count in read.key_counts:
                if count is None:
                    return (), f"{op.output.name}: visible key count not derived"
                if count != ONE:
                    return (), f"{op.output.name}: attended key count {count} is not fixed"
            if read.values is not None:
                sums.append((op.output, read.values))
            else:
                pending.append((op.output, read.weights))
    return sums, None


def reselection(op, d, readers, selectors, counts, nodes):
    """The held change must cover the value diameter at every convex-combination reader."""
    from .. import provenance
    from ..assumptions import Decided, Decision

    def failed(reason):
        return (Decided(RESELECTION_UPPER_BOUND.name, Decision.FAILED, f"{op.output.name}: {reason}"),)

    if len(counts) != 1:
        return failed("no unique key count")
    keys, = counts
    for sel in selectors:
        if not sel.finite or sel.along.sort != term.KEY:
            return failed("selection outside the finite key support")
        if sel.k != ONE:
            return failed(f"top-k count {sel.k} is not fixed")
    if keys != ONE:
        return failed(f"top-k declared key count {keys} is not fixed")
    roots = set(d.graph.loss_inputs + d.graph.return_inputs)
    sums, reason = _selection_readers(op.output, readers, roots)
    if reason is not None:
        return failed(reason)
    if not d.settled:
        return failed("held change not derived because the derivation is unsettled")

    for output, values in sums:
        held, scale = d.delta.get(output.name), d.trained(values.name)
        if held is None:
            return failed(f"{output.name}: no held change to cover the values' scale {scale}")
        if not scale.le(held):
            return failed(f"{output.name}: held change {held} falls below the values' scale {scale} on some ray")

    from ..claims import CONVEX_COMBINATION_DIAMETER      # cited in the reason, read by no rule
    from . import evidence
    # Cover every path into visibility, including compound rankings and shared selector nodes.
    sources = set()
    for node in nodes:
        if isinstance(node, term.Input):
            sources.update(provenance.upstream_sources(d.graph, op.inputs[node.index]))
    dependent = []
    for output, values in sums:
        supports = evidence.supports(sources, provenance.upstream_sources(d.graph, values))
        if not evidence.proves("apart", *supports):
            dependent.append(output.name)
    outputs = ", ".join(output.name for output, _ in sums)
    reason = (f"{op.output.name} at {outputs}: convex combinations over fixed key counts and a held change "
              "reaching the values' scale. "
              f"{CONVEX_COMBINATION_DIAMETER.name} bounds the re-selection by the value diameter.")
    decision = Decided(RESELECTION_UPPER_BOUND.name, Decision.DERIVED, reason + (
        f" The premise '{RESELECTION_VALUE_SCALE.name}' is stated at {', '.join(dependent)}." if dependent else
        " The selector and values have disjoint upstream sources: distinct graph inputs read as independent "
        "(the data law's assumption)."))
    return (decision, RESELECTION_VALUE_SCALE) if dependent else (decision,)
