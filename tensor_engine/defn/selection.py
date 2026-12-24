"""Sum over a detached selection. The VJP holds it fixed; a finite change can also cross its boundary."""
import math
from fractions import Fraction
from typing import NamedTuple

from .. import core
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, EXPERT_CONTRAST, RESCALED_ROUTED_UPDATE,
                           ROUTE_CROSSING, SPREAD_ROUTING, UNSPLIT_ROUTER_UPDATE, Decided, Decision, Stated)
from ..errors import DerivationError
from ..exponents import ONE
from ..param_geometry import routed_share
from ..rulelang import (COHERENT_AVERAGE, DX, G, K, NOTHING, ONE_, TRAINING, X, And, Attr, Cat, Change, Flag, If, Input,
                        Need, Not, Or, Saturate, Str, Sub, Sum, SumGains, Times, Under, Var, activation_gain, claim,
                        present, present_, str_eq)
from . import memo, term
from .rules import JointCapture, Transfer
from .memo import fact


def _product(t, atoms=frozenset()):
    """The factors of a product, with multiplicity, in any association, stopping at ``atoms``. A node reached twice
    stays one factor, so a shared DAG is read once."""
    factors, pending, seen = [], [t], set()
    while pending:
        x = pending.pop()
        if (isinstance(x, term.Co) and x.fn == "mul" and x.attr is None and len(x.args) == 2 and x not in seen
                and x not in atoms):
            seen.add(x)
            pending.extend(x.args)
        else:
            factors.append(x)
    return factors


def _constant_product(factors):
    """The exact product of literal factors, or None if any factor is not a literal."""
    from .canonical import number
    q = Fraction(1)
    for x in factors:
        if (v := number(x)) is None:
            return None
        q *= v
    return q


class Scale(NamedTuple):
    constant: term.Const
    fused: bool

    def resolve(self, op, ctx):
        return self.constant.resolve(ctx) * (ctx.factor(op) if self.fused else 1.)


def _split(args, role):
    """Partition a product by role, preserving multiplicity even for repeated operands."""
    yes, no = [], []
    for arg in args:
        (yes if role(arg) else no).append(arg)
    return yes, no


def _ranked(rank):
    """The ranking and the operands of its additive translation, if any: the terms `_ranking` can read as the score."""
    return (rank, *rank.args) if isinstance(rank, term.Co) and rank.fn == "add" and rank.attr is None else (rank,)


def _ranking(sel, score):
    """A detached ranking port. A registered additive bias must translate with the score, live and held."""
    from .bounds import character
    from .correspondence import _local
    rank, *operands = _ranked(sel.arg)
    if rank is score:
        return True
    if not operands:
        return False
    sources, offsets = _split(operands, lambda x: x is score)
    if len(sources) != 1 or len(offsets) != 1:
        return False
    bias, = offsets
    if bias.labels != (sel.along,):
        return False
    if not core.available():
        # The registered balancing buffer has the stated SELECTION_BIAS premise. No new binding without a core.
        return isinstance(bias, term.Buf)
    # A compound external ranking has no binding or update law. Never expand its shared prefixes here.
    if term.children(bias) or not isinstance(bias, (term.Buf, term.Const)):
        return False
    ports, others = {score: term.Input(score.labels, 0)}, ()
    if isinstance(bias, term.Buf) and bias.recorded is None:
        # Check the ranking law for every external bias, not a range for its runtime value.
        ports[bias] = term.Input(bias.labels, 1)
        others = (bias.labels,)
    action = character(_local(rank, ports), (sel.along,), others)
    return action is not None and action.value == action.held == core.Shift("shifted", 1)


def _restriction(factors, axis):
    """(score, indicator, literal) of a product of literals and an indicator of the largest entries of the score it
    multiplies (or of its registered translation) along ``axis``."""
    from .bounds import own_sum, ratio
    selectors, rest = _split(factors, lambda x: isinstance(x, term.Sel))
    if len(selectors) != 1:
        return None
    indicator, = selectors
    scores, literals = _split(rest, lambda x: x.labels == indicator.labels)
    if len(scores) != 1 or (q := _constant_product(literals)) is None or indicator.along != axis or indicator.finite:
        return None
    score, = scores
    if own_sum(score):
        row = ratio(score)
        if row is None or row.axes != (axis,) or row.sink is not None:
            return None
    return (score, indicator, q) if _ranking(indicator, score) else None


def _measure(weight, axis):
    """Restriction by an indicator, with its literal factor; division by selected mass is a separate route premise
    and takes no literal (it would rescale the floor)."""
    from .bounds import own_sum
    floor = None
    if normalized := own_sum(weight):
        weight, axes, floor = normalized
        if floor is None:
            floor = term.Const((), 0.)
        if axes != (axis,) or not isinstance(floor, term.Const) or floor.labels:
            return None
    # The ranked score is one factor however it is spelled: find the indicator, then stop at what it ranks.
    selectors = [x for x in _product(weight) if isinstance(x, term.Sel)]
    if len(selectors) != 1:
        return None
    factors = _product(weight, frozenset(_ranked(selectors[0].arg)))
    restriction = _restriction(factors, axis)
    # A literal in a normalised measure cancels at floor 0 and rescales any other floor: neither is the route's scale.
    # Without the core, only the two-factor measure.
    if restriction is None or floor is not None and restriction[2] != 1 or not core.available() and len(factors) != 2:
        return None
    score, indicator, q = restriction
    return score, indicator, floor, q


@fact
def selected_sum(t):
    """A product, in any association and order, of literals, at most one fused multiplier and one linear contraction
    over a member axis of an indicator-restricted measure with a value operand."""
    from .canonical import _literal as literal
    from .contractions import summed
    totals, factors = _split(_product(t), lambda x: type(x) is term.Ein)
    if len(totals) != 1:
        return None
    total, = totals
    axes = summed(total)
    if len(axes) != 1:
        return None
    axis, = axes
    if axis.sort != term.FEATURE or axis.dim is None:
        return None
    fused, rest = _split(factors, lambda x: isinstance(x, term.Fac) and not x.labels)
    if len(fused) > 1 or (q := _constant_product(rest)) is None:
        return None
    if not core.available() and len(rest) > 1:
        return None  # correspondence through literals needs the core's normal form
    measures, values = [], []
    for arg in total.args:
        if measure := _measure(arg, axis):
            measures.append(measure)
        else:
            values.append(arg)
    if len(measures) != 1 or len(values) != 1:
        return None
    (s, sel, floor, inner), = measures
    v, = values
    scale = Scale(literal(q * inner), bool(fused))
    if (s.labels[-1:] == (axis,) and v.labels[:len(s.labels)] == s.labels
            and not any(l.sort == term.FEATURE for l in s.labels[:-1])
            and t.labels == total.labels == tuple(l for l in v.labels if l != axis)):
        return s, v, sel, floor is not None, floor, scale
    return None


def matching_positions(scores, values, counts, ctx=None):
    """Gather requires identical position domains, including the recorded physical sizes behind equal scales."""
    from ..index_maps import FREE, local_axis
    left, right = scores.physical_layout, values.physical_layout
    if counts is None and left is right is None:
        return True  # abstract moment ports: the supplied common layout premise
    if (left is None or right is None or None in left or left[-len(scores.dims):] != scores.dims
            or right[-len(values.dims):] != values.dims):
        return False
    lead = left[:-len(scores.dims)]
    if lead != right[:-len(values.dims)]:
        return False
    if counts is None:
        return True
    cache = getattr(ctx, "notes", memo.table(matching_positions)).setdefault(local_axis, {})
    a, b = (local_axis(x, counts, cache) for x in (scores, values))
    if a is None or a != b or a is FREE and len(lead) > 1:
        return False
    if getattr(ctx, "position_axis", None) is not None and ctx.position_axis(scores) != ctx.position_axis(values):
        return False
    # Additional recorded axes have no IndexMap transport. Do not equate unrelated runtime bindings.
    for i in range(len(lead)):
        for recording in (counts.position_extents, getattr(ctx, "position_extents", {})):
            x, y = (recording.get((port.name, i)) for port in (scores, values))
            if x != y or x is not None and x[1] is None:
                return False
    return True


def matches(normalize, parts_):
    return (all(isinstance(a, term.Input) for a in parts_[:2])
            and (normalize is None or normalize == parts_[3]))


RECORDED = ("normalize", "top", "exposure_scale", "selects_all", "selection_bias", "eps", "base_scale")


def applies(op, parts_):
    if missing := [a for a in RECORDED if a not in op.attrs]:
        raise DerivationError(f"{op.kind} {op.output.name}: a selected sum records no {', '.join(missing)}")
    scores, _, sel, normalized, floor, scale = parts_
    # Registration is the only boundary where the term is checked against the
    # rule language's recorded attributes; premise readers use the selection.
    count = op.attrs["top_dim"] or term.ScaledCount(op.attrs["top"], routed_share(
        sel.along.dim.base_size, op.attrs["exposure_constant"], f"route {op.output.name}: reference k"))
    return (matches(op.attrs["normalize"], parts_) and sel.labels == scores.labels
            and op.inputs[scores.index].dims == (sel.along.dim,)
            and sel.executed_k == count and sel.k == op.attrs["top"]
            and sel.k - sel.along.dim.size == op.attrs["exposure_scale"]
            # A global no-flip certificate must still hold on a ray. A ray alone cannot certify the whole family.
            and (not op.attrs["selects_all"] or sel.every)
            and (sel.arg is not scores) == op.attrs["selection_bias"]
            and (not normalized or floor.value == op.attrs["eps"]) and scale.fused
            and scale.constant.value == op.attrs["base_scale"])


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
    count = sel.executed_k
    base = count if isinstance(count, int) else count.base_size
    return ((reference if exact and sel.k != ONE and base == 1 else ())
            + unsplit_router(op, assumptions) + rescaled_refused(op, assumptions))


def upstream(op, d, optimizer, parts_):
    """Refuse a vanishing denominator; state the ranking's executed order range; test two-scale selection at the
    trained ranking scale."""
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

    if rules.reselects(op) and any(math.isfinite(of(p).ordered_below(p))
                                   for p in rules.ranking_maps(rules.ranked(op))):
        premises += (ORDERED_SCORE_RANGE,)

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
