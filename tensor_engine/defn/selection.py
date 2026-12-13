"""Sum over a detached selection. The VJP holds it fixed; a finite change can also cross its boundary."""
from .. import rules
from ..assumptions import (BALANCED_EXPOSURE, BOUNDARY_AVOIDANCE, COEFFICIENT_GRADIENT_INDEPENDENCE,
                           PRODUCT_CHANGE_MOMENTS, RESONANT_BASE_CONSTANTS, ROUTE_MARGIN, ROUTER_MAXIMALITY,
                           ROUTER_OWN_DESCENT)
from ..rulelang import (COHERENT_AVERAGE, DX, G, K, NOTHING, ONE_, TRAINING, X, And, Attr, Cat, Change, Flag, If, Input,
                        Need, Not, Or, Saturate, Str, Sub, Sum, SumGains, Times, Under, Var, activation_gain, claim,
                        present, present_, str_eq)
from . import term
from .rules import Transfer


def parts(t):
    """A selected sum, optionally divided by the sum of those same scores."""
    match t:
        case term.Co(fn="mul", args=(term.Ein(args=(a, v)) as total,
                                    term.Co(fn="mul", args=(term.Const(labels=()) as scale, term.Fac())))):
            pass
        case _:
            return None
    axis = eps = None
    match a:
        case term.Co(fn="div", args=(w, term.Co(fn="add", args=(
                term.Red(how="sum", over=(axis,), arg=u), term.Const(labels=()) as eps)))) if u is w:
            a = w
    match a:
        case term.Co(fn="mul", args=(s, term.Sel(finite=False) as sel)):
            n = sel.along
            if (axis is not None and n != axis or n.sort != term.FEATURE
                    or s.labels[-1:] != (n,) or v.labels[:len(s.labels)] != s.labels
                    or any(lab.sort == term.FEATURE for lab in s.labels[:-1])
                    or total.labels != tuple(lab for lab in v.labels if lab != n)):
                return None
            if sel.arg is s:
                return s, v, sel, axis is not None, eps, scale
            match sel.arg:
                case term.Co(fn="add", args=(x, term.Buf(labels=(bias,)))) if x is s and bias == n:
                    return s, v, sel, axis is not None, eps, scale
    return None


def matches(normalize, parts_):
    return (all(isinstance(a, term.Input) for a in parts_[:2])
            and (normalize is None or normalize == parts_[3]))


def applies(op, parts_):
    from ..primitives.route import selection_count
    scores, _, sel, normalized, floor, scale = parts_
    return (matches(op.attrs["normalize"], parts_) and sel.labels == scores.labels
            and sel.along.dim == op.inputs[0].dims[0]
            and sel.executed_k == selection_count(op) and sel.k == op.attrs["top"]
            and sel.k - sel.along.dim.size == op.attrs["exposure_scale"]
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


def _stated(self, op, assumptions=None):
    from ..primitives.route import (weights_split, selection_flips, spreads, product_read, trained_router,
                                    update_stated,
                                    UNCORRELATED_OWN_CHANGES, ALIGNED_ROUTED_PRODUCT, SELECTION_BIAS,
                                    SELECTED_MEAN_CENTERING, NORMALIZER_EPS)
    # the weights' change splits on member-private values at the init reading (`WEIGHTS`)
    split = weights_split(op, assumptions)
    flips = selection_flips(op, assumptions)         # the flip term (`FLIP`): its upper side rests on these, `decided`
    return (spreads(op) + self.assumes
            + ((UNCORRELATED_OWN_CHANGES,) if op.attrs["member_values"] else ())
            + ((ALIGNED_ROUTED_PRODUCT,) if product_read(op) else ())
            + ((ROUTE_MARGIN,) if flips else ())
            + ((SELECTION_BIAS,) if flips and op.attrs["selection_bias"] else ())
            + ((BOUNDARY_AVOIDANCE, RESONANT_BASE_CONSTANTS) if rules.reselects(op) else ())  # free steps re-select
            + ((ROUTER_MAXIMALITY,) if trained_router(op) else ())
            + ((ROUTER_OWN_DESCENT,) if split else ())
            + ((SELECTED_MEAN_CENTERING,) if op.attrs["normalize"] and not op.attrs["eps"] else ())
            + ((NORMALIZER_EPS,) if op.attrs["eps"] else ())
            + (() if assumptions is None else update_stated(op, assumptions, split)))


def _upstream(self, op, d, optimizer):
    """Where untouched rows vanish against trained scores, ordering their ties needs a second scale."""
    from ..assumptions import Decided, Decision, TWO_SCALE_SELECTION
    from ..exponents import ONE
    from ..primitives.route import row_keeping_use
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


def selected(s, v):
    from ..primitives.route import UNCORRELATED_MEMBERS

    def pull(g):
        yield from s.pull(D_SCORES)
        yield from v.pull(D_VALUES)
    return Transfer(FORWARD, DELTA, pull, (UNCORRELATED_MEMBERS, BALANCED_EXPOSURE, PRODUCT_CHANGE_MOMENTS),
                   stated=_stated, ranks=s.value.index, upstream=_upstream)
