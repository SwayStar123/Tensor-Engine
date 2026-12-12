"""Read the same stacked values used as normalized keys, optionally after appending a partial write."""
from .. import rules
from ..assumptions import COEFFICIENT_GRADIENT_INDEPENDENCE
from ..primitives.depth_read import KEY_EPS, ORTHOGONAL_KEYS, QUERY_UPDATE, RANDOM_QUERY
from . import contractions, fold, matrix, normalise, term
from .rules import Transfer, summary
from .program import Reading
from ..rulelang import (DX, INIT_COHERENT, NOTHING, ONE_, TRAINING, UPDATE, X, Absent, Acting, Cat, Do, Each, Expr,
                        If, Item, Let, MaxOf, Need, Or, PropagationGain, Ref, Require, Str, Sub, Sum, SumGains, Term,
                        UpdateGains, Under, Var, aligned_gain, claim, param_part, present, present_)

SOURCES = Need(Var("stack_depth"), "the depth stack's sources")      # entries mixed (the in-block partial sum adds one)
RANDOM = Var("sigma")               # the query's random part (absent: zero init)
WEIGHT = claim("DEPTHMIX_UNIFORM_WEIGHTS", sources=SOURCES)    # each source's weight at a zero query
PARTIAL = Each(Item("input"), first=1)        # the in-block partial sum, if any (the builder gives a read one or two inputs)
CHANGED = present_(Each(Item("change")))
# the stack's state over n, the partial at 1/n: exact at a zero query (claims.DEPTHMIX_UNIFORM_WEIGHTS); a random
# query's logits sum over the features (CLT) and must be O(1), so every weight is within a constant of 1/n
# (claims.DEPTHMIX_SPREAD_WEIGHTS (1)); over near-orthogonal entries, at most a width's worth, their spread re-weights
# them within a constant of the state over n (`RANDOM_QUERY`)
MEAN = Cat(Sum(X, WEIGHT), Each(Sum(Item("input"), WEIGHT), first=1))
FORWARD = If(Absent(RANDOM), MEAN, Do(
    Require(Sum(RANDOM, Term(claim("SUM_OF_MEAN_PLUS_NOISE", size=Var("output_size"), mean=ONE_, noise=ONE_), 1, 2)),
            "{name}: the mixture's logits are O(1) at init"), MEAN))


def logit_read(dls: Expr) -> Expr:
    """sum_s dalpha_s v_s for each logit change in ``dls`` (every one must be O(1)): dalpha ~ dl / n
    (claims.DEPTHMIX_SPREAD_WEIGHTS) times the sources summed as the stack's state at its trained scale
    (`QUERY_UPDATE`), the partial sum's at its trained scale too."""
    return Let("dl", dls, Do(Require(Ref("dl"), "{name}: the mixture's logits change by O(1) per step"),
                             Sum(present("DEPTHMIX_SPREAD_WEIGHTS", dl=Ref("dl"), sources=SOURCES),
                                 Cat(X, DX, PARTIAL, Each(Item("change"), first=1)))))


# The logit change of the query: its update on the unit keys as a readout's update on its input (a pseudo-query's scalar
# output makes every flat update rank one regardless of its use count), its init and grown parts on a changed key. A key
# is its source RMS-normalised, so a changed source moves it by at most the unit scale, whatever the source's own change.
DELTA = Let(
    "gains", UpdateGains(Var("output_size"), ONE_, Str("structure"), matrix.DENSE_POSITIONS, NOTHING),
    Let("key_gain", PropagationGain(Var("output_size"), ONE_, Var("share")),
        # sum_s alpha_s dv_s over the entries (the state's change over n) and the partial sum, then the weights'
        # change; the query's init and grown parts act on the sources' changes
        Cat(Sum(DX, WEIGHT), Each(Sum(Item("change"), WEIGHT), first=1),
            Acting(Cat(logit_read(Sum(UPDATE, Ref("gains"))),
                       logit_read(If(CHANGED, Sum(param_part("sigma"), Ref("key_gain")), NOTHING)),
                       logit_read(If(CHANGED, Sum(param_part("grown"), Ref("gains")), NOTHING))),
                   init=(1,), grown=(2,), decorrelates=True))))


FEATURES = Var("output_size")


def source_read(features: Expr, entries: Expr | None = None) -> Expr:
    """The query's gradient sum_s alpha_s (g . (v_s - h)) u_s: g . v_s (alpha_s's gradient) sums over the features as
    ``features``; weighted 1/n, the entries sum to the scale the solver reads the stack at (`STATE_DIRECTION`) times
    ``entries``, the partial sum is one more source."""
    return Sum(MaxOf(Cat(X if entries is None else Sum(X, entries), PARTIAL)), features, WEIGHT)


# The keys' matrix U (features x sources) acting on its own transpose's product, sum_s (g . u_s) u_s = U U^T g, over
# its CLT sum over the sources: 1, or (sources / features)^1/2 where the keys' mean term leads (`ORTHOGONAL_KEYS`)
KEYS = Sub(PropagationGain(SOURCES, FEATURES, ONE_), Term(SumGains(SOURCES, "independent"), 0, 1))
# coherent in training (or at a coherent init); independent at init over the sources' keys (the sources' own sum is
# the solver's reading of the stack: its pushes state `depth_push.UNCORRELATED` where untied)
GRADIENT = If(Or(INIT_COHERENT, TRAINING), source_read(aligned_gain(FEATURES, "aligned")),
              Under((ORTHOGONAL_KEYS,), source_read(
                  Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), aligned_gain(FEATURES, "independent"), FEATURES),
                  KEYS), SOURCES))


def _stated(self, op, assumptions=None):
    update = (() if assumptions is None else rules.tested_use_stated(
        rules.param_structure(op, assumptions), op.attrs["positions"], op.output.size))
    random = () if op.param.zero_init else (RANDOM_QUERY,)
    return self.default_stated(op) + random + update


def _post(self, op, d, readers):
    from ..primitives.base import floor_read
    return floor_read(op, d, readers, output=op.param.trainable or not op.param.zero_init)


def mixture():
    return Transfer(FORWARD, DELTA, lambda g: Each(Sum(g, WEIGHT)), (QUERY_UPDATE,), GRADIENT, _stated, post=_post)


def read(t, visit):
    from ..primitives.depth_stack import stack_depth
    weights, values = t.args
    parts = contractions.normalized(weights)
    if parts is None or parts[2] is not None:
        return None
    logits, axis, _ = parts
    match logits:
        case term.Ein(args=(keys, term.Move(ix=term.Bc(axis=b, extent=bs), args=(
                term.Move(ix=term.Bc(axis=p, extent=ps), args=(term.Param() as query,)) as timed,)) as batched)):
            pass
        case _:
            return None
    radial = normalise.parts(keys)
    if not radial:
        return None
    source, kind, square, gain, constant, floor, clamp = radial
    features = values.labels[3:]
    dims = tuple(l for l in features if l.sort == term.FEATURE)
    if (source is not values or kind != "rms" or gain or constant or clamp or floor.value != KEY_EPS
            or square.over != features or square.groups != 1 or axis.sort != term.ENTRIES
            or values.labels[:3] != (term.B, term.P, axis) or logits.labels != values.labels[:3]
            or t.labels != (term.B, term.P, *features) or b != bs or b != term.B or p != ps or p != term.P
            or query.labels != dims or timed.labels != (p, *dims) or batched.labels != (b, p, *dims)
            or query.slots and query.slots != tuple(("out_dims", i) for i in range(len(dims)))):
        return None
    inputs = fold.appended(values) or (values,)

    def applies(op):
        return (axis.count == stack_depth(op.inputs[0]) and op.param.out_dims == tuple(l.dim for l in dims)
                and op.attrs.get("positions") is not None)

    def build(g, name, factor, stack, *partial):
        return g.depth_read(stack, name, partial[0] if partial else None)
    return Reading(t, tuple(map(visit, inputs)), build, summary(mixture, 0), query, domain=applies)
