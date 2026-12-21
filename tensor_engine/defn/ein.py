"""Binary Ein: multiply locally, then reduce the labels absent at each destination.

Count holes denote products of axis occurrences (not dimension names). Only after checking
the emitted term's incidence can we bind them to rule-language size expressions.
"""
from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cache

from .. import claims, rulelang as r
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, SPREAD_ATTENTION,
                           UNCORRELATED_SUMMED_COORDINATES, VALUE_INDEPENDENCE, VALUES_GRADIENT_INDEPENDENCE)
from ..claims import attention, attention_scale, elementwise, streammix, sums
from . import contractions, term


@dataclass(frozen=True)
class Count(r.Expr):
    """Product of axis occurrences on a local port, including the empty product."""
    port: int
    axes: tuple[int, ...]

    def labels(self, inputs):
        return tuple(inputs[self.port].labels[i] for i in self.axes)


def count_of(port, source, labels):
    selected = set(labels)
    return Count(port.index, tuple(i for i, label in enumerate(source.labels) if label in selected))


@dataclass(frozen=True, eq=False)
class Application(r.Expr):
    """Match the mathematical declaration, independently of the executable wire's export."""
    law: claims.Claim
    args: tuple
    present: bool = False


def apply(law, **args):
    return Application(law, tuple(args.items()))


def delta(**args):
    return Application(elementwise.MUL_DELTA, tuple(args.items()), True)


@dataclass(frozen=True, eq=False)
class Common(r.Expr):
    """The relative common component of a sum of correlated terms."""
    e: r.Expr


def common_part(size, how):
    return Common(r.EffectiveCount(size, how))


def trained_common(count):
    return r.If(r.TRAINING, common_part(count, "aligned"), common_part(count, r.Str("value_independence")))


def _feature_sum(size, coherent, independent):
    """Multiply gains on disjoint blocks: LLN on the coherent subset, CLT on its complement."""
    aligned = r.COHERENT_SIZE
    return r.If(r.INIT_COHERENT, r.Sum(coherent(aligned), r.SumGains(r.Sub(size, aligned), "independent")),
                independent(size))


def _fixed_sum_change(a, b, change, gain):
    """A coefficient change with fixed sums acts only on the deviation from a copy."""
    axis = "copy_axis"
    full = r.Sum(change, r.Ref("gain"))
    through_values = r.Sum(delta(a=a.value, b=b.value, db=b.change), r.Ref("gain"))

    def centred(seen):
        correction = Application(streammix.FIXED_SUM_ANNIHILATION, (("change", a.change), ("deviation", seen)), True)
        return r.Cat(through_values, r.Sum(correction, r.Ref("gain")))

    fixed = r.If(r.str_eq(r.Str("channel"), "deviation"),
                 r.If(r.DeviatingAlong(axis), centred(b.change), full),
                 r.If(r.OnCopies(b.value.index, axis), centred(r.Deviation(b.value.index, axis, r.NOTHING)), full))
    return r.Let("gain", gain, r.If(r.FixedSums(a.value.index, axis), fixed, full))


def coefficient_sum(g, other, factor, count, *, collapse=False):
    """The other port's free coordinates, including a broadcast key if present."""
    mean = r.Sum(other, common_part(count, r.Str("gradient_coherence")))
    if factor is None:
        product = apply(attention.ATTEND_BACKWARD_PROBS, grad=g, count=count, noise=other, mean=mean)
    else:
        product = apply(streammix.COEFFICIENT_GRADIENT, grad=g, count=count, mean=mean, noise=other, factor=factor)
    if collapse:
        product = r.MaxOf(product)
    return r.init_under((UNCORRELATED_SUMMED_COORDINATES,),
                       r.Under((COEFFICIENT_GRADIENT_INDEPENDENCE,), product, count), count)


def _average(p, v, keys, logits):
    """Conditionally common part plus noise. With shared sources, read the overlap or the coherent bound."""
    overlap = r.Var("across_overlap")
    shared = r.If(r.Absent(overlap), common_part(keys, "aligned"),
                  apply(attention_scale.ATTENTION_SCORE_SCALE_MOMENT, common=Common(r.Var("across_effective_count")),
                        logits=logits, overlap=overlap))
    mean = r.Sum(v.value, r.If(r.COHERENT_AVERAGE, shared, common_part(keys, r.Str("value_independence"))))
    return r.Prune(apply(attention.ATTEND_MEAN_PLUS_NOISE, size=keys, weight=p.value, noise=v.value, mean=mean))


def _feature_value(a, b, size, outer):
    """The same coherent/orthogonal split under the moment law of the retained coordinates."""
    if outer:
        def score(law):
            return lambda n: apply(law, a=a.value, b=b.value, size=n, factor=r.K)
        coherent = score(attention.CONTRACT_SELF_DIAGONAL)
        independent = score(attention.CONTRACT_INIT_FORWARD)
    else:
        def weighted(law):
            return lambda n: apply(law, size=n, weight=a.value, x=b.value, factor=r.K)
        coherent = weighted(streammix.WEIGHTED_SUM_COHERENT)
        independent = weighted(streammix.WEIGHTED_SUM_ORTHOGONAL)
    init = _feature_sum(size, coherent, independent)
    # Only an outer position product contains its whole self-diagonal.
    return r.If(r.Flag("same_inputs"), coherent(size), init) if outer else init


def _change(a, b, size, keys, coefficient):
    if keys:
        return r.averaged_product_delta(a.value, a.change, b.value, b.change, size, delta=delta)
    change = delta(a=a.value, da=a.change, b=b.value, db=b.change)
    gain = r.activation_gain(size)
    if coefficient:
        return _fixed_sum_change(a, b, change, r.Sum(gain, r.K))
    return r.Sum(change, gain, r.K)


def _position_sum(g, other, count, position):
    law = attention.CONTRACT_BACKWARD_KEYS if position.sort == term.KEY else attention.CONTRACT_BACKWARD_QUERIES
    return apply(law, grad=g, factor=r.K, count=count, noise=other, mean=r.Sum(other, trained_common(count)))


def _value_sum(g, weight, count, queries):
    if queries:
        product = apply(attention.ATTEND_BACKWARD_VALUES, weight=weight, count=count, noise=g,
                        mean=r.Sum(g, trained_common(count)))
    else:
        local = apply(streammix.WEIGHTED_SUM_VJP, grad=g, weight=weight, factor=r.K)
        product = r.Sum(local, r.aligned_gain(count, r.Str("gradient_coherence")))
    return r.Under((VALUES_GRADIENT_INDEPENDENCE,), product, count)


def _pull_block(g, other, count, block, *, coefficient, averaged):
    """Free label contributions: position row, target fan, or Cartesian coefficient sum."""
    if block.pair:
        position, = block.pair
        return _position_sum(g, other, count, position)
    if coefficient:
        return coefficient_sum(g, other, None if averaged else r.K, count)
    return _value_sum(g, other, count, block.rows)


def transfer(ports):
    """Each absent coordinate contributes once, to just one of the three Cartesian products."""
    from . import key_sum
    from .rules import Transfer, _port
    operands = ports.left, ports.right
    a, b = map(_port, range(len(operands)))
    bound, free_values, targets = ports.blocks()
    size = count_of(a.value, ports.left, bound.labels)
    averaged = bool(bound.rows)
    outer = free_values.pair + targets.pair

    def pull(g):
        for target, other, source, block, coefficient in (
                (a, b, ports.right, free_values, True), (b, a, ports.left, targets, False)):
            count = count_of(other.value, source, block.labels)
            yield from target.pull(_pull_block(g, other.value, count, block,
                                               coefficient=coefficient, averaged=averaged))

    # Rule-language auxiliary inputs follow the local tensor ports.
    value = (_average(a, b, size, r.Input(len(operands))) if averaged else _feature_value(a, b, size, outer))
    change = _change(a, b, size, averaged, not outer)
    assumes = (PRODUCT_CHANGE_MOMENTS,)
    reader = contractions.paired_premises if outer else contractions.weighted_premises
    if averaged:
        assumes = (SPREAD_ATTENTION, *assumes, VALUE_INDEPENDENCE)
        reader = key_sum.score_stated
    return Transfer(value, change, pull, assumes, stated=reader, reads_logits=averaged)


def _same_law(actual, expected):
    return (actual is expected or isinstance(actual, claims.Claim)
            and replace(actual, name=expected.name, used_by=expected.used_by) == expected)


def unify(actual, pattern):
    """Unify whole programs, recording each count use for checking against the actual term."""
    from ..rulelang.semantics import declaration
    bindings = []

    @cache
    def same(a, b):
        if isinstance(b, Count) and isinstance(a, r.Expr):
            bindings.append((a, b))
            return True
        if isinstance(b, Application):
            return (type(a) is r.Claim and _same_law(declaration(a), b.law)
                    and a.present == b.present and same(a.args, b.args))
        if isinstance(b, Common):
            return (type(a) is r.Scale and _same_law(declaration(a), sums.EQUICORRELATED_SUM)
                    and a.term == 0 and a.name == "effective" and same(a.e, b.e))
        if type(a) is not type(b):
            return False
        if a is b:
            return True
        if isinstance(a, tuple):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if is_dataclass(a):
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return a == b

    if same(actual, pattern):
        return tuple(bindings)
    return None
