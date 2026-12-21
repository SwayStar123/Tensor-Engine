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


def _average(p, v, keys):
    """Conditionally common part plus noise. With shared sources, read the overlap or the coherent bound."""
    overlap = r.Var("across_overlap")
    shared = r.If(r.Absent(overlap), common_part(keys, "aligned"),
                  apply(attention_scale.ATTENTION_SCORE_SCALE_MOMENT, common=Common(r.Var("across_effective_count")),
                        logits=r.Input(2), overlap=overlap))
    mean = r.Sum(v.value, r.If(r.COHERENT_AVERAGE, shared, common_part(keys, r.Str("value_independence"))))
    value = r.Prune(apply(attention.ATTEND_MEAN_PLUS_NOISE, size=keys, weight=p.value, noise=v.value, mean=mean))
    return value, r.averaged_product_delta(p.value, p.change, v.value, v.change, keys, delta=delta)


def _feature_product(a, b, size, diagonal):
    """A retained outer pair adds a diagonal; a coefficient product admits fixed-sum cancellation."""
    def value(law):
        if diagonal:
            return lambda n: apply(law, a=a.value, b=b.value, size=n, factor=r.K)
        return lambda n: apply(law, size=n, weight=a.value, x=b.value, factor=r.K)

    coherent = value(attention.CONTRACT_SELF_DIAGONAL if diagonal else streammix.WEIGHTED_SUM_COHERENT)
    independent = value(attention.CONTRACT_INIT_FORWARD if diagonal else streammix.WEIGHTED_SUM_ORTHOGONAL)
    init = _feature_sum(size, coherent, independent)
    change = delta(a=a.value, da=a.change, b=b.value, db=b.change)
    gain = r.activation_gain(size)
    if diagonal:
        init = r.If(r.Flag("same_inputs"), coherent(size), init)
        return init, r.Sum(change, gain, r.K), contractions.paired_premises
    return init, _fixed_sum_change(a, b, change, r.Sum(gain, r.K)), contractions.weighted_premises


def _adjoint(g, other, count, position, factor, coefficient):
    """Multiply by the opposite operand and sum over its free coordinates."""
    if position is not None:
        mean = trained_common(count)
        if factor is None:
            product = apply(attention.ATTEND_BACKWARD_VALUES, weight=other, count=count, noise=g, mean=r.Sum(g, mean))
            return r.Under((VALUES_GRADIENT_INDEPENDENCE,), product, count)
        law = attention.CONTRACT_BACKWARD_KEYS if position.sort == term.KEY else attention.CONTRACT_BACKWARD_QUERIES
        return apply(law, grad=g, factor=factor, count=count, noise=other, mean=r.Sum(other, mean))
    if coefficient:
        return coefficient_sum(g, other, factor, count)
    product = apply(streammix.WEIGHTED_SUM_VJP, grad=g, weight=other, factor=factor)
    gain = r.aligned_gain(count, r.Str("gradient_coherence"))
    return r.Under((VALUES_GRADIENT_INDEPENDENCE,), r.Sum(product, gain), count)


def transfer(ports):
    from . import key_sum
    from .rules import Transfer, _port
    a, b = _port(0), _port(1)
    bound, left, right = ports.reductions()
    size = count_of(a.value, ports.left, bound)
    # A key broadcast over a per-position coefficient is a copy in its VJP, not an outer pair.
    positions = {ports.query, ports.key} if ports.query is not None else set()
    retained = positions.difference(bound)
    factor = None if ports.key in bound else r.K

    def pull(g):
        for target, other, source, free in ((a, b, ports.right, left), (b, a, ports.left, right)):
            count = count_of(other.value, source, free)
            position = next((l for l in free if l in retained), None)
            yield from target.pull(_adjoint(g, other.value, count, position, factor, target is a))

    assumes = (PRODUCT_CHANGE_MOMENTS,)
    if ports.key in bound:
        value, change = _average(a, b, size)
        assumes = (SPREAD_ATTENTION, *assumes, VALUE_INDEPENDENCE)
        reader = key_sum.score_stated
    else:
        value, change, reader = _feature_product(a, b, size, ports.key in retained)
    return Transfer(value, change, pull, assumes, stated=reader, reads_logits=ports.key in bound)


def _same_law(actual, expected):
    return (actual is expected or isinstance(actual, claims.Claim)
            and replace(actual, name=expected.name, used_by=expected.used_by, statement=expected.statement) == expected)


def unify(actual, pattern):
    """Unify whole programs, recording each count use for checking against the actual term."""
    bindings = []

    @cache
    def same(a, b):
        if isinstance(b, Count) and isinstance(a, r.Expr):
            bindings.append((a, b))
            return True
        if isinstance(b, Application):
            return (type(a) is r.Claim and _same_law(a.law, b.law)
                    and a.present == b.present and same(a.args, b.args))
        if isinstance(b, Common):
            return (type(a) is r.Scale and _same_law(a.law, sums.EQUICORRELATED_SUM)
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
