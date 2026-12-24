"""Binary Ein: multiply locally, then reduce the labels absent at each destination.

Count holes denote products of axis occurrences (not dimension names). Only after checking
the emitted term's incidence can we bind them to rule-language size expressions.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from functools import cache, partial

from .. import claims, rulelang as r
from ..assumptions import (COEFFICIENT_GRADIENT_INDEPENDENCE, PRODUCT_CHANGE_MOMENTS, SPREAD_ATTENTION, Stated,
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


def projection(node):
    """The same claim projection as the shared rule-language constructor."""
    from ..rulelang.semantics import declaration
    if isinstance(node, Common):
        reference = r.common_part(r.ONE_, "aligned")
        return sums.EQUICORRELATED_SUM, reference.term, reference.name, node.e
    return declaration(node), node.term, node.name, node.e


def common_part(size, how):
    return Common(r.EffectiveCount(size, how))


def trained_common(count):
    return r.If(r.TRAINING, common_part(count, "aligned"), common_part(count, r.Str("value_independence")))


def _feature_sum(size, coherent, independent):
    """Multiply gains on disjoint blocks: LLN on the coherent subset, CLT on its complement."""
    aligned = r.COHERENT_SIZE
    return r.If(r.INIT_COHERENT, r.Sum(coherent(aligned), r.SumGains(r.Sub(size, aligned), "independent")),
                independent(size))


@dataclass(frozen=True)
class FixedAxis:
    """An occurrence binder for every copy-sensitive guard of a reduction."""
    count: Count

    def matches(self, op, name, inputs):
        axes = self.count.labels(inputs)
        if len(axes) != 1:
            return op.attrs.get(name) is None
        axis, = axes
        attrs = (axis.attr,) if axis.attr and isinstance(axis.attr[0], str) else axis.attr
        return (name, 0) in attrs and op.attrs.get(name) == axis.dim


def copy_change(weight, moved, values, dvalues, gain, full, through_values, axis):
    """Fixed sums act only on deviations. This correction belongs to a coefficient edge."""

    def centred(seen):
        correction = Application(streammix.FIXED_SUM_ANNIHILATION, (("change", moved), ("deviation", seen)), True)
        return r.Cat(through_values, r.Sum(correction, r.Ref("gain")))

    fixed = r.If(r.str_eq(r.Str("channel"), "deviation"),
                 r.If(r.DeviatingAlong(axis), centred(dvalues), full),
                 r.If(r.OnCopies(values.index, axis), centred(r.Deviation(values.index, axis, r.NOTHING)), full))
    return r.Let("gain", gain, r.If(r.FixedSums(weight.index, axis), fixed, full))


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


def key_value(p, v, keys, logits, independent, overlap_gain):
    """The common part plus the noise; independent is the common gain without shared sources."""
    overlap = r.Var("across_overlap")
    shared = r.If(r.Absent(overlap), common_part(keys, "aligned"),
                  apply(attention_scale.ATTENTION_SCORE_SCALE_MOMENT, common=overlap_gain, logits=logits,
                        overlap=overlap))
    mean = r.Sum(v, r.If(r.COHERENT_AVERAGE, shared, independent))
    return r.Prune(apply(attention.ATTEND_MEAN_PLUS_NOISE, size=keys, weight=p, noise=v, mean=mean))


def pair_moments(a, b, size):
    """The largest entry of a retained position product includes the self diagonal."""
    def value(law):
        return lambda n: apply(law, a=a, b=b, size=n, factor=r.K)
    coherent = value(attention.CONTRACT_SELF_DIAGONAL)
    split = _feature_sum(size, coherent, value(attention.CONTRACT_INIT_FORWARD))
    return r.If(r.Flag("same_inputs"), coherent(size), split)


def weighted_moments(a, b, size):
    def value(law):
        return lambda n: apply(law, size=n, weight=a, x=b, factor=r.K)
    return _feature_sum(size, value(streammix.WEIGHTED_SUM_COHERENT), value(streammix.WEIGHTED_SUM_ORTHOGONAL))


def position_sum(g, other, count, sort):
    law = attention.CONTRACT_BACKWARD_KEYS if sort == term.KEY else attention.CONTRACT_BACKWARD_QUERIES
    return apply(law, grad=g, factor=r.K, count=count, noise=other, mean=r.Sum(other, trained_common(count)))


def query_sum(g, weight, count):
    product = apply(attention.ATTEND_BACKWARD_VALUES, weight=weight, count=count, noise=g,
                    mean=r.Sum(g, trained_common(count)))
    return r.Under((VALUES_GRADIENT_INDEPENDENCE,), product, count)


def target_sum(g, weight, count):
    local = apply(streammix.WEIGHTED_SUM_VJP, grad=g, weight=weight, factor=r.K)
    product = r.Sum(local, r.aligned_gain(count, r.Str("gradient_coherence")))
    return r.Under((VALUES_GRADIENT_INDEPENDENCE,), product, count)


def emit(expr):
    """Serialize a ground law into the static rule language. Keep named count subterms shared."""
    @cache
    def visit(node):
        if isinstance(node, Application):
            return r.Claim(node.law.name.upper(), tuple((k, visit(v)) for k, v in node.args), node.present)
        if isinstance(node, Common):
            law, index, name, arg = projection(node)
            return r.Scale(law.name.upper(), name, visit(arg), index)
        if isinstance(node, (r.Sum, r.Cat)):
            parts = tuple(map(visit, node.parts))
            return node if parts == node.parts else type(node)(*parts)
        if isinstance(node, (r.If, r.Under, r.Prune, r.MaxOf, r.Let)):
            changes = {}
            for f in fields(node):
                v = getattr(node, f.name)
                if isinstance(v, r.Expr) and (child := visit(v)) is not v:
                    changes[f.name] = child
            if changes:
                return replace(node, **changes)
        return node
    return visit(expr)


def transfer(ports):
    """Fold free-axis actions into the duals, then apply the bound-axis law to the product."""
    from . import key_sum
    from .rules import Transfer, _port
    operands = ports.left, ports.right
    a, b = map(_port, range(len(operands)))
    # A Cartesian sum is taken once per destination, even for an empty (unit) fibre.
    primal, left, right = ports.blocks()
    factor = r.K if primal.features else None
    duals = []
    for block, source, port, other in ((left, ports.right, a, b.value), (right, ports.left, b, a.value)):
        count = count_of(other, source, block.labels)
        if block.pair:
            position, = block.pair
            reduce = partial(position_sum, other=other, count=count, sort=position.sort)
        elif block.rows:
            reduce = partial(query_sum, weight=other, count=count)
        elif source is ports.coefficient:
            reduce = partial(target_sum, weight=other, count=count)
        else:
            reduce = partial(coefficient_sum, other=other, count=count, factor=factor)
        duals.append((port, reduce))

    def pull(g):
        for target, reduce in duals:
            yield from target.pull(reduce(g))

    size = count_of(a.value, ports.left, primal.labels)
    if primal.rows:
        logits = r.Input(len(operands))
        value = key_value(a.value, b.value, size, logits, common_part(size, r.Str("value_independence")),
                          Common(r.Var("across_effective_count")))
        change = r.row_product_delta(a.value, a.change, b.value, b.change, size, delta=delta)
        assumes = (SPREAD_ATTENTION, PRODUCT_CHANGE_MOMENTS, VALUE_INDEPENDENCE)
        return Transfer(value, change, pull, assumes, stated=key_sum.score_stated, reads_logits=True)

    # Feature sums share a gain. Only a coefficient edge admits the fixed-sum correction.
    product = delta(a=a.value, da=a.change, b=b.value, db=b.change)
    gain = r.activation_gain(size)
    if ports.coefficient is None:
        value = pair_moments(a.value, b.value, size)
        reader = contractions.paired_premises
        change = r.Sum(product, gain, r.K)
    else:
        value = weighted_moments(a.value, b.value, size)
        reader = contractions.weighted_premises
        moved = delta(a=a.value, b=b.value, db=b.change)
        change = copy_change(a.value, a.change, b.value, b.change, r.Sum(gain, r.K),
                             r.Sum(product, r.Ref("gain")), r.Sum(moved, r.Ref("gain")), FixedAxis(size))
    return Transfer(value, change, pull, (PRODUCT_CHANGE_MOMENTS,), stated=reader)


def symbols():
    """Intern all declaration fields, including non-comparing premise fields, once per DAG.
    Claim export and caller names are not part of the mathematical reading.
    """
    codes, visited = {}, {}

    def symbol(x):
        if id(x) in visited:
            return visited[id(x)][1]
        if isinstance(x, type):
            payload = x
        elif is_dataclass(x):
            data = replace(x, name="", used_by="") if isinstance(x, claims.Claim) else x
            payload = tuple(symbol(getattr(data, f.name)) for f in fields(data))
        elif isinstance(x, tuple):
            payload = tuple(map(symbol, x))
        elif isinstance(x, Mapping):
            payload = frozenset((symbol(k), symbol(v)) for k, v in x.items())
        else:
            payload = x
        code = codes.setdefault((type(x), payload), len(codes))
        visited[id(x)] = x, code
        return code

    return symbol


def unify(actual, pattern):
    """Unify whole programs, recording each count use for checking against the actual term."""
    from ..rulelang.semantics import declaration
    bindings = []
    axes, seen = {}, {}
    symbol = symbols()

    def same(a, b):
        key = id(a), id(b)
        if key in seen:
            return True
        seen[key] = a, b
        if isinstance(b, FixedAxis) and isinstance(a, str):
            bindings.append((a, b))
            return axes.setdefault(b, a) == a
        if isinstance(b, Count) and isinstance(a, r.Expr):
            bindings.append((a, b))
            return True
        if isinstance(b, Application):
            return (type(a) is r.Claim and symbol(declaration(a)) == symbol(b.law)
                    and a.present == b.present and same(a.args, b.args))
        if isinstance(b, Common):
            if type(a) is not r.Scale:
                return False
            actual, *args = projection(a)
            expected, *required = projection(b)
            return symbol(actual) == symbol(expected) and same(tuple(args), tuple(required))
        if isinstance(a, r.RuleSet) and isinstance(b, r.RuleSet):
            # Compare the claim program, not the generating transfer (absent on hand programs).
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(r.RuleSet) if f.name != "source")
        if type(a) is not type(b):
            return False
        if a is b:
            return True
        if isinstance(a, Stated):
            return symbol(a) == symbol(b)
        if isinstance(a, tuple):
            return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
        if is_dataclass(a):
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return a == b

    if same(actual, pattern):
        return tuple(bindings)
    return None
