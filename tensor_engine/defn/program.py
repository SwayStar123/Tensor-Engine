"""Composition keeps a separate rule environment at every internal wire.

The existing graph interpreter handles effects, reverse traversal, gradient accumulation, hypothesis
discharge and certificates. A compound definition is not a new trusted kernel or a new opaque solver row.
"""
from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .. import core
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Dim, conv_extent, graph_inputs, parameter_axes
from . import contractions, memo, term
from .correspondence import agrees, labelled, placed, reduction_axes

if TYPE_CHECKING:
    from .rules import Transfer


def require(ok, node, missing):
    if not ok:
        fn = f"({node.fn})" if isinstance(node, term.Co) else ""
        labels = ", ".join(l.name for l in node.labels)
        raise DerivationError(f"{type(node).__name__}{fn}[{labels}]: need {missing}")


def dims(t):
    return tuple(l.dim for l in t.labels if l.sort == term.FEATURE)


def _sources(graph, x):
    from ..primitives.base import random_sources
    return (random_sources(x) | {("input", t.source) for t in graph_inputs([x])}
            | {("param", op.param.name) for op in graph.upstream_ops([x]) if op.param is not None})


@dataclass(frozen=True, eq=False)
class Reading:
    """One local transfer and its operand readings. A builder binds all local claims to their actual inputs."""
    node: term.Term
    operands: tuple[Reading, ...] = ()
    build: Callable | None = None
    transfer: Transfer | None = None
    resource: term.Term | None = None
    original: term.Term | None = None
    domain: Callable | None = None
    premises: tuple = ()

    @property
    def source(self):
        return self.node if self.original is None else self.original

    def representative(self):
        return self

    @memo.scope()
    def bind(self, graph, inputs, name, factor=ONE):
        for leaf in term.walk(self.source):
            require(core.executor_matches(leaf), leaf, "the registered scalar executor")
            require(core.finite_literal(leaf), leaf, "finite scalar literals for a real-valued definition")
            require(labelled(leaf), leaf, "the same computation and labelled axes in the expanded definition")
        values = {}
        resources = set()
        number = 0

        def apply(cell):
            nonlocal number
            if cell in values:
                return values[cell]
            key = cell
            cell = cell.representative()
            t = cell.node
            require(core.executor_matches(t), t, "the registered scalar executor")
            if isinstance(t, term.Input):
                source = cell.source
                require(isinstance(source, term.Input) and source.index == t.index and source.labels == t.labels
                        and source.one_hot == t.one_hot, t, "the same input port as the source")
                require(0 <= t.index < len(inputs), t, f"input {t.index}")
                x = inputs[t.index]
                require(graph.tensors.get(x.name) is x and x.dims == dims(t), t, "matching graph input dimensions")
                require(placed(x, t), t, "one label per recorded physical input axis")
                values[cell] = x
                return x
            xs = tuple(apply(a) for a in cell.operands)
            if cell.resource is not None:
                require(cell.resource not in resources, t, "a joint action law for a repeated parameter or draw")
                resources.add(cell.resource)
                product = t.args[0] if isinstance(t, term.Co) and isinstance(t.args[1], term.Fac) else t
                if isinstance(cell.resource, term.Param) and not isinstance(product, term.Ein):
                    axes = parameter_axes(xs[0].dims, dims(cell.resource), name)
                    features = tuple(l for l in cell.operands[0].node.labels if l.sort == term.FEATURE)
                    labels = cell.operands[0].node.labels
                    require((not axes or labels[-len(features):] == features)
                            and tuple(features[i] for i in axes) == cell.resource.labels, t,
                            "the parameter's exact executed axis occurrences")
            label = name if key is self else f"{name}_{number}"
            number += 1
            require(not isinstance(cell.resource, term.Param) or label not in graph.params, t,
                    "a fresh parameter for this instruction")
            y = cell.build(graph, label, factor, *xs)
            from ..primitives import of
            op = y.producer
            from ..primitives.base import MASKED, term_for, visible_keys
            definition = term_for(of(op), op)
            require(all(map(core.executor_matches, term.walk(definition.out))), t, "the registered scalar executor")
            # A real-valued rewrite does not extend to hidden -inf entries: check the original program instead.
            if cell is not key and any((r := visible_keys(x)) and r.hidden == MASKED for x in xs):
                require(agrees(key, definition.out, op), t, "a translation law on masked entries")
            require(op.inputs == xs and y.dims == dims(t) and agrees(cell, definition.out, op),
                    t, "the same computation and labelled axes in the expanded definition")
            from .rules import instantiate
            instantiate(op, definition.out, of(op).rule_set, requested=cell)
            values[key] = y
            return y

        # A refused candidate must not leave new parameters, readers or outputs on the caller's graph.
        before = len(graph.ops)
        params, tensors, uses = graph.params.copy(), graph.tensors.copy(), graph.base_uses.copy()
        readers = [(op, op.attrs.copy(), op.own_pairs) for op in graph.ops]
        try:
            result = apply(self)
            for cell in values:
                graph.stated.extend(p for p in cell.premises if p not in graph.stated)
            return result
        except Exception:
            del graph.ops[before:]
            graph.params, graph.tensors, graph.base_uses = params, tensors, uses
            for op, attrs, pairs in readers:
                op.attrs, op.own_pairs = attrs, pairs
            raise


def product(t):
    def build(g, name, factor, x, y):
        require(_sources(g, x).isdisjoint(_sources(g, y)), t,
                "a joint fourth-moment bound for a product sharing a source")
        return g.mul(x, y, name)
    return build


def activation(fn):
    def build(g, name, factor, x):
        key, sep, value = fn.partition("@")
        if sep:
            from ..activations import ACTIVATIONS
            option = ACTIVATIONS[key].parameter.option
            return g.act(x, key, name, **{option: float(value)})
        return g.act(x, key, name)
    return build


def projection(t, parts):
    _, kind, square, gain, fixed, floor, clamp = parts
    constant = fixed.value if fixed is not None else 1.
    eps = floor if clamp else floor.value

    def build(g, name, factor, x):
        over = tuple(l.dim for l in square.over)
        require(not callable(eps) and not callable(constant) and square.groups == 1
                and all(over) and square.arg.labels[-len(over):] == square.over, t,
                "a fixed floor and a trailing feature statistic")
        return g.norm(x, name, gain=gain is not None, over=over, gain_dims=dims(gain) if gain else None,
                      kind=kind, eps=eps, clamp=clamp, constant_gain=constant)
    return build


def matmul(product, scaled, frames):
    a, w = product.args

    def build(g, name, factor, x):
        outputs = tuple(l for l in product.labels if l not in a.labels)
        summed = contractions.summed(product)
        require(w.labels == outputs + summed, product, "a transposed parameter use with a declared source")
        out = tuple(l.dim for l in outputs)
        if frames:
            axes = tuple(ix.axis for ix in frames)
            require(all(ix.axis.sort == term.POSITION and ix.axis == ix.window and not ix.reverse
                        and ix.mode == "zeros" and ix.lo == ix.hi and ix.fill == 0 for ix in frames)
                    and a.labels == (term.B, *summed[:-1], *axes, summed[-1])
                    and product.labels == (term.B, *outputs, *axes)
                    and len(outputs) == 1 and len(summed) == 2 and (not scaled or factor == ONE),
                    product, "an unscaled channel-first convolution with symmetric windows")
            tap = summed[-1].dim
            sizes = tuple(ix.kernel.extent if isinstance(ix.kernel, Dim) else ix.kernel for ix in frames)
            require(all(isinstance(n, int) and n > 0 for n in sizes) and tap.extent == math.prod(sizes), a,
                    "a fixed kernel extent matching the tap label")
            layout = x.physical_layout
            require(layout is not None and len(layout) == len(frames) + 2 and layout[:2] == ("batch", summed[0].dim),
                    a, "a recorded channel-first input layout")
            y = g.conv(x, out, tap, name)
            spatial = {"kernel_size": sizes}
            for key, field, default in (("padding", "lo", 0), ("stride", "stride", 1), ("dilation", "dilation", 1)):
                values = tuple(getattr(ix, field) for ix in frames)
                if any(v != default for v in values):
                    spatial[key] = values
            y.producer.attrs["spatial"] = spatial
            positions = []
            for n, ix, size in zip(layout[2:], frames, sizes):
                same = ix.stride == 1 and 2 * ix.lo == ix.dilation * (size - 1)
                positions.append(n if same else conv_extent(n, size, ix.stride, ix.lo, ix.dilation))
            y.layout = ("batch", out[0], *positions)
            return y
        require(a.labels[-len(summed):] == summed and product.labels == a.labels[:-len(summed)] + outputs,
                product, "a matrix contraction on trailing coordinates")
        return g.linear(x, out, name, over=tuple(l.dim for l in summed), scale=factor if scaled else ONE)
    return build


def reduction(t):
    def build(g, name, factor, x):
        axes = reduction_axes(t)
        if all(l.sort == term.POSITION for l in t.over):
            return g.position_reduce(x, name, axes=axes, operation=t.how)
        require(all(l.sort == term.FEATURE for l in t.over), t, "a homogeneous reduction axis")
        return g.feature_reduce(x, tuple(l.dim for l in t.over), dims(t), name, t.how, axes, False)
    return build


def movement(t):
    def build(g, name, factor, *xs):
        args = t.args
        match t.ix:
            case term.Bc(axis=lab, extent=n) if lab.sort == term.FEATURE and len(xs) == 1:
                require(lab not in args[0].labels and t.labels.count(lab) == 1
                        and tuple(k for k in t.labels if k != lab) == args[0].labels
                        and (n == lab.dim or n == lab.dim.extent), t, "a broadcast of the declared extent")
                features = [l for l in t.labels if l.sort == term.FEATURE]
                return g.expand(xs[0], dims(t), name, new=(features.index(lab),))
            case term.Radix(axes=(), outs=()) if len(xs) == 1 and set(args[0].labels) == set(t.labels):
                return g.reshape(xs[0], dims(t), name, order=tuple(args[0].labels.index(l) for l in t.labels))
            case term.Radix(axes=axes, outs=outs, extents=extents) if len(xs) == 1:
                require(args[0].labels == (term.B, term.P, *axes) and t.labels == (term.B, term.P, *outs)
                        and (not extents or extents == dims(t)), t, "a feature regroup with verified extents")
                return g.reshape(xs[0], dims(t), name)
            case term.Cat(out=axis, axes=axes) if axis.sort == term.FEATURE:
                require(len(axes) == len(xs) and all(tuple(axis if l == src else l for l in a.labels) == t.labels
                                                       for a, src in zip(args, axes)), t,
                        "a disjoint concatenation on one labelled feature")
                return g.concat(list(xs), dims(t), name)
        require(False, t, f"an adjoint multiplicity law for {type(t.ix).__name__}")
    return build


def _length(root, joins):
    """Emit a flat sum of leaf counts. Propagate multiplicities backwards once per join, not once per path."""
    if root not in joins:
        return root
    uses = Counter({root: 1})
    for node in reversed(joins):
        if node in uses:
            copies = uses.pop(node)
            for part in joins[node]:
                uses[part] += copies
    terms = [expr if n == 1 else ("mul", n, expr) for expr, n in uses.items()]
    return terms[0] if len(terms) == 1 else ("add", *terms)


def pair_count(t, scores):
    """Collect declarations under PAIR_DOMAIN, not a proof of runtime shape or broadcast compatibility."""
    from ..primitives import of
    from ..primitives.base import contracted_pairs, key_position_count, visible_keys
    missing = "producer key and query counts for every contributing pair port"
    checked, joins = memo.table(pair_count), memo.table(_length)
    intern = memo.table((pair_count, _length))
    pending = [(scores, False)]
    while pending:
        x, done = pending.pop()
        if x in checked:
            continue
        op = x.producer
        require(op is not None, t, missing)
        require(visible_keys(x) is None, t, "a masked moment law for the finite query domain and joint visibility")
        primitive = of(op)
        if not primitive.contracts_pairs(op):
            require(primitive.pair_inputs(op), t, missing)
            if not done:
                pending.append((x, True))
                pending.extend((a, False) for a in op.inputs)
                continue
            domains = {checked[a][:2] for a in op.inputs}
            require(len(domains) == 1, t, "uniform key and query counts across joined or selected domains")
            sizes = tuple(checked[a][2] for a in op.inputs)
            definition = memo.term_for(primitive, op)
            require(definition is not None, t, "a finite key-domain map")
            out = definition.out
            require(not any(isinstance(y, term.Move) and y is not out for y in term.walk(out)),
                    t, "a finite key count through a nested index map")
            if isinstance(out, term.Move):
                require(isinstance(out.ix, term.Cat) and all(isinstance(a, term.Input) for a in out.args),
                        t, "a finite key count through this index map")
                require(out.ix.out.sort == term.KEY, t, "a finite query count through this join")
                parts = tuple(sizes[a.index] for a in out.args)
                # Repeated constructions of the same length share a token, even on different tensors.
                length = intern.setdefault(parts, object())
                joins[length] = parts
                sizes = (length,)
            require(sizes and all(n == sizes[0] for n in sizes), t, "a common finite key count")
            checked[x] = (*next(iter(domains)), sizes[0])
            continue
        require(all(term.leading(a) == (term.B, term.P) for a in op.inputs), t,
                "a pair contraction layout with one position axis per operand")
        counts = contracted_pairs(x)
        require(counts is not None and counts.queries is not None, t, missing)
        checked[x] = counts.keys, counts.queries, key_position_count(op)
    emitted = contracted_pairs(scores)
    require(emitted is not None and checked[scores][:2] == (emitted.keys, emitted.queries), t, missing)
    return _length(checked[scores][2], joins)


def selected(t, parts):
    scores, _, sel, normalize, floor, multiplier = parts
    eps = floor.value if normalize else 0.
    scale = multiplier.constant.value

    def build(g, name, factor, s, v):
        from ..primitives.base import MASKED, visible_keys
        require(not any((r := visible_keys(x)) and (r.hidden == MASKED or r.pairs is None) for x in (s, v)),
                t, "finite selection operands even outside the gathered support")
        require(len(v.dims) >= 2, t, "a selection law for scalar member values")
        # A gather takes its complete leading shape from the indices, unlike a broadcasting Ein.
        left, right = s.physical_layout, v.physical_layout
        require(left is not None and right is not None and None not in left
                and left[-len(s.dims):] == s.dims and right[-len(v.dims):] == v.dims
                and left[:-len(s.dims)] == right[:-len(v.dims)], t,
                "matching executed score and value positions or a broadcast adjoint law")
        k = sel.executed_k
        require(sel.arg is scores, t, "a ranking correspondence for an external selection bias")
        require(isinstance(eps, (int, float)) and isinstance(scale, (int, float))
                and isinstance(k, (int, Dim, term.ScaledCount)),
                t, "a supported selection count and a fixed score scale")
        base = k.base_size if isinstance(k, term.ScaledCount) else k if isinstance(k, int) else None
        try:
            return g.route(s, v, sel.along.dim, k if isinstance(k, Dim) else sel.k, name, normalize=normalize,
                           top_base_size=base, eps=eps, scale=factor if multiplier.fused else ONE, base_scale=scale)
        except ValueError as error:
            require(False, t, f"valid selection parameters: {error}")
    return build


def unroll(t, transition):
    def build(g, name, factor, *xs):
        args = dict(zip(transition.slots, xs))
        return g.delta_rule(args["q"], args["k"], args["v"], args.get("decay"), args.get("beta"), name,
                            memory=t.memory, erase=transition.erase)
    return build


def shift(t, w):
    def build(g, name, factor, x):
        require(isinstance(w, term.Param), t, "a storage declaration for an indexed parameter")
        return g.bias(x, name, dims(w))
    return build


def constant(t, c, op, scaled=False):
    def build(g, name, factor, x):
        require(isinstance(c, term.Const) and not c.labels and isinstance(c.value, (int, float)), t,
                "a fixed scalar or a registered table contract")
        if op == "add":
            return g.offset(x, name, value=c.value)
        require(c.value != 0, t, "a nonzero constant multiplier")
        return g.scale(x, factor if scaled else ONE, name, base_factor=c.value if op == "mul" else 1 / c.value)
    return build


def mask(t, law, per):
    def build(g, name, factor, x):
        require(law.factor is None and not law.attention_layout, t, "a fixed Bernoulli probability")
        return g.dropout(x, law.rate, name, ratio=ONE, per=per)
    return build
