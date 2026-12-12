"""Composition keeps a separate rule environment at every internal wire.

The existing graph interpreter handles effects, reverse traversal, gradient accumulation, hypothesis
discharge and certificates. A compound definition is not a new trusted kernel or a new opaque solver row.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Dim, conv_extent, graph_inputs, parameter_axes
from . import contractions, term
from .correspondence import agrees, labelled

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

    @property
    def source(self):
        return self.node if self.original is None else self.original

    def bind(self, graph, inputs, name, factor=ONE):
        for leaf in term.walk(self.source):
            require(labelled(leaf), leaf, "the same computation and labelled axes in the expanded definition")
            if isinstance(leaf, term.Param):
                require(leaf.differential is None, leaf, "a builder for a weighted parameter differential")
        values = {}
        resources = set()
        number = 0

        def apply(cell):
            nonlocal number
            if cell in values:
                return values[cell]
            t = cell.node
            if isinstance(t, term.Input):
                require(0 <= t.index < len(inputs), t, f"input {t.index}")
                x = inputs[t.index]
                require(graph.tensors.get(x.name) is x and x.dims == dims(t), t, "matching graph input dimensions")
                layout = x.physical_layout
                require(layout is not None and len(layout) == len(t.labels)
                        and len(set(t.labels)) == len(t.labels)
                        and term.laid_out(x, tuple(l for l in t.labels if l.sort == term.FEATURE)) == t.labels,
                        t, "one label per recorded physical input axis")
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
            label = name if cell is self else f"{name}_{number}"
            number += 1
            require(not isinstance(cell.resource, term.Param) or label not in graph.params, t,
                    "a fresh parameter for this instruction")
            y = cell.build(graph, label, factor, *xs)
            from ..primitives import of
            op = y.producer
            definition = of(op).defn(op)
            require(op.inputs == xs and y.dims == dims(t) and definition is not None and agrees(cell, definition.out, op),
                    t, "the same computation and labelled axes in the expanded definition")
            from .rules import instantiate
            instantiate(op, definition.out, of(op).rule_set, requested=cell)
            values[cell] = y
            return y

        # A refused candidate must not leave new parameters, readers or outputs on the caller's graph.
        before = len(graph.ops)
        params, tensors, uses = graph.params.copy(), graph.tensors.copy(), graph.base_uses.copy()
        readers = [(op, op.attrs.copy(), op.own_pairs) for op in graph.ops]
        try:
            return apply(self)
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


def matmul(product, scaled):
    a, w = product.args

    def build(g, name, factor, x):
        outputs = tuple(l for l in product.labels if l not in a.labels)
        summed = contractions.summed(product)
        require(w.labels == outputs + summed, product, "a transposed parameter use with a declared source")
        out = tuple(l.dim for l in outputs)
        if isinstance(a, term.Move) and isinstance(a.ix, term.Aff):
            ix = a.ix
            require(ix.axis == ix.window == term.P and ix.tap == summed[-1] and not ix.reverse
                    and a.args[0].labels == (term.B, *summed[:-1], term.P)
                    and product.labels == (term.B, *outputs, term.P)
                    and len(outputs) == 1 and len(summed) == 2 and ix.mode == "zeros"
                    and ix.lo == ix.hi and ix.fill == 0 and not isinstance(ix.kernel, tuple)
                    and (not scaled or factor == ONE), product,
                    "an unscaled channel-first convolution with a symmetric window")
            tap = ix.tap.dim
            require(tap.extent is not None and (ix.kernel == tap or ix.kernel == tap.extent), a,
                    "a fixed kernel extent matching the tap label")
            y = g.conv(x, out, tap, name)
            spatial = {"kernel_size": (tap.extent,)}
            for key, value, default in (("padding", ix.lo, 0), ("stride", ix.stride, 1), ("dilation", ix.dilation, 1)):
                if value != default:
                    spatial[key] = (value,)
            y.producer.attrs["spatial"] = spatial
            layout = x.physical_layout
            require(layout is not None and len(layout) == 3 and layout[:2] == ("batch", summed[0].dim),
                    a, "a recorded channel-first input layout")
            same = ix.stride == 1 and 2 * ix.lo == ix.dilation * (tap.extent - 1)
            size = layout[2] if same else conv_extent(layout[2], tap.extent, ix.stride, ix.lo, ix.dilation)
            y.layout = ("batch", out[0], size)
            return y
        require(a.labels[-len(summed):] == summed and product.labels == a.labels[:-len(summed)] + outputs,
                product, "a matrix contraction on trailing coordinates")
        return g.linear(x, out, name, over=tuple(l.dim for l in summed), scale=factor if scaled else ONE)
    return build


def reduction(t):
    def build(g, name, factor, x):
        axes = tuple(t.arg.labels.index(l) for l in t.over)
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


def selected(t, parts):
    scores, _, sel, normalize, floor, multiplier = parts
    eps = floor.value if normalize else 0.
    scale = multiplier.value

    def build(g, name, factor, s, v):
        k = sel.executed_k
        require(sel.arg is scores and isinstance(eps, (int, float)) and isinstance(scale, (int, float))
                and isinstance(k, (int, Dim)) and dims(parts[1]) and dims(parts[1])[0] == sel.along.dim,
                t, "a supported selection count and a fixed score scale")
        return g.route(s, v, sel.along.dim, k if isinstance(k, Dim) else ONE, name, normalize=normalize,
                       top_base_size=k if isinstance(k, int) else None, eps=eps, scale=factor, base_scale=scale)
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
        require(isinstance(law.rate, (int, float)) and not law.attention_layout, t, "a fixed Bernoulli probability")
        return g.dropout(x, law.rate, name, ratio=ONE, per=per)
    return build
