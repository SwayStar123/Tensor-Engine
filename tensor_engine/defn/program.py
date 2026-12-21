"""Composition keeps a separate rule environment at every internal wire.

The existing graph interpreter handles effects, reverse traversal, gradient accumulation, hypothesis
discharge and certificates. A compound definition is not a new trusted kernel or a new opaque solver row.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ..errors import DerivationError
from ..exponents import ONE
from ..graph import Dim, conv_extent, parameter_axes
from . import contractions, term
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
    positioned: bool = False  # builder reads the physical witnesses of its operand axes
    apart: bool = False       # product without an independent joint-moment premise

    @property
    def source(self):
        return self.node if self.original is None else self.original

    def bind(self, graph, inputs, name, factor=ONE):
        for leaf in term.walk(self.source):
            require(labelled(leaf), leaf, "the same computation and labelled axes in the expanded definition")
        keys, queries, positions = set(), set(), set()
        for node in term.walk(self.node):
            if isinstance(node, term.Ein) and len(node.args) == 2 and (ports := contractions.roles(node)):
                for arg in node.args:
                    positions.update(l for l in arg.labels if l.sort in (term.POSITION, term.KEY))
                if ports.key is not None:
                    keys.add(ports.key)
                if ports.query is not None:
                    queries.add(ports.query)
        values = {}
        witnesses = {}
        supports = {}
        products = set()

        def extent(source, value, axis):
            key = value, source.labels.index(axis), axis
            if key not in witnesses:
                witnesses[key] = _position_extent(graph, source, value, axis)
            return witnesses[key]

        resources = set()
        number = 0

        def apply(cell):
            nonlocal number
            if cell in values:
                return values[cell]
            t = cell.node
            if isinstance(t, term.Input):
                source = cell.source
                require(isinstance(source, term.Input) and source.index == t.index and source.labels == t.labels
                        and source.one_hot == t.one_hot, t, "the same input port as the source")
                require(0 <= t.index < len(inputs), t, f"input {t.index}")
                x = inputs[t.index]
                require(graph.tensors.get(x.name) is x and x.dims == dims(t), t, "matching graph input dimensions")
                require(placed(x, _storage(t, keys, queries)), t, "one label per recorded physical input axis")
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
            # Equal scale annotations cannot rule out a singleton expansion at an entrywise join.
            entry = (isinstance(t, term.Co) and not positions.isdisjoint(t.labels)
                     and all(a.node.labels == t.labels for a in cell.operands))
            if entry:
                for axis in t.labels:
                    if axis.sort in (term.POSITION, term.KEY):
                        spans = {extent(a.node, x, axis) for a, x in zip(cell.operands, xs)}
                        require(len(spans) == 1, t, "matching physical positions or a broadcast adjoint")
            if cell.apart:
                from .. import core
                from ..primitives.base import product_sources
                require(core.available(), t, core.UNAVAILABLE.name + ": product support separation")
                from . import evidence
                samples = [product_sources(x, supports) for x in xs]
                require(evidence.proves("apart", *evidence.supports(*(s for s, _, _ in samples))), t,
                        "a joint fourth-moment bound for a product sharing a source")
                products.add(cell)
            if any(child in products for child in cell.operands):
                products.add(cell)
                if isinstance(t, term.Red):
                    from ..primitives.base import product_sources
                    from . import evidence
                    for x in xs:
                        _, ancestors, fixed = product_sources(x, supports)
                        # No absence of cancellation is inferred through a map. An upstream
                        # fixed sum anywhere on the support needs a stronger joint reading.
                        require(evidence.proves("apart", *evidence.supports(ancestors, fixed)), t,
                                "a symmetric fixed-sum correction before reduction")
            options = dict(extent_of=extent) if cell.positioned else {}
            y = cell.build(graph, label, factor, *xs, **options)
            from ..primitives import of
            op = y.producer
            from ..primitives.base import term_for
            definition = term_for(of(op), op)
            actual = _pair_axes(cell, definition.out, keys)
            require(op.inputs == xs and y.dims == dims(t) and agrees(cell, actual, op),
                    t, "the same computation and labelled axes in the expanded definition, or a permutation law")
            from .rules import instantiate
            instantiate(op, definition.out, of(op).rule_set, requested=cell)
            # Entrywise maps and sums preserve the checked extents of surviving labels.
            if entry or cell.positioned:
                for a, x in zip(cell.operands, xs):
                    for axis in set(t.labels).intersection(a.node.labels):
                        key = x, a.node.labels.index(axis), axis
                        if key in witnesses:
                            witnesses[y, t.labels.index(axis), axis] = witnesses[key]
            values[cell] = y
            return y

        # A refused candidate must not leave new parameters, readers or outputs on the caller's graph.
        before = len(graph.ops)
        params, tensors, uses = graph.params.copy(), graph.tensors.copy(), graph.base_uses.copy()
        readers = [(op, op.attrs.copy(), op.own_pairs) for op in graph.ops]
        from .. import index_maps
        try:
            with index_maps.fixed_inputs(graph):
                return apply(self)
        except Exception:
            # The incremental position pass may already have visited the provisional ops.
            index_maps.invalidate_extents(graph)
            del graph.ops[before:]
            graph.params, graph.tensors, graph.base_uses = params, tensors, uses
            for op, attrs, pairs in readers:
                op.attrs, op.own_pairs = attrs, pairs
            raise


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


# Erase pair roles at storage and restore them at entrywise wires without moving or merging axis occurrences.
def _storage(port, keys, queries):
    """Query and key counts are local to the contraction, not stored position metadata."""
    if keys.isdisjoint(port.labels) and queries.isdisjoint(port.labels):
        return port
    return replace(port, labels=tuple(replace(l, sort=term.POSITION, count=None)
                                      if l in keys or l in queries else l for l in port.labels))


def _pair_axes(cell, actual, keys):
    """An entrywise instruction stores both members of a pair as positions."""
    from .canonical import rebuild
    labels = cell.source.labels
    if not keys or not isinstance(actual, term.Co) or len(actual.labels) != len(labels):
        return actual
    roles = {a: replace(a, sort=term.KEY) for a, b in zip(actual.labels, labels)
             if a.sort == term.POSITION and b in keys}
    if not roles:
        return actual
    nodes = {}
    for x in term.walk(actual):
        if not isinstance(x, (term.Input, term.Co, term.Fac, term.Const)) or x.labels and x.labels != actual.labels:
            return actual
        nodes[x] = replace(rebuild(x, nodes), labels=tuple(roles.get(l, l) for l in x.labels))
    return nodes[actual]


def _position_extent(g, source, value, label):
    """Read the extent of this axis occurrence, not just its annotation or the graph default."""
    from ..exponents import is_mono
    from ..index_maps import extents
    from ..primitives.base import contracted_pairs, weights_logits
    from ..primitives.keymask import score_axes

    axis = source.labels.index(label)
    layout = value.physical_layout
    if layout is None:
        # Only the query and key occurrences of an unplaced pair have a position witness.
        lead = term.leading(value, pairwise=True)
        require(axis < len(lead) and lead[axis].sort == label.sort and
                label == next(l for l in source.labels if l.sort == label.sort), source,
                "a physical extent for the carried position of this pair")
        value = weights_logits(value) or value
        pairs = contracted_pairs(value)
        axes = score_axes(g, value)
        require(pairs is not None and axes is not None, source, "a pair with known physical query and key extents")
        query_extent, key_extent = axes
        expected, extent = (pairs.keys, key_extent) if label.sort == term.KEY else (pairs.queries, query_extent)
    else:
        require(len(layout) == len(source.labels), source, "one physical extent per position label")
        expected = ONE if isinstance(layout[axis], int) else layout[axis]
        # IndexMap transports the primary position only. Other positions need their own witness.
        primary = term.laid_out(value, term.features(value.dims), layout=layout)
        if primary[axis] == term.P:
            # A projection copies growth into the layout, not the finite input-axis witness.
            span = extents(g, building=True).get(value)
            require(span is not None, source, "an index map for this position")
            extent = span.axis
        else:
            extent = layout[axis]
            require(isinstance(extent, int), source, "a finite extent for a secondary carried position")
    if layout is not None and isinstance(layout[axis], int):
        require(extent == layout[axis], source, "the recorded finite extent of the physical position axis")
    if isinstance(extent, int):
        growth, finite = ONE, extent
    elif isinstance(extent, tuple) and extent[:1] == ("input",):
        _, growth = g.counts.position_extents.get(extent[1:], (None, None))
        finite = extent
    else:
        require(extent == g.counts.seq, source, "a finite extent law for an independent position scale")
        growth, finite = extent, None
    require(is_mono(growth) and expected == growth, source, "the recorded growth law of the physical position axis")
    return growth, finite


def key_row(source, key):
    """The normalizer and the contraction it reads use the same physical key count."""
    def build(g, name, factor, scores, *, extent_of):
        from ..primitives.base import visible_keys
        positions = [l for l in source.labels if l.sort == term.POSITION]
        require(len(positions) == 1 and visible_keys(scores) is None, source,
                "a single query axis with unrestricted key visibility")
        query, = positions
        queries, _ = extent_of(source, scores, query)
        keys, extent = extent_of(source, scores, key)
        return g.softmax(scores, name, mask="none", keys=keys, queries=queries, key_count=extent)
    return build


def contraction(product, ports, scaled):
    """Bind the role counts to a shipped sum. Correspondence checks the actual axis incidences."""
    from .run import is_run
    require(all(sum(map(is_run, a.labels)) <= 1 for a in product.args), product,
            "at most one variable-width position axis per operand")
    over = tuple(l.dim for l in ports.over if l.sort == term.FEATURE)
    require(all(over), product, "a feature count for the summed axes")
    require(over or not scaled, product, "a scaled key sum law")

    def build(g, name, factor, a, b, *, extent_of):
        from .. import core
        require(core.available(), product, "verified contraction moments or a stated joint law")
        options = dict(scale=factor if scaled else ONE) if over else {}
        for axis in set(ports.left.labels).intersection(ports.right.labels):
            if axis.sort == term.POSITION:
                require(extent_of(ports.left, a, axis) == extent_of(ports.right, b, axis),
                        product, "the same physical extent for a carried position, or a broadcast adjoint")
        if ports.key is not None:
            if ports.query is None:
                # The broadcast must insert its singleton on the executed pair layout's key.
                lead = term.leading(b, pairwise=True)
                require(tuple(l.sort for l in lead) == tuple(l.sort for l in ports.right.labels
                                                             if l.sort != term.FEATURE), product,
                        "key insertion at the executed broadcast axis")
            keys, extent = extent_of(ports.right, b, ports.key)
            if ports.query is not None:
                queries, query_extent = extent_of(ports.left, a, ports.query)
                options.update(queries=queries, key_count=extent)
                if ports.attends:
                    options.update(query_count=query_extent)
            if ports.attends:
                require(extent_of(ports.left, a, ports.key) == (keys, extent), product,
                        "the same physical key extent in both factors")
            if not ports.scores:
                from ..primitives import softmax
                from ..primitives.base import ZERO, visible_keys
                pairs = a if ports.attends else b
                if pairs.physical_layout is None or visible_keys(pairs) is not None:
                    shown = softmax.pairs_of(g, pairs, None, None, ZERO)
                    require(shown.keys == keys and (not ports.attends or shown.queries == queries), product,
                            "a visible-key sum law for restricted pairs")
            options["keys"] = keys
        try:
            # Lower the bound axis and any outer position product, never search declarations for a rule.
            if ports.attends:
                return g.attend(a, b, name, **options)
            if ports.scores:
                return g.contract(a, b, over, name, **options)
            return g.mix(a, b, over, name, **options)
        except ValueError as exc:
            require(False, product, f"a contraction kernel for these feature axes: {exc}")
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


def selected(t, parts):
    scores, _, sel, normalize, floor, multiplier = parts
    eps = floor.value if normalize else 0.
    scale = multiplier.value

    def build(g, name, factor, s, v):
        k = sel.executed_k
        require(sel.arg is scores and isinstance(eps, (int, float)) and isinstance(scale, (int, float))
                and isinstance(k, (int, Dim, term.ScaledCount)),
                t, "a supported selection count and a fixed score scale")
        base = k.base_size if isinstance(k, term.ScaledCount) else k if isinstance(k, int) else None
        return g.route(s, v, sel.along.dim, k if isinstance(k, Dim) else sel.k, name, normalize=normalize,
                       top_base_size=base, eps=eps, scale=factor, base_scale=scale)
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
