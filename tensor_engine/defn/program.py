"""Composition keeps a separate rule environment at every internal wire.

The existing graph interpreter handles effects, reverse traversal, gradient accumulation, hypothesis
discharge and certificates. A compound definition is not a new trusted kernel or a new opaque solver row.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from .. import core
from ..assumptions import SQUARE_KURTOSIS
from ..errors import DerivationError
from ..exponents import ONE
from ..graph import CountDAG, Dim, conv_extent, parameter_axes
from . import contractions, memo, term
from .correspondence import agrees, labelled, placed, reduction_axes
from .reads import CONSTRUCTORS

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
    negative: int | None = None
    table: bool = False
    materialize: bool = False
    carriers: frozenset = frozenset()
    arithmetic_ports: frozenset = frozenset()
    domain: Callable | None = None
    premises: tuple = ()
    positioned: bool = False  # builder reads the physical witnesses of its operand axes

    @property
    def source(self):
        return self.node if self.original is None else self.original

    def representative(self):
        return self

    def local_inputs(self):
        """Operand order of an already emitted local instruction."""
        return self.operands

    def corresponds(self, actual, op):
        return agrees(self, actual, op)

    # Share row tables while expanding, not bindings of a graph still being built.
    @memo.scope(bindings=False)
    def bind(self, graph, inputs, name, factor=ONE, *, storage=frozenset(), draws=frozenset()):
        for leaf in term.walk(self.source, auxiliary=True):
            require(type(leaf) in CONSTRUCTORS, leaf, "an execution law for this constructor")
            require(core.executor_matches(leaf), leaf, "the registered scalar executor")
            require(core.finite_literal(leaf), leaf, "finite scalar literals for a real-valued definition")
            require(labelled(leaf), leaf, "the same computation and labelled axes in the expanded definition")
            if isinstance(leaf, term.Param):
                require(leaf.differential is None, leaf, "a builder for a weighted parameter differential")
        if not storage:
            expanded, lifted = _carriers(self.source, self.carriers, self.arithmetic_ports)
            if lifted:
                from .rules import read
                return read(expanded).bind(graph, inputs, name, factor, storage=lifted, draws=self.carriers)
        from ..primitives.base import product_sources
        keys, queries = set(), set()
        # A standalone arithmetic instruction can use its own broadcast law without a sum witness.
        check_spans = core.available() or bool(graph.counts.position_extents)
        for node in term.walk(self.node):
            check_spans |= isinstance(node, (term.Ein, term.Red))
            if isinstance(node, term.Ein) and len(node.args) == 2 and (ports := contractions.roles(node)):
                if ports.key is not None:
                    keys.add(ports.key)
                if ports.query is not None:
                    queries.add(ports.query)
        values = {}
        witnesses = {}
        supports = {}

        def extent(source, value, axis):
            key = value, source.labels.index(axis), axis
            if key not in witnesses:
                witnesses[key] = _position_extent(graph, source, value, axis)
            return witnesses[key]

        resources = set()
        squares = []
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
                require(placed(x, _storage(t, keys, queries)), t, "one label per recorded physical input axis")
                values[cell] = x
                return x
            require(cell.build is not None, t, "a tensor carrier or a registered table contract")
            xs = tuple(apply(a) for a in cell.operands)
            if cell.resource is not None:
                require(cell.resource not in resources, t, "a joint action law for a repeated parameter or draw")
                resources.add(cell.resource)
                product = t.args[0] if isinstance(t, term.Co) and isinstance(t.args[1], term.Fac) else t
                if isinstance(cell.resource, term.Param) and not isinstance(product, term.Ein):
                    try:
                        axes = parameter_axes(xs[0].dims, dims(cell.resource), name)
                    except ValueError as error:
                        raise DerivationError(f"{name}: need parameter axes in the operand's physical order") from error
                    features = tuple(l for l in cell.operands[0].node.labels if l.sort == term.FEATURE)
                    labels = cell.operands[0].node.labels
                    require((not axes or labels[-len(features):] == features)
                            and tuple(features[i] for i in axes) == cell.resource.labels, t,
                            "the parameter's exact executed axis occurrences")
            label = name if key is self else f"{name}_{number}"
            number += 1
            # A single lifted resource belongs to the definition, not to the temporary broadcast wire.
            lifted_name = name if cell.resource in storage and len(storage) == 1 else label
            require(not isinstance(cell.resource, term.Param) or lifted_name not in graph.params, t,
                    "a fresh parameter for this instruction")
            # Equal scale annotations cannot rule out a singleton expansion at an entrywise join.
            entry = (isinstance(t, term.Co) and all(a.node.labels == t.labels for a in cell.operands))
            if check_spans and entry and len(xs) > 1:
                for axis in t.labels:
                    if axis.sort in (term.POSITION, term.KEY):
                        spans = {extent(a.node, x, axis) for a, x in zip(cell.operands, xs)}
                        require(len(spans) == 1, t, "matching physical positions or a broadcast adjoint")
            # With free features on both sides, output order cannot choose which sum cancels.
            dot = contractions.binary_product(t)
            ports = contractions.roles(dot) if dot is not None and cell.positioned else None
            symmetric = ports and all(block.features for block in ports.blocks()[1:])
            if isinstance(t, term.Red) or dot is not None and contractions.summed(dot):
                for x in xs:
                    source = product_sources(x, supports)
                    # A sum of squares of one subterm: nonnegative terms, read by `SUM_OF_SQUARES`.
                    if isinstance(t, term.Red) and t.how in ("sum", "mean") and source.square:
                        squares.append(SQUARE_KURTOSIS)
                        continue
                    if source.multiplied:
                        require(core.available(), t, core.UNAVAILABLE.name + ": product support separation")
                        require(source.separated, t, "a joint fourth-moment sum law for a product sharing a source")
                    require(not (symmetric or source.multiplied) or source.risk is None, t,
                            "a symmetric fixed-sum correction before reduction")
            options = ({"storage_name": lifted_name, "draw": cell.resource in draws}
                       if cell.resource in storage else {})
            if cell.positioned:
                options["extent_of"] = extent
            y = cell.build(graph, label, factor, *xs, **options)
            from ..primitives import of
            op = y.producer
            from ..primitives.base import MASKED, term_for, visible_keys
            definition = term_for(of(op), op)
            require(all(map(core.executor_matches, term.walk(definition.out))), t, "the registered scalar executor")
            # A real-valued rewrite does not extend to hidden -inf entries: check the original program instead.
            if cell is not key and any((r := visible_keys(x)) and r.hidden == MASKED for x in xs):
                require(agrees(key, definition.out, op), t, "a translation law on masked entries")
            actual = _pair_axes(cell, definition.out, keys)
            wire = cell
            if cell.negative is not None:
                # The negative edge was checked separately. Compare the composition to the original source.
                from .canonical import rebuild
                i = cell.negative
                ports = {x: term.co("neg", x) for x in actual.operands if isinstance(x, term.Input) and x.index == i}
                actual = rebuild(actual, ports)
                operands = list(cell.operands)
                operands[i], = operands[i].operands
                wire = replace(cell, operands=tuple(operands))
            require(op.inputs == xs and y.dims == dims(t) and wire.corresponds(actual, op),
                    t, "the same computation and labelled axes in the expanded definition, or a permutation law")
            from .rules import instantiate
            instantiate(op, definition.out, of(op).rule_set, requested=cell)
            # Entrywise maps and sums preserve the checked extents of surviving labels.
            if entry or cell.positioned:
                for a, x in zip(cell.operands, xs):
                    for axis in set(t.labels).intersection(a.node.labels):
                        witness = x, a.node.labels.index(axis), axis
                        if witness in witnesses:
                            witnesses[y, t.labels.index(axis), axis] = witnesses[witness]
            values[key] = y
            return y

        # A refused candidate must not leave new parameters, readers or outputs on the caller's graph.
        before = len(graph.ops)
        params, tensors, uses = graph.params.copy(), graph.tensors.copy(), graph.base_uses.copy()
        readers = [(op, op.attrs.copy(), op.own_pairs) for op in graph.ops]
        from .. import index_maps
        try:
            with index_maps.fixed_inputs(graph):
                y = apply(self)
            # A chart checks its original execution first. Also certify any folded arithmetic
            # before committing the expanded graph.
            _source_scales(self.source)
            for p in (*squares, *(p for cell in values for p in cell.premises)):
                if p not in graph.stated:
                    graph.stated.append(p)
            return y
        except Exception:
            # The incremental position pass may already have visited the provisional ops.
            index_maps.invalidate_extents(graph)
            del graph.ops[before:]
            graph.params, graph.tensors, graph.base_uses = params, tensors, uses
            for op, attrs, pairs in readers:
                op.attrs, op.own_pairs = attrs, pairs
            raise


def _source_scales(root):
    """Check literals and intervening scales before reassociation or reciprocal folding can erase them."""
    from operator import mul, neg, truediv
    from .bounds import fixed_scalar, known_scalar, precisions
    from .canonical import number
    product = {("neg", 1): neg, ("mul", 2): mul, ("div", 2): truediv}
    factors = {}
    literal = {}
    unit = None
    nodes = term.walk(root)
    products = set()
    for x in reversed(nodes):
        if isinstance(x, term.Co) and (x.fn in ("mul", "div") or x in products and x.fn == "neg"):
            products.update(x.args)
    for x in nodes:
        if (q := number(x)) is not None:
            literal[x] = q
        elif (isinstance(x, term.Co) and (apply := product.get((x.fn, len(x.args)))) is not None
              and (x.fn != "neg" or x in products)
              and (x.fn == "neg" or any(a in literal or a in factors for a in x.args))):
            for arg in x.args:
                if arg in literal and arg not in factors:
                    q = literal[arg]
                    require(fixed_scalar(q), x, "a certified nonzero constant scale")
                    factors[arg] = tuple(precisions(float(q)))
            if unit is None:
                unit = tuple(precisions(1.))
                require(unit, x, "execution precisions for the source scale")
            args = (factors.get(a, unit) for a in x.args)
            factors[x] = tuple(apply(*values) for values in zip(*args, strict=True))
            require(all(known_scalar(v.item()) for v in factors[x]), x, "a certified nonzero constant scale")


def scaled_shifts(nodes):
    """Mark shifts with a formal port factor, without expanding products of sums."""
    ports = set()
    for x in nodes:
        if isinstance(x, term.Input) or any(a in ports for a in x.operands):
            ports.add(x)
    scaled = set()
    for x in reversed(nodes):
        if not isinstance(x, term.Co) or x.fn not in ("add", "sub", "mul"):
            continue
        if x in scaled:
            scaled.update(x.args)
        if x.fn == "mul":
            a, b = x.args
            if a in ports:
                scaled.add(b)
            if b in ports:
                scaled.add(a)
    return {a for a in nodes if a in scaled and isinstance(a, term.Param) and a.start == term.Start.DRAW}


def _carriers(root, draws, ports):
    """Allocate storage used on several edges once. Broadcast on a zero with the output layout."""
    # Allocation uses the original edges and the binding's draw policy; canonicalisation may fuse those edges.
    from collections import Counter
    from .canonical import rebuild
    nodes = term.walk(root)
    uses = Counter(a for x in nodes for a in term.children(x) if isinstance(a, term.Param))
    needed = {a for a, count in uses.items() if count > 1 or a in draws}
    for x in nodes:
        if isinstance(x, term.Co):
            needed.update(a for a in x.args if isinstance(a, term.Param)
                          and (x.fn == "sub" or x.labels != root.labels and set(x.labels) == set(root.labels)))
    # References inside a summary cut are not independent arithmetic uses of its storage.
    needed.intersection_update(ports)
    if not needed:
        return root, frozenset()
    carrier = next((v for v in nodes if isinstance(v, term.Input) and v.labels == root.labels), None)
    mapped = {}
    for x in nodes:
        if x in needed:
            require(carrier is not None and set(x.labels) <= set(carrier.labels) and x.start == term.Start.DRAW, x,
                    "an input carrying the shared parameter axes and a draw initialization")
            mapped[x] = term.co("add", term.Const(carrier.labels, 0., like=carrier), x)
        elif any(a in mapped for a in term.children(x)):
            require(isinstance(x, term.Co) and x.fn in ("add", "sub", "mul", "div", "neg") and x.attr is None, x,
                    "a pointwise use of the shared parameter")
            updated = rebuild(x, mapped)
            mapped[x] = term.co(updated.fn, *updated.args)
    require(mapped[root].labels == root.labels, root, "unchanged output axes for the shared parameter")
    return mapped[root], frozenset(needed)


def arithmetic(t, args):
    """Bind tensor ports or inline leaves. The same constructor handles arbitrary producers."""
    from .bounds import fixed_scalar
    from .rules import edge
    from .canonical import canonical, number
    fn = t.fn
    a, b = args
    signed_port = None
    if fn == "sub":
        # Lower the negative edge as its own canonical instruction, with the usual wire check.
        if number(b.node) is not None:
            b = Reading(term.Const((), -b.node.value))
        else:
            port = term.Input(b.node.labels, 0)
            negative = canonical(term.co("neg", port))
            coefficient = negative.args[-1]
            source = term.co("neg", b.source)
            b = replace(arithmetic(replace(negative, args=(b.source, coefficient)), (b, Reading(coefficient))),
                        original=source)
            signed_port = 1
            if number(a.node) is not None:
                a, b = b, a
                signed_port = 0
        fn = "add"
    elif isinstance(a.node, term.Param) and (b.build is not None or isinstance(b.node, term.Input)):
        a, b = b, a
    leaf = b.node
    inline = b.build is None and isinstance(leaf, (term.Param, term.Const, term.Buf, term.Fac))
    operands = (a,) if inline else (a, b)
    resource = leaf if isinstance(leaf, term.Param) else None

    def build(g, name, factor, *xs, storage_name=None, draw=False):
        x = xs[0]
        if not inline:
            require(a.node.labels == b.node.labels, t, "matching axes on pointwise tensor ports")
            return (g.add if fn == "add" else g.mul)(*xs, name)
        if resource is not None:
            if fn == "add":
                require(leaf.start == term.Start.DRAW, leaf, "a non-draw additive initialization law for this start")
                axes = dims(leaf)
                require(not axes or x.dims[-len(axes):] == axes, leaf, "a storage law for non-trailing bias axes")
                # Only a multiplicative use needs a draw. Carrier allocation does not change a shift's zero start.
                return g.bias(x, name, axes, zero_init=not draw, param_name=storage_name)
            require(leaf.start == term.Start.ONES, leaf, "a diagonal initialization law for this start")
            return g.gain(x, name, dims(leaf))
        if isinstance(leaf, term.Fac):
            require(fn == "mul", t, "a multiplicative use of the output factor")
            return g.scale(x, factor, name)
        require(number(leaf) is not None, t, "a fixed scalar or a registered table contract")
        # Disappearing shifts use the unit-only chart, never ordinary offset attainment.
        require(fixed_scalar(leaf.value), t, "a certified nonzero constant scale")
        if fn == "add":
            return g.offset(x, name, value=leaf.value)
        return g.scale(x, ONE, name, base_factor=leaf.value)

    materialize = resource is not None and fn == "mul" and resource.start == term.Start.DRAW
    return Reading(t, operands, build, edge(fn, leaf if inline else None), resource,
                   negative=signed_port, materialize=materialize)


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
                "a fixed floor and an ungrouped trailing feature statistic")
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


def _input_axis(extent):
    return isinstance(extent, tuple) and extent[:1] == ("input",)


def _growth(g, extent):
    """A recorded extent's growth law: O(1) when finite; an input axis's, recorded with its traced extent."""
    if isinstance(extent, int):
        return ONE
    return g.counts.position_extents.get(extent[1:], (None, None))[1] if _input_axis(extent) else extent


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
        expected = _growth(g, layout[axis])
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
    if layout is not None and (isinstance(layout[axis], int) or _input_axis(layout[axis])):
        require(extent == layout[axis], source, "the recorded finite extent of the physical position axis")
    finite = extent if isinstance(extent, int) or _input_axis(extent) else None
    if finite is None:
        require(extent == g.counts.seq, source, "a finite extent law for an independent position scale")
    growth = _growth(g, extent)
    require(is_mono(growth) and expected == growth, source, "the recorded growth law of the physical position axis")
    return growth, finite


def contraction(product, ports, scaled):
    """Bind the role counts to a shipped sum. Correspondence checks the actual axis incidences."""
    from .run import is_run
    require(all(sum(map(is_run, a.labels)) <= 1 for a in product.args), product,
            "at most one variable-width position axis per operand")
    over = tuple(l.dim for l in ports.over if l.sort == term.FEATURE)
    require(all(over), product, "a feature count for the summed axes")
    require(over or not scaled, product, "a scaled key sum law")

    def build(g, name, factor, a, b, *, extent_of):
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
                queries, _ = extent_of(ports.left, a, ports.query)
                options.update(queries=queries, key_count=extent)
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


def key_counts(t, logits, key, scores, extent_of):
    """Keys, queries and the finite key count of a key normalization. A produced pair's come from its producers
    (`pair_count`); unproduced scores' from their own physical layout, read by the term's query and key labels."""
    from ..primitives.base import visible_keys
    if scores.producer is not None:
        return None, None, pair_count(t, scores)
    positions = [l for l in logits.labels if l.sort == term.POSITION]
    require(len(positions) == 1 and visible_keys(scores) is None, t,
            "a single query axis with unrestricted key visibility")
    queries, _ = extent_of(logits, scores, positions[0])
    keys, extent = extent_of(logits, scores, key)
    return keys, queries, extent


def pair_count(t, scores):
    """Collect declarations under PAIR_DOMAIN, not a proof of runtime shape or broadcast compatibility."""
    from ..primitives import of
    from ..primitives.base import key_position_count, own_counts, pair_query_scale, visible_keys
    missing = "producer key and query counts for every contributing pair port"
    checked = memo.table(pair_count)
    lengths = memo.table(CountDAG).setdefault(pair_count, CountDAG())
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
                sizes = (lengths.join(parts),)
            require(sizes and all(n == sizes[0] for n in sizes), t, "a common finite key count")
            keys, queries = next(iter(domains))
            require(pair_query_scale(op, queries) == queries, t, missing)
            checked[x] = keys, queries, sizes[0]
            continue
        require(all(term.leading(a) == (term.B, term.P) for a in op.inputs), t,
                "a pair contraction layout with one position axis per operand")
        counts = own_counts(op)
        require(counts.queries is not None, t, missing)
        checked[x] = counts.keys, counts.queries, lengths.read(key_position_count(op))
    return lengths.emit(checked[scores][2])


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
        from .selection import matching_positions
        require(matching_positions(s, v, g.counts), t,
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
    from .scan import certified_memory

    def build(g, name, factor, *xs):
        eq = transition.equation
        by_port = dict(zip(eq.at, xs, strict=True))
        decay = by_port.get(transition.decay)
        strength = by_port.get(transition.strength)
        memory = certified_memory(t, tuple(by_port[x] for x in t.at), g.counts, decay)
        return g.delta_rule(by_port[transition.probe], by_port[transition.key], by_port[transition.value],
                            decay, strength, name, memory=memory, erase=transition.erase)
    return build


def step(fn):
    return lambda g, name, factor, x: g.step(x, fn, name)


def mask(t, law, per):
    def build(g, name, factor, x):
        require(law.factor is None and not law.attention_layout, t, "a fixed Bernoulli probability")
        return g.dropout(x, law.rate, name, ratio=ONE, per=per)
    return build
