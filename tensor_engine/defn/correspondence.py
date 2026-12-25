"""Correspondence of a lowering, one wire at a time.

The local inputs of the emitted term are holes bound to the exact operand subterms already checked.
Local labels may be renamed, but their occurrences, physical order and incidences cannot change.
"""
from __future__ import annotations

from dataclasses import fields, replace

from .. import core
from ..exponents import ONE
from ..graph import Dim, total_size
from . import term
from .bounds import CountRatio, NominalCount
from .canonical import number, rebuild
from .mask import Inverted


def _extent(n):
    return n.extent if isinstance(n, Dim) and n.extent is not None else n


def _frames(ix):
    return tuple(tuple(_extent(n) for n in frame) for frame in ix.frames())


def _axis(a, b):
    return (isinstance(b, term.Label) and a.sort == b.sort and a.dim == b.dim
            and (b.count is None or b.count == a.count) and (b.extent == "infer" or b.extent == a.extent)
            and (b.width is None or b.width == (a.width or 1)) and not a.packed and not b.packed)


def placed(x, t):
    layout = term.placement(x)
    if layout is None or len(layout) != len(t.labels):
        return False
    features = tuple(l for l in t.labels if l.sort == term.FEATURE)
    axes = (term.bind_axes(layout, x.dims, features, pairwise=True)
            if core.available() and any(l.sort == term.KEY for l in t.labels) else term.laid_out(x, features))
    return all(_axis(a, b) for a, b in zip(axes, t.labels, strict=True))


def reduction_axes(x):
    return tuple(x.arg.labels.index(l) for l in x.over)


def _metadata(x):
    """Use the primitive's statistic for feature runs and bind axes in the checked physical order."""
    from .normalise import statistic
    return replace(x, statistic=statistic(x), axes=x.axes or reduction_axes(x))


def _factored(cell, op):
    """Check a two-wire expansion against the original Ein on the very same local ports."""
    from types import SimpleNamespace
    if not core.available() or len(cell.operands) != 1 or len(op.inputs) != 1:
        return None
    mul, = cell.operands
    intermediate, = op.inputs
    if intermediate.producer is None or len(mul.operands) != 2:
        return None
    inputs = intermediate.producer.inputs
    if len(mul.operands) != len(inputs):
        return None
    ports = {}
    for i, x in enumerate(mul.operands):
        leaf = term.Input(x.source.labels, i)
        for endpoint in (x.node, x.source):
            bound = ports.setdefault(endpoint, leaf)
            # One operand read twice (a square) is one port: both of the product's inputs are its tensor.
            if bound is not leaf and not (inputs[bound.index] is inputs[i] and bound.labels == leaf.labels):
                return None
    expanded = replace(cell.node, arg=mul.source)
    local = SimpleNamespace(inputs=inputs, output=op.output, attrs={})
    axes = {l: l for l in mul.source.labels}
    proposed, original = (_local(node, dict(ports)) for node in (expanded, cell.source))
    if proposed is not None and original is not None and _verified(local, proposed, original, axes):
        return expanded
    return None


def agrees(cell, actual, op):
    """Match the emitted term to the source with a consistent alpha-renaming at this instruction."""
    source = cell.source
    if isinstance(source, term.Ein) and isinstance(cell.node, term.Red):
        source = _factored(cell, op)
        if source is None:
            return False
    if isinstance(source, (term.Ein, term.Red)) and "base_factor" not in op.attrs:
        actual = _checked_unscaled(actual, op)
    labels, inverse, slots = {}, {}, {}
    seen = set()

    def axis(a, b):
        if not _axis(a, b):
            return False
        # Each concatenated part has its own bound axis, even for equal-length slices.
        if not (isinstance(actual, term.Move) and isinstance(actual.ix, term.Cat) and a in actual.ix.axes):
            if inverse.setdefault(b, a) != a:
                return False
        return labels.setdefault(a, b) == b

    def same(a, b):
        if isinstance(a, term.Label):
            return axis(a, b)
        if isinstance(a, tuple):
            return isinstance(b, tuple) and len(a) == len(b) and all(same(u, v) for u, v in zip(a, b))
        if isinstance(a, term.Term):
            if not isinstance(b, term.Term) or not same(a.labels, b.labels) or len(set(a.labels)) != len(a.labels):
                return False
            if isinstance(a, term.Input):
                return (b is cell.operands[a.index].source
                        and a.one_hot == (isinstance(b, term.Input) and b.one_hot))
            if type(a) is not type(b):
                return False
            if (a, b) in seen:
                return True
            seen.add((a, b))
            if isinstance(a, term.Slot):
                return slots.setdefault(a, b) is b
            # Empty slots declare fresh storage; only pre-bound slots constrain its allocation.
            if isinstance(a, term.Param):
                return (a.start is b.start and (not b.slots or a.slots == b.slots)
                        and (a.differential is None) == (b.differential is None)
                        and (a.differential is None or same(a.differential, b.differential)))
            if isinstance(a, term.Red):
                a, b = _metadata(a), _metadata(b)
            # Labels were unified above; names describe sums, not their execution.
            return all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a)
                       if f.name not in ("labels", "name"))
        if isinstance(a, Inverted):
            return a.factor is None and a == b
        if isinstance(a, term.ScaledCount) and isinstance(b, int):
            return a.size == ONE and a.base_size == b
        if isinstance(a, term.Aff):
            return (isinstance(b, term.Aff) and same((a.axis, a.window, a.tap), (b.axis, b.window, b.tap))
                    and _frames(a) == _frames(b) and (a.fill, a.mode, a.reverse) == (b.fill, b.mode, b.reverse))
        if isinstance(a, term.Bc):
            return isinstance(b, term.Bc) and same(a.axis, b.axis) and _extent(a.extent) == _extent(b.extent)
        if isinstance(a, (term.Cat, term.Radix, term.Gat, term.Mod, term.Drop)):
            return type(a) is type(b) and all(same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
        return not callable(a) and not callable(b) and a == b

    if same(actual, source):
        return True
    if not core.available():
        return False

    labels.clear()
    inverse.clear()
    if not same(actual.labels, source.labels):
        return False
    ports = {}
    weight = None
    for node in term.walk(actual):
        if isinstance(node, term.Input):
            operand = cell.operands[node.index].source
            if (not same(node.labels, operand.labels) or node.one_hot != (
                    isinstance(operand, term.Input) and operand.one_hot)):
                return False
            ports[operand] = replace(node, labels=operand.labels)
        if isinstance(node, term.Param):
            if weight is not None or not isinstance(cell.resource, term.Param):
                return False
            weight = node
    if len(ports) != len(cell.operands):
        return False
    # Fresh weights have no storage order until binding. Address the same entries in the allocated order.
    if weight is not None:
        w = cell.resource
        if (w.start is not weight.start or w.slots and w.slots != weight.slots
                or any(l not in labels for l in weight.labels)):
            return False
        order = tuple(labels[l] for l in weight.labels)
        if w.labels != order:
            written = tuple(l for l in order if l in source.labels)
            read = tuple(l for l in order if l not in source.labels)
            if w.slots or not read or order != written + read or w.labels != read + written:
                return False
        ports[w] = replace(w, labels=order)
    # A detached selector is a common external port only after checking its ranking, count and axis.
    selectors = [x for x in term.walk(actual) if isinstance(x, term.Sel)]
    if selectors:
        from ..graph import Tensor
        # Bound operand producers have their own correspondence; do not traverse shared rankings again.
        cuts, pending, visited = [], [source], set(ports)
        while pending:
            x = pending.pop()
            if x in visited:
                continue
            visited.add(x)
            if isinstance(x, term.Sel):
                cuts.append(x)
            pending.extend(term.children(x))
        seen.clear()
        if len(selectors) != 1 or len(cuts) != 1 or not same(selectors[0], cuts[0]):
            return False
        selector, = selectors
        i = len(op.inputs)
        extra = Tensor("indicator", tuple(l.dim for l in selector.labels if l.sort == term.FEATURE))
        op = replace(op, inputs=(*op.inputs, extra))
        ports[cuts[0]] = term.Input(cuts[0].labels, i)
        supplied = {x: x for x in term.walk(actual) if isinstance(x, term.Input)}
        supplied[selector] = term.Input(selector.labels, i)
        if op.factor == ONE:
            supplied.update((x, term.Const((), 1.)) for x in term.walk(actual) if isinstance(x, term.Fac))
        actual = _local(actual, supplied)
        if actual is None:
            return False
    # TermEval has one node per input; independent reads of the same local port share its address.
    leaves = {(x.index, x.labels, x.one_hot): y for x, y in ports.items() if isinstance(x, term.Input)}
    local = _local(source, ports, leaves)
    if local is None:
        return False
    # A fixed scale's literal is carried by the execution context, not the Fac instruction.
    if "base_factor" in op.attrs and op.factor == ONE:
        actual = _local(actual, {x: term.Const((), op.attrs["base_factor"]) if isinstance(x, term.Fac) else x
                                 for x in term.walk(actual)
                                 if isinstance(x, (term.Input, term.Fac))})
    return _verified(op, actual, local, labels)


def _checked_unscaled(actual, op):
    """A sum builder's emission without its multiplier, else ``actual`` unchanged: its ``Fac`` (at ``op.factor``) times
    its count correction is 1, or exactly 1 / (the executed count of what a sum sums), which makes the sum a mean."""
    body, leaves = actual, []
    while isinstance(body, term.Co) and body.fn == "mul" and isinstance(body.args[1], (term.Fac, term.Const)):
        body, leaf = body.args
        leaves.append(leaf)
    facs = [x for x in leaves if isinstance(x, term.Fac)]
    corrections = [x for x in leaves if isinstance(x, term.Const)]
    if len(facs) != 1 or len(corrections) > 1 or not isinstance(body, (term.Ein, term.Red)):
        return actual
    if not corrections:
        return body if op.factor == ONE else actual
    c, = corrections
    if not isinstance(body, term.Red) or body.groups != 1:
        return actual
    match c.value:
        case CountRatio(dims) if c.scale == ONE:        # nominal^-1 (nominal / executed) makes a sum a mean
            count, how, over = total_size(dims), "sum", tuple(lab.dim for lab in body.over) == dims
        case NominalCount(size):                        # size^-1 size is 1: a mean stays one
            count, how, over = size, "mean", True
        case _:
            return actual
    return replace(body, how="mean") if op.factor == -count and body.how == how and over else actual


def _local(node, ports, leaves=None):
    """Postorder substitution stops at the supplied ports, even on deep shared prefixes."""
    stack = [(node, False)]
    while stack:
        x, done = stack.pop()
        if x in ports:
            continue
        if isinstance(x, term.Input) and leaves:
            ports[x] = leaves.get((x.index, x.labels, x.one_hot))
            if ports[x] is None:
                return None
        elif isinstance(x, (term.Input, term.Param)):
            return None
        elif done:
            ports[x] = rebuild(x, ports)
        else:
            stack.append((x, True))
            stack.extend((a, False) for a in term.children(x, auxiliary=True))
    return ports[node]


def _verified(op, actual, local, labels):
    from .reads import valued
    if actual is None or not all(map(labelled, term.walk(actual))):
        return False
    for root, axes in ((actual, labels), (local, set(labels.values()))):
        for x in term.walk(root):
            if (not core.executor_matches(x)
                    or not isinstance(x, (term.Input, term.Param, term.Co, term.Red, term.Ein)) and number(x) is None
                    or any(l not in axes for l in x.labels)
                    or isinstance(x, term.Co) and x.attr is not None
                    or isinstance(x, term.Red) and x.first is not None):
                return False
    # The value wire omits statistic declarations: compare them before encoding.
    statistics = {(x.how, tuple(labels[l] for l in x.over), _metadata(x).statistic)
                  for x in term.walk(actual) if isinstance(x, term.Red)}
    if any((x.how, x.over, x.statistic) not in statistics for x in term.walk(local)
           if isinstance(x, term.Red) and x.statistic is not None):
        return False
    a, _ = valued(op, term.Defn(actual), "", axes=labels)
    b, _ = valued(op, term.Defn(local), "", axes=labels.values())
    return core.equivalent(a, b)


def labelled(t):
    """No unnamed permutations at pointwise sites, nor disagreements between labels and executed reductions."""
    if len(set(t.labels)) != len(t.labels):
        return False
    if isinstance(t, term.Co):
        return t.labels == tuple(dict.fromkeys(l for arg in t.args for l in arg.labels))
    if isinstance(t, term.Red):
        if len(set(t.over)) != len(t.over) or not set(t.over) <= set(t.arg.labels):
            return False
        if t.axes and reduction_axes(t) != t.axes:
            return False
        return t.labels == term.red(t.how, t.over, t.arg, groups=t.groups).labels
    if isinstance(t, term.Sel):
        return t.labels == t.arg.labels and t.along in t.labels
    return True
