"""Compare one-port cuts on both labelled wires before feeding a stable form to the reader."""
from fractions import Fraction
from types import SimpleNamespace

from .. import core
from . import term
from .canonical import number, rebuild
from .correspondence import _local, labelled
from .reads import valued
from .scalar import _nonempty


def pending_rows(op, definition):
    """Feature slots where a later sum may still supply a uniform cotangent. Veto only.

    Follow the bound labels, not dimension names, even across separate Graph.define calls.
    """
    from .rules import softmax_parts
    inherited = any(x.pending_rows for x in op.inputs)
    if definition is None:
        return frozenset(range(len(op.output.dims))) if inherited else frozenset()
    out = definition.out
    pair = softmax_parts(out)
    if not pair and not inherited:
        return frozenset()

    def features(x):
        return (a for a in x.labels if a.sort == term.FEATURE)

    rows = {}
    for x in term.walk(out):
        if isinstance(x, term.Input):
            slots = op.inputs[x.index].pending_rows
            rows[x] = {a for i, a in enumerate(features(x)) if i in slots}
        else:
            axes = set().union(*(rows[a] for a in x.operands))
            if isinstance(x, term.Move):
                # Regrouping can change a retained label's coordinates; a pure permutation cannot.
                if isinstance(x.ix, term.Radix) and axes.intersection(x.ix.axes):
                    axes.update(x.ix.outs)
                elif not axes.issubset(x.labels):
                    axes.update(x.labels)
            rows[x] = axes.intersection(x.labels)
    if pair:
        rows[out].add(pair[1])
    return frozenset(i for i, a in enumerate(features(out)) if a in rows[out])


def _fact(out, base, *, source=True):
    axes = base.labels
    ports = {base: term.Input(axes, 0)}
    local = _local(out, ports, limit=256)
    if local is None:
        return None
    # Keep ordinary scalar regions on the producer side of the cut, with their
    # execution and precision checks. Across a reduction allow only one literal
    # edge (no folded scale chains), within the scalar chart's precision budget.
    rows = set()
    literals = 0
    for x in ports:
        if x is base:
            continue
        if type(x) is term.Red:
            if x.first is not None or x.groups != 1 or x.statistic is not None:
                return None
            rows.add(x)
        elif type(x) is term.Co:
            if x.attr is not None or not x.fn.isidentifier():
                return None
            if any(a in rows for a in x.args):
                rows.add(x)
            constants = sum(number(a) is not None for a in x.args)
            if source and len(x.args) > 1:
                if x not in rows or sum(a.labels == axes for a in x.args) > 1:
                    return None
                if x.labels != axes and not constants:
                    return None
            literals += constants
            if literals > 1:
                return None
        elif type(x) is term.Const:
            q = number(x)
            if q is None or not Fraction(1, 2**14) <= abs(q) <= 256 or float(q) != q:
                return None
        elif type(x) is term.Stop:
            if x.arg in rows:
                rows.add(x)
        else:
            return None
        if not labelled(x) or not set(x.labels) <= set(axes):
            return None
    # RowSlope uses only the term, not graph dimensions or visibility.
    def shape(node):
        return SimpleNamespace(dims=tuple(l.dim for l in node.labels if l.sort == term.FEATURE))

    op = SimpleNamespace(inputs=(shape(base),), output=shape(out), attrs={})
    wire, _ = valued(op, term.Defn(local), "", axes=axes)
    reply = core.ask(f"row.slope {len(axes) - 1} {wire}")
    if reply == "_":
        return None
    tag, num, den = reply.split()
    return tag, Fraction(int(num), int(den))


def _supported(axes):
    return (axes and axes[-1].sort == term.FEATURE and _nonempty(axes[-1]) and len(set(axes)) == len(axes)
            and all(not l.packed and l.sort in (term.FEATURE, term.POSITION, term.BATCH)
                    and (l.sort != term.FEATURE or l.dim is not None) for l in axes))


def _proposal(out, candidates, probabilities):
    from .rules import softmax_parts
    if not _supported(out.labels):
        return out
    for base in candidates:
        if base.labels != out.labels:
            continue
        fact = _fact(out, base)
        if fact is None or fact[0] != "p":
            continue
        _, q = fact
        if float(q) != q:
            continue
        logits = base if q == 1 else term.co("mul", base, term.Const((), float(q)))
        # An already bindable wire needs no rewrite or arithmetic premise.
        proposal = out
        if softmax_parts(out) != (logits, out.labels[-1]):
            proposal = term.softmax(logits, out.labels[-1])
            if _fact(proposal, base, source=False) != fact:
                continue
        probabilities[proposal] = logits
        return proposal
    return out


def _fixed_rows(root, probabilities):
    """Only materialise surviving reductions: a larger cut may consume a fixed jet internally."""
    changed = {}
    for x in term.walk(root):
        y = rebuild(x, changed) if any(a in changed for a in term.children(x)) else x
        if isinstance(x, term.Red) and x.arg in probabilities:
            logits = probabilities[x.arg]
            base = changed.get(logits, logits)
            if _fact(y, base) == ("f", 1):
                zero = term.Const(base.labels, 0., like=base)
                y = term.co("add", term.red("mean", y.over, zero), term.Const((), 1.))
        if y is not x:
            changed[x] = y
    return changed.get(root, root)


def stable(root):
    """Common dominators of all nonliteral reads, ordered from producer to consumer."""
    if not core.available():
        return root
    changed, ports, rows, probabilities = {}, {}, set(), {}
    for x in term.walk(root):
        y = rebuild(x, changed) if any(a in changed for a in term.children(x)) else x
        parents = [ports[a] for a in x.operands if ports[a]]
        # A chain of common ancestors is bounded by the validated nesting depth.
        common = tuple(a for a in parents[0] if all(a in p for p in parents[1:])) if parents else ()
        if isinstance(x, term.Red) or any(a in rows for a in x.operands):
            rows.add(x)
        z = _proposal(y, common, probabilities) if x in rows and isinstance(x, term.Co) else y
        ports[x] = (*common, z) if number(x) is None else ()
        if z is not x:
            changed[x] = z
    result = changed.get(root, root)
    if probabilities:
        result = _fixed_rows(result, probabilities)
    if result is not root:
        from .program import _source_scales
        _source_scales(root)
    return result
