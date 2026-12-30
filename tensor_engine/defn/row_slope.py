"""Compare one-port cuts on both labelled wires before feeding a stable form to the reader."""
from fractions import Fraction
from types import SimpleNamespace

from .. import core
from . import term
from .canonical import number, rebuild
from .correspondence import _local, labelled
from .reads import valued
from .scalar import _nonempty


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
            if q is None or float(q) != q or not Fraction(1, 2**14) <= abs(q) <= 256:
                return None
        elif type(x) is term.Stop:
            if x.arg in rows:
                rows.add(x)
        else:
            return None
        if not labelled(x) or not set(x.labels) <= set(axes):
            return None
    # RowSlope uses only the term, not graph dimensions or visibility.
    shape = SimpleNamespace(dims=tuple(l.dim for l in axes if l.sort == term.FEATURE))
    op = SimpleNamespace(inputs=(shape,), output=shape, attrs={})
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


def _proposal(out, candidates):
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
        proposal = term.softmax(logits, out.labels[-1])
        if _fact(proposal, base, source=False) == fact:
            return proposal
    return out


def _fixed_rows(root, materialized):
    """Only materialise surviving reductions: a larger cut may consume a fixed jet internally."""
    from .rules import softmax_parts
    changed = {}
    for x in term.walk(root):
        y = rebuild(x, changed) if any(a in changed for a in x.operands) else x
        if isinstance(y, term.Red) and (pair := softmax_parts(y.arg)):
            base, axis = pair
            if (_supported(base.labels) and axis == base.labels[-1] and y.over == (axis,)
                    and _fact(y, base) == ("f", 1)):
                zero = term.Const(base.labels, 0., like=base)
                y = term.co("add", term.red("mean", y.over, zero), term.Const((), 1.))
                materialized.add(y)  # an offset on a shape carrier, not a scalar chart on dense data
        if y is not x:
            changed[x] = y
    return changed.get(root, root)


def stable(root, materialized):
    """Common dominators of all nonliteral reads, ordered from producer to consumer."""
    if not core.available():
        return root
    changed, ports, rows = {}, {}, set()
    for x in term.walk(root):
        y = rebuild(x, changed) if any(a in changed for a in x.operands) else x
        parents = [ports[a] for a in x.operands if ports[a]]
        # A chain of common ancestors is bounded by the validated nesting depth.
        common = tuple(a for a in parents[0] if all(a in p for p in parents[1:])) if parents else ()
        if isinstance(x, term.Red) or any(a in rows for a in x.operands):
            rows.add(x)
        z = _proposal(y, common) if x in rows and isinstance(x, term.Co) else y
        ports[x] = (*common, z) if number(x) is None else ()
        if z is not x:
            changed[x] = z
    result = _fixed_rows(changed.get(root, root), materialized)
    if result is not root:
        from .program import _source_scales
        _source_scales(root)
    return result
