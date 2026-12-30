"""Compare one-port cuts on both labelled wires before feeding a stable form to the reader."""
from fractions import Fraction
from types import SimpleNamespace

from .. import core
from . import term
from .canonical import number, rebuild
from .correspondence import _local, labelled
from .reads import valued
from .scalar import _nonempty


def _slope(out, base, *, source=True):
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
    return None if reply == "_" else Fraction(*map(int, reply.split()))


def _proposal(out, candidates):
    if not out.labels:
        return out
    axis = out.labels[-1]
    if (axis.sort != term.FEATURE or not _nonempty(axis) or len(set(out.labels)) != len(out.labels)
            or any(l.packed or l.sort not in (term.FEATURE, term.POSITION, term.BATCH)
                   or l.sort == term.FEATURE and l.dim is None for l in out.labels)):
        return out
    for base in candidates:
        if base.labels != out.labels:
            continue
        q = _slope(out, base)
        if q is None or float(q) != q:
            continue
        logits = base if q == 1 else term.co("mul", base, term.Const((), float(q)))
        proposal = term.softmax(logits, axis)
        if _slope(proposal, base, source=False) == q:
            return proposal
    return out


def stable(root):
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
    if changed:
        from .program import _source_scales
        _source_scales(root)
    return changed.get(root, root)
