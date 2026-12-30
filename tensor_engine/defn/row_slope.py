"""Propose a one-port cut; compare both labelled wires before feeding the stable form to the reader."""
from fractions import Fraction
from types import SimpleNamespace

from .. import core
from . import term
from .canonical import number, rebuild
from .correspondence import _local, labelled
from .reads import valued
from .scalar import _nonempty


def _slope(out, base):
    # The same tensor, not just another producer on the same labels, fills the hole.
    axes = base.labels
    port = term.Input(axes, 0)
    ports = {base: port}
    local = _local(out, ports, limit=256)
    if local is None or local.labels != axes:
        return None
    for x in ports:
        if x is base:
            continue
        if (type(x) not in (term.Stop, term.Co, term.Red) and not (
                type(x) is term.Const and number(x) is not None)):
            return None
        if (isinstance(x, term.Red) and (x.first is not None or x.groups != 1 or x.statistic is not None)
                or isinstance(x, term.Co) and (x.attr is not None or not x.fn.isidentifier())
                or not labelled(x) or not set(x.labels) <= set(axes)):
            return None
    # RowSlope uses only the term, not graph dimensions or visibility.
    shape = SimpleNamespace(dims=tuple(l.dim for l in axes if l.sort == term.FEATURE))
    op = SimpleNamespace(inputs=(shape,), output=shape, attrs={})
    wire, _ = valued(op, term.Defn(local), "", axes=axes)
    reply = core.ask(f"row.slope {len(axes) - 1} {wire}")
    return None if reply == "_" else Fraction(*map(int, reply.split()))


def _proposal(out):
    if not isinstance(out, term.Co) or out.fn != "div" or not out.labels:
        return out
    axis = out.labels[-1]
    if (axis.sort != term.FEATURE or not _nonempty(axis) or len(set(out.labels)) != len(out.labels)
            or any(l.packed or l.sort not in (term.FEATURE, term.POSITION, term.BATCH)
                   or l.sort == term.FEATURE and l.dim is None for l in out.labels)):
        return out
    numerator, _ = out.args
    if not isinstance(numerator, term.Co) or numerator.fn != "exp":
        return out
    base, = numerator.args
    while isinstance(base, term.Co) and base.fn in ("add", "sub", "mul", "div"):
        full = {a for a in base.args if a.labels == out.labels}
        if len(full) != 1:
            break
        base, = full
    if base.labels != out.labels:
        return out
    q = _slope(out, base)
    if q is None or float(q) != q:
        return out
    logits = base if q == 1 else term.co("mul", base, term.Const((), float(q)))
    proposal = term.softmax(logits, axis)
    return proposal if _slope(proposal, base) == q else out


def stable(root):
    if not core.available():
        return root
    changed = {}
    for x in term.walk(root):
        y = rebuild(x, changed) if any(a in changed for a in x.operands) else x
        z = _proposal(y)
        if z is not x:
            changed[x] = z
    if changed:
        from .program import _source_scales
        _source_scales(root)
    return changed.get(root, root)
