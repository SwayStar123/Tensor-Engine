"""Structural properties of a term and its linearisation."""
from ..activations import ACTIVATIONS
from .term import Co, Const, Ein, Input, Param, Red, walk


def _is(t, *fns):
    return isinstance(t, Co) and t.fn in fns


def activation(out):
    if isinstance(out, Co) and len(out.args) == 1 and isinstance(out.args[0], Input):
        if out.fn.partition("@")[0] in ACTIVATIONS:
            return ACTIVATIONS[out.fn]
    return None


def _parameter_contraction(out):
    return next((t for t in walk(out) if isinstance(t, Ein) and any(isinstance(a, Param) for a in walk(t))), None)


def matrix(out):
    """A diagonal filter can contract a tap without writing a new axis."""
    mat = _parameter_contraction(out)
    return mat if mat and {"in", "out"} <= set(roles(out)) else None


def roles(out):
    mat = _parameter_contraction(out)
    w = next(t for t in walk(out) if isinstance(t, Param))
    if mat is None:
        return tuple("diag" for _ in w.labels)
    read = {l for a in mat.args if w not in walk(a) for l in a.labels}
    return tuple("in" if l not in mat.labels else "diag" if l in read or slot and slot[0] == "group_dims"
                 else "out" for l, slot in zip(w.labels, w.slots))


def projection(out):
    """Identify the radial subtraction: a value divided by the root of its own reduced square."""
    while _is(out, "mul") and isinstance(out.args[1], (Param, Const)):
        out = out.args[0]
    if not _is(out, "mul", "div"):
        return None
    x, divisor = out.args
    if out.fn == "div" and _is(divisor, "clamp"):
        divisor = divisor.args[0]
    if not (_is(divisor, "sqrt", "sqrt0") if out.fn == "div" else _is(divisor, "rsqrt")):
        return None
    square = divisor.args[0]
    if _is(square, "add") and isinstance(square.args[1], Const):
        square = square.args[0]
    if isinstance(square, Red) and _is(square.arg, "sq") and square.arg.args[0] is x:
        return square
    return None
