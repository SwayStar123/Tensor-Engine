"""Structural properties of a term and its linearisation."""
from ..activations import ACTIVATIONS
from .term import Co, Const, Input, Param, Red


def _is(t, *fns):
    return isinstance(t, Co) and t.fn in fns


def activation(out):
    if isinstance(out, Co) and len(out.args) == 1 and isinstance(out.args[0], Input):
        if out.fn.partition("@")[0] in ACTIVATIONS:
            return ACTIVATIONS[out.fn]
    return None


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
