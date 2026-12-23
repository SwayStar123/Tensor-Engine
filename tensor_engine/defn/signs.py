"""Real-arithmetic signs of a term's nodes: POSITIVE (every defined entry is > 0) or NONNEGATIVE, else None; its
inputs' from their producers (`primitives.base.entry_sign`)."""
from ..activations import ACTIVATIONS
from ..primitives.base import NONNEGATIVE, POSITIVE
from . import term
from .canonical import number


def _weakest(signs) -> str | None:
    signs = list(signs)
    return None if None in signs else NONNEGATIVE if NONNEGATIVE in signs else POSITIVE


def _strongest(signs) -> str | None:
    signs = list(signs)
    return POSITIVE if POSITIVE in signs else NONNEGATIVE if NONNEGATIVE in signs else None


def _scalar(n: term.Co, s: list) -> str | None:
    """One rule per scalar instruction; a registered activation's from its registry entry."""
    if (act := ACTIVATIONS.get(n.fn)) is not None:
        positive = act.strictly_positive or act.positive_floor == "always"
        return POSITIVE if positive else NONNEGATIVE if act.nonnegative else None
    match n.fn:
        case "mul" | "sqrt" | "sqrt0":
            return _weakest(s)
        case "div":
            return s[0] if s[1] == POSITIVE else None
        case "add":
            return _weakest(s) and _strongest(s)
        case "max":
            return _strongest(s)
        case "min":
            return _weakest(s)
        case "where":
            return _weakest(s[1:])
        case "pow" | "rsqrt" | "reciprocal":
            return POSITIVE if s[0] == POSITIVE else None     # a positive base to any real power is positive
        case "sq":
            return POSITIVE if s[0] == POSITIVE else NONNEGATIVE
        case "clamp":
            floor = POSITIVE if n.attr > 0 else NONNEGATIVE if n.attr >= 0 else None
            return _strongest((floor, s[0]))
        case "ones_like":
            return POSITIVE
        case "zeros_like" | "isfinite" | "equal" | "winner" | "share":
            return NONNEGATIVE
    return None


def _node(n, s: list, inputs) -> str | None:
    """``s``: the signs of ``n``'s operands (`term.children`); ``inputs``: index -> the sign of that input."""
    match n:
        case term.Input():
            return inputs(n.index)
        case term.Const():
            q = number(n)
            return None if q is None else POSITIVE if q > 0 else NONNEGATIVE if q == 0 else None
        case term.Buf():
            return n.floor
        case term.Stop() | term.Move() | term.Ein():
            return _weakest(s)
        case term.Red() if n.how in ("sum", "mean", "max", "min"):
            return s[0]
        case term.Sel():
            return NONNEGATIVE
        case term.Co():
            return _scalar(n, s)
    return None


def signs(out, inputs) -> dict:
    """The sign of every node of ``out`` (by id), each visited once."""
    found = {}
    for n in term.walk(out, auxiliary=True):
        found[id(n)] = _node(n, [found[id(a)] for a in term.children(n, auxiliary=True)], inputs)
    return found

