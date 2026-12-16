"""An op's `Defn` term as the one-width-coordinate row term `Core/NetsorTerm.lean` compiles (the certificate's `dt`
field, trusted like `law`): `x` (the op's input), `p` (its gain, one entry per width coordinate), `k<num>/<den>` (a fixed
constant), `mul`, `add`, `sub`, `sq`, `rsqrt` (coordinatewise) and `mean` (over the width label alone, one group). `-`
outside that fragment."""
from __future__ import annotations

from fractions import Fraction

from .. import primitives
from . import term

COORDINATEWISE = {"mul": 2, "add": 2, "sub": 2, "sq": 1, "rsqrt": 1}


def _width(out: tuple) -> term.Label | None:
    """The output's one feature label whose dim grows with width."""
    grown = [lab for lab in out if lab.sort == term.FEATURE and lab.dim is not None and lab.dim.size.powers]
    return grown[0] if len(grown) == 1 else None


def _encode(t: term.Term, out: tuple, width: term.Label) -> str | None:
    match t:
        case term.Input(labels=labels, index=0, one_hot=False) if labels == out:
            return "x"
        case term.Param(labels=labels, differential=None) if labels == (width,):
            return "p"
        case term.Const(labels=(), value=v, like=None) if isinstance(v, (int, float)):
            q = Fraction(v)
            return f"k{q.numerator}/{q.denominator}"
        case term.Co(fn=fn, args=args, attr=None) if COORDINATEWISE.get(fn) == len(args):
            parts = [_encode(a, out, width) for a in args]
            return None if None in parts else f"{fn}({','.join(parts)})"
        case term.Red(how="mean", over=(lab,), arg=arg, groups=1) if lab == width:
            inner = _encode(arg, out, width)
            return None if inner is None else f"mean({inner})"
    return None


def row_term(op) -> str:
    """``op``'s term encoded in the row fragment, or ``-``."""
    defn = primitives.of(op).defn(op)
    if defn is None or (width := _width(defn.out.labels)) is None:
        return "-"
    return _encode(defn.out, defn.out.labels, width) or "-"
