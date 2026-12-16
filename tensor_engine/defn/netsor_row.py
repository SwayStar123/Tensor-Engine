"""An op's `Defn` term as the one-width-coordinate row term `Core/NetsorTerm.lean` compiles (the certificate's `dt`
field, trusted like `law`): `x` (the op's input), `p` (its gain, one entry per width coordinate), `k<num>/<den>` (a fixed
constant), `mul`, `add`, `sub`, `sq`, `rsqrt` (coordinatewise) and `mean` (over the width label alone, one group). `-`
outside that fragment."""
from __future__ import annotations

import math
from fractions import Fraction

from .. import primitives
from . import term

WIDTH = "width"
COORDINATEWISE = {"mul": 2, "add": 2, "sub": 2, "sq": 1, "rsqrt": 1}


def _width(out: tuple) -> term.Label | None:
    """The output's one feature label, whose dim's size is the width axis to the first power."""
    features = [lab for lab in out if lab.sort == term.FEATURE]
    if len(features) != 1 or features[0].dim is None:
        return None
    return features[0] if features[0].dim.size.powers == ((WIDTH, Fraction(1)),) else None


def _encode(t: term.Term, out: tuple, width: term.Label) -> str:
    """``t`` in the fragment, or `-`."""
    match t:
        case term.Input(labels=labels, index=0, one_hot=False) if labels == out:
            return "x"
        case term.Param(labels=labels, differential=None) if labels == (width,):
            return "p"
        case term.Const(labels=(), value=v, like=None) if isinstance(v, (int, float)) and math.isfinite(v):
            q = Fraction(v)
            return f"k{q.numerator}/{q.denominator}"
        case term.Co(fn=fn, args=args, attr=None) if COORDINATEWISE.get(fn) == len(args):
            parts = [_encode(a, out, width) for a in args]
            return "-" if "-" in parts else f"{fn}({','.join(parts)})"
        case term.Red(how="mean", over=(lab,), arg=arg, groups=1) if lab == width:
            inner = _encode(arg, out, width)
            return "-" if inner == "-" else f"mean({inner})"
    return "-"


def row_term(op) -> str:
    """``op``'s term encoded in the row fragment, or ``-``."""
    defn = primitives.of(op).defn(op)
    if defn is None or (width := _width(defn.out.labels)) is None:
        return "-"
    return _encode(defn.out, defn.out.labels, width)
