"""Exact scalar substitutions at Defn expansion, before proposing any graph cuts."""
from fractions import Fraction

from .. import core
from ..checks import Passed
from ..steps import STEPS
from . import term
from .bounds import fixed_scalar
from .canonical import number, rebuild


def _unary(n):
    return (type(n) is term.Co and not n.labels and len(n.args) == 1 and n.attr is None
            and type(n.fn) is str and n.fn.isidentifier() and n.fn not in STEPS)


def exact(q) -> Passed:
    """The binary64 literal is the proved rational and survives the narrowest exponent range."""
    try:
        return float(q) == q and fixed_scalar(float(q))
    except OverflowError:
        return False


def fold_closed(root):
    """The core reads the original DAG. Opaque sites include all labelled and context-dependent leaves."""
    from .program import validate_source
    from .regions import validate_inputs
    nodes = term.walk(root, auxiliary=True)
    # Protocol.countLimit: DAG width, unlike nesting depth, can exhaust the recursive wire parser.
    if not core.available() or len(nodes) > 256 or not any(map(_unary, nodes)):
        return root
    validate_inputs(root)
    validate_source(root)  # Rebuilding an ancestor must not hide an unsupported constructor.
    ids = {n: i for i, n in enumerate(nodes)}

    def encode(n):
        if type(n) is term.Const and (q := number(n)) is not None:
            return f"q {core._fraction(q)}"
        if _unary(n):
            arg, = n.args
            return f"f {n.fn} 1 {ids[arg]}"
        return "x"

    reply = core.ask(f"chart.closed {len(nodes)} " + " ".join(map(encode, nodes)))
    changed = {}
    for n, token in zip(nodes, reply.split(), strict=True):
        if token != "_" and isinstance(n, term.Co) and exact(q := Fraction(token)):
            changed[n] = term.Const((), float(q))
        elif any(a in changed for a in term.children(n, auxiliary=True)):
            changed[n] = rebuild(n, changed)
    return changed.get(root, root)
