"""Exact scalar substitutions at Defn expansion, before proposing any graph cuts."""
from fractions import Fraction
from types import SimpleNamespace

from .. import core
from ..checks import Passed
from ..steps import STEPS
from . import term
from .bounds import fixed_scalar, precisions
from .canonical import number, rebuild
from .run import _Interpreter


def _unary(n):
    return (type(n) is term.Co and not n.labels and len(n.args) == 1 and n.attr is None
            and type(n.fn) is str and n.fn.isidentifier() and n.fn not in STEPS)


def agrees(n, q, kernels) -> Passed:
    # Rounding may veto the real identity (including overflow inside a composition).
    if float(q) != q or not fixed_scalar(q):
        return False
    values = tuple(precisions(float(q)))
    if not values:
        return False
    import torch
    for v in values:
        if v.is_meta or type(v) is not torch.Tensor:
            return False
        if v.dtype not in kernels:
            kernels[v.dtype] = _Interpreter(None, [], None, SimpleNamespace(dtype=v.dtype))
        if not kernels[v.dtype].value(n).tensor.equal(v):
            return False
    return True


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
    kernels = {}
    changed = {}
    for n, token in zip(nodes, reply.split(), strict=True):
        if token != "_" and isinstance(n, term.Co) and agrees(n, q := Fraction(token), kernels):
            changed[n] = term.Const((), float(q))
        elif any(a in changed for a in term.children(n, auxiliary=True)):
            changed[n] = rebuild(n, changed)
    return changed.get(root, root)
