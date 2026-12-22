"""A traced call no frontend arm reads, lowered to Core ATen by torch's decomposition tables on each build's recorded
operands and read as one term: pointwise ops by their scalar law (a registered activation, `registered`, or a
definition over existing leaves, `SCALAR`), reductions by `REDUCTIONS` (a reduced operand broadcast back by explicit
`Bc`), Scalar arguments as literals.
Anything else is refused, naming the missing law (fills only feed `where`, read in I2)."""
from __future__ import annotations

import math
from fractions import Fraction
import functools
from functools import lru_cache

import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_map

from . import activations
from .defn import term
from .defn.term import co
from .assumptions import Stated
from .errors import FrontendError


def literal(value) -> term.Const:
    if not math.isfinite(value):
        raise FrontendError(f"the non-finite literal {value}: a term states finite rationals only")
    return term.Const((), Fraction(value))


def _t(value):
    """An operand as a term: a tensor's own, a number as a literal, None as None."""
    return value if value is None or isinstance(value, term.Term) else literal(value)


def _extreme(sign: int, a, b):
    """max(a, b) = (a + b + |a - b|) / 2; min (``sign`` -1) subtracts |a - b|."""
    a, b = _t(a), _t(b)
    if b is None:
        return a
    return co("div", co("add" if sign > 0 else "sub", co("add", a, b), co("abs", co("sub", a, b))), literal(2))


def _clamp(a, low, high):
    """clamp(x, a, b) = min(max(x, a), b), one-sided without a bound."""
    return _extreme(-1, _extreme(1, a, low), high)


def _power(a):
    """x ** p at a literal p; c ** x = exp(x ln c) at a positive literal base c."""
    base, exponent = a["self"], a["exponent"]
    if isinstance(exponent, term.Term):
        if isinstance(base, term.Term) or base <= 0:
            return None
        return co("exp", co("mul", exponent, literal(math.log(base))))
    return co("pow", base, literal(exponent))


def _scaled(fn):
    """``self fn alpha * other`` (add and sub's ``alpha``)."""
    return lambda a: co(fn, _t(a["self"]), _t(a["other"]) if a["alpha"] == 1 else co("mul", _t(a["other"]),
                                                                                   literal(a["alpha"])))


def _elu(a):
    """scale (relu(x) + alpha (exp(input_scale min(x, 0)) - 1)), min(x, 0) = x - relu(x): torch's branch is x > 0
    whatever input_scale's sign."""
    x = a["self"]
    positive = co("relu", x)
    below = co("sub", x, positive)
    inner = below if a["input_scale"] == 1 else co("mul", below, literal(a["input_scale"]))
    negative = co("sub", co("exp", inner), literal(1))
    out = co("add", positive, negative if a["alpha"] == 1 else co("mul", negative, literal(a["alpha"])))
    return out if a["scale"] == 1 else co("mul", out, literal(a["scale"]))


def _unary(fn):
    return lambda a: co(fn, a["self"])


# ATen overload packet -> its arguments by schema name (tensors as terms) -> term: a chart leaf, or a definition over
# existing leaves (None: no law for these operands). Registered activations are not listed: `registered` finds them.
SCALAR = {
    "add": _scaled("add"),
    "sub": _scaled("sub"),
    "mul": lambda a: co("mul", _t(a["self"]), _t(a["other"])),
    "div": lambda a: co("div", _t(a["self"]), _t(a["other"])) if a.get("rounding_mode") is None else None,
    "neg": _unary("neg"),
    "cos": _unary("cos"),
    "rsqrt": _unary("rsqrt"),
    "reciprocal": _unary("reciprocal"),
    "log": _unary("log"),
    "expm1": lambda a: co("sub", co("exp", a["self"]), literal(1)),
    "sinh": lambda a: co("div", co("sub", co("exp", a["self"]), co("exp", co("neg", a["self"]))), literal(2)),
    "cosh": lambda a: co("div", co("add", co("exp", a["self"]), co("exp", co("neg", a["self"]))), literal(2)),
    "elu": _elu,
    "hardtanh": lambda a: _clamp(a["self"], a["min_val"], a["max_val"]),
    "clamp": lambda a: _clamp(a["self"], a["min"], a["max"]),
    "maximum": lambda a: _extreme(1, a["self"], a["other"]),
    "minimum": lambda a: _extreme(-1, a["self"], a["other"]),
    "pow": _power,
    "clone": lambda a: a["self"],
    "detach": lambda a: term.Stop(a["self"]),
}
# the overloads whose torch gradient at a tie with a Scalar bound (none) their law (a + b ± |a - b|) / 2 (1/2) differs
# from; clamp.Tensor splits a tie as the law does
TIES = Stated(
    "lowered clamp ties",
    "a lowered clamp or hardtanh with a Scalar bound reads it through max/min = (a + b ± |a - b|) / 2, whose gradient "
    "at a tie (the input exactly at the bound) is 1/2, where torch's passes none: the derivation takes ties to carry "
    "no gradient mass (it fails where an input sits at a bound with positive probability and its own gradient there "
    "is nonzero)")
TIED = {torch.ops.aten.clamp.default, torch.ops.aten.hardtanh.default}


def _maximum(over, x, counts):
    if len(set(counts)) != 1:
        raise FrontendError("a maximum over a count that differs between builds depends on the input law's tail (a "
                            "logarithmic order statistic), and no such law is stated")
    return term.red("max", over, x)


def _variance(over, x, a, counts):
    """mean((x - mean x)^2) · n / (n - c) at the correction c (default 1), n the count every build reduces."""
    c = 1 if a["correction"] is None else a["correction"]
    if c != 0 and len(set(counts)) != 1:
        raise FrontendError(f"a variance with correction {c} over a count that differs between builds scales by the "
                            "extent-dependent n / (n - c), which no literal states")
    if counts[0] <= c:
        raise FrontendError(f"a variance with correction {c} over {counts[0]} entries, which torch makes inf or NaN")
    centred = co("sub", x, _expand(term.red("mean", over, x), list(x.labels)))
    out = term.red("mean", over, co("mul", centred, centred))
    return out if c == 0 else co("mul", out, literal(Fraction(counts[0]) / (counts[0] - Fraction(c))))


# ATen reduction packet -> (reduced labels, operand term, arguments, each build's reduced count) -> its term over `Red`
REDUCTIONS = {
    "sum": lambda over, x, a, counts: term.red("sum", over, x),
    "mean": lambda over, x, a, counts: term.red("mean", over, x),
    "amax": lambda over, x, a, counts: _maximum(over, x, counts),
    "amin": lambda over, x, a, counts: co("neg", _maximum(over, co("neg", x), counts)),
    "var": _variance,
}


def packet(target) -> str:
    return target.overloadpacket.__name__.removesuffix("_")


def arguments(node: fx.Node) -> dict:
    """A call's arguments by schema name, defaults filled in."""
    schema = node.target._schema.arguments
    bound = {arg.name: value for arg, value in zip(schema, node.args)} | dict(node.kwargs)
    return {arg.name: bound[arg.name] if arg.name in bound else arg.default_value if arg.has_default_value() else None
            for arg in schema}


def options(node: fx.Node) -> tuple:
    """A call's non-tensor arguments that differ from their schema defaults, by name."""
    defaults = {arg.name: arg.default_value for arg in node.target._schema.arguments if arg.has_default_value()}
    return tuple(sorted((name, value) for name, value in arguments(node).items()
                        if not isinstance(value, fx.Node) and name in defaults and value != defaults[name]))


def _call(f, kwargs, x):
    return f(x, **kwargs)


@lru_cache(maxsize=None)
def registered() -> dict[tuple[str, tuple], str]:
    """(ATen packet, non-default options) -> registry activation: each activation's public function at its options,
    lowered without decompositions on a sample, where that is one ATen call of the input."""
    out = {}
    for name, a in activations.ACTIVATIONS.items():
        for f in a.functions:
            gm = make_fx(functools.partial(_call, activations.resolve(f), dict(a.options)))(torch.randn(4))
            calls = [n for n in gm.graph.nodes if n.op == "call_function"]
            if len(calls) == 1 and [n.op for n in calls[0].all_input_nodes] == ["placeholder"]:
                out.setdefault((packet(calls[0].target), options(calls[0])), name)
    return out


def activation(node: fx.Node) -> str | None:
    """The registry activation an ATen call executes (a family member at its parameter's value), or None."""
    key, given = packet(node.target), options(node)
    table = registered()
    if (key, given) in table:
        return table[key, given]
    family = table.get((key, ()))
    parameter = activations.ACTIVATIONS[family].parameter if family else None
    if parameter is None or {name for name, _ in given} != {parameter.option}:
        return None
    return activations.key(*activations.member(family, dict(given)))


@lru_cache(maxsize=None)
def decompositions() -> dict:
    """torch's Core ATen table, keeping whole each op a registered activation or a `SCALAR` law reads."""
    from torch._decomp import core_aten_decompositions
    kept = set(SCALAR) | {key for key, _ in registered()}
    return {op: fn for op, fn in core_aten_decompositions().items() if packet(op) not in kept}


def lower(call, operands) -> fx.GraphModule:
    """``call(*operands)`` traced to Core ATen; the operands are its placeholders, everything else is baked in."""
    return make_fx(call, decomposition_table=decompositions())(*operands)


def signature(gm: fx.GraphModule) -> tuple:
    """The lowered graph up to its tensors' extents: each call's op and arguments, a node by its position and a size
    list equal to the call's own output shape as ``"shape"``, a tensor constant by its value."""
    index, rows = {}, []
    for k, node in enumerate(gm.graph.nodes):
        index[node] = k
        val = node.meta.get("val")
        shape = tuple(val.shape) if isinstance(val, torch.Tensor) else None
        constant = getattr(gm, node.target) if node.op == "get_attr" else None
        value = None if constant is None else (tuple(constant.shape), tuple(constant.reshape(-1).tolist()))
        rows.append((node.op, str(node.target), value, tree_map(
            lambda a: ("node", index[a]) if isinstance(a, fx.Node)
            else "shape" if isinstance(a, (list, tuple)) and shape is not None and tuple(a) == shape else a,
            (node.args, node.kwargs))))
    return tuple(rows)


class Lowered:
    """A lowered value: its term, per torch axis its label (None: a singleton it broadcasts along), and the premises
    its laws state."""

    def __init__(self, t: term.Term, labels: list, stated: frozenset[Stated] = frozenset()):
        self.term, self.labels, self.stated = t, labels, stated


def _broadcast(values: list[Lowered]) -> list:
    """The output's label per torch axis, right-aligned as torch broadcasts."""
    rank = max((len(v.labels) for v in values), default=0)
    out = []
    for k in range(rank):
        found = {v.labels[k - rank + len(v.labels)] for v in values if k - rank + len(v.labels) >= 0} - {None}
        if len(found) > 1:
            raise FrontendError(f"operands broadcast the different axes {sorted(lab.name for lab in found)} together")
        out.append(next(iter(found), None))
    return out


def _expand(t: term.Term, target: list) -> term.Term:
    """A pointwise operand broadcast along the output feature axes it lacks (a reduced value read back across what it
    reduced), one explicit `Bc` per axis in the output's order; literals stay scalars."""
    if isinstance(t, term.Const):
        return t
    for lab in target:
        if lab in t.labels:
            continue
        if lab.sort != term.FEATURE or lab.dim is None:     # a `Bc` from an axis to itself reads as a peer broadcast
            raise FrontendError(f"a broadcast along the non-feature axis {lab.name}: only a declared feature dimension "
                                "is broadcast back")
        t = term.move([k for k in target if k in t.labels or k == lab], term.Bc(lab, lab.dim), t)
    return t


def _reduce(node, a: dict, x: Lowered, counts: list[int]) -> Lowered:
    """A reduction's term over the labels of its reduced axes (`REDUCTIONS`)."""
    if a.get("dtype") not in (None, node.args[0].meta["val"].dtype):
        raise FrontendError(f"{node.target}: a reduction in another dtype")
    dims = a.get("dim")
    axes = sorted({d % len(x.labels) for d in dims} if dims else range(len(x.labels)))
    over = tuple(x.labels[d] for d in axes if x.labels[d] is not None)
    if any(lab.sort == term.BATCH for lab in over):
        raise FrontendError(f"{node.target}: a lowered reduction over the batch axis, which only the objective reads")
    labels = [None if d in axes else lab for d, lab in enumerate(x.labels) if a.get("keepdim") or d not in axes]
    return Lowered(REDUCTIONS[packet(node.target)](over, x.term, a, counts), labels)


def result_axes(out: Lowered, labels: list) -> list[tuple[int, term.Label | None]]:
    """Per torch axis of a lowered result, the axis of the operand labelled ``labels`` it is (None: a kept reduced
    singleton): the operand's axes, some reduced away or kept as singletons, in their order."""
    kept = [lab for lab in out.labels if lab is not None]
    same_rank = len(out.labels) == len(labels) and all(lab in (k, None) for k, lab in zip(labels, out.labels))
    if not labels or tuple(out.term.labels) != tuple(kept) or not (same_rank or len(kept) == len(out.labels)
                                                                  and set(kept) <= set(labels)):
        raise FrontendError("its result's axes are not its first computed operand's, some reduced or kept as "
                            "singletons, in their order")
    return list(enumerate(out.labels)) if same_rank else [(labels.index(lab), lab) for lab in kept]


def to_term(gms: list[fx.GraphModule], inputs: list[Lowered]) -> Lowered:
    """Read the base build's lowered graph (``gms[0]``, agreeing with every build's by `signature`) as a term over
    ``inputs``, one per placeholder."""
    graphs = [list(gm.graph.nodes) for gm in gms]
    placeholders = iter(inputs)
    env, stated = {}, set()
    *nodes, output = graphs[0]
    for k, node in enumerate(nodes):
        if node.op == "placeholder":
            env[node] = next(placeholders)
            continue
        if node.op != "call_function":
            raise FrontendError(f"it reads the tensor constant {node.target}: a lowered call reads its operands and "
                                "Scalar literals only")
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or not val.dtype.is_floating_point:
            raise FrontendError(f"{node.target} computes a {getattr(val, 'dtype', type(val).__name__)} value; a "
                                "lowered call reads floating-point values only")
        a = {name: env[v] if isinstance(v, fx.Node) else v for name, v in arguments(node).items()}
        tensors = [v for v in a.values() if isinstance(v, Lowered)]
        key = packet(node.target)
        if key in REDUCTIONS:
            dims = a.get("dim") or range(len(tensors[0].labels))
            counts = [math.prod(nodes[k].args[0].meta["val"].shape[d] for d in dims) for nodes in graphs]
            env[node] = _reduce(node, a, tensors[0], counts)
            continue
        name = activation(node) if len(tensors) == 1 else None
        law = SCALAR.get(key)
        if name is None and law is None:
            raise FrontendError(f"{node.target} (Core ATen) has no scalar law: neither a registered activation "
                                "(`activations.ACTIVATIONS`) nor a definition over existing leaves")
        if name is None and any(isinstance(v, (list, tuple, str)) for v in a.values()):
            raise FrontendError(f"{node.target}: an argument its scalar law does not read")
        labels = _broadcast(tensors)
        target = [lab for lab in labels if lab is not None]
        out = co(name, tensors[0].term) if name is not None else law(
            {n: _expand(v.term, target) if isinstance(v, Lowered) else v for n, v in a.items()})
        if out is None:
            raise FrontendError(f"{node.target}: no scalar law for these operands")
        if name is None and node.target in TIED:
            stated.add(TIES)
        env[node] = Lowered(out, labels)
    results = output.args[0] if isinstance(output.args[0], (tuple, list)) else (output.args[0],)
    if len(results) != 1 or not isinstance(results[0], fx.Node):
        raise FrontendError(f"it returns {results!r}: a lowered call reads one tensor result")
    return Lowered(env[results[0]].term, env[results[0]].labels, frozenset(stated))
