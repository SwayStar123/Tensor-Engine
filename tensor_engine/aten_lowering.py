"""A traced call no frontend arm reads, lowered to Core ATen by torch's decomposition tables on each build's recorded
operands and read as one term: pointwise ops by their scalar law (a registered activation, `registered`, or a
definition over existing leaves, `SCALAR`), reductions by `REDUCTIONS` (a reduced operand broadcast back by explicit
`Bc`), Scalar arguments as literals. A bool value is its 0/1 indicator over the step leaves (`steps.STEPS`):
comparisons, indicator algebra and `where` are definitions over them.
Anything else is refused, naming the missing law."""
from __future__ import annotations

import itertools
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
from .steps import STEPS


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
    """x ** p at a literal p; c ** x = exp(x ln c) at a positive literal base c; x ** y the function ``power`` of
    both (read by an optimizer step's law; no model rule reads it)."""
    base, exponent = a["self"], a["exponent"]
    if isinstance(exponent, term.Term):
        if isinstance(base, term.Term):
            return co("power", base, exponent)
        return None if base <= 0 else co("exp", co("mul", exponent, literal(math.log(base))))
    return co("pow", base, literal(exponent))


def _cast(a):
    """A bool as its 0/1 indicator; a float in another float dtype of 32 bits or more as the same real, in a
    narrower one as its rounding there (a function of that name)."""
    if a["dtype"] is None or not a["dtype"].is_floating_point:
        return None
    if "self" not in a["booleans"] and not a["floating"]:
        return None
    return a["self"] if torch.finfo(a["dtype"]).bits >= 32 else co(f"round:{a['dtype']}", a["self"])


def _scaled(fn):
    """``self fn alpha * other`` (add and sub's ``alpha``); two bools add to their or, as torch's bool add does."""
    def law(a):
        if {"self", "other"} <= a["booleans"]:
            return _or(a["self"], a["other"]) if fn == "add" else None
        return co(fn, _t(a["self"]), _t(a["other"]) if a["alpha"] == 1 else co("mul", _t(a["other"]),
                                                                              literal(a["alpha"])))
    return law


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


def _difference(a):
    return _t(a["self"]) if a["other"] == 0 else co("sub", _t(a["self"]), _t(a["other"]))


def _compare(leaf):
    """The indicator ``leaf`` of self - other: torch's comparison (gt: positive, ..., le: nonpositive) on reals, false
    at NaN. Not at infinities (inf - inf is NaN where eq(inf, inf) is true): a term's literals are finite (`literal`)
    and the derivation reads its operands as reals; the user's model executes torch's own op."""
    return lambda a: co(leaf, _difference(a))


def _equal(a):
    """1[d >= 0] 1[d <= 0] of d = self - other: torch's eq on reals (`_compare`), false at NaN."""
    d = _difference(a)
    return co("mul", co("nonnegative", d), co("nonpositive", d))


def _not(c):
    """1 - c of a 0/1 value as 1[c <= 0]."""
    return co("nonpositive", c)


def _truth(a, name):
    """Argument ``name`` read as a truth value: itself if bool (already 0/1), else 1[x != 0]."""
    x = a[name]
    return x if name in a["booleans"] else _not(_equal({"self": x, "other": 0}))


def _logical(join, bitwise=False):
    """A truth function of two arguments, ``join`` of their 0/1 values; a bitwise one reads bools only."""
    def law(a):
        if bitwise and {"self", "other"} - a["booleans"]:
            return None
        return join(_truth(a, "self"), _truth(a, "other"))
    return law


def _and(p, q):
    return co("mul", p, q)


def _or(p, q):
    return co("positive", co("add", p, q))


def _xor(p, q):
    return co("sub", _or(p, q), _and(p, q))


def _select(c, x):
    """c x, at a literal branch: none at 0, c at 1."""
    if isinstance(x, term.Const) and x.value in (0, 1):
        return c if x.value else None
    return co("mul", c, x)


def _where(a):
    """condition self + (1 - condition) other: exact where every entry of both branches is finite (a non-finite
    literal is refused); an unselected log or division outside its domain (``where(x > 0, x.log(), 0)``) gives
    0 NaN, which the chart calculus refuses (`tests/test_aten_lowering.py`)."""
    c, x, y = a["condition"], _t(a["self"]), _t(a["other"])
    if any(isinstance(v, term.Const) and not math.isfinite(v.value) for v in (x, y)):
        return None
    parts = [p for p in (_select(c, x), _select(_not(c), y)) if p is not None]
    return co("add", *parts) if len(parts) == 2 else parts[0] if parts else literal(0)


def _rounded(mode, a, b):
    """``mode`` (a step leaf: torch's rounding modes floor and trunc) of a / b."""
    return co(mode, co("div", _t(a), _t(b))) if mode in STEPS else None


def _modulo(mode):
    """self - other * mode(self / other): fmod with trunc, remainder with floor."""
    return lambda a: co("sub", _t(a["self"]), co("mul", _t(a["other"]), _rounded(mode, a["self"], a["other"])))


# ATen overload packet -> its arguments by schema name (tensors as terms) -> term: a chart leaf, or a definition over
# existing leaves (None: no law for these operands). Registered activations are not listed: `registered` finds them.
SCALAR = {
    "add": _scaled("add"),
    "sub": _scaled("sub"),
    "mul": lambda a: co("mul", _t(a["self"]), _t(a["other"])),
    "div": lambda a: co("div", _t(a["self"]), _t(a["other"])) if a.get("rounding_mode") is None
    else _rounded(a["rounding_mode"], a["self"], a["other"]),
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
    "scalar_tensor": lambda a: literal(a["s"]),
    "_to_copy": _cast,
    "copy": lambda a: a["src"],
    "lerp": lambda a: co("add", _t(a["self"]), co("mul", _t(a["weight"]), co("sub", _t(a["end"]), _t(a["self"])))),
    "sqrt": _unary("sqrt"),
    "abs": _unary("abs"),
    "zeros_like": lambda a: literal(0), "ones_like": lambda a: literal(1),
    "full_like": lambda a: _t(a["fill_value"]),
    "lift_fresh_copy": lambda a: a["self"],
    "gt": _compare("positive"), "lt": _compare("negative"),
    "ge": _compare("nonnegative"), "le": _compare("nonpositive"),
    "eq": _equal, "ne": lambda a: _not(_equal(a)),
    "heaviside": lambda a: _where({"condition": _equal({"self": a["self"], "other": 0}), "self": a["values"],
                                   "other": co("positive", a["self"])}),
    "sign": lambda a: co("sub", co("positive", a["self"]), co("negative", a["self"])),
    "floor": _unary("floor"), "ceil": _unary("ceil"), "trunc": _unary("trunc"),
    "round": lambda a: co("round", a["self"]) if not a.get("decimals") else None,
    "fmod": _modulo("trunc"), "remainder": _modulo("floor"),
    "logical_not": lambda a: _not(_truth(a, "self")),
    "bitwise_not": lambda a: _not(a["self"]) if a["booleans"] == {"self"} else None,
    "logical_and": _logical(_and), "logical_or": _logical(_or), "logical_xor": _logical(_xor),
    "bitwise_and": _logical(_and, True), "bitwise_or": _logical(_or, True), "bitwise_xor": _logical(_xor, True),
    "where": _where,
    "detach": lambda a: term.Stop(a["self"]),
}
# ATen factory packet -> the one value its result holds
FILLS = {"full": lambda a: a["fill_value"], "zeros": lambda a: 0, "ones": lambda a: 1}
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


# ATen reduction packet -> (reduced labels, operand term, arguments, each build's reduced count) -> its term over `Red`;
# a bool result reads its operand's truth values (any = max of the 0/1 indicators)
REDUCTIONS = {
    "sum": lambda over, x, a, counts: term.red("sum", over, x),
    "mean": lambda over, x, a, counts: term.red("mean", over, x),
    "amax": lambda over, x, a, counts: _maximum(over, x, counts),
    "any": lambda over, x, a, counts: _maximum(over, x, counts),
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
    dims = (a["dim"],) if isinstance(a.get("dim"), int) else a.get("dim")
    axes = sorted({d % len(x.labels) for d in dims} if dims else range(len(x.labels)))
    over = tuple(x.labels[d] for d in axes if x.labels[d] is not None)
    if any(lab.sort == term.BATCH for lab in over):
        raise FrontendError(f"{node.target}: a lowered reduction over the batch axis, which only the objective reads")
    labels = [None if d in axes else lab for d, lab in enumerate(x.labels) if a.get("keepdim") or d not in axes]
    return Lowered(REDUCTIONS[packet(node.target)](over, x.term, a, counts), labels)


def _permute(a: dict, x: Lowered) -> Lowered:
    """The same term, its torch axes reordered: a term's entries are named by label."""
    return Lowered(x.term, [x.labels[d] for d in a["dims"]])


def _twin(lab: term.Label, taken) -> term.Label:
    """``lab``'s dimension under a label none of ``taken`` holds."""
    return next(twin for k in itertools.count(1) if (twin := term.feature(lab.dim, "'" * k)) not in taken)


def _relabel(x: term.Term, old: term.Label, new: term.Label) -> term.Term:
    if old == new:
        return x
    return term.move([new if lab == old else lab for lab in x.labels], term.Mod(old, new), x)


def _matmul(a: dict, x: Lowered, y: Lowered) -> Lowered:
    """mm: the contraction of x's second axis with y's first, the result's second axis relabelled where it would
    repeat its first (a Gram matrix)."""
    (row, inner), (joined, column) = x.labels, y.labels
    if None in (row, inner, joined, column) or inner.dim != joined.dim or joined == column:
        raise FrontendError("a matrix product over axes of different dimensions, a singleton's, or with a right "
                            "operand whose axes share one label")
    out = _twin(column, (row,)) if column == row else column
    spare = _twin(inner, (row, out, inner)) if inner in (row, out) else inner      # the contracted label, in neither
    left = _relabel(x.term, inner, spare)
    right = _relabel(_relabel(y.term, column, out), joined, spare)
    return Lowered(term.ein((row, out), left, right), [row, out])


def _addmm(a: dict, x: Lowered, m1: Lowered, m2: Lowered) -> Lowered:
    """beta x + alpha m1 m2."""
    product = _matmul(a, m1, m2)
    if product.labels != x.labels:
        raise FrontendError("addmm onto a matrix of other axes than its product's")
    scaled = [co("mul", t, literal(a[scale])) for t, scale in ((x.term, "beta"), (product.term, "alpha"))]
    return Lowered(co("add", *scaled), x.labels)


STRUCTURAL = {"permute": _permute, "mm": _matmul, "addmm": _addmm}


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


def to_terms(gms: list[fx.GraphModule], inputs: list[Lowered]) -> list[Lowered]:
    """Read the base build's lowered graph (``gms[0]``, agreeing with every build's by `signature`) as terms over
    ``inputs``, one per placeholder: one term per tensor result."""
    graphs = [list(gm.graph.nodes) for gm in gms]
    placeholders = iter(inputs)
    env, stated = {}, set()
    *nodes, output = graphs[0]
    for k, node in enumerate(nodes):
        if node.op == "placeholder":
            env[node] = next(placeholders)
            continue
        # a tensor the code itself builds from a number (``torch.tensor(1.0)``: read only through its fresh copy)
        if node.op == "get_attr" and (constant := getattr(gms[0], node.target)).numel() \
                and (constant == constant.reshape(-1)[0]).all() \
                and all(user.op == "call_function" and packet(user.target) == "lift_fresh_copy" for user in node.users):
            env[node] = Lowered(literal(constant.reshape(-1)[0].item()), [None] * constant.ndim)
            continue
        if node.op != "call_function":
            raise FrontendError(f"it reads the tensor constant {node.target}: a lowered call reads its operands, "
                                "Scalar literals and one-value tensors built in the code only")
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype.is_complex:
            raise FrontendError(f"{node.target} computes a {getattr(val, 'dtype', type(val).__name__)} value; a "
                                "lowered call reads real values only (a bool as its 0/1 indicator)")
        a = {name: env[v] if isinstance(v, fx.Node) else v for name, v in arguments(node).items()}
        tensors = [v for v in a.values() if isinstance(v, Lowered)]
        key = packet(node.target)
        if key in FILLS:
            env[node] = Lowered(literal(FILLS[key](a)), [None] * val.ndim)
            continue
        if key in STRUCTURAL:
            env[node] = STRUCTURAL[key](a, *tensors)
            continue
        if key in REDUCTIONS:
            dims = (a["dim"],) if isinstance(a.get("dim"), int) else a.get("dim") or range(len(tensors[0].labels))
            counts = [math.prod(nodes[k].args[0].meta["val"].shape[d] for d in dims) for nodes in graphs]
            x = tensors[0]
            if val.dtype == torch.bool and node.args[0].meta["val"].dtype != torch.bool:
                x = Lowered(_not(_equal({"self": x.term, "other": 0})), x.labels)
            env[node] = _reduce(node, a, x, counts)
            continue
        name = activation(node) if len(tensors) == 1 else None
        law = SCALAR.get(key)
        if name is None and law is None:
            raise FrontendError(f"{node.target} (Core ATen) has no scalar law: neither a registered activation "
                                "(`activations.ACTIVATIONS`) nor a definition over existing leaves")
        if name is None and any(isinstance(v, (list, tuple)) for v in a.values()):
            raise FrontendError(f"{node.target}: an argument its scalar law does not read")
        labels = _broadcast(tensors)
        target = [lab for lab in labels if lab is not None]
        booleans = frozenset(n for n, v in arguments(node).items()
                             if isinstance(v, fx.Node) and v.meta["val"].dtype == torch.bool)
        out = co(name, tensors[0].term) if name is not None else law(
            {n: _expand(v.term, target) if isinstance(v, Lowered) else v for n, v in a.items()}
            | {"booleans": booleans, "floating": node.args[0].meta["val"].is_floating_point()
               if node.args and isinstance(node.args[0], fx.Node) else False})
        if out is None:
            raise FrontendError(f"{node.target}: no scalar law for these operands")
        if name is None and node.target in TIED:
            stated.add(TIES)
        env[node] = Lowered(out, labels)
    results = output.args[0] if isinstance(output.args[0], (tuple, list)) else (output.args[0],)
    if not all(isinstance(result, fx.Node) for result in results):
        raise FrontendError(f"it returns {results!r}: a lowered call reads tensor results")
    return [Lowered(env[result].term, env[result].labels, frozenset(stated)) for result in results]


def to_term(gms: list[fx.GraphModule], inputs: list[Lowered]) -> Lowered:
    """`to_terms` of a call with one tensor result."""
    results = to_terms(gms, inputs)
    if len(results) != 1:
        raise FrontendError(f"it returns {len(results)} results: a lowered call reads one tensor result")
    return results[0]
