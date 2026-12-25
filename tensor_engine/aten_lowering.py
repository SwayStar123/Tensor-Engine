"""A traced call no frontend arm reads, lowered to Core ATen by torch's decomposition tables on each build's recorded
operands and read as one term: pointwise ops by their scalar law (a registered activation, `registered`, or a
definition over existing leaves, `SCALAR`), reductions by `REDUCTIONS` (a reduced operand broadcast back by explicit
`Bc`), Scalar arguments as literals. A bool value is its 0/1 indicator over the step leaves (`steps.STEPS`):
comparisons, indicator algebra and `where` are definitions over them.
Anything else is refused, naming the missing law."""
from __future__ import annotations

import math
from fractions import Fraction
import functools
from functools import lru_cache
from types import SimpleNamespace

import torch
import torch.fx as fx
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._pytree import tree_map

from . import activations
from .defn import term
from .defn.term import co
from .primitives.reshape import regrouped
from .assumptions import Stated
from .errors import DerivationError, FrontendError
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
    """x ** p at a literal p; c ** x = exp(x ln c) at a positive literal base c; x ** y = exp(y log x), real where x is
    positive (the chart calculus refuses log elsewhere)."""
    base, exponent = a["self"], a["exponent"]
    if isinstance(exponent, term.Term):
        if isinstance(base, term.Term):
            return co("exp", co("mul", exponent, co("log", base)))
        if base <= 0:
            return None
        return co("exp", co("mul", exponent, literal(math.log(base))))
    return co("pow", base, literal(exponent))


def _log1p(x):
    return co("log", co("add", literal(1), x))


def _asin(x):
    """asin x = atan(x / sqrt(1 - x²)), real where |x| < 1 (the chart calculus refuses the root and the division
    elsewhere)."""
    return co("atan", co("div", x, co("sqrt", co("sub", literal(1), co("mul", x, x)))))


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
    "log1p": lambda a: _log1p(a["self"]),
    "log2": lambda a: co("div", co("log", a["self"]), literal(math.log(2))),
    "log10": lambda a: co("div", co("log", a["self"]), literal(math.log(10))),
    "erf": _unary("erf"),
    "asinh": _unary("asinh"),
    "atan": _unary("atan"),
    "asin": lambda a: _asin(a["self"]),
    "acos": lambda a: co("sub", literal(math.pi / 2), _asin(a["self"])),
    "atanh": lambda a: co("div", co("sub", _log1p(a["self"]), _log1p(co("neg", a["self"]))), literal(2)),
    "acosh": lambda a: co("log", co("add", a["self"], co("sqrt", co("sub", co("mul", a["self"], a["self"]),
                                                                        literal(1))))),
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
    "_to_copy": lambda a: a["self"] if "self" in a["booleans"] and a["dtype"] is not None
    and a["dtype"].is_floating_point else None,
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
# the (packet, overload)s whose torch gradient at a tie with a Scalar bound (none at a two-sided clamp, all at a
# one-sided one) their law (a + b ± |a - b|) / 2 (1/2) differs from; clamp.Tensor splits a tie as the law does
TIES = Stated(
    "lowered clamp ties",
    "a lowered clamp or hardtanh with a Scalar bound reads it through max/min = (a + b ± |a - b|) / 2, whose gradient "
    "at a tie (the input exactly at the bound) is 1/2, where torch's passes none (all, at a one-sided clamp): the "
    "derivation takes ties to carry no gradient mass (it fails where an input sits at a bound with positive "
    "probability and its own gradient there is nonzero)")
TIED = {("clamp", "default"), ("hardtanh", "default")}


FOLD_LIMIT = 16     # entries of a fixed axis folded pair by pair: one graph instruction each


def _folded(pair, what: str, over, x, counts):
    """``x`` folded over fixed-count feature axes: ``pair`` (associative) on the literal picks along each."""
    if len(set(counts)) != 1:
        raise FrontendError(f"a {what} over a count that differs between builds depends on the input law's tail (a "
                            "logarithmic order statistic), and no such law is stated")
    for lab in over:
        if lab.sort != term.FEATURE or lab.dim.size.powers:
            raise FrontendError(f"a {what} over a position axis: only a fixed-count feature axis is read by literal "
                                "picks")
        if lab.dim.base_size > FOLD_LIMIT:
            raise FrontendError(f"a {what} over {lab.dim.base_size} entries: a pairwise fold is read up to "
                                f"{FOLD_LIMIT}, and no law of a longer one is stated")
        rest = [v for v in x.labels if v is not lab]
        picks = [term.move(rest, term.Gat(lab, None, i), x) for i in range(lab.dim.base_size)]
        while len(picks) > 1:
            picks = [pair(*picks[i:i + 2]) if i + 1 < len(picks) else picks[i] for i in range(0, len(picks), 2)]
        x, = picks
    return x


def _maximum(over, x, counts):
    return _folded(lambda a, b: _extreme(1, a, b), "maximum", over, x, counts)


def _logaddexp(a, b):
    """log(e^a + e^b) = a + softplus(b - a)."""
    return co("add", a, co("softplus", co("sub", b, a)))


def _log_softmax(over, x, counts):
    return co("sub", x, _expand(_folded(_logaddexp, "log-sum-exp", over, x, counts), list(x.labels)))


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


# ATen reduction packet -> (reduced labels, operand term, arguments, each build's reduced count) -> its term;
# a bool result reads its operand's truth values (any = max of the 0/1 indicators)
REDUCTIONS = {
    "sum": lambda over, x, a, counts: term.red("sum", over, x),
    "mean": lambda over, x, a, counts: term.red("mean", over, x),
    "amax": lambda over, x, a, counts: _maximum(over, x, counts),
    "any": lambda over, x, a, counts: _maximum(over, x, counts),
    "amin": lambda over, x, a, counts: co("neg", _maximum(over, co("neg", x), counts)),
    "var": _variance,
}
# as `REDUCTIONS`, for a law that keeps the axes it normalises along
NORMALISERS = {"_log_softmax": _log_softmax}


def _named(t: term.Term, labels: dict) -> term.Term:
    """A graph input read under other coordinate names (``labels``: old label -> new)."""
    if not labels:
        return t
    if not isinstance(t, term.Input):
        raise FrontendError("a contraction joins a position axis of a computed operand to another position: only a "
                            "graph input's coordinates are renamed")
    return term.Input(tuple(labels.get(lab, lab) for lab in t.labels), t.index, t.one_hot)


def _parameter(x) -> bool:
    """Whether ``x`` is a parameter graph input a contraction may bind: its axes have no coordinates of their own
    (`term.STORAGE`). Routing only: `to_term` refuses, by value kind, any other read of a parameter."""
    return isinstance(x, Lowered) and isinstance(x.term, term.Input) and any(
        lab is not None and lab.sort == term.STORAGE for lab in x.labels)


def _ein(subscripts: str, *operands: Lowered, parameters=None, sizes=()) -> Lowered:
    """The contraction ``subscripts`` (an einsum over the operands' torch axes) as one `Ein`. A letter is one
    coordinate: its feature and batch axes must carry one label in every operand, its position axes are renamed to its
    first one's. A second letter on one position label reads that position twice, as the (query, key) pairs of
    pairwise scores: both letters take the pair's counted labels (``parameters.pair``, from the operands' traced
    ``sizes``: per operand each build's shape). A parameter operand acts as a matrix on the other's trailing axis,
    bound by ``parameters.matrix`` (the frontend's ``F.linear``)."""
    inputs, out = subscripts.split("->")
    if any(map(_parameter, operands)):
        (x, w), (xs, ws) = operands, inputs.split(",")
        joined = set(xs) & set(ws)
        if _parameter(x) or len(ws) != 2 or len(joined) != 1 or xs[-1] not in joined or out != xs[:-1] + \
                ws.replace(xs[-1], ""):
            raise FrontendError("it reads a parameter other than as a matrix acting on its other operand's trailing "
                                "axis")
        return parameters.matrix(x, w, ws.index(xs[-1]))
    letters: dict[str, term.Label] = {}
    first: dict[str, tuple[int, int]] = {}      # a letter's first (operand, torch axis)
    pair = None
    for i, (x, letters_of) in enumerate(zip(operands, inputs.split(","))):
        for j, (c, lab) in enumerate(zip(letters_of, x.labels, strict=True)):
            if lab is None:
                raise FrontendError("a contraction over a broadcast singleton axis")
            known = letters.get(c)
            if known is None:
                if lab in letters.values():         # another letter's coordinates
                    if lab.sort != term.POSITION or pair or any(k.sort == term.KEY for k in letters.values()):
                        raise FrontendError(f"a contraction whose result holds the axis {lab.name} twice: only a "
                                            "second position is read, as the keys of pairwise scores")
                    pair = next(d for d, k in letters.items() if k == lab), c
                letters[c], first[c] = lab, (i, j)
            elif known != lab and {lab.sort, known.sort} - {term.POSITION, term.KEY}:
                raise FrontendError(f"a contraction joins the different axes {known.name} and {lab.name}")
    if pair:
        (qi, qj), (ki, kj) = first[pair[0]], first[pair[1]]
        letters[pair[0]], letters[pair[1]] = parameters.pair(operands[qi], qj, operands[ki], kj,
                                                             [s[qj] for s in sizes[qi]], [s[kj] for s in sizes[ki]])
    args = [_named(x.term, {lab: letters[c] for c, lab in zip(letters_of, x.labels) if letters[c] != lab})
            for x, letters_of in zip(operands, inputs.split(","))]
    labels = [letters[c] for c in out]
    return Lowered(term.ein(tuple(labels), *args), labels)


def _addmm(a) -> Lowered:
    """beta self + alpha mat1 mat2, a unit coefficient left out and self ignored at beta 0 (torch's, NaN included)."""
    def scaled(t, c):
        return t if c == 1 else co("mul", t, literal(c))
    product = _product("ij,jk->ik", a, "mat1", "mat2")
    acting = _parameter(a["mat1"]) or _parameter(a["mat2"])       # a matrix action, bound (`_ein`)
    out = Lowered(scaled(product.term, a["alpha"]), product.labels) if a["alpha"] == 1 or not acting \
        else a["parameters"].scale(product, a["alpha"])
    if a["beta"] == 1 and acting and _parameter(a["self"]):     # F.linear's bias, its shape checked there
        return a["parameters"].bias(out, a["self"])
    if a["beta"] != 0:
        return Lowered(co("add", out.term, scaled(_expand(a["self"].term, product.labels), a["beta"])), out.labels)
    return out


def _product(subscripts: str, a, *names: str) -> Lowered:
    """`_ein` of the arguments ``names``."""
    return _ein(subscripts, *(a[name] for name in names), parameters=a["parameters"],
                sizes=[a["sizes"][name] for name in names])


# ATen contraction packet -> its arguments by schema name (tensors as `Lowered`; "sizes": each one's shape in every
# build) -> its value over one `Ein`, the contraction's subscripts over its operands' torch axes (`_ein`)
CONTRACTIONS = {
    "mm": lambda a: _product("ij,jk->ik", a, "self", "mat2"),
    "bmm": lambda a: _product("bij,bjk->bik", a, "self", "mat2"),
    "addmm": _addmm,
}


def contracted_only(gm: fx.GraphModule, parameters: set[int]) -> tuple[set[int], set[int]]:
    """The placeholders (by position; ``parameters``: those reading a parameter) every use of which is a
    `CONTRACTIONS` call, and among them those every such call also reads a parameter (its matrix acts on them)."""
    placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
    read = {node: k for k, node in enumerate(placeholders)}
    contracted = {k for k, node in enumerate(placeholders) if node.users and all(
        user.op == "call_function" and packet(user.target) in CONTRACTIONS for user in node.users)}
    acted = {k for k in contracted - parameters if all(
        any(read.get(m) in parameters for m in user.all_input_nodes) for user in placeholders[k].users)}
    return contracted, acted


# ----- index-only ops (reader (b)) ------------------------------------------------------------------------------------
# An index-only op reads one operand entry per output entry. Its law proposes `Move`s over the operand's labels (a
# torch axis per label, None for a singleton); the core certifies at every build that they read what torch's op reads
# on an injective encoding of the operand (`certify`, `Core/IndexTable.lean`). New feature axes take the frontend's dim
# for their sizes over the builds (``dim``).

def _ones(sizes) -> bool:
    return set(sizes) == {1}


def _fresh(d, used) -> term.Label:
    """A feature label of dim ``d`` no label in ``used`` is."""
    lab, k = term.feature(d), 1
    while lab in used:
        lab, k = term.feature(d, f"#{k}"), k + 1
    used.add(lab)
    return lab


def _relabel(t: term.Term, labels) -> term.Term:
    """``t`` with its labels in the order ``labels`` (a coordinate-preserving relabel), itself where already so."""
    labels = tuple(lab for lab in labels if lab is not None)
    return t if tuple(t.labels) == labels else term.move(labels, term.Radix((), ()), t)


def _groups(ins: list, outs: list) -> list[tuple[list[int], list[int]]]:
    """Row-major runs of input and output axes (axes of extent 1 in every build left out) whose extents have equal
    products in every build (a view keeps each build's element count, so the last run closes)."""
    i = [k for k, sizes in enumerate(ins) if not _ones(sizes)]
    j = [k for k, sizes in enumerate(outs) if not _ones(sizes)]
    runs, a, b = [], [], []

    def product(axes, sizes):
        return tuple(math.prod(s) for s in zip(*(sizes[k] for k in axes))) if axes else (1,) * len(ins[0] or outs[0])
    while i or j:
        pa, pb = product(a, ins), product(b, outs)
        if a and b and pa == pb:
            runs.append((a, b))
            a, b = [], []
        elif j and (not i or a and pa[0] > pb[0] or not b and a):
            b = b + [j.pop(0)]
        else:
            a = a + [i.pop(0)]
    if a or b:
        runs.append((a, b))
    return runs


def _view(x: Lowered, a, ins, outs, dim) -> Lowered:
    """A row-major regroup of the trailing feature axes (`reshape.regrouped`, the reshape primitive's own term), the
    batch and position axes passing through: each run of axes of equal extent products keeps its label where it is
    one non-feature axis of unchanged extent, else holds features only."""
    if any(lab is not None and _ones(sizes) for lab, sizes in zip(x.labels, ins)):
        raise FrontendError("a view of a labelled axis of extent 1 in every build")
    labels = [None] * len(outs)
    for run_in, run_out in _groups(ins, outs):
        if all(x.labels[k].sort == term.FEATURE for k in run_in):
            continue
        if not (len(run_in) == len(run_out) == 1 and ins[run_in[0]] == outs[run_out[0]]):
            raise FrontendError("a view regrouping the batch or a position axis: its extents would be read off the "
                                "traced builds")
        labels[run_out[0]] = x.labels[run_in[0]]
    features = [k for k, lab in enumerate(labels) if lab is None and not _ones(outs[k])]
    source = [lab for lab in x.term.labels if lab.sort == term.FEATURE]
    lead = len(x.term.labels) - len(source)
    if any(lab.sort == term.FEATURE for lab in x.term.labels[:lead]):
        raise FrontendError("a view of a layout whose features do not trail its batch and position axes")
    before, after = tuple(lab.dim for lab in source), tuple(dim(outs[k]) for k in features)
    if before == after:
        targets, t = source, x.term
    else:
        used = set(x.term.labels)
        t = regrouped(x.term, before, after, tuple(_fresh(d, used) for d in after), after)
        targets = t.labels[lead:]
    for k, lab in zip(features, targets, strict=True):
        labels[k] = lab
    return Lowered(t, labels)


def _permute(x: Lowered, a, ins, outs, dim) -> Lowered:
    labels = [x.labels[d % len(x.labels)] for d in a["dims"]]
    return Lowered(_relabel(x.term, labels), labels)


def _unsqueeze(x: Lowered, a, ins, outs, dim) -> Lowered:
    labels = list(x.labels)
    labels.insert(a["dim"] % (len(labels) + 1), None)
    return Lowered(x.term, labels)


def _squeeze(x: Lowered, a, ins, outs, dim) -> Lowered:
    """Axes of extent 1 in every build removed (one of extent 1 in some builds only changes the rank, which `to_term`
    refuses); a removed axis must be a singleton."""
    dims = a.get("dim")
    named = range(len(ins)) if dims is None else [d % len(ins) for d in ((dims,) if isinstance(dims, int) else dims)]
    gone = {k for k in named if _ones(ins[k])}
    if any(x.labels[k] is not None for k in gone):
        raise FrontendError("a squeeze of a labelled axis of extent 1 in every build")
    return Lowered(x.term, [lab for k, lab in enumerate(x.labels) if k not in gone])


def _grow(x: Lowered, a, ins, outs, dim) -> Lowered:
    """A singleton (or new leading) axis grown to a feature axis of the frontend's dim for its sizes, by `Bc`."""
    lead = len(outs) - len(ins)
    used, labels, grown = set(x.term.labels), [], []
    for k, sizes in enumerate(outs):
        source = x.labels[k - lead] if k >= lead else None
        if source is None and not _ones(sizes):
            source = _fresh(dim(sizes), used)
            grown.append(source)
        labels.append(source)
    t = x.term
    for new in grown:
        t = term.move([lab for lab in labels if lab in t.labels or lab is new], term.Bc(new, new.dim), t)
    return Lowered(t, labels)


def _fixed_feature(x: Lowered, k: int, what: str) -> term.Label:
    lab = x.labels[k]
    if lab is None or lab.sort != term.FEATURE or lab.dim.size.powers:
        kind = "a growing feature" if lab is not None and lab.sort == term.FEATURE else "the batch or a position"
        raise FrontendError(f"a {what} of {kind} axis: only a fixed-count feature axis is selected by literal indices")
    return lab


def _pick(x: Lowered, a, ins, outs, dim) -> Lowered:
    k = a["dim"] % len(ins)
    if _ones(ins[k]):
        return Lowered(x.term, [lab for j, lab in enumerate(x.labels) if j != k])
    lab = _fixed_feature(x, k, "select")
    labels = [other for j, other in enumerate(x.labels) if j != k]
    return Lowered(term.move([v for v in labels if v is not None], term.Gat(lab, None, a["index"] % ins[k][0]), x.term),
                   labels)


_ATEN = torch.ops.aten
# Core ATen overload (another overload of the packet, as `view.dtype`, reads values) -> (operand, arguments by schema
# name, per torch axis its sizes over the builds for the operand and the output, the frontend's dim for a run of
# sizes) -> its `Move`s
INDEX = {
    _ATEN.view.default: _view, _ATEN.permute.default: _permute, _ATEN.unsqueeze.default: _unsqueeze,
    _ATEN.squeeze.dims: _squeeze, _ATEN.expand.default: _grow, _ATEN.select.int: _pick,
    _ATEN.alias.default: lambda x, a, ins, outs, dim: x,
}


def _encoded(node: fx.Node, operand: torch.Tensor) -> torch.Tensor:
    args, kwargs = tree_map(lambda v: operand if isinstance(v, fx.Node) else v, (node.args, node.kwargs))
    return node.target(*args, **kwargs)


def certify(node: fx.Node, builds: list[fx.Node], x: Lowered, read) -> None:
    """Refuse unless the core certifies, at every build, that ``read``'s moves over the operand read at each output
    entry the operand entry torch's op reads on ``arange`` (agreeing on a fixed non-monotone permutation of it, so
    the op reads no values) (`Core/IndexTable.lean`)."""
    from . import core
    from .defn import reads
    if not core.available():
        raise FrontendError(f"{node.target}: its index map needs the verified core's index-table certificate "
                            f"({core.UNAVAILABLE.name})")
    source = term.Input(tuple(lab for lab in x.labels if lab is not None), 0)
    local = read(Lowered(source, x.labels))
    ports = [SimpleNamespace(dims=tuple(lab.dim for lab in t.labels if lab.sort == term.FEATURE))
             for t in (source, local.term)]
    wire, labels = reads.valued(SimpleNamespace(inputs=ports[:1], output=ports[1], attrs={}), term.Defn(local.term),
                                "")
    for build in builds:
        shape, out = tuple(build.args[0].meta["val"].shape), tuple(build.meta["val"].shape)
        sizes = {lab: n for lab, n in zip(x.labels, shape) if lab is not None}
        sizes |= {lab: n for lab, n in zip(local.labels, out) if lab is not None}
        encoding = torch.arange(math.prod(shape), dtype=torch.int64)
        shuffled = torch.randperm(encoding.numel(), generator=torch.Generator().manual_seed(0))
        table = _encoded(build, encoding.reshape(shape))
        if not torch.equal(_encoded(build, shuffled.reshape(shape)), shuffled[table]):
            raise FrontendError(f"{node.target}: it reads operand values, not only their positions")

        def axes(ls, extents):
            return " ".join([str(len(ls)), *(f"{'_' if lab is None else labels.index(lab)} {n}"
                                             for lab, n in zip(ls, extents))])
        if any(lab not in sizes for lab in labels):
            raise FrontendError(f"{node.target}: its proposed index map has an axis neither the operand nor the "
                                "output has")
        request = " ".join(["index.table" + wire, str(len(labels)), *(str(sizes[lab]) for lab in labels),
                            axes(local.labels, out), "1", axes(x.labels, shape), str(table.numel()),
                            *(f"0 {v}" for v in table.reshape(-1).tolist())])
        if core.ask(request) != "1":
            raise FrontendError(f"{node.target}: the core does not certify its proposed index map "
                                f"{type(local.term).__name__} at the build of operand shape {list(shape)}")


def packet(target) -> str:
    """An ATen op's law key; another namespace's op is qualified, so no table lists it."""
    name = target.overloadpacket.__name__.removesuffix("_")
    return name if target.namespace == "aten" else f"{target.namespace}::{name}"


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
    """``call(*operands)`` traced to Core ATen, functionalised (an in-place write is its out-of-place op, seen by
    every alias); the operands are its placeholders, everything else is baked in."""
    return make_fx(torch.func.functionalize(call), decomposition_table=decompositions())(*operands)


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


class _Arguments(dict):
    """A law's arguments; ``truth`` records whether it read which are bools (so reads them as truth values)."""
    truth = False

    def __getitem__(self, name):
        self.truth |= name == "booleans"
        return super().__getitem__(name)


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
    """A reduction's term over the labels of its reduced axes (`REDUCTIONS`, `NORMALISERS`)."""
    if a.get("dtype") not in (None, node.args[0].meta["val"].dtype) or a.get("dtype") == torch.bool:
        raise FrontendError(f"{node.target}: a reduction in another dtype, or in bool (torch's saturates)")
    dims = (a["dim"],) if isinstance(a.get("dim"), int) else a.get("dim")
    axes = sorted({d % len(x.labels) for d in dims} if dims else range(len(x.labels)))
    over = tuple(x.labels[d] for d in axes if x.labels[d] is not None)
    if any(lab.sort == term.BATCH for lab in over):
        raise FrontendError(f"{node.target}: a lowered reduction over the batch axis, which only the objective reads")
    if (law := NORMALISERS.get(packet(node.target))) is not None:
        return Lowered(law(over, x.term, counts), x.labels)
    labels = [None if d in axes else lab for d, lab in enumerate(x.labels) if a.get("keepdim") or d not in axes]
    return Lowered(REDUCTIONS[packet(node.target)](over, x.term, a, counts), labels)


def result_axes(out: Lowered, read: dict, feature, singleton) -> list:
    """Per torch axis of a lowered result, its axis: ``read``'s (label -> the axis of a computed input the term reads),
    ``feature(label)`` for a new feature label, ``singleton`` for a singleton; the term's labels must be the result's in
    torch order."""
    kept = tuple(lab for lab in out.labels if lab is not None)
    if not read or tuple(out.term.labels) != kept:
        raise FrontendError("its result's term does not label its torch axes in order")
    if any(lab not in read and lab.sort != term.FEATURE for lab in kept):
        raise FrontendError("its result has a batch or position axis none of its operands has")
    return [singleton if lab is None else read[lab] if lab in read else feature(lab) for lab in out.labels]


def to_term(gms: list[fx.GraphModule], inputs: list[Lowered], dim=None, replays: list[fx.GraphModule] = (),
            parameters=None) -> Lowered:
    """Read the base build's lowered graph (``gms[0]``, agreeing with every build's by `signature`) as a term over
    ``inputs``, one per placeholder; ``dim`` gives a new feature axis's dim from its sizes over the builds, and
    ``parameters`` binds a contraction's parameter reads (`_ein`, `_addmm`): a node whose term still reads one, or which
    fails reading one, is refused naming it (`_unbound`), before a binder defines its term. Each index map is also
    certified on ``replays``, the call lowered at other batch and position extents."""
    def ops(gm):        # its calls and their operand nodes: the sizes they read may follow the replayed extents
        return [(n.op, n.target, [m.name for m in n.all_input_nodes]) for n in gm.graph.nodes]
    if any(ops(gm) != ops(gms[0]) for gm in replays):
        raise FrontendError("it lowers to other Core ATen ops at a replayed batch or position extent")
    graphs = [list(gm.graph.nodes) for gm in gms]
    replayed = [list(gm.graph.nodes) for gm in replays]
    placeholders = iter(inputs)
    env, stated = {}, set()
    *nodes, output = graphs[0]
    for k, node in enumerate(nodes):
        if node.op == "placeholder":
            env[node] = next(placeholders)
            _shaped(env[node], [build[k] for build in graphs])
            continue
        try:
            env[node] = _node_term(node, k, graphs, replayed, env, dim, parameters, stated)
        except (FrontendError, DerivationError) as error:      # a law refusing a parameter operand, as that read
            for m in node.all_input_nodes:
                _unbound(env[m], parameters, f" ({error})")
            raise
        _unbound(env[node], parameters)
        _shaped(env[node], [build[k] for build in graphs])
    results = output.args[0] if isinstance(output.args[0], (tuple, list)) else (output.args[0],)
    if len(results) != 1 or not isinstance(results[0], fx.Node):
        raise FrontendError(f"it returns {results!r}: a lowered call reads one tensor result")
    _unbound(env[results[0]], parameters)
    return Lowered(env[results[0]].term, env[results[0]].labels, frozenset(stated))


def _shaped(x: Lowered, builds: list[fx.Node], pointwise: bool = True) -> None:
    """Refuse ``x`` unless it labels each torch axis of its node, None only where every build's extent is 1. A bare
    literal is the same along every axis, so it stands for any shape where only a pointwise law reads it."""
    if isinstance(x.term, term.Const) and not x.labels and pointwise:
        return
    for node in builds:
        shape = list(node.meta["val"].shape)
        if len(x.labels) != len(shape) or any(lab is None and n != 1 for lab, n in zip(x.labels, shape)):
            raise FrontendError(f"{node.name} labels {sum(lab is not None for lab in x.labels)} of the axes of its "
                                f"torch shape {shape}: the others' extents are not 1")


def _unbound(x: Lowered, parameters, cause: str = "") -> None:
    """Refuse ``x`` if its term reads a parameter graph input (``parameters.reads``, by value kind): a contraction's
    bound weight or bias is read through its binder's result."""
    read = parameters.reads(x.term) if parameters is not None else ()
    if read:
        raise FrontendError(f"it reads parameter {read[0]!r} other than as a contraction's bound weight or an F.linear "
                            f"bias{cause}")


def _node_term(node, k: int, graphs, replayed, env, dim, parameters, stated: set) -> Lowered:
    """`to_term`'s term of call ``node`` (the ``k``th of each build's ``graphs``) over its operands' (``env``)."""
    if node.op != "call_function":
        raise FrontendError(f"it reads the tensor constant {node.target}: a lowered call reads its operands and "
                            "Scalar literals only")
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype.is_complex:
        raise FrontendError(f"{node.target} computes a {getattr(val, 'dtype', type(val).__name__)} value; a "
                            "lowered call reads real values only (a bool as its 0/1 indicator)")
    a = {name: env[v] if isinstance(v, fx.Node) else v for name, v in arguments(node).items()}
    tensors = [v for v in a.values() if isinstance(v, Lowered)]
    key = packet(node.target)
    if key in CONTRACTIONS or node.target in INDEX or key in REDUCTIONS or key in NORMALISERS:
        for name, v in a.items():
            if isinstance(v, Lowered):
                _shaped(v, [arguments(nodes[k])[name] for nodes in graphs], pointwise=False)
    if key in CONTRACTIONS:
        sizes = {name: [tuple(arguments(nodes[k])[name].meta["val"].shape) for nodes in graphs]
                 for name, v in a.items() if isinstance(v, Lowered)}
        return CONTRACTIONS[key](a | {"parameters": parameters, "sizes": sizes})
    if node.target in INDEX:
        x = a["self"]
        builds = [nodes[k] for nodes in graphs]
        ins = list(zip(*(tuple(b.args[0].meta["val"].shape) for b in builds)))
        outs = list(zip(*(tuple(b.meta["val"].shape) for b in builds)))
        if len({len(b.meta["val"].shape) for b in builds}) != 1:
            raise FrontendError(f"{node.target}: an output rank that differs between builds")
        moves = functools.partial(lambda law, v: law(v, a, ins, outs, dim), INDEX[node.target])
        certify(node, [*builds, *(nodes[k] for nodes in replayed)], x, moves)
        return moves(Lowered(_relabel(x.term, x.labels), x.labels, x.stated))
    if key in REDUCTIONS or key in NORMALISERS:
        dims = (a["dim"],) if isinstance(a.get("dim"), int) else a.get("dim") or range(len(tensors[0].labels))
        counts = [math.prod(nodes[k].args[0].meta["val"].shape[d] for d in dims) for nodes in graphs]
        x = tensors[0]
        if val.dtype == torch.bool and node.args[0].meta["val"].dtype != torch.bool:
            x = Lowered(_not(_equal({"self": x.term, "other": 0})), x.labels)
        return _reduce(node, a, x, counts)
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
    packed = _Arguments({n: _expand(v.term, target) if isinstance(v, Lowered) else v for n, v in a.items()}
                        | {"booleans": booleans})
    out = co(name, tensors[0].term) if name is not None else law(packed)
    if out is None:
        raise FrontendError(f"{node.target}: no scalar law for these operands")
    if val.dtype == torch.bool and booleans and not packed.truth and len(booleans) == len(tensors):
        out = _not(_equal({"self": out, "other": 0}))       # real arithmetic on bools: torch's result is 1[v != 0]
    if name is None and (key, node.target._overloadname) in TIED:
        stated.add(TIES)
    return Lowered(out, labels)
