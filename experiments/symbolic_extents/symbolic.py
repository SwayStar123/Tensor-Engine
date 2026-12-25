"""Prototype: a symbolic extent certificate. One run of the traced fx graph on fake tensors whose batch and position
axes are ShapeEnv symbols gives every shape-derived scalar as an exact expression and every tensor a symbolic shape; an
ATen-level abstract interpretation (`Stability`) classifies each value-free tensor as stable under a change of extents.
A scalar is extent-free when the verified core proves ``expr == traced value`` at every extent >= 2
(`shape_guards.always`, `Core/Guard.lean`), after a cheap exact falsifier search. Not shipped code."""
from __future__ import annotations

import itertools
import time
from dataclasses import dataclass, field

import sympy
import torch
import torch.fx as fx
from torch._dispatch.python import enable_python_dispatcher
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext
from torch.utils._python_dispatch import TorchDispatchMode

try:
    from tensor_engine import shape_guards
except ImportError:      # master before `cl-frontend-holes-3`: no core prover, only sympy's reduction
    shape_guards = None

aten = torch.ops.aten
SCALARS = (torch.SymInt, torch.SymFloat, torch.SymBool)

# ---------------------------------------------------------------------------------------------------------------
# expressions: torch's sympy functions to the guard language the core reads


def converted(e: sympy.Basic) -> sympy.Basic:
    """ShapeEnv expression ``e`` in `shape_guards`' sympy forms; `Unread` outside them."""
    name = type(e).__name__
    if e.is_Symbol or e.is_Number or e in (sympy.true, sympy.false):
        return e
    args = [converted(a) for a in e.args]
    if name in ("FloorDiv", "CleanDiv"):
        return sympy.floor(args[0] / args[1])
    if name in ("Mod", "PythonMod"):
        return shape_guards.mod(*args) if shape_guards else sympy.Mod(*args)
    if name in ("ToFloat", "OpaqueUnaryFn_identity"):
        return args[0]
    if name in ("IntTrueDiv", "FloatTrueDiv"):
        return args[0] / args[1]
    if name in ("PowByNatural", "FloatPow") and args[1].is_Integer and args[1] >= 0:
        return args[0] ** args[1]
    if name in ("FloorToInt", "floor"):
        return sympy.floor(args[0])
    if name in ("CeilToInt", "ceiling"):
        return sympy.ceiling(args[0])
    if name in ("Add", "Mul", "Max", "Min", "And", "Or"):
        return getattr(sympy, name)(*args)
    if name == "Pow" and args[1].is_Integer and args[1] >= 0:
        return args[0] ** args[1]
    if name == "Not":
        return negated(args[0])
    if isinstance(e, sympy.core.relational.Relational):
        return type(e)(*args)
    raise Unread(name)


class Unread(ValueError):
    """An expression outside the guard language."""


NEGATIONS = {sympy.Eq: sympy.Ne, sympy.Ne: sympy.Eq, sympy.Lt: sympy.Ge, sympy.Ge: sympy.Lt, sympy.Le: sympy.Gt,
             sympy.Gt: sympy.Le}


def negated(g: sympy.Basic) -> sympy.Basic:
    """The negation of a guard, as a formula without `Not` (the core's language has none)."""
    if type(g) in NEGATIONS:
        return NEGATIONS[type(g)](*g.args)
    if isinstance(g, (sympy.And, sympy.Or)):
        return (sympy.Or if isinstance(g, sympy.And) else sympy.And)(*map(negated, g.args))
    raise Unread(type(g).__name__)


def proved(formula: sympy.Basic) -> bool:
    """``formula`` proved at every extent >= 2: by the verified core where it is built, else only sympy's reduction."""
    if formula is sympy.true:
        return True
    if shape_guards is None:
        steps = {s: sympy.Symbol(f"{s}_step", integer=True, nonnegative=True) + 2 for s in formula.free_symbols}
        return formula.subs(steps) is sympy.true
    return shape_guards.always(formula)


ENUMERATED = 4096      # `proved_on` proves a claim at each value of an extent bounded above, up to this many


def interval(g: sympy.Basic):
    """Guard ``g`` as (symbol, low, high) when it bounds one extent by a number; None otherwise."""
    if not isinstance(g, (sympy.Le, sympy.Lt, sympy.Ge, sympy.Gt)):
        return None
    a, b = g.args
    if a.is_Number and b.is_Symbol:
        a, b, g = b, a, type(g).reversed(b, a)
    if not (a.is_Symbol and b.is_Integer):
        return None
    c = int(b)
    return {sympy.Le: (a, None, c), sympy.Lt: (a, None, c - 1), sympy.Ge: (a, c, None),
            sympy.Gt: (a, c + 1, None)}[type(g)]


def proved_on(claim: sympy.Basic, hypotheses: list) -> bool:
    """``claim`` proved at every extent >= 2 where each hypothesis holds. The core proves closed claims at extents >= 2
    only (`Core/Guard.lean`), so: a lower bound k on an extent shifts it (x = x' + k - 2), an upper bound enumerates it
    (at most `ENUMERATED` values), any other hypothesis h makes the claim ``claim or not h``."""
    low, high, rest = {}, {}, []
    for h in hypotheses:
        bound = interval(h)
        if bound is None:
            rest.append(h)
            continue
        s, lo, hi = bound
        if lo is not None:
            low[s] = max(low.get(s, 2), lo)
        if hi is not None:
            high[s] = min(high.get(s, hi), hi)
    try:
        claim = sympy.Or(claim, *map(negated, rest)) if rest else claim
    except Unread:
        pass        # the claim alone: stronger
    cases = [claim]
    for s, hi in high.items():
        lo = low.pop(s, 2)
        if hi - lo >= ENUMERATED:
            continue
        cases = [case.subs(s, v) for case in cases for v in range(lo, hi + 1)]
        if len(cases) > ENUMERATED:
            return False
    shift = {s: s + lo - 2 for s, lo in low.items() if lo > 2}
    return all(case is sympy.true or case is not sympy.false and proved(case.subs(shift)) for case in cases)


def points(hints: dict) -> list[dict]:
    """Extents the falsifier evaluates: each symbol alone at values around its traced one and far from it, then all
    together (exact evaluation, no run of the model)."""
    out = []
    for s, n in hints.items():
        for v in {2, 3, 4, 5, 7, n - 1, n + 1, n // 2, 2 * n, 2 * n + 1, 3 * n + 2, 64 * n, 1000 * n + 7, 2 ** 20 + 1}:
            if v >= 2 and v != n:
                out.append({**hints, s: v})
    for scale in (2, 3, 17, 1024):
        out.append({s: scale * n + 1 for s, n in hints.items()})
    return out


@dataclass
class Verdict:
    ok: bool
    kind: str        # const | proved | stable | falsified | unproved | data | dep | norun | domain
    detail: str = ""

    def __str__(self):
        return f"{'accept' if self.ok else 'refuse'}:{self.kind}" + (f" ({self.detail})" if self.detail else "")


def constant(expr, hints: dict, domain: list) -> Verdict:
    """Whether scalar expression ``expr`` is the same at every extent (where each guard of ``domain`` holds)."""
    if not isinstance(expr, sympy.Basic) or not expr.free_symbols:
        return Verdict(True, "const")
    hints = {s: n for s, n in hints.items() if s in expr.free_symbols or any(s in g.free_symbols for g in domain)}
    if not set(expr.free_symbols) <= set(hints):
        return Verdict(False, "unproved", f"{expr} reads a size that is no input extent")
    at = {s: sympy.Integer(v) for s, v in hints.items()}
    traced = expr.xreplace(at)
    for point in points({s: hints[s] for s in expr.free_symbols if s in hints}):
        there = {s: sympy.Integer(v) for s, v in {**hints, **point}.items()}
        if all(g.xreplace(there) is sympy.true for g in domain) and expr.xreplace(there) != traced:
            moved = {str(s): v for s, v in point.items() if v != hints[s]}
            return Verdict(False, "falsified", f"{expr} is {traced} as traced, {expr.xreplace(there)} at {moved}")
    try:
        claim = sympy.Eq(converted(expr), converted(traced), evaluate=False) \
            if not isinstance(expr, sympy.logic.boolalg.Boolean) else (converted(expr) if traced is sympy.true
                                                                       else negated(converted(expr)))
        hypotheses = [converted(g) for g in domain]
    except Unread as error:
        return Verdict(False, "unproved", f"{expr}: {error} is outside the guard language")
    if claim is sympy.true or proved_on(claim, hypotheses):
        return Verdict(True, "proved", str(expr))
    return Verdict(False, "unproved", f"{expr} == {traced} is not proved at every extent")


# ---------------------------------------------------------------------------------------------------------------
# tensors: stability under a change of extents, one rule per ATen op class

DATA, DEP = "data", "dep"       # reads an input's values; depends on the extents in a way no rule certifies


@dataclass(frozen=True)
class Free:
    """A value-free tensor whose entry at an index is the same at every extent where the index exists. Per axis: "F" a
    fixed size, "U" a symbolic size the entries do not vary along, "I" a symbolic size they vary along (by index)."""
    axes: tuple[str, ...]


def symbolic(size) -> bool:
    return isinstance(size, SCALARS) and bool(size.node.expr.free_symbols)


def tags_of(shape, sym: str = "U") -> tuple[str, ...]:
    return tuple(sym if symbolic(n) else "F" for n in shape)


def broadcast(shapes_tags: list[tuple[tuple, tuple]], out_shape) -> tuple[str, ...]:
    out = []
    for j in range(-1, -len(out_shape) - 1, -1):
        tag = "F"
        for shape, tags in shapes_tags:
            if len(shape) >= -j and tags[j] != "F":
                tag = "I" if "I" in (tag, tags[j]) else "U"
        if tag == "F" and symbolic(out_shape[j]):
            tag = "U"
        out.append(tag)
    return tuple(reversed(out))


SHAPE_ONLY = {"zeros_like", "ones_like", "full_like", "new_zeros", "new_ones", "new_full", "empty_like", "new_empty",
              "sym_size", "sym_numel", "dim", "size"}
FACTORIES = {"zeros", "ones", "full", "empty"}
PASS = {"alias", "detach", "clone", "contiguous", "_to_copy", "to", "lift_fresh", "lift_fresh_copy", "type_as",
        "positive", "view_as_real", "requires_grad_", "detach_"}
REDUCTIONS = {"sum", "mean", "amax", "amin", "prod", "all", "any", "var", "std", "logsumexp", "norm", "max", "min",
              "argmax", "argmin"}


class Stability(TorchDispatchMode):
    """Tags every tensor an ATen op returns (`DATA`, `DEP` with a reason, or `Free`)."""

    def __init__(self):
        super().__init__()
        self.tags: dict[int, object] = {}
        self.keep: list = []
        self.reasons: dict[int, str] = {}
        self.unruled: dict[str, int] = {}

    def tag(self, x, value, reason: str = "") -> None:
        self.tags[id(x)] = value
        self.keep.append(x)
        if reason:
            self.reasons[id(x)] = reason

    def of(self, x):
        """An untagged tensor is a parameter, buffer or literal: fixed."""
        return self.tags.get(id(x), Free(("F",) * x.dim()))

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        out = func(*args, **kwargs)
        outs = [o for o in (out if isinstance(out, (tuple, list)) else [out]) if isinstance(o, torch.Tensor)]
        if outs:
            value, reason = self.rule(func, args, kwargs, outs[0])
            for o in outs:
                self.tag(o, value if o is outs[0] or not isinstance(value, Free) or len(value.axes) == o.dim()
                         else DEP, reason)
        return out

    def rule(self, func, args, kwargs, out):
        name = func._schema.name.split("::")[-1]
        base = name[:-1] if name.endswith("_") and not name.endswith("__") else name
        flat = [a for a in itertools.chain(args, kwargs.values())]
        tensors = [a for a in flat if isinstance(a, torch.Tensor)]
        tensors += [t for a in flat if isinstance(a, (list, tuple)) for t in a if isinstance(t, torch.Tensor)]
        scalars = [a for a in flat if not isinstance(a, torch.Tensor)]
        scalars = [s for a in scalars for s in (a if isinstance(a, (list, tuple)) else [a])]
        sym_scalars = [s for s in scalars if symbolic(s)]
        tagged = [self.of(t) for t in tensors]
        if torch.Tag.nondeterministic_seeded in func.tags:
            return DEP, f"{name} draws random numbers"
        if base in SHAPE_ONLY or base in FACTORIES:
            fills = [a for a in (args[1:] if base in SHAPE_ONLY else args[1:2]) if symbolic(a)] \
                + [v for k, v in kwargs.items() if k == "fill_value" and symbolic(v)]
            if fills:
                return DEP, f"{name} is filled with a value computed from an extent"
            return Free(tags_of(out.shape)), ""
        if DATA in tagged:
            return DATA, ""
        if DEP in tagged:
            return DEP, next(self.reasons.get(id(t), "") for t in tensors if self.of(t) == DEP)
        if base == "arange":
            starts = [] if len(args) == 1 else [args[0], *args[2:]]      # (end) or (start, end[, step])
            if any(symbolic(s) for s in starts) or symbolic(kwargs.get("step")):
                return DEP, "arange starts or steps at a value computed from an extent"
            return Free(tags_of(out.shape, sym="I")), ""
        if base in PASS or torch.Tag.pointwise in func.tags or base in ("where", "masked_fill", "logical_not"):
            if sym_scalars:
                return DEP, f"{name} reads a scalar computed from an extent"
            return Free(broadcast([(t.shape, g.axes) for t, g in zip(tensors, tagged)], out.shape)), ""
        x = tagged[0] if tagged else None
        if base in ("unsqueeze", "squeeze", "transpose", "permute", "t", "expand", "slice", "select", "tril", "triu",
                    "cumsum", "view", "reshape", "_unsafe_view", "flatten", "repeat", "embedding", "index", "cat",
                    "stack", "diagonal", "unbind", "split", "split_with_sizes", "chunk", "unflatten", "movedim",
                    "narrow", "flip", "mm", "matmul", "bmm") or base in REDUCTIONS:
            structural = getattr(self, f"rule_{base}", None) or (self.rule_reduction if base in REDUCTIONS else None)
            if structural is not None:
                result = structural(args, kwargs, out, x, tensors, tagged)
                if result is not None:
                    return result
        if not sym_scalars and all(set(g.axes) <= {"F"} for g in tagged) and not any(map(symbolic, out.shape)):
            return Free(("F",) * out.dim()), ""         # a deterministic function of fixed tensors and literals
        self.unruled[name] = self.unruled.get(name, 0) + 1
        return DEP, f"no stability rule for {name} over a runtime extent"

    # each returns (tag, reason), or None for the default

    def rule_unsqueeze(self, args, kwargs, out, x, tensors, tagged):
        dim = args[1] % out.dim()
        return Free((*x.axes[:dim], "F", *x.axes[dim:])), ""

    def rule_squeeze(self, args, kwargs, out, x, tensors, tagged):
        kept = [tag for tag, n in zip(x.axes, tensors[0].shape) if tag != "F" or not (isinstance(n, int) and n == 1)]
        dims = args[1:] and (args[1] if isinstance(args[1], (list, tuple)) else [args[1]])
        if dims:
            dims = {d % tensors[0].dim() for d in dims}
            kept = [tag for j, (tag, n) in enumerate(zip(x.axes, tensors[0].shape))
                    if j not in dims or not (isinstance(n, int) and n == 1)]
        return (Free(tuple(kept)), "") if len(kept) == out.dim() else None

    def rule_transpose(self, args, kwargs, out, x, tensors, tagged):
        axes = list(x.axes)
        axes[args[1]], axes[args[2]] = axes[args[2]], axes[args[1]]
        return Free(tuple(axes)), ""

    def rule_t(self, args, kwargs, out, x, tensors, tagged):
        return Free(tuple(reversed(x.axes))), ""

    def rule_permute(self, args, kwargs, out, x, tensors, tagged):
        return Free(tuple(x.axes[d] for d in args[1])), ""

    def rule_expand(self, args, kwargs, out, x, tensors, tagged):
        lead = out.dim() - len(x.axes)
        return Free(tuple(tag if tag != "F" else ("U" if symbolic(n) else "F")
                          for tag, n in zip(("F",) * lead + x.axes, out.shape))), ""

    def rule_slice(self, args, kwargs, out, x, tensors, tagged):
        dim = (args[1] if len(args) > 1 else kwargs.get("dim", 0)) % len(x.axes)
        start = args[2] if len(args) > 2 else kwargs.get("start")
        end = args[3] if len(args) > 3 else kwargs.get("end")
        step = args[4] if len(args) > 4 else kwargs.get("step", 1)
        if symbolic(start) or symbolic(step) or isinstance(start, int) and start < 0 and x.axes[dim] != "F":
            return DEP, "a slice starts at an offset computed from an extent"
        if x.axes[dim] == "F" and isinstance(end, int) and end < 0 and symbolic(out.shape[dim]):
            return DEP, "a slice ends at an offset from an end"
        if x.axes[dim] != "F" and isinstance(end, int) and end < 0:
            return DEP, "a slice ends at an offset from a runtime end"
        tag = x.axes[dim] if x.axes[dim] != "F" else ("I" if symbolic(out.shape[dim]) else "F")
        if not symbolic(out.shape[dim]):
            tag = "F"
        return Free((*x.axes[:dim], tag, *x.axes[dim + 1:])), ""

    def rule_select(self, args, kwargs, out, x, tensors, tagged):
        dim, index = args[1] % len(x.axes), args[2]
        if symbolic(index) or x.axes[dim] == "I" and index < 0:
            return DEP, "a selection at an index computed from an extent"
        return Free((*x.axes[:dim], *x.axes[dim + 1:])), ""

    def rule_tril(self, args, kwargs, out, x, tensors, tagged):
        if any(symbolic(a) for a in args[1:]) or symbolic(kwargs.get("diagonal")):
            return DEP, "a triangle's diagonal is computed from an extent"
        return Free((*x.axes[:-2], *("I" if tag != "F" else "F" for tag in x.axes[-2:]))), ""

    rule_triu = rule_tril

    def rule_cumsum(self, args, kwargs, out, x, tensors, tagged):
        dim = args[1] % len(x.axes)
        return Free((*x.axes[:dim], "I" if x.axes[dim] != "F" else "F", *x.axes[dim + 1:])), ""

    def rule_view(self, args, kwargs, out, x, tensors, tagged):
        """Only a reshape that inserts or removes axes of one entry carries the tags."""
        def one(n):
            return isinstance(n, int) and n == 1
        source = [(tag, n) for tag, n in zip(x.axes, tensors[0].shape) if not one(n)]
        target = [n for n in out.shape if not one(n)]
        if len(source) != len(target) or any(symbolic(a) != symbolic(b) or symbolic(a) and a.node.expr != b.node.expr
                                             or not symbolic(a) and a != b for (_, a), b in zip(source, target)):
            return None
        tags = iter(tag for tag, _ in source)
        return Free(tuple("F" if one(n) else next(tags) for n in out.shape)), ""

    rule_reshape = rule__unsafe_view = rule_flatten = rule_unflatten = rule_view

    def rule_repeat(self, args, kwargs, out, x, tensors, tagged):
        lead = out.dim() - len(x.axes)
        axes = []
        for tag, n, count, size in zip(("F",) * lead + x.axes, (1,) * lead + tuple(tensors[0].shape), args[1],
                                       out.shape):
            if symbolic(count):
                if not (isinstance(n, int) and n == 1):
                    return DEP, "a repeat by a count computed from an extent of an axis with several entries"
                axes.append("U")
            elif count == 1:
                axes.append(tag)
            elif tag == "U":
                axes.append("U")
            elif tag == "F":
                axes.append("F")
            else:
                return DEP, "a repeat of an axis sized by an extent"
        return Free(tuple(axes)), ""

    def rule_embedding(self, args, kwargs, out, x, tensors, tagged):
        weight, index = tagged[0], tagged[1]
        if set(weight.axes) != {"F"}:
            return None
        return Free((*index.axes, *weight.axes[1:])), ""

    def rule_index(self, args, kwargs, out, x, tensors, tagged):
        indices = args[1]
        if len(indices) != 1 or indices[0] is None or x.axes[0] != "F":
            return None
        return Free((*self.of(indices[0]).axes, *x.axes[1:])), ""

    def rule_cat(self, args, kwargs, out, x, tensors, tagged):
        dim = (args[1] if len(args) > 1 else kwargs.get("dim", 0)) % out.dim()
        parts = [(t, g) for t, g in zip(tensors, tagged) if t.dim() == out.dim()]
        if any(g.axes[dim] != "F" for _, g in parts):
            return DEP, "a concatenation along an axis sized by an extent"
        merged = broadcast([(t.shape, g.axes) for t, g in parts], out.shape)
        return Free((*merged[:dim], "F", *merged[dim + 1:])), ""

    def rule_mm(self, args, kwargs, out, x, tensors, tagged):
        """A contraction over a fixed axis: each entry a sum of products of entries at its own indices."""
        a, b = tagged[0], tagged[1]
        if len(a.axes) < 2 or len(b.axes) < 2 or a.axes[-1] != "F" or b.axes[-2] != "F":
            return None
        lead = broadcast([(tensors[0].shape[:-2], a.axes[:-2]), (tensors[1].shape[:-2], b.axes[:-2])], out.shape[:-2])
        return Free((*lead, a.axes[-2], b.axes[-1])), ""

    rule_matmul = rule_bmm = rule_mm

    def rule_reduction(self, args, kwargs, out, x, tensors, tagged):
        dims = args[1] if len(args) > 1 else kwargs.get("dim")
        if dims is None or isinstance(dims, bool):
            dims = list(range(len(x.axes)))
        dims = {d % max(len(x.axes), 1) for d in (dims if isinstance(dims, (list, tuple)) else [dims])}
        if any(x.axes[d] != "F" for d in dims if x.axes):
            return DEP, "a reduction over an axis sized by an extent"
        keep = out.dim() == len(x.axes)
        return Free(tuple("F" if j in dims else tag for j, tag in enumerate(x.axes) if keep or j not in dims)), ""


# ---------------------------------------------------------------------------------------------------------------
# one symbolic run of a traced graph


@dataclass
class Run:
    values: dict = field(default_factory=dict)        # fx node name -> fake value
    stability: Stability | None = None
    env: ShapeEnv | None = None
    hints: dict = field(default_factory=dict)         # symbol -> traced extent
    roles: dict = field(default_factory=dict)         # symbol -> "batch" | "pos"
    names: dict = field(default_factory=dict)         # symbol -> "input.axis"
    error: str = ""                                   # the node the run stopped at, and why
    seconds: float = 0.0
    domain: list = field(default_factory=list)        # guards not true at every extent: the stated domain
    proved_guards: int = 0
    pinned: list = field(default_factory=list)        # guards fixing an extent to its traced value
    coupled: list = field(default_factory=list)       # equalities of two inputs' extents
    fixed: dict = field(default_factory=dict)         # pinned symbol -> its traced extent
    sources: dict = field(default_factory=dict)       # guard -> the fx node op whose run recorded it
    unit: list = field(default_factory=list)          # batch and position axes traced at one entry: not symbols
    branches: list = field(default_factory=list)      # shape branches inside torch's kernels: not semantic, dropped
    specialised: str = ""       # a pin the model does not have (it runs off it): the trace read an extent as a literal

    def reduced(self, expr):
        """``expr`` under the run's couplings (ShapeEnv's replacements) and pins."""
        if not isinstance(expr, sympy.Basic) or not expr.free_symbols:
            return expr
        return self.env.simplify(expr).xreplace({s: sympy.Integer(n) for s, n in self.fixed.items()})

    def guards(self) -> None:
        """Sort the run's guards: an equality of two input extents (stated: one extent), an extent pinned to its traced
        value (`pins`: the graph holds at that extent only), a guard the core proves at every extent >= 2 under those
        (certified, nothing stated), the rest the stated domain."""
        for s in self.hints:
            to = self.env.replacements.get(s)
            if to is not None and to != s:
                (self.pinned if to.is_Number else self.coupled).append(sympy.Eq(s, to, evaluate=False))
                if to.is_Number:
                    self.fixed[s] = self.hints[s]
        rest = []
        for guard in self.env.guards:
            g = guard.expr
            if g in (sympy.true, sympy.false) or not g.free_symbols:
                continue
            if self.env.simplify(g) is sympy.true:        # a coupling or pin the replacements hold
                continue
            if pins(g, self.hints, self.roles):
                self.pinned.append(g)
                self.fixed.update({s: self.hints[s] for s in g.free_symbols & set(self.hints)})
            else:
                rest.append(g)
        for g in rest:
            g = self.reduced(g)
            if g is sympy.true or not g.free_symbols:
                continue
            try:
                if proved(converted(g)):
                    self.proved_guards += 1
                    continue
            except Unread:
                pass
            if not literal_read(g) and self.sources.get(str(g), "").startswith("torch:"):
                self.branches.append(g)
            elif g not in self.domain:
                self.domain.append(g)


def pins(guard: sympy.Basic, hints: dict, roles: dict | None = None) -> bool:
    """Whether ``guard`` holds at none of the falsifier's other values of one of its extents, moved alone and with the
    other extents of its role traced at its value (two inputs' batch extents move together: a coupling is no pin):
    it fixes that extent to its traced value. Only chooses between a pin and stating the guard as the domain."""
    def false_along(moved: set) -> bool:
        line = [{**hints, **{t: p[s] for t in moved}} for p in points({s: hints[s]})]
        return all(guard.xreplace({t: sympy.Integer(v) for t, v in at.items()}) is sympy.false for at in line)

    for s in guard.free_symbols & set(hints):
        together = {t for t in hints if roles and roles.get(t) == roles.get(s) and hints[t] == hints[s]} | {s}
        if false_along({s}) and false_along(together):
            return True
    return False


def source(gm: fx.GraphModule, n) -> str:
    """``library:op`` of the fx node whose run recorded a guard: "torch" for torch's and the engine's own ops, whose
    kernels branch on shapes without changing the function they compute; "user" for a leaf of the model's code."""
    if n.op == "call_module":
        kind = type(gm.get_submodule(n.target))
        module, name = kind.__module__, kind.__name__
    else:
        module = "torch" if n.op != "call_function" else getattr(n.target, "__module__", None) or "torch"
        name = str(getattr(n.target, "__name__", n.target))
    trusted = module.split(".")[0] in ("torch", "tensor_engine", "_operator", "operator", "builtins", "math")
    return f"{'torch' if trusted else 'user'}:{name}"


def literal_read(guard: sympy.Basic) -> bool:
    """A guard ``expr == number``: what ShapeEnv records when an op takes a symbolic scalar as a plain literal (an
    eps, an integer index, a literal view size against a symbolic count), and when a shape must match a fixed one."""
    return isinstance(guard, sympy.Eq) and any(a.is_Number for a in guard.args)


def run(gm: fx.GraphModule, record: dict, dynamic: dict[str, dict[int, str]]) -> Run:
    """Run ``gm`` on fake tensors shaped like ``record``'s inputs, each axis in ``dynamic[input]`` (axis -> role) a
    symbol. Stops at the first node that does not run symbolically (`Run.error`)."""
    started = time.perf_counter()
    out = Run(env=ShapeEnv(), stability=Stability())
    mode = FakeTensorMode(shape_env=out.env, allow_non_fake_inputs=True)
    interpreter = fx.Interpreter(gm, garbage_collect_values=False)
    from torch._dynamo.source import ConstantSource
    try:
        seen = 0
        with mode, enable_python_dispatcher(), out.stability, torch.no_grad():     # symint-aware decompositions
            for n in gm.graph.nodes:
                if n.op == "output":
                    continue
                if n.op == "placeholder":
                    value = record[n.name]
                    if isinstance(value, torch.Tensor):
                        axes = dynamic.get(n.name, {})
                        context = StatelessSymbolicContext(dynamic_sizes=[
                            DimDynamic.DYNAMIC if j in axes and value.shape[j] >= 2 else DimDynamic.STATIC
                            for j in range(value.dim())])
                        out.unit += [f"{n.name}.{j}" for j in axes if value.shape[j] < 2]
                        value = mode.from_tensor(value, symbolic_context=context, source=ConstantSource(n.name))
                        for j, size in enumerate(value.shape):
                            if symbolic(size) and size.node.expr.is_Symbol:
                                s = size.node.expr
                                out.hints[s], out.roles[s] = record[n.name].shape[j], axes[j]
                                out.names[s] = f"{n.name}.{j}"
                        out.stability.tag(value, DATA)
                else:
                    args, kwargs = interpreter.fetch_args_kwargs_from_env(n)
                    try:
                        value = getattr(interpreter, n.op)(n.target, args, kwargs)
                    except Exception as error:     # noqa: BLE001 - the reason is the result
                        out.error = f"{n.name}: {type(error).__name__}: {str(error)[:200]}"
                        break
                interpreter.env[n] = out.values[n.name] = value
                for guard in out.env.guards[seen:]:
                    out.sources.setdefault(str(guard.expr), source(gm, n))
                seen = len(out.env.guards)
        out.guards()
    except Exception as error:     # noqa: BLE001
        out.error = out.error or f"{type(error).__name__}: {str(error)[:200]}"
    out.seconds = time.perf_counter() - started
    return out


def certify(r: Run, name: str) -> Verdict:
    """The symbolic counterpart of `_Builder.extent_free` for fx node ``name``."""
    if name not in r.values:
        return Verdict(False, "norun", r.error or "not run")
    if r.specialised:
        return Verdict(False, "specialised", r.specialised)
    value = r.values[name]
    return _certify(r, value)


def _certify(r: Run, value) -> Verdict:
    if isinstance(value, torch.Tensor):
        tag = r.stability.of(value)
        if tag == DATA:
            return Verdict(False, "data", "computed from a model input's values")
        if tag == DEP:
            return Verdict(False, "dep", r.stability.reasons.get(id(value), ""))
        sizes = [r.reduced(size.node.expr) if symbolic(size) else size for size in value.shape]
        for j, (size, axis) in enumerate(zip(sizes, tag.axes)):
            if isinstance(size, sympy.Basic) and axis == "I" \
                    and any(r.roles.get(s) == "batch" for s in size.free_symbols):
                return Verdict(False, "dep", f"axis {j} varies along the batch index")
        runtime = any(isinstance(size, sympy.Basic) and size.free_symbols for size in sizes)
        return Verdict(True, "stable" if runtime else "const", "".join(tag.axes))
    if isinstance(value, SCALARS):
        return constant(r.reduced(value.node.expr), r.hints, r.domain)
    if isinstance(value, (tuple, list)):
        verdicts = [_certify(r, v) for v in value]
        return next((v for v in verdicts if not v.ok), Verdict(True, "const"))
    if isinstance(value, slice):
        return _certify(r, [value.start, value.stop, value.step])
    return Verdict(True, "const")


def copy_roles(r: Run, name: str, source: str) -> dict[int, str] | Verdict:
    """The symbolic counterpart of `_Builder.copy_extents`: each output axis of copy ``name`` (from the end) sized by
    the batch extent exactly ("batch") or by position extents alone ("pos"); fixed and source-carried axes left out."""
    if name not in r.values or source not in r.values:
        return Verdict(False, "norun", r.error or "not run")
    if r.specialised:
        return Verdict(False, "specialised", r.specialised)
    out, src = r.values[name], r.values[source]
    if not isinstance(out, torch.Tensor):
        return Verdict(False, "norun", "not a tensor")
    roles = {}
    src_shape = tuple(src.shape) if isinstance(src, torch.Tensor) else ()
    for j in range(-out.dim(), 0):
        size = out.shape[j]
        if not symbolic(size):
            continue
        expr = r.reduced(size.node.expr)
        if not expr.free_symbols:
            continue
        if len(src_shape) >= -j and symbolic(src_shape[j]) and r.reduced(src_shape[j].node.expr) == expr:
            continue
        kinds = {r.roles.get(s) for s in expr.free_symbols}
        if kinds == {"batch"} and expr.is_Symbol:
            roles[j] = "batch"
        elif kinds == {"pos"}:
            roles[j] = "pos"
        else:
            return Verdict(False, "dep", f"output axis {out.dim() + j} has {expr} entries: not the source's, a fixed "
                                         "count, the batch extent or a function of position extents")
    return roles


def describe(r: Run) -> dict:
    return {"seconds": round(r.seconds, 4), "error": r.error, "symbols": {r.names[s]: n for s, n in r.hints.items()},
            "guards": len(r.env.guards) if r.env else 0, "proved_guards": r.proved_guards,
            "domain": [str(g) for g in r.domain], "pinned": [str(g) for g in r.pinned],
            "coupled": [str(g) for g in r.coupled], "fixed": {r.names[s]: n for s, n in r.fixed.items()},
            "roles": {r.names[s]: role for s, role in r.roles.items()},
            "unit": r.unit, "specialised": r.specialised, "branches": len(r.branches),
            "sources": {str(g): r.sources.get(str(g), "") for g in [*r.domain, *r.pinned]},
            "unruled": dict(r.stability.unruled) if r.stability else {}}

