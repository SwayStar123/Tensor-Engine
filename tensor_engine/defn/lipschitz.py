"""An op's Lipschitz bound (`lipschitz.OpBound`) from its term: one rule per node (`_Walk.rule`) and one for the
self-normalising shape (`_Walk.normalised`, its floor premise on the matched numerator u's RMS, `numerator_rms`), in
the inputs' common norm, else RMS. A node's state bounds its magnitude in that norm and in max and, per source (an
input index, ``W`` the parameter in its use's norm), its change; an Input's and the output's FEATURE labels must sit on
the axes `lipschitz.feature_axes` reads."""
from __future__ import annotations

import math
from fractions import Fraction
from dataclasses import dataclass, field, replace

from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..exponents import Mono
from ..graph import Dim
from ..steps import STEPS
from ..lipschitz import (NORMS, UNIT, UNIT_BOUND, ZERO, Bound, OpBound, const, convert, extent, factor, feature_axes,
                         key_count, largest, layout_of, least, no_rule, normaliser, spread, unbounded)
from . import contractions, term
from .memo import term_for
from .run import is_run, node_value
from .structure import core
from .normalise import sites

W = "W"     # the parameter's source key


@dataclass(frozen=True)
class _Fixed:
    """A fixed node's least and largest entry, least |entry| and growth (a str: why it is not derived)."""
    lo: float
    hi: float
    floor: float
    scale: Mono | str


def _floor(lo: float, hi: float) -> float:
    return 0.0 if lo <= 0 <= hi else lo if lo > 0 else -hi


def _growth(op, fn: str, *scales) -> Mono | str:
    """The growth of a fixed node's entries from its operands': a product's adds, a power's scales, a sum's is its
    operands' common one."""
    open_ = sorted({s for s in scales if isinstance(s, str)})
    if open_:
        return "; ".join(open_)
    if fn == "mul":
        return scales[0] + scales[1]
    if fn in _POWERS:
        return scales[0] * _POWERS[fn]
    return scales[0] if len(set(scales)) == 1 else f"{op.output.name}: a sum of fixed terms of different growth"


_POWERS = {"reciprocal": Fraction(-1), "rsqrt": Fraction(-1, 2), "sqrt": Fraction(1, 2)}


@dataclass(frozen=True)
class _State:
    norm: str                           # the norm its size and changes are in
    size: Bound | None                  # in norm (None: no rule in it)
    top: Bound | None                   # in max (None: not known)
    change: dict = field(default_factory=dict)          # source -> constant in norm (None: no rule in it)
    change_top: dict = field(default_factory=dict)      # source -> constant in max, where known
    fixed: _Fixed | None = None         # a fixed node's entries
    own: bool = True                    # its max bound is no mere conversion of its bound in norm (`OpBound.also`)
    alt: dict = field(default_factory=dict)             # norm -> (size, change) held directly, not converted
    refused: frozenset = frozenset()    # why it has no rule (its operands' refusal propagates)


class _NoNorm(Exception):
    """A node has no rule in the working norm."""


class _Unsized(Exception):
    """A label whose entry count the context does not give."""


def bound(primitive, op, xs: list, weight, ctx) -> OpBound:
    """`Primitive.lipschitz` from the op's term."""
    try:
        defn = term_for(primitive, op)
    except DerivationError as e:
        return no_rule(op, f"no bound derived: {e}")
    if defn is None:
        raise NotImplementedError(f"{op.kind}: no Lipschitz rule and no term")
    try:
        placed, why = _placed(op, defn.out), "its term places features off the executed axes certify measures"
    except ValueError as e:     # a tensor with no executed axis per feature dim (`lipschitz.feature_axes`)
        placed, why = False, e
    if not placed:
        return _Walk(op, xs, weight, ctx, "max").bound(defn.out, why)
    norms = {x.norm for x in xs}
    for norm in dict.fromkeys((*norms, "rms") if len(norms) == 1 else ("rms",)):
        try:
            return _Walk(op, xs, weight, ctx, norm).bound(defn.out)
        except _NoNorm:
            continue
    return no_rule(op, "no bound derived: a node of its term has no rule in RMS")


def _placed(op, out) -> bool:
    """Each Input's and the output's FEATURE labels are exactly those on its feature axes (`lipschitz.feature_axes`):
    labels bind executed axes from the last back to a run (`run.is_run`), as broadcasting aligns them, and those before
    a run from the first axis of its layout (`lipschitz.layout_of`; the default (batch, positions, *dims))."""
    def agrees(labels, tensor):
        axes = feature_axes(tensor)
        layout = layout_of(tensor)
        rank = len(tensor.dims) + 2 if layout is None else len(layout)
        widths = [lab.width or 1 for lab in labels]
        run = next((k for k, lab in enumerate(labels) if is_run(lab)), None)
        at = {lab: sum(widths[k:]) * -1 if run is None or k > run else sum(widths[:k]) - rank
              for k, lab in enumerate(labels)}
        features = [lab for lab in labels if lab.sort == term.FEATURE]
        return not any(lab.sort == term.STORAGE for lab in labels) and sorted(at[lab] for lab in features) == sorted(axes)
    inputs = [t for t in term.walk(out) if isinstance(t, term.Input)]
    return agrees(out.labels, op.output) and all(agrees(t.labels, op.inputs[t.index]) for t in inputs)


def _sum(a, b):
    return None if a is None or b is None else a + b


def _least(*xs):
    """The least of the bounds known (None: none is)."""
    known = [x for x in xs if x is not None]
    return least(*known) if known else None


def _features(labels) -> list:
    return [lab for lab in labels if lab.sort == term.FEATURE]


class _Walk:
    def __init__(self, op, xs, weight, ctx, norm):
        self.op, self.xs, self.weight, self.ctx, self.norm = op, xs, weight, ctx, norm
        self.states: dict[int, _State] = {}

    def bound(self, out, unplaced=None) -> OpBound:
        """``unplaced``: why the term's features are off the executed axes. A term of moves then still has a bound, as
        it takes each output entry from an input entry (or a fill of 0 or -inf): its largest entry is kept."""
        self.normalisers = len(sites(out))
        self.keys = {lab: self.xs[t.index].keys for t in term.walk(out) if isinstance(t, term.Input)
                     and self.xs[t.index].keys is not None for lab in t.labels if lab.sort == term.KEY}
        for t in term.walk(out, bodies=False):    # a key a move makes: its own entries, a join's every part's
            if not isinstance(t, term.Move):
                continue
            read = {lab for a in t.args for lab in a.labels}
            joined = t.ix.out if isinstance(t.ix, (term.Cat, term.Gat)) else None     # may keep its operand's label
            for made in (lab for lab in t.labels if lab.sort == term.KEY and (lab == joined or lab not in read)):
                parts = (t.ix.axes or (made,) * len(t.args)) if isinstance(t.ix, term.Cat) else (made,)
                try:
                    self.keys[made] = sum((self.count((lab,)) for lab in parts), ZERO)
                except _Unsized as e:
                    self.keys[made] = unbounded(f"{self.op.output.name}: its made key {e} has no count")
        self.keys |= {lab: key_count(self.op, self.ctx) for lab in out.labels if lab.sort == term.KEY
                      and lab not in self.keys}
        slots = {lab for lab in out.labels if lab.sort != term.FEATURE}
        keys = next((self.keys[lab] for lab in slots if lab.sort == term.KEY), None) or next(
            (self.xs[t.index].keys for t in term.walk(out) if isinstance(t, term.Input) and self.xs[t.index].keys
             is not None and slots == {lab for lab in t.labels if lab.sort != term.FEATURE}), None)
        if unplaced is not None:
            nodes = term.walk(out)
            if not all(isinstance(n, term.Input) or isinstance(n, term.Move)
                       and getattr(n.ix, "fill", 0) in (0, -math.inf) for n in nodes):
                return no_rule(self.op, f"no bound derived: {unplaced}")
            read = {n.index for n in nodes if isinstance(n, term.Input)}
            return OpBound(("max",) * len(self.xs),
                           tuple(UNIT_BOUND if i in read else ZERO for i in range(len(self.xs))),
                           largest(*(self.xs[i].size_in("max") for i in read)), "max", keys=keys)
        for node in term.walk(out, bodies=False):
            self.states[id(node)] = self.rule(node)
        s = self.states[id(out)]
        if s.size is None or None in s.change.values():
            raise _NoNorm
        op = self.op
        inputs = tuple(s.change.get(i, ZERO) for i in range(len(op.inputs)))
        also = {"max": s.top} if s.norm != "max" and s.top is not None and s.own else {}
        also |= {n: size for n, (size, _) in s.alt.items()
                 if n not in (s.norm, *also) and size is not None and (n != "keys_l1" or keys is not None)}
        return OpBound(tuple(x.norm for x in self.xs), inputs, s.size, s.norm,
                       None if op.param is None else s.change.get(W, ZERO), keys, also)

    def no(self, reason: str) -> _State:
        return self.blocked(frozenset({f"{self.op.kind} {self.op.output.name}: {reason}"}))

    def refused(self, nodes) -> _State | None:
        """The operands' refusals, propagated (None: none refuses)."""
        reasons = frozenset().union(*(self.states[id(a)].refused for a in nodes))
        return self.blocked(reasons) if reasons else None

    def blocked(self, reasons: frozenset) -> _State:
        infinite = Bound("unbounded", reasons=reasons)
        return _State(self.norm, infinite, infinite, dict.fromkeys((*range(len(self.op.inputs)), *(
            () if self.op.param is None else (W,))), infinite), own=False, refused=reasons)

    def count(self, labels) -> Bound:
        """The entries of ``labels`` at the context's shape, growing like their dims (`_Unsized`: not known)."""
        out = UNIT_BOUND
        for lab in labels:
            size = lab.dim if lab.dim is not None else lab.extent
            if isinstance(size, Dim):
                out = out * extent(self.ctx, (size,))
            elif isinstance(size, int):
                out = out * const(size)
            elif lab in self.keys:
                out = out * self.keys[lab]
            else:
                raise _Unsized(lab.name)
        return out

    def convert(self, source: str, target: str, node) -> Bound | None:
        """c with ||x||_target <= c ||x||_source on ``node``'s slots (None: its features or keys are not counted)."""
        try:
            keys = [lab for lab in node.labels if lab.sort == term.KEY]
            return convert(source, target, self.count(_features(node.labels)),
                           self.keys.get(keys[0]) if len(keys) == 1 else None)
        except (_Unsized, ValueError):
            return None

    def to(self, s: _State, node, norm: str) -> _State:
        """``s`` (the state of ``node``) in ``norm``: held directly, else converted from its norm or from max."""
        if s.norm == norm or s.refused:
            return s
        if norm in s.alt:
            size, change = s.alt[norm]
            return replace(s, norm=norm, size=size, change=change)
        if s.fixed is not None:
            return self.fixed(s.fixed, norm, node)
        c, c_top = self.convert(s.norm, norm, node), self.convert("max", norm, node)
        return replace(s, norm=norm, size=_least(_times(s.size, c), _times(s.top, c_top)),
                       change={k: _least(_times(v, c), _times(s.change_top.get(k), c_top))
                               for k, v in s.change.items()})

    def ones(self, norm: str | None = None, node=None) -> Bound | None:
        """c with ||x||_norm <= c max |x| (in l1 counted on ``node``; none in keys_l1)."""
        norm = norm or self.norm
        if norm in ("rms", "max"):
            return UNIT_BOUND
        return self.convert("max", norm, node) if norm == "l1" and node is not None else None

    def fixed(self, entries: _Fixed, norm: str | None = None, node=None) -> _State:
        top = const(max(abs(entries.lo), abs(entries.hi)), entries.scale)
        norm = norm or self.norm
        return _State(norm, top if top.value == 0 else _times(self.ones(norm, node), top), top, fixed=entries)

    def hull(self, fixed: list[_Fixed], fill=()) -> _State:
        """Fixed entries each one of ``fixed``'s or of ``fill``."""
        return self.fixed(_Fixed(min([*(f.lo for f in fixed), *fill]), max([*(f.hi for f in fixed), *fill]),
                                 min([*(f.floor for f in fixed), *map(abs, fill)]),
                                 _growth(self.op, "add", *(f.scale for f in fixed), *(UNIT for v in fill if v))))

    def rule(self, t) -> _State:
        s = self.states
        match t:
            case term.Input(index=i):
                x = self.xs[i]
                own = x.norm in ("max", "l1", "keys_l1") or "max" in x.also     # max from these is no conversion
                held = {n: (x.size_in(n), {i: convert(x.norm, n, x.numel, x.keys)})
                        for n in (self.norm, x.norm, *x.also)}
                size, change = held.pop(self.norm)
                return _State(self.norm, size, x.size_in("max"), change, {i: UNIT_BOUND} if x.norm != "rms"
                              else {}, own=own, alt=held)
            case term.Param():
                return self.param(t)
            case term.Fac():
                top, f = factor(self.ctx, self.op), self.ctx.factor(self.op)
                return _State(self.norm, _times(self.ones(), top), top,
                              fixed=_Fixed(f, f, abs(f), self.ctx.factor_scale(self.op)))
            case term.Const(value=v):
                return self.table(t.resolve(self.ctx), literal=not callable(v))
            case term.Pred(pred=(relation, *_)) if relation in ("<=", "<", "=", "and"):
                return self.fixed(_Fixed(0.0, 1.0, 0.0, UNIT))     # an indicator
            case term.Buf():
                if t.moving:
                    return self.no("no bound derived: its buffer is updated between steps")
                if t.whole is None and t.recorded is not None:
                    return self.no("no bound derived: its buffer reads entries its value at these extents may not hold")
                return self.table((t.whole or t.value)(self.ctx))
            case term.Draw():
                sup = getattr(t.law, "sup", None)
                if sup is None:
                    return self.no("no bound derived: its draws have no stated bound")
                top = sup(self.ctx)
                return _State(self.norm, _times(self.ones(), top), top)
            case term.Stop(arg=a) | term.Fold(step=a):
                return s[id(a)]
            case term.Move(ix=term.Aff(tap=None, stride=1, dilation=1, kernel=1, fill=0, mode="zeros") as ix,
                           args=(term.Param(labels=(stored,)) as a,)):
                return s[id(a)] if self.cropped(ix, stored) else self.no(
                    "no bound derived: it crops its parameter to a part its use's norm does not measure")
            case term.Co(fn=fn, args=args):
                fused = self.normalised(t) or self.rows(t)
                if fused:
                    return fused
                if fn == "where":
                    return self.where(t)
                return self.refused(args) or self.co(t, fn, args)
            case term.Ein(args=args):
                return self.ein(t)
            case term.Sel():
                return self.refused(t.operands) or self.select(t)
            case term.Red():
                return self.refused(t.operands) or self.reduce(t)
            case term.Move():
                return self.refused(t.args) or self.move(t)
        return self.no(f"no bound derived: no Lipschitz rule for its {type(t).__name__}")

    def broadcast(self, x: _State, inner, outer) -> _State:
        """``x`` copied along the labels of ``outer`` it lacks: every per-slot norm kept, but l1 copied along features
        grows by their count and keys_l1 copied along a slot label (the term need not name the key) has no rule."""
        new = [lab for lab in outer if lab not in inner]
        copies = _features(new)
        if not new:
            return x
        try:
            k = self.count(copies)
        except _Unsized:
            k = None
        return self.scale(x, {"l1": k, "keys_l1": None if len(copies) < len(new) else UNIT_BOUND})

    def scale(self, x: _State, gain: dict, top=UNIT_BOUND, fill: float = 0.0, node=None) -> _State:
        """``x`` with its size and changes in each norm times its ``gain`` (default 1; None: no rule in it), its max
        times ``top``, and a fill's value as an entry of ``node`` (its slot then at least the fill's in that norm)."""
        def one(norm, size, change):
            k = gain.get(norm, UNIT_BOUND)
            size = _times(size, k)
            if fill and size is not None:
                filled = _times(self.ones(norm, node), const(fill))
                size = None if filled is None else largest(size, filled)
            return size, {s: _times(v, k) for s, v in change.items()}
        size, change = one(x.norm, x.size, x.change)
        peak = _times(x.top, top)
        if fill and peak is not None:
            peak = largest(peak, const(fill))
        return replace(x, size=size, change=change, top=peak,
                       change_top={} if top is None else {s: _times(top, v) for s, v in x.change_top.items()},
                       alt={n: one(n, *held) for n, held in x.alt.items()})

    def param(self, t) -> _State:
        from ..param_geometry import use_norm
        kind = use_norm(self.op).kind
        w = self.weight
        if kind == "sign":
            ones = self.ones()
            return _State(self.norm, _times(ones, w), w, {W: ones}, {W: UNIT_BOUND})
        if kind == "columns" and all(lab.sort == term.FEATURE for lab in t.labels):
            # a column's RMS bounds a slot's: the broadcast repeats each entry equally often
            rms = self.norm == "rms"
            return _State(self.norm, w if rms else None, None, {W: UNIT_BOUND if rms else None})
        return self.no(f"no bound derived: its parameter enters entrywise in its {kind} norm")

    def cropped(self, ix, stored) -> bool:
        """Whether a crop of the parameter is the part its use's norm measures (`ParamNorm.slice`), or any part of an
        entrywise one."""
        from ..param_geometry import use_norm
        norm = use_norm(self.op)
        part = norm.slice
        return norm.kind == "sign" or part is not None and (ix.lo, ix.hi) == (("round", stored, -part[0]),
                                                                            ("round", stored, part[1] - 1))

    def normalised(self, t) -> _State | None:
        """u d(s), s a group's statistic of u (`structure.core`), u = P z with P the matched centring
        (`contractions.centred_source`) or I: P489's rule. Constants per its table (1), its floor premise on u's RMS
        (`numerator_rms`), sizes its whole-space ones, changes L_{N,N} times z's (the denominator's own nodes are not
        read). None: not this shape."""
        found = core(t)
        if found is None:
            return None
        u, square, eps, clamped = found
        eps = eps if clamped else eps.resolve(self.ctx)
        if why := self.refusal(u, square, eps):
            return self.no(f"no bound derived: {why}")
        features = [lab for lab in u.labels if lab.sort == term.FEATURE]
        n = extent(self.ctx, [lab.dim for lab in square.over]) / square.groups
        z = contractions.centred_source(square)
        source = z if z is not None else u
        centred, z = z is not None, self.to(self.states[id(source)], source, self.norm)
        if centred and n.value == 1:
            return _State(self.norm, ZERO, ZERO, dict.fromkeys(z.change, ZERO), dict.fromkeys(z.change, ZERO))
        count = n.value
        # P's diagonal p and max -> RMS norm b per group
        p, b = (1 - 1 / count, math.sqrt(1 - count % 2 / count ** 2)) if centred else (1.0, 1.0)
        c = n if square.how == "mean" else UNIT_BOUND
        root = (c / n) ** 0.5
        a = normaliser(self.op, eps, clamped, root)
        clamp_k, added_k = _max_gains(int(count), centred)
        half = (n ** 0.5).scale            # K grows like sqrt(n) (P489 4.4)
        k = a * const(clamp_k, half)
        if not clamped and eps > 0:
            k = least(const(added_k / math.sqrt(eps), half), k)
        # whole-space sizes (3.1): a ball's would put u's magnitude in a min, which a stack's depth growth cannot solve
        top = (c * p) ** 0.5
        size = {"rms": root, "max": top, "l1": extent(self.ctx, [lab.dim for lab in features]) * const(b) * root}
        gain = {"rms": a, "max": k, "l1": k}.get(self.norm)
        change = {s: _times(v, gain) for s, v in z.change.items()}
        # L_{N,max}; in RMS (a sqrt(D p)) never the better factor of a product, which reads it first (`_product`)
        across = {"max": k, "l1": a * const(p)}.get(self.norm)
        return _State(self.norm, size.get(self.norm), top, change, {} if across is None else
                      {s: v * across for s, v in z.change.items() if v is not None})

    def refusal(self, u, square, eps) -> str | None:
        """Why a matched normaliser has no rule (None: it has one)."""
        features = [lab for lab in u.labels if lab.sort == term.FEATURE]
        if square.how not in ("mean", "sum"):
            return f"its statistic is a {square.how}, not a mean or sum of squares"
        if any(lab.sort != term.FEATURE for lab in square.over):
            return ("its statistic sums over batch or position entries, coupling the slots, whose count is not in the "
                    "shape")
        if not isinstance(eps, (int, float)) or not eps >= 0:
            return f"its eps {eps!r} is not a nonnegative scalar"
        if any(lab.dim is None or lab.count is not None for lab in features) or not set(square.over) <= set(features):
            return "its statistic reads a feature without a dim or with a count of its own"
        if (total := self.ctx.numel([lab.dim for lab in square.over])) % square.groups:
            return f"its {total} reduced entries do not split into {square.groups} equal groups"
        if self.normalisers > 1:
            return "its term holds several normalisers, which would share its floor premise"
        return None

    def table(self, value, literal: bool = False, scale=None) -> _State:
        """Fixed entries: size-free only for a literal scalar (one computed from the context may grow with it)."""
        import torch
        v = torch.as_tensor(value, dtype=torch.float64)
        if not v.numel():
            return self.fixed(_Fixed(0.0, 0.0, 0.0, UNIT))
        scale = scale or (UNIT if literal and v.numel() == 1 else f"{self.op.output.name}: computed or tabled entries")
        return self.fixed(_Fixed(v.min().item(), v.max().item(), v.abs().min().item(), scale))

    def co(self, t, fn, args) -> _State:
        states = [self.states[id(a)] for a in args]
        moving = [x for x in states if x.fixed is None]
        # one varying operand keeps its norm (an entrywise map or a fixed factor); several meet in the working norm
        norm = moving[0].norm if len(moving) == 1 else self.norm
        xs = [self.broadcast(self.to(x, a, norm), a.labels, t.labels) for x, a in zip(states, args)]
        if all(x.fixed is not None for x in xs):
            return self.interval(fn, [x.fixed for x in xs])
        if fn in ("add", "sub") and len(xs) == 2:
            a, b = xs
            change_top = {k: v for k, v in _plus(a.change_top, b.change_top).items()
                          if all(k in x.change_top or k not in x.change for x in xs)}
            return _State(norm, _sum(a.size, b.size), _sum(a.top, b.top), _plus(a.change, b.change), change_top,
                          own=a.own or b.own)
        if fn == "mul" and len(xs) == 2 and len(moving) == 1:
            x, f = xs if xs[1].fixed is not None else xs[::-1]
            return self.scale(x, dict.fromkeys(NORMS, f.top), f.top)
        if fn == "mul" and len(xs) == 2:
            if set(_features(args[0].labels)) & set(_features(args[1].labels)) or norm == "keys_l1":
                return _product(*xs)
            return _outer(*xs)
        if fn == "div" and len(xs) == 2:
            a, b = xs
            if b.fixed is None:
                return self.no("no bound derived: its denominator has no floor")
            inverse = self.interval("reciprocal", [b.fixed])
            return inverse if inverse.fixed is None else _product(a, self.to(inverse, args[1], norm))
        if fn == "neg" and len(xs) == 1:
            return xs[0]
        if fn.partition("@")[0] in ACTIVATIONS and len(xs) == 1:
            return self.act(t, fn, xs[0])
        if fn in STEPS:
            return self.no(f"no finite bound: the step leaf {fn} jumps at its breakpoints")
        return self.no(f"no bound derived: no Lipschitz rule for {fn}")

    def interval(self, fn, args) -> _State:
        """A fixed node's entries from its operands' (`_Fixed`)."""
        match fn, args:
            case ("add" | "sub", [x, y]):
                lo, hi = (x.lo + y.lo, x.hi + y.hi) if fn == "add" else (x.lo - y.hi, x.hi - y.lo)
                out = _Fixed(lo, hi, _floor(lo, hi), _growth(self.op, fn, x.scale, y.scale))
            case ("mul", [x, y]):
                corners = (x.lo * y.lo, x.lo * y.hi, x.hi * y.lo, x.hi * y.hi)
                out = _Fixed(min(corners), max(corners), x.floor * y.floor, _growth(self.op, fn, x.scale, y.scale))
            case ("neg", [x]):
                out = _Fixed(-x.hi, -x.lo, x.floor, x.scale)
            case ("reciprocal", [x]) if x.floor > 0:
                lo, hi = sorted((1 / x.lo, 1 / x.hi)) if x.lo > 0 or x.hi < 0 else (-1 / x.floor, 1 / x.floor)
                out = _Fixed(lo, hi, 1 / max(-x.lo, x.hi), _growth(self.op, fn, x.scale))
            case ("rsqrt", [x]) if x.lo > 0:
                out = _Fixed(x.hi ** -0.5, x.lo ** -0.5, x.hi ** -0.5, _growth(self.op, fn, x.scale))
            case ("sqrt", [x]) if x.lo >= 0:
                out = _Fixed(x.lo ** 0.5, x.hi ** 0.5, x.lo ** 0.5, _growth(self.op, fn, x.scale))
            case ("div", [x, y]):
                inverse = self.interval("reciprocal", [y])
                return inverse if inverse.fixed is None else self.interval("mul", [x, inverse.fixed])
            case ("reciprocal" | "rsqrt" | "sqrt", [x]):
                return self.no(f"no bound derived: its fixed {'denominator' if fn == 'reciprocal' else fn + ' operand'}"
                               f" reaches {x.floor if fn == 'reciprocal' else x.lo:g}")
            case _:
                return self.no(f"no bound derived: no interval rule for its fixed {fn}")
        return self.fixed(out)

    def act(self, t, fn, x) -> _State:
        from ..primitives.act import NONPOSITIVE_RANGE, input_regime
        a, ones = ACTIVATIONS[fn], self.ones(x.norm)
        if a.floored:
            return self.no(f"{fn}'s constant 1 / (2 sqrt m) needs its input floor m, which the certificate does not "
                           "track")
        arg, = t.args
        if (a.on_range is not None and isinstance(arg, term.Input)
                and input_regime(fn, self.op.inputs[arg.index]) == NONPOSITIVE_RANGE):
            # on x <= 0: |phi| and |phi'| at most their sups there (`Activation.nonpositive`)
            magnitude, slope, _ = a.nonpositive
            return _entrywise(x, const(slope), _times(ones, const(magnitude)), const(magnitude), True)
        if a.on_range is not None:
            # the value-range certificate: on |x| <= M, its argument's max-norm bound, |phi| and |phi'| <= c(M)
            m = x.top
            if m is None:
                return self.no(f"no bound derived: {fn}'s argument has no max-norm bound")
            known = m.evaluate(dict.fromkeys(m.symbols(), math.inf))      # M whatever the weights and data
            overflow = a.overflow(self.ctx.dtype)
            if math.isfinite(known) and known >= overflow:
                return self.no(f"{fn}'s input range M = {known:g} reaches its {self.ctx.dtype} overflow "
                               f"{overflow:.4g}: the executed output is inf")
            c = a.on_range(m)
            return _entrywise(x, c, _times(ones, c), c, True)
        lo, hi, cap = a.magnitude

        def size(s, unit):
            bounds = [b for b in (_sum(_times(unit, const(lo)) if lo else ZERO, _times(const(hi), s)),
                                  None if cap is None else _times(unit, const(cap))) if b is not None]
            return least(*bounds) if bounds else None
        return _entrywise(x, const(a.lipschitz), size(x.size, ones), size(x.top, UNIT_BOUND), x.own or cap is not None)

    def where(self, t) -> _State:
        """Entries chosen from two operands by a fixed condition: a -inf one is absent from every norm, a fixed one adds
        its largest entry, two varying ones add."""
        cond, a, b = t.args
        if self.states[id(cond)].fixed is None:
            return self.refused((cond,)) or self.no("no bound derived: its condition varies with its inputs")
        for x, fill in ((a, b), (b, a)):
            if isinstance(fill, term.Const) and not callable(fill.value) and fill.value == -math.inf:
                return self.broadcast(self.states[id(x)], x.labels, t.labels)
        if refused := self.refused((a, b)):
            return refused
        sa, sb = self.states[id(a)], self.states[id(b)]
        if sa.fixed is not None and sb.fixed is not None:
            return self.hull([sa.fixed, sb.fixed])
        if sa.fixed is not None:
            a, b, sa, sb = b, a, sb, sa
        if sb.fixed is not None:
            x, fill = self.broadcast(sa, a.labels, t.labels), sb.top
            if fill.value == 0 and fill.kind == "const":
                return x
            return replace(x, size=_sum(x.size, _times(self.ones(x.norm), fill)),
                           top=None if x.top is None else largest(x.top, fill), alt={})
        return self.co(t, "add", (a, b))

    def ein(self, t) -> _State:
        """A product summed over the labels its output drops: a parameter applied in its use's norm (`apply`), or
        two operands bounded by Cauchy-Schwarz over the summed features and Hölder over a summed key (`bilinear`)."""
        args = t.args
        params = [a for a in args if isinstance(a, term.Param) or isinstance(a, term.Move) and isinstance(
            a.ix, term.Aff) and len(a.args) == 1 and isinstance(a.args[0], term.Param)]
        if len(args) != 2:
            return self.refused(args) or self.no(f"no bound derived: no Lipschitz rule for an Ein of {len(args)} "
                                                 "operands")
        if len(params) == 1:
            w, = params
            x = args[1 - args.index(w)]
            if isinstance(w, term.Move) and not self.cropped(w.ix, w.args[0].labels[0]):
                return self.no("no bound derived: it crops its parameter to a part its use's norm does not measure")
            return self.refused((x,)) or self.apply(t, x, w)
        return self.refused(args) or self.bilinear(t, *args)

    def apply(self, t, x, w) -> _State:
        """W x per slot, W in its use's norm (`param_geometry.use_norm`): RMS -> RMS through each block (spectral, rows)
        or l1 -> RMS selecting columns of a one-hot input: |W x| <= |W| |x| and bilinear in (W, x)."""
        from ..param_geometry import use_norm
        kind = use_norm(self.op).kind
        summed = [lab for lab in x.labels if lab not in t.labels]
        if any(lab.sort != term.FEATURE or lab not in w.labels for lab in summed) or any(
                lab not in t.labels for lab in w.labels if lab not in x.labels):
            return self.no("no bound derived: its parameter is not applied to its operand's summed features alone")
        if kind in ("spectral", "rows"):
            read = "rms"
        elif kind == "columns" and isinstance(x, term.Input) and x.one_hot and summed == _features(x.labels):
            read = "l1"
        else:
            return self.no(f"no bound derived: its parameter enters a contraction in its {kind} norm")
        s = self.to(self.states[id(x)], x, read)
        if s.size is None:
            return self.no(f"no bound derived: its operand has no bound in {read}")
        size = self.weight * s.size
        change = _plus({k: _times(self.weight, v) for k, v in s.change.items()}, {W: s.size})
        if kind == "rows" and s.top is not None:    # |w_r . x_r| <= sqrt(fan_in) |w_r| max |x|
            return _State("rms", size, self.weight * s.top, change, own=True)
        return _State("rms", size, _times(size, self.convert("rms", "max", t)), change, own=False)

    def bilinear(self, t, a, b) -> _State:
        """Two operands multiplied and summed: per output entry Cauchy-Schwarz over the summed features (a head's l2
        norm at most the slot's, or s times its share under the spread premise `lipschitz.spread`), Hölder over a
        summed key (one operand's keys_l1 times the other's per-slot norm); bilinear, so each change times the other's
        bound. The output is entrywise (max) where every output feature indexes both operands (heads), else RMS."""
        A, B, out = set(a.labels), set(b.labels), set(t.labels)
        summed = [lab for lab in A | B if lab not in out]
        fixed = [x for x in (a, b) if self.states[id(x)].fixed is not None]
        if len(fixed) == 1 and not _features(fixed[0].labels):
            return self.mixed(t, fixed[0], b if fixed[0] is a else a, summed)
        heads = [lab for lab in A & B & out if lab.sort == term.FEATURE]
        keyed = any(lab.sort != term.FEATURE for lab in summed)
        if keyed:       # Hölder over one key: the weights p in keys_l1, their features heads of the values v
            p, v = (a, b) if set(_features(a.labels)) <= B else (b, a)
            if not (len(summed) == 1 and summed[0].sort == term.KEY and summed[0] in A & B
                    and set(_features(p.labels)) <= set(_features(v.labels)) & out):
                return self.no("no bound derived: it sums over slots other than one key its weights hold in keys_l1")
        try:
            h = self.count(heads)
            own = [self.count(lab for lab in summed if lab in x and lab not in (A & B)) for x in (A, B)]
            n = [self.count(_features(x.labels)) for x in (a, b)]
            n_out = self.count(_features(t.labels))
        except _Unsized as e:
            return self.no(f"no bound derived: its label {e} has no entry count")
        s = least(h ** 0.5, self.spread()) if heads and self.spread() is not None else h ** 0.5
        if keyed:       # per entry |sum_k p_k v_k| <= ||p||_1 max_k |v_k|; over the heads sum_h max_k ||v_kh||^2
            sp, sv = self.to(self.states[id(p)], p, "keys_l1"), self.to(self.states[id(v)], v, "rms")
            if sp.size is None or sv.size is None or sv.top is None:
                return self.no("no bound derived: its weights have no bound in keys_l1")
            values = least(s * sv.size, sv.top)         # <= s^2 N max_k RMS(v_k)^2
            change = _plus({k: _times(c, values) for k, c in sp.change.items()},
                           {k: _times(c, s * sp.size) for k, c in sv.change.items()})
            return _State("rms", sp.size * values, sp.size * sv.top, change, own=True)
        sa, sb = (self.to(self.states[id(x)], x, "rms") for x in (a, b))
        if sa.size is None or sb.size is None:
            return self.no("no bound derived: an operand has no bound in RMS")
        # each operand's slot (l2) and largest head (l2), from its RMS (and l1 and max where held)
        l1 = [self.to(x, node, "l1").size for x, node in zip((sa, sb), (a, b))]
        whole = [_least(k ** 0.5 * x.size, y) for k, x, y in zip(n, (sa, sb), l1)]
        head = [least(w, s * (k / h) ** 0.5 * x.size, *((k / h) ** 0.5 * x.top,) * (x.top is not None))
                for w, k, x in zip(whole, n, (sa, sb))]
        unit = [least(k ** 0.5, s * (k / h) ** 0.5) for k in n]        # a change's largest head per unit RMS
        r = (own[0] * own[1]) ** 0.5
        if all(lab in A & B for lab in _features(t.labels)):
            size = r * head[0] * head[1]
            change = _plus({k: _times(v, r * unit[0] * head[1]) for k, v in sa.change.items()},
                                {k: _times(v, r * unit[1] * head[0]) for k, v in sb.change.items()})
            return _State("max", size, size, change, own=True)
        r = r / n_out ** 0.5
        size = r * least(whole[0] * head[1], head[0] * whole[1])
        change = _plus({k: _times(v, r * n[0] ** 0.5 * head[1]) for k, v in sa.change.items()},
                            {k: _times(v, r * n[1] ** 0.5 * head[0]) for k, v in sb.change.items()})
        # an entry: Hölder, one operand's l1 over the summed features times the other's largest entry
        tops = [x.top for x in (sa, sb)]
        width = self.count(lab for lab in summed if lab in A & B)
        top = None if None in tops else _least(width * own[0] * own[1] * tops[0] * tops[1],
                                               _times(own[1] * tops[1], l1[0]), _times(own[0] * tops[0], l1[1]))
        return _State("rms", size, top, change, own=top is not None)

    def mixed(self, t, f, x, summed) -> _State:
        """sum_s T_os x_s over slots s, T fixed without features: per output slot every per-slot norm at most
        max_o sum_s |T_os| times the largest slot's (a literal table's mass is fixed); keys_l1 has no rule."""
        if any(lab.sort == term.FEATURE or lab not in f.labels for lab in summed):
            return self.no("no bound derived: it sums over labels its fixed featureless operand lacks")
        try:
            v = node_value(f, f, self.op, [], None, self.ctx).double().abs()
        except ValueError as e:
            return self.no(f"no bound derived: its fixed operand does not evaluate ({e})")
        if v.ndim != len(f.labels):
            return self.no("no bound derived: its fixed operand's labels do not each hold one axis")
        mass = v.sum(dim=[f.labels.index(lab) for lab in summed]) if summed else v
        literal = isinstance(f, term.Const) and not callable(f.value)
        k = const(mass.max().item(), UNIT if literal else self.states[id(f)].fixed.scale)
        return self.scale(self.states[id(x)], {"rms": k, "max": k, "l1": k, "keys_l1": None}, k)

    def spread(self) -> Bound | None:
        from ..primitives import of
        return spread(self.op) if of(self.op).spread_heads(self.op) else None

    def reduce(self, t) -> _State:
        """A sum, mean or max over labels: over m features c m in every per-slot norm but l1's c (c = 1 / m for a mean;
        Cauchy-Schwarz in RMS), a max's sqrt(m) in RMS; over slots their count for a sum, 1 for a mean or max (a max's
        RMS at most sqrt(min(m, D)) times the largest slot's over its D features); a key summed from keys_l1 is
        entrywise (max)."""
        x = self.states[id(t.arg)]
        if t.groups != 1 or t.how not in ("sum", "mean", "max"):
            return self.no(f"no bound derived: no Lipschitz rule for a {t.how} reduction"
                           f"{'' if t.groups == 1 else ' in groups'}")
        features, slots = _features(t.over), [lab for lab in t.over if lab.sort != term.FEATURE]
        try:
            if x.fixed is not None:
                fixed = x.fixed.scale == UNIT and (t.how == "max" or self.count(t.over).scale == UNIT)
                return self.evaluated(t, UNIT if fixed else f"{self.op.output.name}: a reduction of fixed entries")
            m = self.count(features)
            if x.norm == "keys_l1" and not features and t.how != "max" and [lab.sort for lab in slots] == [term.KEY]:
                k = UNIT_BOUND if t.how == "sum" else self.count(slots) ** -1
                return _State("max", x.size * k, x.size * k, {s: _times(v, k) for s, v in x.change.items()},
                              {s: v * k for s, v in x.change.items() if v is not None})
            c = m ** -1 if t.how == "mean" else UNIT_BOUND
            gain = ({"rms": m ** 0.5, "max": UNIT_BOUND, "l1": UNIT_BOUND, "keys_l1": m} if t.how == "max"
                    else {"rms": c * m, "max": c * m, "l1": c, "keys_l1": c * m})
            if slots and t.how == "sum":
                many = self.count(slots)
                gain = {n: k * many for n, k in gain.items()}
            elif slots and t.how == "max":
                d = self.count(_features(t.labels))
                try:
                    d = least(d, self.count(slots))
                except _Unsized:
                    pass
                gain = {"rms": gain["rms"] * d ** 0.5, "max": gain["max"], "l1": None, "keys_l1": None}
        except _Unsized as e:
            if slots and t.how == "sum":
                return self.no(f"no bound derived: a sum over its {e} label: its constant is the label's count, which "
                               "the certificate's context does not carry")
            return self.no(f"no bound derived: its label {e} has no entry count")
        out = self.scale(x, gain, gain["max"])
        return replace(out, size=_least(out.size, x.top)) if slots and t.how == "max" and x.norm == "rms" else out

    def select(self, t) -> _State:
        """A top-k indicator: fixed (all ones) where it selects every entry of its label at this shape, else it jumps
        where the scores tie."""
        try:
            every = t.resolve(self.ctx) >= self.count((t.along,)).value
        except (_Unsized, ValueError):
            every = False
        return self.fixed(_Fixed(1.0, 1.0, 1.0, UNIT)) if every else self.no(
            "no finite bound: its top-k selection jumps where its scores tie")

    def evaluated(self, t, scale) -> _State:
        """A fixed node's entries, evaluated at the context's shape."""
        try:
            return self.table(node_value(t, t, self.op, [], None, self.ctx), scale=scale)
        except ValueError as e:
            return self.no(f"no bound derived: its fixed {type(t).__name__} does not evaluate ({e})")

    def move(self, t) -> _State:
        """An index map: per-slot norms kept where each output slot holds one input slot's entries (or a fill), a
        window of K slots as K features grows l1 by K, a feature selection's RMS by its share, a join's by the
        parts' shares, and entries moved across slots are bounded entrywise (max)."""
        ix, args = t.ix, t.args
        xs = [self.states[id(a)] for a in args]
        if all(x.fixed is not None for x in xs):
            fill = [getattr(ix, "fill", 0.0)] if isinstance(ix, term.Aff) and ix.mode == "zeros" else []
            if not all(map(math.isfinite, fill)):
                return self.no("no bound derived: a fixed fill of -inf")
            return self.hull([x.fixed for x in xs], fill)
        match ix:
            case term.Bc() | term.Drop():
                return self.broadcast(xs[0], args[0].labels, t.labels)
            case term.Cat():
                return self.join(t, ix, args, xs)
            case term.Aff():
                return self.window(t, ix, args[0], xs[0])
            case term.Gat():
                return self.gather(t, ix, xs[0])
            case term.Radix():
                labels = (*ix.axes, *ix.outs)
                kinds = {lab.sort == term.FEATURE for lab in labels}
                if len(kinds) <= 1 and not (xs[0].norm == "keys_l1" and any(lab.sort == term.KEY for lab in labels)):
                    return xs[0]            # a regroup within slots, or of whole slots
                return replace(self.to(xs[0], args[0], "max"), alt={})   # entries move between slots: only max kept
            case term.Mod(extent=None):
                return xs[0]                # a cyclic shift along one label
        return self.no(f"no bound derived: no Lipschitz rule for its Move by {type(ix).__name__}")

    def join(self, t, ix, args, xs) -> _State:
        """Operands joined along ``ix.out``: along a feature RMS^2 is the parts' shares' sum (RMS <= sum_i sqrt(n_i / n)
        RMS_i) and l1 adds; along slots a per-slot norm is the parts' largest, a key's keys_l1 adds."""
        norm = xs[0].norm if len({x.norm for x in xs}) == 1 else self.norm
        xs = [self.to(x, a, norm) for x, a in zip(xs, args)]
        if any(x.size is None for x in xs):
            return self.no(f"no bound derived: a part has no bound in {norm}")
        tops = None if any(x.top is None for x in xs) else largest(*(x.top for x in xs))
        change_top = _plus(*(x.change_top for x in xs)) if all(x.change_top.keys() >= x.change.keys() for x in xs) \
            else {}
        share = [UNIT_BOUND] * len(xs)
        if ix.out.sort == term.FEATURE and norm == "rms":
            try:
                n = self.count(_features(t.labels))
                share = [(self.count(_features(a.labels)) / n) ** 0.5 for a in args]
            except _Unsized as e:
                return self.no(f"no bound derived: its label {e} has no entry count")
        adds = norm in ("rms", "l1") if ix.out.sort == term.FEATURE else norm == "keys_l1" and ix.out.sort == term.KEY
        size = sum((s * x.size for s, x in zip(share, xs)), ZERO) if adds else largest(*(x.size for x in xs))
        change = _plus(*({k: _times(v, s) for k, v in x.change.items()} for s, x in zip(share, xs)))
        return _State(norm, size, tops, change, change_top, own=all(x.own for x in xs))

    def selection(self, axis, out, mult: Bound) -> dict:
        """The gains of entries along the feature ``axis`` read by ``out`` (None: one entry), each at most ``mult``
        times: l1 by mult, RMS by sqrt(mult n_in / n_out)."""
        n_out = UNIT_BOUND if out is None else self.count((out,))
        return {"rms": (mult * self.count((axis,)) / n_out) ** 0.5, "l1": mult}

    def window(self, t, ix, a, x) -> _State:
        """Each output slot reads one input slot per tap (or the fill): per-slot norms kept, l1 times the taps where the
        tap is a feature; a fill adds its value as an entry (-inf: absent). Along a feature without taps: a crop or pad,
        each output entry one input entry (`selection`)."""
        try:
            if ix.axis.sort == term.FEATURE and ix.window.sort == term.FEATURE and ix.tap is None \
                    and (ix.stride, ix.kernel, ix.mode) == (1, 1, "zeros") and ix.fill in (0, -math.inf):
                gain = self.selection(ix.axis, ix.window, UNIT_BOUND)
            elif ix.axis.sort == term.FEATURE or ix.window.sort == term.FEATURE:
                return self.no("no bound derived: a window along a feature")
            elif ix.tap is not None and ix.tap.sort == term.KEY:
                return self.no("no bound derived: a window whose taps are keys")
            else:   # keys_l1 has no rule along the keys it sums over
                taps = ix.tap is not None and ix.tap.sort == term.FEATURE
                gain = {"l1": self.count((ix.tap,)) if taps else UNIT_BOUND,
                        "keys_l1": None if term.KEY in (ix.axis.sort, ix.window.sort) else UNIT_BOUND}
        except _Unsized as e:
            return self.no(f"no bound derived: its label {e} has no entry count")
        fill = abs(ix.fill) if ix.mode == "zeros" and math.isfinite(ix.fill) else 0.0
        return self.scale(x, gain, fill=fill, node=t)

    def gather(self, t, ix, x) -> _State:
        """Fixed entries along one label: an entry read m times (at most the ids' count where the label has none) grows
        keys_l1 by m along slots, and along a feature as `selection` says; max and the other per-slot norms are kept."""
        try:
            n = int(self.count((ix.axis,)).value)
            ids = range(n)[ix.ids] if isinstance(ix.ids, (slice, int)) else [i % n for i in ix.ids]
            ids = [ids] if isinstance(ids, int) else list(ids)
            mult = const(max(map(ids.count, ids)))
        except _Unsized as e:
            if ix.axis.sort == term.FEATURE:
                return self.no(f"no bound derived: its label {e} has no entry count")
            mult = const(1 if isinstance(ix.ids, (slice, int)) else len(ix.ids))
        if ix.axis.sort != term.FEATURE:
            return self.scale(x, {"keys_l1": mult})
        try:
            gain = self.selection(ix.axis, ix.out, mult)
        except _Unsized:
            gain = {"rms": None, "l1": mult}
        return self.scale(x, gain)

    def rows(self, t) -> _State | None:
        """Softmax rows e^(x - shift) / (sum e^(x - shift) [+ e^(b - shift)]), the shift constant along the row: a
        row's l1 change at most the largest logit change (sink included), its max change half that (the change sums to
        zero), its weights nonnegative summing to at most 1: keys_l1 along a key, RMS along features (a row's l2 at
        most 1), else max. None: not this shape."""
        if not (isinstance(t, term.Co) and t.fn == "div"):
            return None
        e, total = t.args
        if not (isinstance(e, term.Co) and e.fn == "exp" and isinstance(e.args[0], term.Co) and e.args[0].fn == "sub"
                and isinstance(e.args[0].args[1], term.Stop)):
            return None
        x, shift = e.args[0].args
        sink = None
        if isinstance(total, term.Co) and total.fn == "add":
            total, extra = total.args
            if not (isinstance(extra, term.Co) and extra.fn == "exp" and isinstance(extra.args[0], term.Co)
                    and extra.args[0].fn == "sub" and extra.args[0].args[1] is shift):
                return None
            sink = extra.args[0].args[0]
        if not (isinstance(total, term.Red) and total.how == "sum" and total.arg is e and len(total.over) == 1
                and total.groups == 1) or total.over[0] in shift.labels:
            return None
        along, = total.over
        logits = [n for n in (x, sink) if n is not None]
        if refused := self.refused(logits):
            return refused
        moved = _plus(*(self.to(self.states[id(n)], n, "max").change for n in logits))
        half = {k: _times(v, const(0.5)) for k, v in moved.items()}
        if along.sort == term.KEY:
            return _State("keys_l1", UNIT_BOUND, UNIT_BOUND, moved, half)
        if along.sort != term.FEATURE:
            return _State("max", UNIT_BOUND, UNIT_BOUND, half, half)
        try:
            root, rows = self.count((along,)) ** -0.5, self.count(_features(t.labels)) / self.count((along,))
        except _Unsized as e:
            return self.no(f"no bound derived: its label {e} has no entry count")
        return _State("rms", root, UNIT_BOUND, {k: _times(v, root) for k, v in moved.items()}, half,
                      alt={"l1": (rows, {k: _times(v, rows) for k, v in moved.items()})})


def numerator_rms(primitive, op, xs: list, w, ctx):
    """The RMS of every group the op's one normaliser (`_Walk.normalised`) divides, of its numerator u as its term
    computes it from the executed inputs and parameter as used (torch): what ``1/rms|<op output>`` bounds from below
    (`lipschitz.measured_floors`)."""
    out = term_for(primitive, op).out
    found = sites(out)
    if len(found) != 1:
        raise ValueError(f"{op.kind} {op.output.name}: {len(found)} normalisers in its term, not one")
    u, square, _, _ = core(found[0])
    mean_square = term.red("mean", square.over, term.co("sq", u), groups=square.groups)
    return node_value(out, mean_square, op, xs, w, ctx).sqrt()


def _max_gains(n: int, centred: bool) -> tuple[float, float]:
    """K / a clamped and K sqrt(eps) added at zero floor (P489 (3), (4)), over its pairs (A, B) (2), enumerated."""
    pairs = ([(2 * k / n, 2 * math.sqrt((n - 1) * k * (n - k)) / n) for k in range(1, n)] if centred
             else [(1.0, math.sqrt(n))])

    def added(a, b):
        t = 2 * (b - 2 * a) / (3 * (b - a)) if b > 2 * a else 0.0
        return math.sqrt(1 - t) * (a + (b - a) / 2 * t)
    return max((a + b) / 2 for a, b in pairs), max(added(a, b) for a, b in pairs)


def _times(a, b):
    return None if a is None or b is None else b if a is UNIT_BOUND else a * b


def _plus(*ds: dict) -> dict:
    out = {}
    for d in ds:
        out = {k: _sum(out.get(k, ZERO), d.get(k, ZERO)) for k in (*out, *(k for k in d if k not in out))}
    return out


def _entrywise(x: _State, k: Bound, size, top, own: bool) -> _State:
    """|f(u) - f(v)| <= k |u - v| entrywise: every change scales by k."""
    return _State(x.norm, size, top, {s: _times(v, k) for s, v in x.change.items()},
                  {s: v * k for s, v in x.change_top.items()}, own=own)


def _outer(a: _State, b: _State) -> _State:
    """Per slot the product of operands on disjoint features: every per-slot norm but keys_l1 is the product of the
    factors' (||a b^T|| = ||a|| ||b||), and |ab - a'b'| <= |a - a'| |b| + |a'| |b - b'|."""
    def through(x, other):
        return {s: _times(v, other.size) for s, v in x.change.items()}
    return _State(a.norm, _times(a.size, b.size), _times(a.top, b.top), _plus(through(a, b), through(b, a)),
                  own=a.own and b.own)


def _product(a: _State, b: _State) -> _State:
    """Hölder, entrywise: |ab - a'b'| <= |a - a'| |b| + |a'| |b - b'|, a difference in max times the other factor in N
    where its change in max is known, else in N times the other in max."""
    def through(x, other):
        return {s: x.change_top[s] * other.size if s in x.change_top and other.size is not None
                else _times(v, other.top) for s, v in x.change.items()}

    def top(x, other):
        return {s: v * other.top for s, v in x.change_top.items()} if other.top is not None else {}
    change_top = {s: v for s, v in _plus(top(a, b), top(b, a)).items()
                  if all(s in x.change_top and y.top is not None or s not in x.change for x, y in ((a, b), (b, a)))}
    # a factor whose bound in N is its max bound adds nothing to the other pairing's product
    pairs = [(a.size, b.top)] * (a.size is not a.top or b.size is b.top) + [(a.top, b.size)] * (b.size is not b.top)
    sizes = [_times(p, q) for p, q in pairs if p is not None and q is not None]
    return _State(a.norm, least(*sizes) if sizes else None, _times(a.top, b.top),
                  _plus(through(a, b), through(b, a)), change_top, own=a.own and b.own)
