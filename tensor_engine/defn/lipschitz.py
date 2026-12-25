"""An op's Lipschitz bound (`lipschitz.OpBound`) from its term: one rule per node (`_Walk.rule`) and one for the
self-normalising shape (`_Walk.normalised`, its floor premise on the matched numerator u's RMS, `numerator_rms`), in
the inputs' common norm, else RMS. A node's state bounds its magnitude in that norm and in max and, per source (an
input index, ``W`` the parameter in its use's norm), its change; an Input's and the output's FEATURE labels must sit on
the axes `lipschitz.feature_axes` reads."""
from __future__ import annotations

import math
from fractions import Fraction
from dataclasses import dataclass, field

from ..activations import ACTIVATIONS
from ..errors import DerivationError
from ..exponents import Mono
from ..steps import STEPS
from ..lipschitz import (UNIT, UNIT_BOUND, ZERO, Bound, OpBound, const, extent, factor, feature_axes, layout_of, least,
                         no_rule, normaliser, unbounded)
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
    size: Bound | None                  # in N (None: no rule in N)
    top: Bound | None                   # in max (None: not known)
    change: dict = field(default_factory=dict)          # source -> constant in N (None: no rule in N)
    change_top: dict = field(default_factory=dict)      # source -> constant in max, where known
    fixed: _Fixed | None = None         # a fixed node's entries
    own: bool = True                    # its max bound is not just its bound in N converted (`OpBound.also` keeps it)


class _NoNorm(Exception):
    """A node has no rule in the working norm."""


def bound(primitive, op, xs: list, weight, ctx) -> OpBound:
    """`Primitive.lipschitz` from the op's term."""
    try:
        defn = term_for(primitive, op)
    except DerivationError as e:
        return no_rule(op, f"no bound derived: {e}")
    if defn is None:
        raise NotImplementedError(f"{op.kind}: no Lipschitz rule and no term")
    try:
        placed = _placed(op, defn.out)
    except ValueError as e:     # a tensor with no executed axis per feature dim (`lipschitz.feature_axes`)
        return no_rule(op, f"no bound derived: {e}")
    if not placed:
        return no_rule(op, "no bound derived: its term places features off the executed axes certify measures")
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


def _plus(*ds: dict) -> dict:
    out = {}
    for d in ds:
        for k, v in d.items():
            out[k] = v if k not in out else out[k] + v
    return out


def _sum(a, b):
    return None if a is None or b is None else a + b


class _Walk:
    def __init__(self, op, xs, weight, ctx, norm):
        self.op, self.xs, self.weight, self.ctx, self.norm = op, xs, weight, ctx, norm
        self.states: dict[int, _State] = {}

    def bound(self, out) -> OpBound:
        self.normalisers = len(sites(out))
        for node in term.walk(out, bodies=False):
            self.states[id(node)] = self.rule(node)
        s = self.states[id(out)]
        if s.size is None or None in s.change.values():
            raise _NoNorm
        op = self.op
        inputs = tuple(s.change.get(i, ZERO) for i in range(len(op.inputs)))
        slots = {lab for lab in out.labels if lab.sort != term.FEATURE}
        keys = next((self.xs[t.index].keys for t in term.walk(out) if isinstance(t, term.Input)
                     and self.xs[t.index].keys is not None and slots <= set(t.labels)), None)
        also = {"max": s.top} if self.norm != "max" and s.top is not None and s.own else {}
        return OpBound((self.norm,) * len(op.inputs), inputs, s.size, self.norm,
                       None if op.param is None else s.change.get(W, ZERO), keys, also)

    def no(self, reason: str) -> _State:
        infinite = unbounded(f"{self.op.kind} {self.op.output.name}: {reason}")
        return _State(infinite, infinite, {i: infinite for i in range(len(self.op.inputs))}
                      | ({} if self.op.param is None else {W: infinite}), own=False)

    def ones(self) -> Bound | None:
        """c with ||x||_N <= c max |x| (none in l1 or keys_l1)."""
        return UNIT_BOUND if self.norm in ("rms", "max") else None

    def fixed(self, entries: _Fixed) -> _State:
        top = const(max(abs(entries.lo), abs(entries.hi)), entries.scale)
        return _State(top if top.value == 0 else _times(self.ones(), top), top, fixed=entries)

    def rule(self, t) -> _State:
        s = self.states
        match t:
            case term.Input(index=i):
                x = self.xs[i]
                top = {i: UNIT_BOUND} if self.norm in ("max", "l1", "keys_l1") else {}
                own = x.norm in ("max", "l1", "keys_l1") or "max" in x.also     # max from these is no conversion
                return _State(x.size_in(self.norm), x.size_in("max"), {i: UNIT_BOUND}, top, own=own)
            case term.Param():
                return self.param(t)
            case term.Fac():
                top, f = factor(self.ctx, self.op), self.ctx.factor(self.op)
                return _State(_times(self.ones(), top), top, fixed=_Fixed(f, f, abs(f), self.ctx.factor_scale(self.op)))
            case term.Const(value=v):
                return self.table(t.resolve(self.ctx), not callable(v))
            case term.Buf():
                if t.moving:
                    return self.no("no bound derived: its buffer is updated between steps")
                if t.whole is None and t.recorded is not None:
                    return self.no("no bound derived: its buffer reads entries its value at these extents may not hold")
                return self.table((t.whole or t.value)(self.ctx), False)
            case term.Draw():
                sup = getattr(t.law, "sup", None)
                if sup is None:
                    return self.no("no bound derived: its draws have no stated bound")
                top = sup(self.ctx)
                return _State(_times(self.ones(), top), top)
            case term.Stop(arg=a) | term.Fold(step=a):
                return s[id(a)]
            case term.Move(ix=term.Bc() | term.Drop(), args=(a,)):
                return self.broadcast(s[id(a)], a.labels, t.labels)
            case term.Move(ix=term.Aff(tap=None, stride=1, dilation=1, kernel=1, fill=0, mode="zeros") as ix,
                           args=(term.Param(labels=(stored,)) as a,)):
                return self.crop(s[id(a)], ix, stored)
            case term.Co(fn=fn, args=args):
                fused = self.normalised(t)
                return fused or self.co(t, fn, [self.broadcast(s[id(a)], a.labels, t.labels) for a in args])
        return self.no(f"no bound derived: no Lipschitz rule for its {type(t).__name__}"
                       f"{'' if not isinstance(t, term.Move) else ' by ' + type(t.ix).__name__}")

    def broadcast(self, x: _State, inner, outer) -> _State:
        """``x`` copied along the labels of ``outer`` it lacks: every norm kept but l1 copied along a feature and
        keys_l1 along a slot label (the term need not name the key), which grow by its extent (no rule in them)."""
        if not any(lab not in inner and (lab.sort == term.FEATURE) == (self.norm == "l1") for lab in outer
                   if self.norm in ("l1", "keys_l1")):
            return x
        return _State(None, x.top, dict.fromkeys(x.change), x.change_top, x.fixed, x.own)

    def param(self, t) -> _State:
        from ..param_geometry import use_norm
        kind = use_norm(self.op).kind
        w = self.weight
        if kind == "sign":
            ones = self.ones()
            return _State(_times(ones, w), w, {W: ones}, {W: UNIT_BOUND})
        if kind == "columns" and all(lab.sort == term.FEATURE for lab in t.labels):
            # a column's RMS bounds a slot's: the broadcast repeats each entry equally often
            rms = self.norm == "rms"
            return _State(w if rms else None, None, {W: UNIT_BOUND if rms else None})
        return self.no(f"no bound derived: its parameter enters entrywise in its {kind} norm")

    def crop(self, w: _State, ix, stored) -> _State:
        """A crop of the parameter: the part its use's norm measures (`ParamNorm.slice`), or any part of an entrywise
        one."""
        from ..param_geometry import use_norm
        norm = use_norm(self.op)
        part = norm.slice
        if norm.kind == "sign" or part is not None and (ix.lo, ix.hi) == (("round", stored, -part[0]),
                                                                          ("round", stored, part[1] - 1)):
            return w
        return self.no("no bound derived: it crops its parameter to a part its use's norm does not measure")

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
        centred, z = z is not None, self.states[id(z if z is not None else u)]
        if centred and n.value == 1:
            return _State(ZERO, ZERO, dict.fromkeys(z.change, ZERO), dict.fromkeys(z.change, ZERO))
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
        return _State(size.get(self.norm), top, change, {} if across is None else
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

    def table(self, value, literal: bool) -> _State:
        """Fixed entries: size-free only for a literal scalar (one computed from the context may grow with it)."""
        import torch
        v = torch.as_tensor(value, dtype=torch.float64)
        if not v.numel():
            return self.fixed(_Fixed(0.0, 0.0, 0.0, UNIT))
        scale = UNIT if literal and v.numel() == 1 else f"{self.op.output.name}: computed or tabled entries"
        return self.fixed(_Fixed(v.min().item(), v.max().item(), v.abs().min().item(), scale))

    def co(self, t, fn, xs) -> _State:
        if all(x.fixed is not None for x in xs):
            return self.interval(fn, [x.fixed for x in xs])
        if fn in ("add", "sub") and len(xs) == 2:
            a, b = xs
            change_top = {k: v for k, v in _plus(a.change_top, b.change_top).items()
                          if all(k in x.change_top or k not in x.change for x in xs)}
            return _State(_sum(a.size, b.size), _sum(a.top, b.top), _plus_none(a.change, b.change), change_top,
                          own=a.own or b.own)
        if fn == "mul" and len(xs) == 2:
            return _product(*xs)
        if fn == "div" and len(xs) == 2:
            a, b = xs
            if b.fixed is None:
                return self.no("no bound derived: its denominator has no floor")
            inverse = self.interval("reciprocal", [b.fixed])
            return inverse if inverse.fixed is None else _product(a, inverse)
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
        from ..primitives.act import NONPOSITIVE_RANGE, input_regime, lipschitz_constant
        a, ones = ACTIVATIONS[fn], self.ones()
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
        return _entrywise(x, const(lipschitz_constant(fn)), size(x.size, ones), size(x.top, UNIT_BOUND),
                          x.own or cap is not None)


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


def _plus_none(a: dict, b: dict) -> dict:
    return {k: _sum(a.get(k, ZERO), b.get(k, ZERO)) for k in (*a, *(k for k in b if k not in a))}


def _entrywise(x: _State, k: Bound, size, top, own: bool) -> _State:
    """|f(u) - f(v)| <= k |u - v| entrywise: every change scales by k."""
    return _State(size, top, {s: _times(v, k) for s, v in x.change.items()},
                  {s: v * k for s, v in x.change_top.items()}, own=own)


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
    return _State(least(*sizes) if sizes else None, _times(a.top, b.top),
                  _plus_none(through(a, b), through(b, a)), change_top, own=a.own and b.own)
