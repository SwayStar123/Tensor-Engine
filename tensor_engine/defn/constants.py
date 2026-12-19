"""A term's structural constants (`Primitive.constants`): the term interpreted (`run._Interpreter`) over an abstract value
per entry, a known float (possibly infinite) or an unknown of a kind. A parameter, a draw and a varying input entry are
unknown finite; a product with a known zero factor over finite ones is an exact zero. An unknown entry also carries the
identity of the value it copies, so x - x is exact. A varying input entry has the kind its producing op proved of it
(`Known.kind`: finite, positive, nonnegative, finite or -inf, or any; a graph input's: finite). Anything not proved
is unknown and possibly non-finite, so a refused term only loses certificates. Real arithmetic: finite x finite is
finite, so IEEE overflow is outside the claim; POSITIVE is robust to underflow (an activation's constant floor, a
clamp's floor, an exact one), so exp is only nonnegative. A row witness is a slice with one entry proved positive
(a top-k mask, k >= 1, times a positive finite factor; exp of x minus its slice's finite maximum) or exactly zero (that
difference); a sum over the slice is then positive. A cover is the same for a shift that maxes the slice's maximum with
further operands c: the finite shift is one of them, so the exps of x - shift over the slice plus those of c - shift
sum to at least 1, and a sum over the slice with those exps added is positive."""
from __future__ import annotations

import math
from dataclasses import replace
from typing import NamedTuple

import torch

from ..activations import ACTIVATIONS
from ..graph import Op
from ..primitives.dependence import ANY, FINITE, KNOWN, LOW, NONNEG, POSITIVE, Known, viewed
from .run import (UnboundLayout, _Interpreter, _Value, _aligned, _axes_over, _axis, _einsum_spec, _grouping, _reduce,
                  _slots, _spread, _stacked, _unrolled, _winner)
from .term import Aff, Buf, Co, Const, Draw, Ein, Fac, Fold, Input, Move, Param, Pred, Rec, Red, Sel, Stop, walk

BITS = 3
NAN = float("nan")


class Row(NamedTuple):
    """A row witness along ``labels``: where ``mask``, every slice over them has an entry of the ``zero`` kind (exactly
    zero) or else one proved positive."""
    labels: frozenset
    zero: bool
    mask: torch.Tensor


class Cover(NamedTuple):
    """Exps of x - ``shift`` along ``labels`` (empty once summed over them), where ``shift`` maxes x's slice maximum with
    the ``rest`` terms: wherever ``mask`` (the shift is finite), the entries' sum plus the exps of ``rest`` - ``shift``
    not yet added is at least 1."""
    labels: frozenset
    shift: object
    rest: tuple
    mask: torch.Tensor


def _unstopped(t):
    return t.arg if isinstance(t, Stop) else t


def _maxed(t) -> list:
    """The operands of a (nested) binary max."""
    return [o for a in t.args for o in _maxed(a)] if isinstance(t, Co) and t.fn == "max" else [t]


def _shifted(t: Co):
    """(the slice maximum, the other operands) of the shift ``t`` subtracts from the term it maxes, if it does and no
    other operand carries one of the slice's labels (else the shift differs per entry and none need be exactly x's)."""
    operands = _maxed(_unstopped(t.args[1]))
    rows = [o for o in operands if isinstance(o, Red) and o.how == "max" and o.groups == 1 and o.first is None
            and o.arg is t.args[0]]
    if len(rows) != 1:
        return None
    rest = tuple(o for o in operands if o is not rows[0])
    return None if any(set(o.labels) & set(rows[0].over) for o in rest) else (rows[0], rest)


def _consumed(cover: Cover, other) -> tuple | None:
    """The ``rest`` of ``cover`` left once ``other`` (a term) is added, if ``other`` is exp(c - shift) of one of it."""
    if not (isinstance(other, Co) and other.fn == "exp" and isinstance(other.args[0], Co) and other.args[0].fn == "sub"):
        return None
    c, shift = other.args[0].args
    if _unstopped(shift) is not _unstopped(cover.shift) or not any(c is r for r in cover.rest):
        return None
    return tuple(r for r in cover.rest if r is not c)


def _product_row(row: Row | None, factor: "Flags") -> Row | None:
    """A positive entry stays positive times a factor positive and finite everywhere."""
    return row if row is not None and not row.zero and (factor.pos & factor.fin).all() else None


class Flags(NamedTuple):
    known: torch.Tensor
    fin: torch.Tensor
    pos: torch.Tensor
    nonneg: torch.Tensor
    zero: torch.Tensor
    nonzero: torch.Tensor
    ident: torch.Tensor
    low: torch.Tensor

    def same(self, other: "Flags") -> torch.Tensor:
        """The entries that are one input entry's value in both."""
        return (self.ident == other.ident) & (self.ident > 0)


def flags(v: torch.Tensor, meta: torch.Tensor) -> Flags:
    """What an entry's (value, kind | identity << BITS) says: known, finite, positive, nonnegative, zero, nonzero."""
    k = meta & (1 << BITS) - 1
    known = k == KNOWN
    positive = (k == POSITIVE) | known & (v > 0)
    fin = (k != ANY) & (k != LOW) & (~known | v.isfinite())
    return Flags(known, fin, positive, positive | (k == NONNEG) | known & (v >= 0), known & (v == 0),
                 (k == POSITIVE) | known & (v != 0), meta >> BITS, fin | (k == LOW) | known & (v == -torch.inf))


def residue(value: torch.Tensor, scale: torch.Tensor, terms) -> torch.Tensor:
    """Entries of a sum of ``terms`` nonzero ones within rounding of cancelling to zero (or an exact zero of three or
    more, which depends on the summation order): no executed dtype or order reproduces them."""
    near = value.isfinite() & (value.abs() <= 32 * torch.finfo(value.dtype).eps * scale)
    return near & ((value != 0) | (terms >= 3))


def kind(fin, pos, nonneg, low=None) -> torch.Tensor:
    k = torch.full(fin.shape, FINITE, dtype=torch.int64)
    k[nonneg & fin] = NONNEG
    k[pos & fin] = POSITIVE
    k[~fin] = ANY
    if low is not None:
        k[low & ~fin] = LOW
    return k


def entries(value: torch.Tensor, known, fin, pos, nonneg, low=None):
    """``value`` where ``known`` (an entry that computes to NaN is unknown), else an unknown of the flagged kind."""
    unsure = known & value.isnan()
    known = known & ~unsure
    k = torch.where(unsure, ANY, kind(fin, pos, nonneg, low))
    return value.where(known, NAN), k.masked_fill(known, KNOWN)


def _unknown(fn: str, a: Flags, b: Flags | None, attr):
    """The flags (finite, positive, nonnegative) of ``fn`` where some argument is unknown. A product or quotient of
    unknown positives is only nonnegative (it underflows); with an exact factor it keeps the other's floor."""
    no = torch.zeros_like(a.fin)
    root = a.nonneg & a.fin
    match fn:
        case "mul":
            return b.fin & a.fin, a.pos & b.pos & (a.known | b.known), a.nonneg & b.nonneg
        case "add":
            return a.fin & b.fin, a.pos & b.nonneg | a.nonneg & b.pos, a.nonneg & b.nonneg
        case "sub":
            return a.fin & b.fin, no, no
        case "div":
            return a.fin & b.nonzero & b.fin, a.pos & b.pos & (a.known | b.known), a.nonneg & b.pos
        case "rsqrt" | "reciprocal":
            return a.pos & a.fin, a.pos & a.fin, a.pos & a.fin
        case "sqrt" | "sqrt0":
            return root, a.pos & a.fin, root
        case "sq" | "abs":
            return a.fin, a.pos & a.fin, a.fin
        case "exp":
            return a.low, no, a.low
        case "log":
            return a.pos & a.fin, no, no
        case "max":
            return a.fin & b.low | a.low & b.fin, a.pos | b.pos, a.nonneg | b.nonneg
        case "min":
            return a.fin & b.fin, a.pos & b.pos, a.nonneg & b.nonneg
        case "pow":
            return a.pos & a.fin & b.fin, no, a.pos & a.fin & b.fin
        case "isfinite" | "winner" | "equal" | "share":
            return ~no, no, ~no
        case "clamp":
            return a.fin, a.pos | (attr > 0), a.nonneg | (attr >= 0)      # ``attr``: the floor in the executed dtype
    if (act := ACTIVATIONS.get(fn)) is not None:
        return a.fin, a.fin & (act.positive_floor == "always"), a.fin & act.nonnegative
    return a.fin, no, no       # neg, sin, cos and slope: finite where the argument is


def _low(fn: str, a: Flags, b: Flags | None) -> torch.Tensor | None:
    """The entries of ``fn`` that are finite or -inf (never NaN or +inf) where its arguments are."""
    match fn:
        case "add" | "max" | "min":
            return a.low & b.low
        case "sub":
            return a.low & b.fin
        case "mul":
            return a.low & b.pos & b.fin | b.low & a.pos & a.fin
    return None


def _exact(fn: str, a: Flags, b: Flags | None, va, vb):
    """The (entries, value) ``fn`` computes exactly whatever an unknown argument is."""
    inf_a = a.known & va.isinf()
    inf_b = None if b is None else b.known & vb.isinf()
    same = None if b is None else a.same(b)
    match fn:
        case "mul":
            return a.zero & b.fin | b.zero & a.fin, 0.
        case "div":
            return a.zero & b.nonzero, 0.
        case "sub":
            return same & a.fin | inf_a & b.fin | inf_b & a.fin, torch.where(inf_a, va, torch.where(inf_b, -vb, 0.))
        case "add":
            return inf_a & b.fin | inf_b & a.fin, torch.where(inf_a, va, vb)
        case "zeros_like":
            return torch.ones_like(a.fin), 0.
        case "ones_like":
            return torch.ones_like(a.fin), 1.
        case "isfinite":
            return a.fin, 1.
    return None


def _alias(fn: str, a: Flags, b: Flags | None, va, vb):
    """The entries ``fn`` returns its first (resp. second) argument at, and the argument they take from."""
    match fn:
        case "add":
            return [(b.zero, 0), (a.zero, 1)]
        case "sub":
            return [(b.zero, 0)]
        case "mul":
            return [(b.known & (vb == 1), 0), (a.known & (va == 1), 1)]
        case "div":
            return [(b.known & (vb == 1), 0)]
        case "max":
            return [(b.known & (vb == -torch.inf) | a.same(b), 0), (a.known & (va == -torch.inf), 1)]
        case "min":
            return [(b.known & (vb == torch.inf) | a.same(b), 0), (a.known & (va == torch.inf), 1)]
    return []


class _UnsupportedTerm(NotImplementedError):
    """No abstract transfer for this instruction."""


class _Abstract(_Interpreter):
    """`_Interpreter` over (value, meta) pairs: the value tensor is NaN where unknown; `metas` holds each term's
    kind | identity << BITS on the same axes (an identity names one input entry, so equal ones are equal values)."""

    def __init__(self, op: Op, step, env=None, metas=None, shared=None, scope=()):
        w = None if step.w_shape is None else viewed(op, torch.zeros(step.w_shape, dtype=torch.float64))
        super().__init__(op, list(step.constants), w, step.ctx, env)
        self.step, self.metas, self.dtype = step, dict(metas or {}), step.ctx.dtype
        self.sources, self.starts, self.scope = step.sources, shared if shared is not None else {}, scope
        self.rows: dict[int, Row] = {}
        self.covers: dict[int, Cover] = {}

    def meta(self, t) -> _Value:
        self.value(t)
        return self.metas[id(t)]

    def _identities(self, key, shape) -> torch.Tensor:
        """Identities of an unknown source's entries: ``key`` names the tensor (one per executed tensor)."""
        n = shape.numel()
        if key not in self.starts:
            self.starts[key] = self.starts.get(None, 1)      # the key None holds the next free identity
            self.starts[None] = self.starts[key] + n
        return (self.starts[key] + torch.arange(n)).reshape(shape)

    def _unknown_source(self, key, v: _Value, kind=FINITE):
        unknown = v.tensor.isnan()
        ids = self._identities(key, v.tensor.shape)
        kind = torch.as_tensor(kind).clamp(min=FINITE)      # an entry its producer knew may vary here (a partial pattern)
        return torch.where(unknown, kind + (ids << BITS), KNOWN)

    def _eval(self, t) -> _Value:
        v, m = self._pair(t)
        self.metas[id(t)] = _Value(m, v.axes)
        return v

    def _pair(self, t) -> tuple[_Value, torch.Tensor]:
        if isinstance(t, Input):
            v = super()._eval(t)
            v, src = _Value(v.tensor.to(self.dtype), v.axes), self.sources[t.index]
            kinds = _spread(self.step.kind_of(t.index), t.labels).tensor     # what the producing op proved
            return v, self._unknown_source(("tensor", t.index) if src is None else ("source", src), v, kinds)
        if isinstance(t, Param | Draw):
            if getattr(t, "differential", None) is not None:
                raise _UnsupportedTerm("a differential parameter")
            shape, axes = (self.w.shape, _spread(self.w, t.labels).axes) if isinstance(t, Param) else self._box(t.labels)
            v = _Value(torch.full(shape, NAN, dtype=self.dtype), axes)
            return v, self._unknown_source((id(t), self.scope if isinstance(t, Draw) else ()), v)     # a draw per step
        if isinstance(t, Fac | Const | Buf | Pred):
            v = super()._eval(t)
            value = v.tensor.to(self.dtype)
            return _Value(value, v.axes), torch.where(value.isnan(), ANY, KNOWN)
        if isinstance(t, Stop):
            return self.value(t.arg), self.meta(t.arg).tensor
        if isinstance(t, Fold):
            return self.value(t.step), self.meta(t.step).tensor
        if isinstance(t, Ein):
            return self._ein_pair(t)
        if isinstance(t, Co):
            return self._co_pair(t)
        if isinstance(t, Red):
            return self._red_pair(t)
        if isinstance(t, Sel):
            return self._sel_pair(t)
        if isinstance(t, Move):
            return self._move_pair(t)
        if isinstance(t, Rec):
            return self._rec_pair(t)
        raise _UnsupportedTerm(f"{type(t).__name__} is not abstractly interpreted")

    def _ein_pair(self, t: Ein):
        args = [self.value(a) for a in t.args]
        fl = [flags(a.tensor, self.meta(b).tensor) for a, b in zip(args, t.args)]
        spec, out = _einsum_spec(args, t.labels)

        def count(*masks):
            return torch.einsum(spec, *(m.to(torch.float64) for m in masks))
        terms = count(*(torch.ones_like(f.fin) for f in fl))
        finite_terms = count(*(f.fin for f in fl))
        # a term is unknown if some factor is, unless a known zero factor sits over finite ones
        zero_over_finite = (finite_terms - count(*(f.fin & ~f.zero for f in fl))
                            - count(*(f.known & f.fin for f in fl)) + count(*(f.known & f.fin & ~f.zero for f in fl)))
        known = (terms - count(*(f.known for f in fl))) - zero_over_finite < 0.5
        factors = [a.tensor.where(f.known, 0.) for a, f in zip(args, fl)]
        value = torch.einsum(spec, *factors)
        nonzero = count(*(f.known & ~f.zero for f in fl))
        known = known & ~residue(value, torch.einsum(spec, *(x.abs() for x in factors)), nonzero)
        nonneg = count(*(f.nonneg & f.fin for f in fl)) == terms
        # a term is positive if its factors are and at most one is unknown (a product of unknowns underflows)
        positive = sum(count(*(f.pos & f.fin & (f.known | (i == j)) for i, f in enumerate(fl))) for j in range(len(fl)))
        v, k = entries(value, known, finite_terms == terms, nonneg & (positive > 0.5), nonneg)
        return _Value(v, out), k

    def _co_pair(self, t: Co):
        base = self._co(t)
        shape = base.tensor.shape
        args = [self.value(a) for a in t.args]
        vs = [_aligned(a, base.axes).expand(shape) for a in args]
        ms = [_aligned(self.meta(a), base.axes).expand(shape) for a in t.args]
        fl = [flags(v, m) for v, m in zip(vs, ms)]
        if t.fn == "where":
            return self._where_pair(base, vs, ms, fl)
        if (row := self._row(t, base, args, fl)) is not None:
            self.rows[id(t)] = row
        covered = self._cover(t, base, fl)
        a, b = fl[0], fl[1] if len(fl) > 1 else None
        known = torch.stack([f.known for f in fl]).all(0)
        if t.fn == "winner":
            known = ~(~known).any(_axes_over(base, t.attr), keepdim=True).expand(shape)
        value = base.tensor
        if t.fn in ("add", "sub"):
            known = known & ~residue(value, vs[0].abs() + vs[1].abs(), 2)
        if (exact := _exact(t.fn, a, b, vs[0], vs[-1])) is not None:
            known, value = known | exact[0], value.where(~exact[0], exact[1])
        floor = torch.tensor(t.attr, dtype=self.dtype) if t.fn == "clamp" else None
        v, m = entries(value, known, *_unknown(t.fn, a, b, floor), _low(t.fn, a, b))
        for mask, source in _alias(t.fn, a, b, vs[0], vs[-1]):
            m = torch.where(mask & (m != KNOWN), ms[source], m)
        if covered is not None:
            m = torch.where(covered & (m != KNOWN), m >> BITS << BITS | POSITIVE, m)
        return _Value(v, base.axes), m

    def _row(self, t: Co, base: _Value, args, fl) -> Row | None:
        """The row witness of ``t``, if any: see the module docstring."""
        held = [self.rows.get(id(a)) if v.axes == base.axes else None for a, v in zip(t.args, args)]
        match t.fn:
            case "mul":
                return _product_row(held[0], fl[1]) or _product_row(held[1], fl[0])
            case "exp" if held[0] is not None and held[0].zero:
                return Row(held[0].labels, False, held[0].mask)
            case "sub" if (shifted := _shifted(t)) is not None and not shifted[1]:
                # x minus its slice's maximum: an exact zero where it is finite
                return Row(frozenset(shifted[0].over), True, fl[1].fin)
        return None

    def _cover(self, t: Co, base: _Value, fl) -> torch.Tensor | None:
        """Records the cover ``t`` carries (see `Cover`) and returns the entries ``t`` is proved positive at: where it
        adds the last of a summed cover's exps."""
        shape = base.tensor.shape
        match t.fn:
            case "sub" if (shifted := _shifted(t)) is not None and shifted[1]:
                red, rest = shifted
                self.covers[id(t)] = Cover(frozenset(red.over), t.args[1], rest, fl[1].fin)
            case "exp" if (held := self.covers.get(id(t.args[0]))) is not None and held.labels:
                self.covers[id(t)] = held
            case "add":
                for i in (0, 1):
                    held = self.covers.get(id(t.args[i]))
                    if held is None or held.labels or (rest := _consumed(held, t.args[1 - i])) is None:
                        continue
                    self.covers[id(t)] = held._replace(rest=rest)
                    if not rest:
                        mask = _Value(held.mask, self.value(t.args[i]).axes)
                        return _aligned(mask, base.axes).expand(shape) & torch.stack(
                            [f.nonneg & f.fin for f in fl]).all(0)
        return None

    @staticmethod
    def _where_pair(base: _Value, vs, ms, fl):
        """A known condition selects an entry; else a branch, kept only where both are one known value."""
        cond, x, y = fl
        pick = vs[0] != 0
        value, m = torch.where(pick, vs[1], vs[2]), torch.where(pick, ms[1], ms[2])
        same = x.known & y.known & (vs[1] == vs[2])
        joined = kind(x.fin & y.fin, x.pos & y.pos, x.nonneg & y.nonneg, x.low & y.low)
        m = torch.where(cond.known, m, torch.where(same, KNOWN, joined))
        return _Value(torch.where(cond.known | same, value, NAN), base.axes), m

    def _red_pair(self, t: Red):
        x, mx = self.value(t.arg), self.meta(t.arg)
        axes = _axes_over(x, t.over)
        out = [(lab, n) for lab, n in x.axes if lab in t.labels]
        if t.groups == 1:
            first = t.how == "max" and t.first is not None
            row = self.rows.get(id(t.arg))
            if (cover := self.covers.get(id(t.arg))) is not None and t.how == "sum" and cover.labels == set(t.over):
                self.covers[id(t)] = cover._replace(labels=frozenset(), mask=cover.mask.any(axes))
            witness = None if row is None or row.zero or not row.labels <= set(t.over) or t.how not in ("sum", "mean") \
                else row.mask.any(axes) if axes else row.mask
            v, m = (self._first_max(t, x, mx, axes) if first
                    else _summarise(x.tensor, mx.tensor, t.how, axes, False, witness))
            return _Value(v, out), m
        group, axes, spread = _grouping(t, x)
        v, m = _summarise(group(x.tensor), group(mx.tensor), t.how, axes, True, None)
        return _Value(spread(v), out), spread(m)

    def _first_max(self, t: Red, x: _Value, mx: _Value, axes):
        """The value at the first eligible maximum: known where every entry and eligibility read is."""
        eligible, me = _aligned(self.value(t.first), x.axes), _aligned(self.meta(t.first), x.axes)
        known = ((mx.tensor == KNOWN) & (me == KNOWN)).all(axes)
        values = x.tensor.where(mx.tensor == KNOWN, 0.)
        mask = _winner(values, eligible.where(me == KNOWN, 1.), axes)
        result = torch.where(mask.any(axes), torch.where(mask, values, 0.).sum(axes), -torch.inf)
        no = torch.zeros_like(known)
        return entries(result, known, no, no, no)

    def _sel_pair(self, t: Sel):
        """Entries of the selection decided whatever the unknown ones are: all (the axis fits in the count), a known
        row whose last selected and first dropped values differ, or a finite selection's non-finite entries."""
        x = self.value(t.arg)
        f = flags(x.tensor, self.meta(t.arg).tensor)
        axis = _axis(x, t.along)
        k = t.resolve(self.ctx)
        if k >= x.tensor.shape[axis]:
            decided = f.known | f.fin if t.finite else torch.ones_like(f.known)
            value = f.fin.to(x.tensor.dtype) if t.finite else torch.ones_like(x.tensor)
        else:
            scores = x.tensor.masked_fill(~f.fin, -torch.inf) if t.finite else x.tensor
            tied = torch.zeros_like(f.known)
            if k > 0:
                last, next_ = scores.sort(axis, descending=True).values.narrow(axis, k - 1, 2).unbind(axis)
                tied = ((last == next_) & ~(t.finite & (last == -torch.inf))).unsqueeze(axis)
            decided = (f.known.all(axis, keepdim=True) & ~tied).expand_as(f.known) | t.finite & f.known & ~f.fin
            value = super()._eval(t).tensor
        if k >= 1 and not t.finite:     # k >= 1 entries of every row are selected
            self.rows[id(t)] = Row(frozenset((t.along,)), False, torch.ones_like(f.known))
        return _Value(value.where(decided, NAN), x.axes), torch.where(decided, KNOWN, NONNEG)

    def _rec_pair(self, t: Rec):
        """The recurrence unrolled over its position, from a known zero state."""
        args = [self.value(a) for a in t.args]
        metas = [self.meta(a) for a in t.args]
        axes, steps, extents = _unrolled(t, args, self._extent)
        state_axes = [(lab, 1) for lab in t.state.labels]
        shape = [n for _, n in extents]
        state = torch.zeros(shape, dtype=self.dtype), torch.zeros(shape, dtype=torch.int64)
        outs = []
        for i in reversed(range(steps)) if t.reverse else range(steps):
            env, metas_at = _slots(t, args, axes, i), _slots(t, metas, axes, i)
            env[id(t.state)], metas_at[id(t.state)] = (_Value(s, state_axes) for s in state)
            body = _Abstract(self.op, self.step, env, metas_at, self.starts, self.scope + (i,))
            state = _aligned(body.value(t.next), state_axes), _aligned(body.meta(t.next), state_axes)
            outs.append((body.value(t.out), body.meta(t.out)))
        return _stacked(t, [o[0] for o in outs]), _stacked(t, [o[1] for o in outs]).tensor

    def _move_pair(self, t: Move):
        v = super()._eval(t)
        ix = replace(t.ix, fill=0) if isinstance(t.ix, Aff) else t.ix
        return v, self._move(replace(t, ix=ix), [self.meta(a) for a in t.args]).tensor


def _summarise(v, m, how, axes, keepdim, witness):
    """A reduction of (value, meta) over ``axes``: known where every entry is (a product also where a known zero
    meets finite entries); the one unknown entry among the reduction's identity elements is the result. A sum of
    nonnegative finite entries is positive if one is (``witness``: where a row witness proves one)."""
    f = flags(v, m)
    over = lambda mask, fn: getattr(mask, fn)(axes, keepdim=keepdim) if axes else mask     # noqa: E731
    known = over(f.known, "all")
    value = _reduce(v.where(f.known, 0.), how, axes, keepdim)
    if how in ("sum", "mean"):
        nonzero = over(f.known & (v != 0), "sum")
        known = known & ~residue(value, _reduce(v.abs().where(f.known, 0.), how, axes, keepdim), nonzero)
    fin = over(f.fin, "all")
    nonneg = over(f.nonneg & f.fin, "all")
    pos = nonneg & over(f.pos & f.fin, "any")
    if witness is not None:
        pos = pos | nonneg & witness
    single = how == "mean" and math.prod(v.shape[a] for a in axes) == 1       # the mean of one entry is that entry
    identity = {"sum": 0., "prod": 1., "max": -torch.inf}.get("sum" if single else how)
    if how == "prod":
        known = known | over(f.zero, "any") & fin
        pos = over(f.pos & f.fin, "all") & (over(~f.known, "sum") <= 1)
    elif how == "max":
        fin = over(f.low, "all") & over(f.fin, "any")
        nonneg, pos = over(f.nonneg, "any") & fin, over(f.pos, "any") & fin
    value, k = entries(value, known, fin, pos, nonneg, over(f.low, "all") if how != "prod" else None)
    if identity is not None:      # every other entry is the identity element: the result is that entry
        lone = over(f.known & (v == identity) | ~f.known, "all") & (over(~f.known, "sum") == 1)
        entry = over(m, "sum")
        if witness is not None:     # the entry is the sum, which the witness proves positive
            entry = torch.where(witness & nonneg, entry >> BITS << BITS | POSITIVE, entry)
        k = torch.where(lone & ~known, entry, k)
    return value, k


def constants(defn, op: Op, step) -> Known | None:
    """The output's structural constants of ``defn`` (NaN: varies) and its varying entries' kinds, or None where the
    term is not interpreted."""
    try:
        interp = _Abstract(op, step)
        for t in walk(defn.out):
            if isinstance(t, Input | Param):
                interp.value(t)
        v, k = interp.value(defn.out).tensor, interp.meta(defn.out).tensor
    except (UnboundLayout, _UnsupportedTerm):
        return None
    return Known(v.to(torch.float64), k & (1 << BITS) - 1) if tuple(v.shape) == tuple(step.out_shape) else None
