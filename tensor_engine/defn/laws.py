"""Init laws of labelled terms. An axis not in rows has no derived radial law. A Gram entry is the
uncentred correlation of two positions differing on that axis, not a correlation across features.

Two limit readings: replace the input row energy of a Gaussian map by its mean, and its position Gram by
its mean. Law.fluctuations gives their sizes under the independent-coordinate hypothesis, not error bounds
on a finite network. Measuring a second moment of the map itself needs neither replacement.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .. import constants
from ..activations import ACTIVATIONS
from ..init_law import InitLaw
from ..exponents import ONE
from ..primitives.base import finite_keys, fresh_use, mapped_parameter, unknown_value, weight_std
from . import term as t


@dataclass(frozen=True)
class Iso:
    """Uniform direction in n dimensions. The mean square is fixed or a scaled chi-square conditional
    on the source row. A source of unknown energy leaves the unconditional radius undetermined."""
    n: int
    fixed: bool
    source: Law | None = None
    over: tuple = ()
    passed: tuple[Fraction, Fraction] | None = None  # after division, the mean share of energy that passes

    @property
    def gaussian(self):
        return not self.fixed and self.source is None and self.passed is None


@dataclass(frozen=True)
class Image:
    fn: str
    source: Law
    scale: float = 1.0


@dataclass(frozen=True)
class Law:
    rms: float
    gram: dict[str, float]
    rows: dict[tuple, Iso] = field(default_factory=dict)
    image: Image | None = None
    selected: tuple[float, float] | None = None  # bracket on the contracted weights' squared length

    @property
    def moments(self):
        return self.rms, self.gram[t.POSITION]

    def scaled(self, k):
        image = replace(self.image, scale=k * self.image.scale) if self.image else None
        return replace(self, rms=self.rms * abs(k), image=image, rows=self.rows if k else {})

    def fluctuations(self, dims: tuple) -> tuple[float | None, float | None]:
        """Relative energy variance and variance of the position inner product per squared mean energy.
        Gaussian pairs use Isserlis; for images the pair term is not known."""
        if self.image:
            row = self.image.source.rows.get(dims)
            if row and row.gaussian:
                kurt = constants.act_kurtosis(self.image.fn, self.image.source.rms)
                return (kurt - 1) / row.n, None
        if row := self.rows.get(dims):
            if row.fixed:
                return 0.0, None
            if row.gaussian:
                return 2 / row.n, (1 + self.gram[t.POSITION] ** 2) / row.n
        return None, None


def opaque(moments):
    return Law(moments[0], {t.POSITION: moments[1]})


@dataclass(frozen=True)
class Radial:
    """An input divided by its own root statistic, possibly after removing its group mean."""
    source: t.Input
    square: t.Red
    centred: bool
    floor: t.Const | float
    gains: tuple

    @property
    def clamp(self):
        return not isinstance(self.floor, t.Const)

    @property
    def size(self):
        return sum((lab.terms for lab in self.square.over), ONE)

    @property
    def count(self):
        sizes = [d.base_size if d is not None else None for d in self.dims]
        return None if None in sizes else math.prod(sizes) / self.square.groups

    @property
    def entries(self):
        return self.count if self.summed else 1

    @property
    def against(self):
        return self.floor ** 2 if self.clamp else self.eps(None)

    def eps(self, ctx):
        return self.floor if self.clamp else self.floor.value(ctx)

    @property
    def dims(self):
        return tuple(lab.dim for lab in self.square.over)

    @property
    def summed(self):
        return self.square.how == "sum"


def radial(y) -> Radial | None:
    gains = []
    while isinstance(y, t.Co) and y.fn == "mul" and isinstance(y.args[1], (t.Param, t.Const)):
        y, gain = y.args
        gains.append(gain)
    match y:
        case t.Co(fn="mul", args=(x, t.Co(fn="rsqrt", args=(t.Co(fn="add", args=(square, t.Const() as eps)),)))):
            pass
        case t.Co(fn="div", args=(x, t.Co(fn="clamp", args=(t.Co(fn="sqrt", args=(square,)),), attr=eps))):
            pass
        case _:
            return None
    if not (isinstance(square, t.Red) and isinstance(square.arg, t.Co) and square.arg.fn == "sq"
            and square.arg.args == (x,)):
        return None
    if isinstance(x, t.Input):
        return Radial(x, square, False, eps, tuple(reversed(gains)))
    match x:
        case t.Co(fn="sub", args=(t.Input() as source, t.Red(how="mean") as mean)):
            if mean.arg is source and (mean.over, mean.groups) == (square.over, square.groups):
                return Radial(source, square, True, eps, tuple(reversed(gains)))
    return None


def _gain(g, op, ctx):
    if isinstance(g, t.Const):
        return g.value(ctx)
    value = ctx.init_scale(op)
    if value is not None:
        value *= ctx.multiplier(op)
    if "parameter_map" in op.attrs:
        value, _ = mapped_parameter(op.attrs["parameter_map"], value)
    return 0.0 if value is None else value


def _normalised(r, op, x, ctx):
    from ..primitives.norm import CENTRED_MEAN_SQUARE, reduction_count
    n, eps = reduction_count(op, ctx), r.eps(ctx)
    ms = CENTRED_MEAN_SQUARE.evaluate(ms=x.rms ** 2, n=n) if r.centred else x.rms ** 2
    total = n * ms if r.summed else ms
    if r.clamp:
        rms = math.sqrt(ms) / max(math.sqrt(total), eps) if ms else 0.0
    else:
        rms = math.sqrt(ms / (total + eps)) if ms else 0.0
    gain = math.prod(_gain(g, op, ctx) for g in r.gains)
    rows = {}
    row = x.rows.get(r.dims)
    if row and row.gaussian and row.n == n and ms and r.square.groups == 1 and not r.clamp:
        from ..radial import passed
        low, high, value = passed(total, n - int(r.centred), eps, constants.MOMENT_TOLERANCE)
        if value is not None:
            rms = math.sqrt(value / (n if r.summed else 1))
        if not r.centred and gain and (op.param is None or unknown_value(op) is None):
            rows[r.dims] = Iso(n, not eps, x, r.dims, (low, high))
    return Law(rms * abs(gain), x.gram, rows)


def projected(op, x, fan_in, lookup, ctx):
    """E (W x)^2 by linearity, with a one-hot input selecting one entry."""
    return weight_std(op, ctx) * (1.0 if lookup else x * math.sqrt(ctx.numel(fan_in)))


def _projection(op, x, source, w, summed, ctx):
    sides = {lab: getattr(op.param, side)[k] for lab, (side, k) in zip(w.labels, w.slots)}
    fan = tuple(sides[lab] for lab in w.labels if lab in summed)
    out = tuple(lab.dim for lab in w.labels if lab not in summed and lab not in source.labels)
    lookup = isinstance(source, t.Input) and source.one_hot
    rms = projected(op, x.rms, fan, lookup, ctx)
    rows = {}
    if (out and rms and getattr(ctx, "init_law", None) == InitLaw.GAUSSIAN and unknown_value(op) == "random draw"
            and fresh_use(op) and not op.value_mapped and not isinstance(source, t.Window)):
        dims = tuple(lab.dim for lab in w.labels if lab in summed)
        fixed = lookup or dims in x.rows and x.rows[dims].fixed
        for i in range(len(out)):
            rows[out[i:]] = Iso(ctx.numel(out[i:]), False, None if fixed else x, dims)
    return Law(rms, x.gram, rows)


@dataclass(frozen=True)
class Selected:
    """A masked product with an optional denominator from the same selected entries."""
    mask: t.Sel
    score: Law
    ranks_score: bool
    eps: float | None = None

    def contract(self, v, scale, ctx):
        from ..selected import energy
        k, s = self.mask.executed_k(ctx), self.score.rms
        image = self.score.image
        if image and image.scale > 0 and self.ranks_score:
            row = image.source.rows.get((self.mask.along.dim,))
            act = ACTIVATIONS[image.fn]
            if (row and row.passed is None and not row.fixed and act.monotone and act.nonnegative
                    and act.positive_floor and (self.eps is not None or act.magnitude is not None)):
                eps = None if self.eps is None else self.eps / image.scale
                low, high = energy(image.fn, image.source.rms, row.n, k, eps)
                if eps is None:
                    low, high = low * image.scale ** 2, high * image.scale ** 2
                return Law(scale * math.sqrt((low + high) / 2) * v.rms, v.gram, selected=(low, high))
        # Under SPREAD_ROUTING only: read k equal scores at their RMS, not an order-statistic result.
        if self.eps is not None:
            s = s / (k * s + self.eps) if self.eps else 1 / k
        return Law(scale * (math.sqrt(k) * s) * v.rms, v.gram)


def _selected(y, read, ctx):
    eps = None
    match y:
        case t.Co(fn="div", args=(arg, t.Co(fn="add", args=(t.Red(how="sum") as red, t.Const() as floor)))):
            if red.arg is not arg:
                return None
            y, eps = arg, floor.value(ctx)
    match y:
        case t.Co(fn="mul", args=(score, t.Sel() as mask)):
            if eps is None or red.over == (mask.along,):
                return Selected(mask, read(score), mask.arg is score or mask.every, eps)
    return None


def _ein(y, op, read, ctx, scale=1):
    from ..primitives.attend import attend_out
    a, b = y.args
    summed = (set(a.labels) | set(b.labels)) - set(y.labels)
    if isinstance(b, t.Param) and summed <= set(b.labels):
        return _projection(op, read(a), a, b, summed, ctx).scaled(scale)
    if len(summed) == 1:
        lab, = summed
        if lab.sort == t.KEY and isinstance(a, t.Input):
            score, mask = ctx.notes[op.inputs[a.index]]
            v = read(b)
            return opaque(attend_out(ctx.seq_len, finite_keys(op, ctx), score, v.rms, v.gram[t.KEY], mask)).scaled(scale)
        if (w := _selected(a, read, ctx)) and w.mask.along == lab:
            return w.contract(read(b), scale, ctx)
    raise NotImplementedError(f"{op.output.name}: no moment law for this contraction")


def evaluate(out, op, xs, ctx) -> Law:
    def scalar(y):
        if isinstance(y, t.Fac):
            return ctx.factor(op)
        if isinstance(y, t.Const):
            return y.value(ctx)
        if isinstance(y, t.Co) and y.fn == "mul":
            a, b = map(scalar, y.args)
            if a is not None and b is not None:
                return a * b
        return None

    def read(y):
        if isinstance(y, t.Input):
            x = xs[y.index]
            if any(l.sort == t.KEY for l in y.labels) and not any(l.sort == t.POSITION for l in y.labels):
                return replace(x, gram={t.KEY: x.gram[t.POSITION]})
            return x
        if isinstance(y, t.Window):
            return opaque(read(y.arg).moments)
        if isinstance(y, t.Ein):
            return _ein(y, op, read, ctx)
        if isinstance(y, t.Co):
            if r := radial(y):
                return _normalised(r, op, read(r.source), ctx)
            if len(y.args) == 1 and y.fn.partition("@")[0] in ACTIVATIONS:
                x = read(y.args[0])
                rms = constants.act_rms(y.fn, x.rms)
                gram = {k: constants.act_corr(y.fn, x.rms, rho) for k, rho in x.gram.items()}
                return Law(rms, gram, image=Image(y.fn, x))
            if y.fn == "mul":
                a, b = y.args
                scale = scalar(b)
                if scale is not None:
                    return _ein(a, op, read, ctx, scale) if isinstance(a, t.Ein) else read(a).scaled(scale)
        if isinstance(y, t.Rec):
            from .rec import moments, rank_one
            if step := rank_one(y):
                return opaque(moments(step, op, [x.moments for x in xs], ctx))
        raise NotImplementedError(f"{op.output.name}: no moment law for {type(y).__name__}")
    return read(out)


def predict(out, op, xs, ctx):
    state = getattr(ctx, "laws", None)
    inputs = [state[x] for x in op.inputs] if state is not None else list(map(opaque, xs))
    law = evaluate(out, op, inputs, ctx)
    if state is not None:
        state[op.output] = law
    return law.moments
