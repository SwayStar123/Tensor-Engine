"""Init laws of labelled terms. An axis not in rows has no derived radial law. A Gram entry is the
uncentred correlation of two positions differing on that axis, not a correlation across features.

Two limit readings: replace the input row energy of a Gaussian map by its mean, and its position Gram by
its mean. Law.fluctuations gives their sizes under the independent-coordinate hypothesis, not error bounds
on a finite network. Measuring a second moment of the map itself needs neither replacement.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from dataclasses import dataclass, field, replace
from fractions import Fraction

from .. import constants
from ..activations import ACTIVATIONS
from ..assumptions import Stated
from ..init_law import InitLaw
from ..exponents import ONE
from ..primitives.base import finite_keys, fresh_use, mapped_parameter, unknown_value, weight_std
from . import term as t

ENERGY_AT_MEAN = Stated(
    "row energy at its mean",
    "a nonlinear read without a finite radial integral takes the row energy at its mean. Its relative variance "
    "is (kurtosis - 1)/n for independent entries; without independence the pair term need not vanish")
GRAM_AT_MEAN = Stated(
    "position Gram at its mean",
    "cross-position kernels use the expected Gram. At joint Gaussian entries of correlation rho the off-diagonal "
    "variance per squared mean power is (1 + rho²)/n. Shared latent scales and lookup collisions need not obey it")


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
class Gram:
    """rho is the mean cosine. For uneven rows keep their full Gram up to scale, including its diagonal."""
    rho: float
    table: Callable | None = None

    def matrix(self, n: int):
        """Expected inner products between n positions per unit of average power."""
        import numpy as np
        if self.table is None:
            return (1 - self.rho) * np.eye(n) + self.rho
        cov = self.table()
        return cov / np.diag(cov).mean()


@dataclass(frozen=True)
class Law:
    rms: float
    gram: dict[str, Gram]
    rows: dict[tuple, Iso] = field(default_factory=dict)
    image: Image | None = None
    selected: tuple[float, float] | None = None  # bracket on the contracted weights' squared length

    @property
    def moments(self):
        return self.rms, self.gram[t.POSITION].rho

    def scaled(self, k):
        image = replace(self.image, scale=k * self.image.scale) if self.image else None
        return replace(self, rms=self.rms * abs(k), image=image, rows=self.rows if k else {})

    def stated(self, dims: tuple):
        """Limit premises for using this row at its mean, with the variance dropped (None if not derived)."""
        energy, gram = self.fluctuations(dims)
        return {ENERGY_AT_MEAN: energy, GRAM_AT_MEAN: gram}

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
                return 2 / row.n, (1 + self.gram[t.POSITION].rho ** 2) / row.n
            if row.passed is None and row.source:
                variance, _ = row.source.fluctuations(row.over)
                if variance is not None:
                    return variance + (1 + variance) * 2 / row.n, None
        return None, None


def opaque(moments):
    return Law(moments[0], {t.POSITION: Gram(moments[1])})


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
    return Law(rms * abs(gain), {k: Gram(g.rho) for k, g in x.gram.items()}, rows)


@dataclass(frozen=True)
class Projection:
    """The parameter slots contracted against a row and those indexing independent outputs."""
    fan: tuple
    out: tuple
    lookup: bool
    window: bool

    def apply(self, op, x, ctx):
        rms = weight_std(op, ctx) * (1.0 if self.lookup else x.rms * math.sqrt(ctx.numel(self.fan)))
        rows = {}
        if (self.out and rms and getattr(ctx, "init_law", None) == InitLaw.GAUSSIAN and not self.window
                and unknown_value(op) == "random draw" and fresh_use(op) and not op.value_mapped):
            fixed = self.lookup or self.fan in x.rows and x.rows[self.fan].fixed
            for i in range(len(self.out)):
                dims = self.out[i:]
                rows[dims] = Iso(ctx.numel(dims), False, None if fixed else x, self.fan)
        return Law(rms, x.gram, rows)

    def limit(self, op, source, out):
        """A lookup or CLT over a growing side of a steady input, not a moment or a transpose correction."""
        from .. import provenance
        if op.param.name in out.zero | out.pretrained or op.output.name in out.zdot:
            return None
        moment = any(c.op == op.output.name and c.coherent for c in out.contractions)
        steady = source is not None and provenance.grows(self.fan) and not moment
        return "gaussian" if self.lookup or steady else None

    def order(self, op, orders, n):
        """A Gaussian projection is an independent Gaussian row times its input norm."""
        from ..claims.core import growing
        if op.param.zero_init or op.param.tied:
            return None
        count = math.inf if any(growing(d.size) for d in self.fan) else orders.numel(self.fan)
        x = orders.of(op.inputs[0], count)
        return None if x is None else min(n, x)

    def channel(self, op, inner):
        if self.lookup or self.window or "embedding" in op.attrs or unknown_value(op) != "random draw":
            return None
        law = inner()
        return None if law is None else law.through(op, self.fan, self.out)


def _projection(op, source, w, summed):
    slots = {lab: getattr(op.param, side)[k] for lab, (side, k) in zip(w.labels, w.slots) if side != "group_dims"}
    fan = tuple(d for lab, d in slots.items() if lab in summed)
    out = tuple(d for lab, d in slots.items() if lab not in summed and lab not in source.labels)
    return Projection(fan, out, isinstance(source, t.Input) and source.one_hot, isinstance(source, t.Window))


def matrix(op, definition):
    """A matrix use: read the actual contraction, or the declared sides where it has no term."""
    if definition is None:
        from ..primitives.linear import fan_dims
        from ..param_geometry import is_lookup_input
        return Projection(*fan_dims(op), is_lookup_input(op.inputs[0]), op.attrs.get("kernel") is not None)
    match definition.out:
        case t.Co(fn="mul", args=(t.Ein(args=(a, t.Param() as w)) as y, t.Fac())):
            return _projection(op, a, w, set(w.labels) - set(y.labels))
    raise NotImplementedError(f"{op.output.name}: not a projection")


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
        if self.eps is None and self.mask.every:
            return Law(abs(scale) * (math.sqrt(k) * s) * v.rms, v.gram, selected=(k * s ** 2, k * s ** 2))
        if image and image.scale > 0 and self.ranks_score:
            row = image.source.rows.get((self.mask.along.dim,))
            act = ACTIVATIONS[image.fn]
            if (row and row.passed is None and not row.fixed and act.monotone and act.nonnegative
                    and act.positive_floor and (self.eps is not None or act.magnitude is not None)):
                eps = None if self.eps is None else self.eps / image.scale
                low, high = energy(image.fn, image.source.rms, row.n, k, eps)
                if eps is None:
                    low, high = low * image.scale ** 2, high * image.scale ** 2
                return Law(abs(scale) * math.sqrt((low + high) / 2) * v.rms, v.gram, selected=(low, high))
        # Under SPREAD_ROUTING only: read k equal scores at their RMS, not an order-statistic result.
        if self.eps is not None:
            s = s / (k * s + self.eps) if self.eps else 1 / k
        return Law(abs(scale) * (math.sqrt(k) * s) * v.rms, v.gram)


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


def _average(queries, keys, score, mask, values):
    """A sum over keys weighted by a softmax row: contract the weights' second moments with the key Gram."""
    from ..primitives.attend import ATTEND_DEGREE, attend_out, output_moments, query_gram
    from ..primitives.softmax import row_law, visible_rows
    gram = values.gram[t.KEY]
    if gram.table is None:
        rms, rho = attend_out(queries, keys, score, values.rms, gram.rho, mask)
        table = partial(query_gram, queries, keys, score, gram.rho, mask)
    else:
        rows = row_law(visible_rows(mask, queries, keys), score, ATTEND_DEGREE, sink=mask.sink)
        cov = rows.pairs("a", "b", [(gram.matrix(keys), "ab")], "tu")
        rms, rho = output_moments(values.rms, cov)

        def table():
            return cov
    return Law(rms, {t.POSITION: Gram(rho, table)})


def _ein(y, op, read, ctx, scale=1):
    a, b = y.args
    summed = (set(a.labels) | set(b.labels)) - set(y.labels)
    if isinstance(b, t.Param) and summed <= set(b.labels):
        return _projection(op, a, b, summed).apply(op, read(a), ctx).scaled(scale)
    if len(summed) == 1:
        lab, = summed
        if lab.sort == t.KEY and isinstance(a, t.Input):
            score, mask = ctx.notes[op.inputs[a.index]]
            return _average(ctx.seq_len, finite_keys(op, ctx), score, mask, read(b)).scaled(scale)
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
                gram = {k: Gram(constants.act_corr(y.fn, x.rms, g.rho)) for k, g in x.gram.items()}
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
    state = getattr(ctx, "moments", None)
    inputs = [state[x] for x in op.inputs] if state is not None else list(map(opaque, xs))
    law = evaluate(out, op, inputs, ctx)
    if state is not None:
        state[op.output] = law
    return law.moments
