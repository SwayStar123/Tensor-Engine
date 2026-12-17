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
from ..assumptions import Stated
from ..init_law import InitLaw
from .memo import dependent, fact
from ..exponents import ONE
from ..errors import FirstStepRefused
from ..primitives.base import finite_keys, fresh_use, init_value, unknown_value, weight_std
from . import contractions, term as t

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

    def against(self, op):
        from .scalar import machine_epsilon
        if not self.clamp and self.floor.value is machine_epsilon:
            return op.attrs["eps"]
        return self.floor ** 2 if self.clamp else self.eps(None)

    def eps(self, ctx):
        return self.floor if self.clamp else self.floor.resolve(ctx)

    @property
    def dims(self):
        return tuple(lab.dim for lab in self.square.over)

    @property
    def summed(self):
        return self.square.how == "sum"


@fact
def radial(y, sources=t.Input) -> Radial | None:
    from . import normalise
    parts = normalise.parts(y)
    if parts is None or not isinstance(parts[0], sources):
        return None
    source, kind, square, gain, constant, floor, _ = parts
    gains = tuple(g for g in (gain, constant) if g is not None)
    return Radial(source, square, kind == "layer", floor, gains)


def _gain(g, op, ctx):
    if isinstance(g, t.Const):
        return g.resolve(ctx)
    return init_value(op, ctx)


def _normalised(r, op, x, ctx, n=None):
    """``n``: the entries one statistic sums over (default: the norm op's own count)."""
    from ..primitives.norm import CENTRED_MEAN_SQUARE, reduction_count
    n, eps = reduction_count(op, ctx) if n is None else n, r.eps(ctx)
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
    transposed: bool = False

    def gaussian(self, op):
        """The Gaussian-law premise covers the executed entries, not a nonlinear image or kept tensor."""
        return unknown_value(op) == "random draw" and not op.value_mapped and op.param.ball is None

    def whole(self, op):
        """A complete, position-wise map in storage orientation (not a view, routed subset or stack)."""
        return (not self.transposed and not self.window and not op.param.group_dims
                and self.fan == op.param.in_dims and self.out == op.param.out_dims
                and not any(op.attrs.get(k) for k in ("support", "support_over", "batched", "execution_transpose"))
                and "embedding" not in op.attrs and "parameter_map" not in op.attrs)

    def apply(self, op, x, ctx):
        rms = weight_std(op, ctx) * (1.0 if self.lookup else x.rms * math.sqrt(ctx.numel(self.fan)))
        rows = {}
        if (self.out and rms and getattr(ctx, "init_law", None) == InitLaw.GAUSSIAN and not self.window
                and self.gaussian(op) and fresh_use(op)):
            fixed = self.lookup or self.fan in x.rows and x.rows[self.fan].fixed
            for i in range(len(self.out)):
                dims = self.out[i:]
                rows[dims] = Iso(ctx.numel(dims), False, None if fixed else x, self.fan)
        return Law(rms, x.gram, rows)

    def limit(self, op, source, out):
        """A lookup or CLT over a growing side of a steady input, not a moment or a transpose correction."""
        from .. import provenance
        if not self.gaussian(op) or op.param.name in out.zero | out.pretrained or op.output.name in out.zdot:
            return None
        moment = any(c.op == op.output.name and c.coherent for c in out.contractions)
        steady = source is not None and provenance.grows(self.fan) and not moment
        return "gaussian" if self.lookup or steady else None

    def order(self, op, orders, n):
        """A Gaussian projection is an independent Gaussian row times its input norm."""
        from ..claims.core import growing
        if not self.gaussian(op) or op.param.tied or self.window or "support" in op.attrs:
            return None
        count = math.inf if any(growing(d.size) for d in self.fan) else orders.numel(self.fan)
        x = orders.of(op.inputs[0], count)
        return None if x is None else min(n, x)

    def channel(self, op, inner):
        if self.lookup or self.window or "embedding" in op.attrs or not self.gaussian(op):
            return None
        law = inner()
        return None if law is None else law.through(op, self.fan, self.out)


def _projection(source, w, summed):
    # The labelled sides have the executed extents, which can differ from storage for a parameter view.
    slots = {lab: side for lab, (side, _) in zip(w.labels, w.slots) if side != "group_dims"}
    fan = tuple(lab.dim for lab in slots if lab in summed)
    out = tuple(lab.dim for lab in slots if lab not in summed and lab not in source.labels)
    transpose = any(slots.get(lab) == "out_dims" for lab in summed)
    return Projection(fan, out, isinstance(source, t.Input) and source.one_hot, isinstance(source, t.Move), transpose)


@dependent
def matrix(op, y):
    """A factored contraction reading one complete parameter side, possibly in independent groups."""
    from .matrix import slots, window
    p = op.param
    if p is None or not p.is_matrix or len(op.inputs) != 1:
        return None
    match y:
        case t.Co(fn="mul", args=(product, t.Fac())):
            if isinstance(product, t.Move) and isinstance(product.ix, t.Radix):
                product, = product.args
        case _:
            return None
    match product:
        case t.Ein(args=(a, t.Param(differential=None) as w)) if (
                w.slots == slots(p.out_dims, p.in_dims, p.group_dims) and len(w.labels) == len(w.slots)):
            if not all(l.sort == t.FEATURE and l.dim is not None for l in w.labels):
                return None
            summed = contractions.summed(product)
            projection = _projection(a, w, summed)
            read = "out_dims" if projection.transposed else "in_dims"
            side = tuple(l for l, slot in zip(w.labels, w.slots) if slot[0] == read)
            if (not side or summed != side or not set(side) <= set(a.labels)
                    or any(l in a.labels for l, (s, _) in zip(w.labels, w.slots) if s not in (read, "group_dims"))
                    or set(product.labels) != (set(a.labels) | set(w.labels)) - set(side)):
                return None
            source, frames = window(a, side[-1])
            if frames and isinstance(source, t.Move) and isinstance(source.ix, t.Radix):
                source, = source.args
            if isinstance(source, t.Input) and source.index == 0:
                return projection
    return None


@dataclass(frozen=True)
class Selected:
    """A masked product with an optional denominator from the same selected entries."""
    mask: t.Sel
    score: Law
    ranks_score: bool
    eps: float | None = None

    def contract(self, v, scale, ctx):
        from ..selected import admissible, energy
        k, s = self.mask.resolve(ctx), self.score.rms
        image = self.score.image
        if self.eps is None and self.mask.every:
            return Law(abs(scale) * (math.sqrt(k) * s) * v.rms, v.gram, selected=(k * s ** 2, k * s ** 2))
        if image and image.scale > 0 and self.ranks_score:
            row = image.source.rows.get((self.mask.along.dim,))
            if row and row.passed is None and not row.fixed and admissible(image.fn, self.eps):
                eps = None if self.eps is None else self.eps / image.scale
                low, high = energy(image.fn, image.source.rms, row.n, k, eps)
                if eps is None:
                    low, high = low * image.scale ** 2, high * image.scale ** 2
                return Law(abs(scale) * math.sqrt((low + high) / 2) * v.rms, v.gram, selected=(low, high))
        # Under SPREAD_ROUTING only: read k equal scores at their RMS, not an order-statistic result.
        if self.eps is not None:
            s = s / (k * s + self.eps) if self.eps else 1 / k
        return Law(abs(scale) * (math.sqrt(k) * s) * v.rms, v.gram)


def _selected(parts, op, read, ctx):
    score, v, mask, normalize, floor, scale = parts
    eps = floor.resolve(ctx) if normalize else None
    w = Selected(mask, read(score), mask.arg is score or mask.every, eps)
    return w.contract(read(v), scale.resolve(ctx) * ctx.factor(op), ctx)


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


def row_note(op, i, ctx):
    """The score RMS and mask a softmax left for input ``i``'s weights (`Primitive.predict`)."""
    if op.inputs[i] not in ctx.notes:
        raise FirstStepRefused(f"{op.output.name}: its weights are not a softmax row of known law")
    return ctx.notes[op.inputs[i]]


def _ein(y, op, read, ctx):
    from .key_sum import over_keys
    a, b = y.args
    summed = set(contractions.summed(y))
    if isinstance(b, t.Param) and summed <= set(b.labels):
        return _projection(a, b, summed).apply(op, read(a), ctx)
    if over_keys(y, a, b) and isinstance(a, t.Input):
        score, mask = row_note(op, a.index, ctx)
        return _average(ctx.seq_len, finite_keys(op, ctx), score, mask, read(b))
    raise NotImplementedError(f"{op.output.name}: no moment law for this contraction")


def _expand(y, op, ctx) -> dict:
    """y as {monomial: coefficient}; a monomial is a tuple of atoms (terms read whole), each at most once."""
    match y:
        case t.Co(fn="add" | "sub" as fn, args=(a, b)):
            sign = 1.0 if fn == "add" else -1.0
            out = dict(_expand(a, op, ctx))
            for m, c in _expand(b, op, ctx).items():
                out[m] = out.get(m, 0.0) + sign * c
            return out
        case t.Co(fn="mul", args=(a, b)):
            out = {}
            for m, c in _expand(a, op, ctx).items():
                for n, d in _expand(b, op, ctx).items():
                    if {_key(x) for x in m} & {_key(x) for x in n}:
                        raise FirstStepRefused(f"{op.output.name}: no moment law for a product repeating a factor")
                    out[m + n] = out.get(m + n, 0.0) + c * d
            return out
        case t.Fac():
            return {(): ctx.factor(op)}
        case t.Const() if isinstance(value := y.resolve(ctx), (int, float)):
            return {(): float(value)}
        case t.Stop():
            return _expand(y.arg, op, ctx)
        case t.Fold():
            return _expand(y.step, op, ctx)
        case t.Move(ix=t.Drop(), args=(a,)):
            return _expand(a, op, ctx)
    return {(y,): 1.0}


def _key(atom):
    """Atoms with one key are the same random values."""
    while isinstance(atom, t.Move) and isinstance(atom.ix, (t.Bc, t.Drop)) and len(atom.args) == 1:
        atom = atom.args[0]
    if isinstance(atom, t.Input):
        return "input", atom.index
    if isinstance(atom, t.Param):
        return ("param",)
    if isinstance(atom, t.Move) and len(atom.args) == 1 and isinstance(atom.args[0], t.Param):
        return "param", id(atom)            # a selection of the parameter's entries
    return ("draw" if isinstance(atom, t.Draw) else "read"), id(atom)


def _leaves(atom):
    return {x.index if isinstance(x, t.Input) else "param" for x in t.walk(atom) if isinstance(x, (t.Input, t.Param))}


def _entry(atom, op, ctx):
    """Mean and second moment of a parameter's or draw's entries at init; None for an atom read as a law."""
    if isinstance(atom, t.Draw):
        return atom.law.moments(ctx)
    if _key(atom)[0] != "param":
        return None
    match unknown_value(op):
        case None:
            v = init_value(op, ctx)
            return v, v * v
        case "random draw" if not op.value_mapped:
            return 0.0, weight_std(op, ctx) ** 2
        case why:
            raise FirstStepRefused(f"{op.output.name}: no moment law for its parameter's entries ({why}"
                                   f"{', read through a map' if op.value_mapped else ''})")


def _broadcast(x, move, op):
    """Copies along a position or key axis: a sort whose only label is the copied one reads cosine 1."""
    sort = move.ix.axis.sort
    if sort not in x.gram:
        return x
    if sum(lab.sort == sort for lab in move.labels) > 1:
        raise NotImplementedError(f"{op.output.name}: no moment law for copies along one of several {sort} axes")
    return Law(x.rms, {**x.gram, sort: Gram(1.0)})


def _polynomial(y, op, read, ctx) -> Law | None:
    """Second moments of elementwise arithmetic over independent atoms. A read atom is taken at mean zero, so
    independent operands' cross terms vanish (as in `mix`); an entry varies across a sort only if one of its labels
    has it."""
    poly = _expand(y, op, ctx)
    if poly == {(y,): 1.0}:
        return None
    atoms = {_key(a): a for m in poly for a in m}
    for k, a in atoms.items():
        if any(_leaves(a) & _leaves(b) for j, b in atoms.items() if j != k):
            raise FirstStepRefused(f"{op.output.name}: no moment law for dependent operands")
    entries = {k: e for k, a in atoms.items() if (e := _entry(a, op, ctx)) is not None}
    fixed = {k for k, (mean, second) in entries.items() if second == mean * mean}
    folded = {}
    for m, c in poly.items():
        keys = tuple(_key(a) for a in m)
        rest = tuple(k for k in keys if k not in fixed)
        folded[rest] = folded.get(rest, 0.0) + c * math.prod(entries[k][0] for k in keys if k in fixed)
    poly = {m: c for m, c in folded.items() if c}
    if len(poly) == 1 and len(m := next(iter(poly))) == 1 and m[0] not in entries:
        law = read(atoms[m[0]])
        return law if Fraction(poly[m]) == 1 else law.scaled(poly[m])     # exactly one: the input's law and notes
    laws = {k: read(atoms[k]) for m in poly for k in m if k not in entries}
    sorts = set.intersection(*(set(law.gram) for law in laws.values())) if laws else {t.POSITION}
    if t.POSITION not in sorts:
        raise NotImplementedError(f"{op.output.name}: no moment law for operands of different Gram sorts")

    def pair(m, n, sort):
        v = poly[m] * poly[n]
        for k in set(m) | set(n):
            both = k in m and k in n
            if k in laws:
                if not both:
                    return 0.0
                v *= laws[k].rms ** 2 * (laws[k].gram[sort].rho if sort else 1.0)
            else:
                mean, second = entries[k]
                varies = sort is not None and any(lab.sort == sort for lab in atoms[k].labels)
                v *= (mean * mean if varies else second) if both else mean
        return v

    def moment(sort):
        return sum(pair(m, n, sort) for m in poly for n in poly)
    power = moment(None)
    return Law(math.sqrt(power), {s: Gram(moment(s) / power if power > 0 else 0.0) for s in sorts})


def evaluate(out, op, xs, ctx) -> Law:
    from . import selection, scan, structure
    from .rec import moments

    def read(y):
        if isinstance(y, t.Input):
            x = xs[y.index]
            if any(l.sort == t.KEY for l in y.labels) and not any(l.sort == t.POSITION for l in y.labels):
                return replace(x, gram={t.KEY: x.gram[t.POSITION]})
            return x
        if isinstance(y, t.Buf) or isinstance(y, t.Const) and not isinstance(y.resolve(ctx), (int, float)):
            raise FirstStepRefused(f"{op.output.name}: fixed table statistics are not derived")
        if isinstance(y, t.Move) and isinstance(y.ix, t.Bc) and len(y.args) == 1:
            return _broadcast(read(y.args[0]), y, op)
        if isinstance(y, (t.Fold, t.Stop)):
            return read(y.step if isinstance(y, t.Fold) else y.arg)
        if isinstance(y, t.Move) and len(y.args) == 1 and (isinstance(y.ix, (t.Radix, t.Aff)) or (
                isinstance(y.ix, t.Gat) and isinstance(y.ix.ids, (slice, int)))):   # distinct entries: their mean cosine
            return opaque(read(y.args[0]).moments)
        if isinstance(y, t.Ein):
            return _ein(y, op, read, ctx)
        if isinstance(y, t.Co):
            if r := radial(y):
                return _normalised(r, op, read(r.source), ctx)
            if (r := radial(y, t.Term)) and None not in r.dims:      # a computed source: no row law
                return _normalised(r, op, read(r.source), ctx, ctx.numel(r.dims) // r.square.groups)
            if structure.activation(y):
                x = read(y.args[0])
                rms = constants.act_rms(y.fn, x.rms)
                gram = {k: Gram(constants.act_corr(y.fn, x.rms, g.rho)) for k, g in x.gram.items()}
                return Law(rms, gram, image=Image(y.fn, x))
            if (parts := selection.parts(y)) and selection.matches(None, parts):
                return _selected(parts, op, read, ctx)
        if (law := _polynomial(y, op, read, ctx)) is not None:
            return law
        if isinstance(y, t.Rec) and (transition := scan.rank_one(y)):
            return opaque(moments(y, transition, op, [x.moments for x in xs], ctx))
        raise NotImplementedError(f"{op.output.name}: no moment law for {type(y).__name__}")
    return read(out)


def predict(out, op, xs, ctx):
    state = getattr(ctx, "moments", None)
    inputs = [state[x] for x in op.inputs] if state is not None else list(map(opaque, xs))
    law = evaluate(out, op, inputs, ctx)
    for x, law_x in zip(op.inputs, inputs):
        if law is law_x and x in ctx.notes:            # the identity carries its input's row law
            ctx.notes[op.output] = ctx.notes[x]
    if state is not None:
        state[op.output] = law
    return law.moments
