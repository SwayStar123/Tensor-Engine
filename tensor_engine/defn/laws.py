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

from .. import constants, core
from ..steps import STEPS
from ..assumptions import Stated
from ..init_law import InitLaw
from .memo import dependent, fact
from ..exponents import ONE
from ..errors import DerivationError, FirstStepRefused
from ..primitives.base import fresh_use, init_value, key_domain, key_position_count, unknown_value, weight_std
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


@dataclass(frozen=True, eq=False)
class Coords:
    """Per-coordinate entry moments where fixed tables or a mean make them uneven, as arrays over ``keys``
    (POSITION, else a feature Dim). The centred part is ``scale`` (signed) times one unit field whose entries at
    two positions correlate by ``kappa``; None where it is not one such field."""
    keys: tuple
    mean: object
    second: object
    scale: object = None
    kappa: float = 0.0


@dataclass(frozen=True)
class Law:
    rms: float
    gram: dict[str, Gram]
    rows: dict[tuple, Iso] = field(default_factory=dict)
    image: Image | None = None
    selected: tuple[float, float] | None = None  # bracket on the contracted weights' squared length
    coords: Coords | None = None

    @property
    def moments(self):
        return self.rms, self.gram[t.POSITION].rho

    def scaled(self, k):
        image = replace(self.image, scale=k * self.image.scale) if self.image else None
        c = self.coords
        coords = c and k and replace(c, mean=k * c.mean, second=k * k * c.second,
                                     scale=None if c.scale is None else k * c.scale) or None
        return replace(self, rms=self.rms * abs(k), image=image, rows=self.rows if k else {}, coords=coords)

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
        if not self.clamp and callable(self.floor.value):
            raise DerivationError(f"{op.kind} {op.output.name}: a floor set at execution has no static value")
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
        if x.coords is not None:
            return Law(rms, x.gram, coords=self.profiled(op, x.coords, rms))
        rows = {}
        if (self.out and rms and getattr(ctx, "init_law", None) == InitLaw.GAUSSIAN and not self.window
                and self.gaussian(op) and fresh_use(op)):
            fixed = self.lookup or self.fan in x.rows and x.rows[self.fan].fixed
            for i in range(len(self.out)):
                dims = self.out[i:]
                rows[dims] = Iso(ctx.numel(dims), False, None if fixed else x, self.fan)
        return Law(rms, x.gram, rows)

    def profiled(self, op, coords, rms):
        """The output profile over positions of uneven or nonzero-mean inputs: mean zero under a sign-symmetric draw,
        the input's mean square over the fan at each position, its centred part no one profiled field."""
        if unknown_value(op) != "random draw" or op.value_mapped or set(coords.keys) - {t.POSITION, *self.fan}:
            raise FirstStepRefused(f"{op.output.name}: no moment law for a projection of uneven or nonzero-mean "
                                   "entries but by a sign-symmetric draw over them")
        if t.POSITION not in coords.keys:
            return None
        i = coords.keys.index(t.POSITION)
        second = coords.second.mean(axis=tuple(j for j in range(coords.second.ndim) if j != i))
        if (second == second.mean()).all():
            return None
        return Coords((t.POSITION,), 0.0 * second, rms ** 2 * second / second.mean())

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


def _projection(product):
    from .structure import parameter
    use = parameter(product)
    return Projection(*use.fans, use.lookup, isinstance(use.source, t.Move), use.transposed)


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
            projection = _projection(product)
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
    score_range: tuple[str, int] | None = None

    def contract(self, v, scale, ctx):
        from ..primitives.base import NONNEGATIVE, POSITIVE
        from ..selected import admissible, energy
        k = t.member_count(self.mask.resolve(ctx), ctx.size(self.mask.along.dim), "selection", FirstStepRefused)
        s = self.score.rms
        if self.eps is not None and not (
                isinstance(self.eps, (int, float, Fraction)) and math.isfinite(self.eps) and self.eps >= 0
                and math.isfinite(s) and s >= 0 and 0 < k * s + self.eps < math.inf):
            raise FirstStepRefused("selected normalization requires a finite positive mass and a nonnegative floor")
        # A one-row energy cannot transport a cross-position Gram: the overlap of the two selected
        # supports and their weights is missing. Under the independent data law only the diagonal survives.
        if any(g.rho != 0 or g.table is not None for g in v.gram.values()):
            raise FirstStepRefused("selected moments need joint selection overlap for correlated positions")
        if self.eps is not None:
            import torch
            info = torch.finfo(ctx.dtype)
            floor, upper = self.score_range or (None, 0)
            from . import evidence
            limits = (s, upper, self.eps, info.tiny, 2 / info.eps, info.max)
            if floor not in (POSITIVE, NONNEGATIVE) or not evidence.proves(
                    "massGuard", int(floor == POSITIVE), k, *map(evidence.number, limits)):
                raise FirstStepRefused("selected normalization needs a certified positive finite denominator")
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


@dataclass(frozen=True)
class _Support:
    """Each component is empty, a singleton, or unknown. A missing summary has an untracked stream."""
    data: frozenset | None
    draws: frozenset | None


def _union(groups):
    result = frozenset()
    for group in groups:
        if group is None:
            return None
        result |= group
        if len(result) > 1:
            return None
    return result


def _member_sources(source, ctx):
    """Bounded support per prediction node. Graph data and conditional draws have different roles."""
    from ..primitives.base import STREAMED, _draws, _upstream
    known = ctx.notes.setdefault(_member_sources, {}) if hasattr(ctx, "notes") else {}

    def sources(x):
        if x.producer is None:
            return _Support(frozenset({x.source}), frozenset())
        return known[x.producer]

    for producer in _upstream(source, known):
        args = [sources(x) for x in producer.inputs]
        draws = _draws(producer)
        if STREAMED in draws or None in args:
            known[producer] = None
        else:
            known[producer] = _Support(_union(x.data for x in args), _union((draws, *(x.draws for x in args))))
    return sources(source)


def _separate_members(scores, values, member, ctx, *, fixed=False):
    """Use independent raw data or a private fresh matrix write. Views alone do not witness distinct members."""
    from ..primitives import of
    from . import evidence, writes
    left, right = _member_sources(scores, ctx), _member_sources(values, ctx)
    if left is None or right is None:
        return False
    producer = values.producer
    # Fixed weights have no random support. The member coordinates must still be orthogonal.
    if not fixed:
        if (left.data is None or right.data is None
                or not evidence.proves("apart", *evidence.supports(left.data, right.data))):
            return False
        if producer is not None and (left.draws is None or right.draws is None
                or not evidence.proves("apart", *evidence.supports(left.draws, right.draws))):
            return False
    if producer is None:
        return True
    p = producer.param
    if (p is None or p.tied or values.dims.count(member) != 1
            or not of(producer).applies_matrix(producer) or not writes.fresh(producer)):
        return False
    # Match the free label occurrence to the stored parameter, not just its dimension name.
    from .memo import term_for
    definition = term_for(of(producer), producer)
    if definition is None:
        return False
    labels = [l for l in definition.out.labels if l.sort == t.FEATURE and l.dim == member]
    stored = [l for x in t.walk(definition.out) if isinstance(x, t.Param) for l in x.labels]
    # Each support query numbers its first occurrence zero, in the same namespace as the second list.
    output, storage = evidence.supports(labels, stored)
    _, flips = evidence.supports([p.name], writes.witness(values).flips)
    return evidence.proves("privateWrite", 0, output, storage, 0, flips)


def _score_range(source, ctx):
    """Both the exact row and the dtype-specific scalar wire must witness the claimed bounds."""
    from ..primitives import of
    from ..primitives.base import NONNEGATIVE, POSITIVE
    from .memo import term_for
    from .scalar import scalar
    op = source.producer
    if op is None or (definition := term_for(of(op), op)) is None or getattr(ctx, "unit", False):
        return None
    fact = core.row_facts(op, definition).get(definition.out)
    if fact is None or not fact.nonnegative or fact.hi is None:
        return None
    executed = scalar(op, definition, (), None, (), str(ctx.dtype).removeprefix("torch."))
    if not executed.safe or executed.bounds is None:
        return None
    _, upper = executed.bounds
    if fact.positive and executed.lower == POSITIVE:
        return POSITIVE, upper
    if executed.lower in (POSITIVE, NONNEGATIVE):
        return NONNEGATIVE, upper
    return None


def _selection_ports(parts, op, read, ctx, supplied):
    from ..primitives.base import POSITIVE
    from . import evidence
    score, v, mask, normalize, _, _ = parts
    if (len(v.labels) <= len(score.labels) or score.index == v.index
            or not all(0 <= p.index < len(op.inputs) for p in (score, v))
            or op.inputs[score.index] is op.inputs[v.index]):
        return None
    scores, values = op.inputs[score.index], op.inputs[v.index]
    from .selection import matching_positions
    if not matching_positions(scores, values, op.counts, ctx):
        return None
    law = read(score)
    score_range = _score_range(scores, ctx) if normalize else None
    fixed = False
    if (supplied and score_range is not None and math.isfinite(law.rms)
            and scores.dims == values.dims[:1] == (mask.along.dim,)):
        _, cap = score_range
        k, n = mask.resolve(ctx), ctx.size(mask.along.dim)
        if type(k) is int and type(n) is int and k >= 0 and n >= 0:
            fixed = evidence.proves("saturated", evidence.number(law.rms), evidence.number(cap), k, n)
            if fixed:
                score_range = POSITIVE, cap
    if _separate_members(scores, values, mask.along.dim, ctx, fixed=fixed):
        return law, score_range


def _selected(parts, op, read, ctx, supplied):
    score, v, mask, normalize, floor, scale = parts
    ports = _selection_ports(parts, op, read, ctx, supplied)
    if ports is None:
        raise FirstStepRefused("selected moments need distinct score and member-value ports with matching positions")
    law, score_range = ports
    eps = floor.resolve(ctx) if normalize else None
    if normalize and isinstance(eps, (float, int, Fraction)):
        import torch
        eps = torch.tensor(float(eps), dtype=ctx.dtype).item()
    w = Selected(mask, law, mask.arg is score or mask.every, eps, score_range)
    return w.contract(read(v), scale.resolve(op, ctx), ctx)


def _positions(op, i, ctx):
    """The extent of the port's position label, not a visible-pair growth exponent."""
    from ..exponents import is_mono
    from ..graph import count_value
    from ..index_maps import FREE, local_axis
    source = op.inputs[i]
    cache = getattr(ctx, "shape_cache", {})
    axis = (ctx.position_axis(source) if ctx.position_axis is not None else
            local_axis(source, op.counts, cache.setdefault(local_axis, {}), physical=True))
    if axis is None or axis is FREE:
        raise FirstStepRefused(f"{source.name}: no finite position extent for the row moments")

    def leaf(e):
        # Only the graph's sequence scale names a length in an index-map expression.
        if is_mono(e):
            if op.counts is None or e != op.counts.seq:
                raise FirstStepRefused(f"{source.name}: position growth {e} has no finite extent")
            e = None
        return ctx.position_count(e)
    return count_value(axis, leaf, _memo=cache.setdefault(_positions, {}))


def _input_keys(source, counts, ctx):
    """Bind the physical key label on a producerless pair tensor, just as on its query port."""
    from ..exponents import is_mono
    layout = source.physical_layout
    if layout is None:
        return None
    labels = t.bind_axes(layout, source.dims, t.features(source.dims), pairwise=True)
    for i, (lab, extent) in enumerate(zip(labels, layout)):
        # A raw row may store the normalized axis itself as a feature. The kernel still reduces axis 2.
        if i == 2 and lab.sort == t.FEATURE and lab.dim is not None:
            return ctx.size(lab.dim)
        if lab.sort == t.KEY:
            if (source.name, i) in ctx.position_extents:
                return ctx.position_count(("input", source.name, i))
            if is_mono(extent):
                return ctx.position_count(None) if counts is not None and extent == counts.seq else None
            return ctx.position_count(extent) if extent is not None else None
    return None


def score_key_counts(op, ctx):
    """The physical key axis behind a normalized row. Carry each pair domain once per prediction."""
    from ..primitives import of
    from ..primitives.base import finite_keys
    from .memo import term_for

    scores, = op.inputs
    known = getattr(ctx, "shape_cache", {}).setdefault(score_key_counts, {})
    pending = [(scores, False)]
    while pending:
        x, done = pending.pop()
        if x in known:
            continue
        producer = x.producer
        if producer is None:
            known[x] = _input_keys(x, op.counts, ctx)
            continue
        rule = of(producer)
        definition = term_for(rule, producer)
        if rule.contracts_pairs(producer):
            key, = (a for a in t.walk(definition.out) if isinstance(a, t.Input)
                    and any(l.sort == t.KEY for l in a.labels))
            count = _positions(producer, key.index, ctx)
            if count != finite_keys(producer, ctx):
                raise FirstStepRefused(f"{x.name}: the contraction's physical key extent disagrees with its count")
            known[x] = count
            continue
        sources = tuple(producer.inputs[i] for i in rule.pair_inputs(producer))
        if not done:
            pending.append((x, True))
            pending.extend((source, False) for source in sources)
            continue
        sizes = [known[source] for source in sources]
        out = definition.out if definition is not None else None
        joined = isinstance(out, t.Move) and isinstance(out.ix, t.Cat)
        unsupported = out is None or any(isinstance(y, t.Move) and not (y is out and joined)
                                         for y in t.walk(out))
        if unsupported or not sizes or None in sizes:
            known[x] = None
        elif joined and out.ix.out.sort == t.KEY:
            known[x] = sum(sizes)
        elif all(n == sizes[0] for n in sizes):
            known[x] = sizes[0]
        else:
            known[x] = None
    if known[scores] is None or known[scores] != finite_keys(op, ctx):
        raise FirstStepRefused(f"{scores.name}: no common physical key extent for the normalized row")
    return key_position_count(op), known[scores]


def _keys(op, values, mask, ctx):
    """The normalized row and its consumer bind the same axis as the values."""
    counts = key_domain(op, ctx, mask.key_counts)
    # Stop is the identity on the primal, including all of its coordinate bindings.
    while isinstance(values, t.Stop):
        values = values.arg
    if not isinstance(values, t.Input) or counts != {_positions(op, values.index, ctx)}:
        raise FirstStepRefused(f"{op.output.name}: need one common key extent for rows, consumer and values")
    return counts.pop()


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
    a, b = y.args
    summed = set(contractions.summed(y))
    if isinstance(b, t.Param) and summed <= set(b.labels):
        return _projection(y).apply(op, read(a), ctx)
    if (ports := contractions.row_ports(y)) and isinstance(ports.left, t.Input):
        score, mask = row_note(op, ports.left.index, ctx)
        queries = _positions(op, ports.left.index, ctx)
        return _average(queries, _keys(op, ports.right, mask, ctx), score, mask, _even(read(ports.right), op))
    if not _leaves(a) & _leaves(b) and not {"param"} & (_leaves(a) | _leaves(b)):
        return _clt(y.labels, (a, b), summed, op, read, ctx)
    raise FirstStepRefused(f"{op.output.name}: no moment law for this contraction")


def _clt(labels, operands, summed, op, read, ctx) -> Law:
    """A sum over feature coordinates of products of independent mean-zero operands: count times power, and per sort
    the product of the varying operands' mean cosines (`GRAM_AT_MEAN`)."""
    if any(lab.sort != t.FEATURE or lab.dim is None for lab in summed) or any(
            isinstance(m, t.Move) and isinstance(m.ix, t.Bc) and m.ix.axis in summed
            for x in operands for m in t.walk(x)):
        raise FirstStepRefused(f"{op.output.name}: no moment law for this contraction")
    laws = [_even(read(x), op) for x in operands]
    sorts = {lab.sort for lab in labels} & {t.POSITION, t.KEY} | {t.POSITION}
    gram = {}
    for sort in sorts:
        varying = [law for x, law in zip(operands, laws) if any(lab.sort == sort for lab in x.labels)]
        if any(sort not in law.gram for law in varying):
            raise FirstStepRefused(f"{op.output.name}: no moment law for operands of different Gram sorts")
        gram[sort] = Gram(math.prod(law.gram[sort].rho for law in varying))
    rms = math.prod(law.rms for law in laws) * math.sqrt(ctx.numel(tuple(lab.dim for lab in summed)))
    return Law(rms, gram)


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
        case t.Co(fn="div", args=(a, b)) if _closed(b):
            inverse = t.Co(b.labels, fn="div", args=(t.Const((), 1.0), b))
            return {m + (inverse,): c for m, c in _expand(a, op, ctx).items()}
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
    _even(x, op)
    if sum(lab.sort == sort for lab in move.labels) > 1:
        raise FirstStepRefused(f"{op.output.name}: no moment law for copies along one of several {sort} axes")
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
    used = {k for m in poly for k in m}
    tables = {k: table for k in used - entries.keys() if (table := _table(atoms[k], op, ctx)) is not None}
    if len(poly) == 1 and len(m := next(iter(poly))) == 1 and m[0] not in entries and m[0] not in tables:
        law = read(atoms[m[0]])
        return law if Fraction(poly[m]) == 1 else law.scaled(poly[m])     # exactly one: the input's law and notes
    laws = {k: read(atoms[k]) for m in poly for k in m if k not in entries and k not in tables}
    if tables or any(law.coords for law in laws.values()) or any(
            c * math.prod(entries[k][0] for k in m) for m, c in poly.items() if not set(m) & laws.keys()):
        return _uneven(poly, atoms, entries, tables, laws, op)
    sorts = set.intersection(*(set(law.gram) for law in laws.values())) if laws else {t.POSITION}
    if t.POSITION not in sorts:
        raise FirstStepRefused(f"{op.output.name}: no moment law for operands of different Gram sorts")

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


def _closed(y) -> bool:
    """A fixed table: a term over constants alone, varying over some label (a buffer's selection may need the
    runtime shapes, which a prediction does not have)."""
    return bool(y.labels) and all(isinstance(x, t.Const) for x in t.walk(y) if not x.operands)


def _table(atom, op, ctx):
    """A fixed table's values as (keys, labels, array) over the labels it varies on; None for any other atom."""
    import numpy as np
    from .run import _Interpreter
    if not _closed(atom):
        return None
    try:
        value = _Interpreter(op, [], None, ctx).value(atom)
    except (ValueError, RuntimeError) as error:
        raise FirstStepRefused(f"{op.output.name}: no moment law for a table its labels do not lay out") from error
    a = value.tensor.detach().cpu().double().numpy()
    if any(n != 1 for _, n in value.axes) or not np.isfinite(a).all():
        raise FirstStepRefused(f"{op.output.name}: no moment law for a table of packed axes or non-finite entries")
    keys, labels = [], []
    for lab, size in zip((lab for lab, _ in value.axes), a.shape):
        if size == 1:
            continue
        key = t.POSITION if lab.sort == t.POSITION else lab.dim if lab.sort == t.FEATURE else None
        if key is None or key in keys:
            raise FirstStepRefused(f"{op.output.name}: no moment law for a table varying over {lab.name}")
        keys.append(key)
        labels.append(lab)
    return tuple(keys), tuple(labels), a.squeeze(tuple(i for i, size in enumerate(a.shape) if size == 1))


def _uneven(poly, atoms, entries, tables, laws, op) -> Law:
    """`_polynomial` with per-coordinate moments: tables at their values, a read atom at its `Coords` (an even one at
    mean zero), independent atoms' moments multiplied per coordinate. Only the position Gram."""
    import numpy as np
    named = {}          # each key's label: two labels on one key (an H and a W position table) are refused
    for k, (keys, labels, _) in tables.items():
        for key, lab in zip(keys, labels):
            named.setdefault(key, lab)
    for k, law in laws.items():
        if set(law.gram) - {t.POSITION} or (law.coords and law.coords.scale is None):
            raise FirstStepRefused(f"{op.output.name}: no moment law for uneven entries beside a key or entry axis, "
                                   "or for an operand whose centred part is not one profiled field")
        for key in law.coords.keys if law.coords else ():
            labs = [lab for lab in atoms[k].labels if (t.POSITION if lab.sort == t.POSITION else lab.dim) == key]
            if len(labs) != 1:
                raise FirstStepRefused(f"{op.output.name}: no moment law for uneven entries over several axes")
            named.setdefault(key, labs[0])
    for k, a in atoms.items():
        for lab in a.labels:
            key = t.POSITION if lab.sort == t.POSITION else lab.dim
            if key in named and lab != named[key]:
                raise FirstStepRefused(f"{op.output.name}: no moment law for tables over two axes of one kind")
    frame = list(named)

    def embed(keys, a):
        a = np.asarray(a, dtype=float)
        if not keys:
            return a.reshape((1,) * len(frame))
        order = sorted(range(len(keys)), key=lambda i: frame.index(keys[i]))
        shape = [1] * len(frame)
        b = a.transpose(order)
        for i, j in enumerate(sorted(frame.index(key) for key in keys)):
            shape[j] = b.shape[i]
        return b.reshape(shape)

    stats = {}      # per atom: mean, second, centred scale (None: a fixed entry's own), cosine
    for k, (keys, _, a) in tables.items():
        a = embed(keys, a)
        stats[k] = (a, a * a, a * 0.0, 0.0)
    for k, law in laws.items():
        c = law.coords
        stats[k] = ((embed(c.keys, c.mean), embed(c.keys, c.second), embed(c.keys, c.scale), c.kappa) if c else
                    (np.zeros(()), np.full((), law.rms ** 2), np.full((), law.rms), law.gram[t.POSITION].rho))
    try:
        full = np.broadcast_shapes(*(v.shape for st in stats.values() for v in st[:3]), (1,) * len(frame))
    except ValueError as error:
        raise FirstStepRefused(f"{op.output.name}: no moment law for tables of different extents") from error
    pos = frame.index(t.POSITION) if t.POSITION in frame else None

    def avg(f, g):
        """The mean of f(c) g(c') over coordinate pairs at two positions, the rest shared."""
        f, g = np.broadcast_to(f, full), np.broadcast_to(g, full)
        if pos is None or full[pos] == 1:
            return float((f * g).mean())
        n = full[pos]
        return float(((f.sum(pos) * g.sum(pos) - (f * g).sum(pos)) / (n * (n - 1))).mean())

    def cross(k):
        """Atom k's moment at two positions as separable terms (weight, f(c), g(c'))."""
        if k in entries:
            mean, second = entries[k]
            one = np.ones(())
            varies = any(lab.sort == t.POSITION for lab in atoms[k].labels)
            return [(1.0, mean * one, mean * one)] if varies else [(second, one, one)]
        mu, _, sd, kappa = stats[k]
        return [(1.0, mu, mu), (kappa, sd, sd)]

    def mean_of(m):
        return math.prod((entries[k][0] if k in entries else stats[k][0] for k in m), start=np.ones(()))

    def second_of(k):
        return entries[k][1] if k in entries else stats[k][1]
    mean = sum((c * mean_of(m) for m, c in poly.items()), start=np.zeros(()))
    second, pairs = np.zeros(()), 0.0
    for m, c in poly.items():
        for n, d in poly.items():
            both, left, right = set(m) & set(n), set(m) - set(n), set(n) - set(m)
            second = second + c * d * math.prod((second_of(k) for k in both), start=mean_of(left) * mean_of(right))
            terms = [(c * d, mean_of(left), mean_of(right))]
            for k in both:
                terms = [(w * v, f * a, g * b) for w, f, g in terms for v, a, b in cross(k)]
            pairs += sum(w * avg(f, g) for w, f, g in terms if w)
    mean, second = np.broadcast_to(mean, full), np.broadcast_to(second, full)
    power = float(second.mean())
    gram = {t.POSITION: Gram(pairs / power if power > 0 else 0.0)}
    if not mean.any() and np.allclose(second, power, rtol=1e-12, atol=0.0):
        return Law(math.sqrt(power), gram)
    random = set(laws) | {k for k, (mu, sq) in entries.items() if sq != mu * mu}
    carriers = {k for m in poly for k in set(m) & random}
    scale, kappa = np.zeros(full), 0.0
    if len(carriers) > 1 or carriers - set(laws):
        scale = None                    # not one profiled field: a product or sum of several random factors
    elif carriers:
        k, = carriers
        factor = sum((c * mean_of(set(m) - {k}) for m, c in poly.items() if k in m), start=np.zeros(()))
        scale, kappa = np.broadcast_to(factor * stats[k][2], full), stats[k][3]
    return Law(math.sqrt(power), gram, coords=Coords(tuple(frame), mean, second, scale, kappa))


def _even(law, op) -> Law:
    """A law read at even, mean-zero entries, which this reader assumes."""
    if law.coords is not None:
        raise FirstStepRefused(f"{op.output.name}: no moment law for this read of uneven or nonzero-mean entries")
    return law


def _region(y, op, read) -> Law | None:
    """A scalar region of one input (`scalar_law.region`): its RMS and correlation map by the verified core
    (`scalar_law.Region`), fluctuations not derived (no image); None for any other term."""
    from ..scalar_law import Region, region
    if region(y) is None:
        return None
    x = _even(read(next(n for n in t.walk(y) if isinstance(n, t.Input))), op)
    law = Region(y, x.rms)
    h = law.corr()
    return Law(law.rms, {k: Gram(float(h(g.rho))) for k, g in x.gram.items()})


def evaluate(out, op, xs, ctx, *, supplied=False) -> Law:
    from . import selection, scan, structure
    from .rec import moments

    def read(y):
        if isinstance(y, t.Input):
            x = xs[y.index]
            if any(l.sort == t.KEY for l in y.labels) and not any(l.sort == t.POSITION for l in y.labels):
                return replace(_even(x, op), gram={t.KEY: x.gram[t.POSITION]})
            return x
        if isinstance(y, t.Buf) or isinstance(y, t.Const) and not isinstance(y.resolve(ctx), (int, float)):
            raise FirstStepRefused(f"{op.output.name}: fixed table statistics are not derived")
        if isinstance(y, t.Move) and isinstance(y.ix, t.Bc) and len(y.args) == 1:
            return _broadcast(read(y.args[0]), y, op)
        if isinstance(y, (t.Fold, t.Stop)):
            return read(y.step if isinstance(y, t.Fold) else y.arg)
        if isinstance(y, t.Move) and len(y.args) == 1 and (isinstance(y.ix, (t.Radix, t.Aff)) or (
                isinstance(y.ix, t.Gat) and isinstance(y.ix.ids, (slice, int)))):   # distinct entries: their mean cosine
            return opaque(_even(read(y.args[0]), op).moments)
        # SELECTION_LAYOUT states gather correspondence, with or without outer scalar factors.
        if (isinstance(y, (t.Ein, t.Co)) and core.available()
                and (parts := selection.selected_sum(y)) and selection.matches(None, parts)):
            return _selected(parts, op, lambda z: _even(read(z), op), ctx, supplied)
        if isinstance(y, t.Ein):
            return _ein(y, op, read, ctx)
        if isinstance(y, t.Co):
            if r := radial(y):
                return _normalised(r, op, _even(read(r.source), op), ctx)
            if (r := radial(y, t.Term)) and None not in r.dims:      # a computed source: no row law
                return _normalised(r, op, _even(read(r.source), op), ctx, ctx.numel(r.dims) // r.square.groups)
            if structure.activation(y):
                x = _even(read(y.args[0]), op)
                rms = constants.act_rms(y.fn, x.rms)
                gram = {k: Gram(constants.act_corr(y.fn, x.rms, g.rho)) for k, g in x.gram.items()}
                return Law(rms, gram, image=Image(y.fn, x))
            if y.fn in STEPS and len(y.args) == 1:
                return _step(y.fn, _even(read(y.args[0]), op), op)
        try:
            law = _polynomial(y, op, read, ctx)
        except FirstStepRefused:        # e.g. dependent operands of one input: its region's law, if it is one
            from ..scalar_law import region
            if region(y) is None:
                raise
            law = None
        if law is not None or (law := _region(y, op, read)) is not None:
            return law
        if isinstance(y, t.Red) and y.how in ("sum", "mean") and y.groups == 1:
            law = _clt(y.labels, (y.arg,), y.over, op, read, ctx)
            return law.scaled(1 / ctx.numel(tuple(lab.dim for lab in y.over))) if y.how == "mean" else law
        if isinstance(y, t.Rec) and (transition := scan.rank_one(y)):
            return opaque(moments(y, transition, op, [_even(x, op).moments for x in xs], ctx))
        raise FirstStepRefused(f"{op.output.name}: no moment law for {type(y).__name__}")
    return read(out)


def _step(fn: str, x: Law, op) -> Law:
    """A step leaf of a Gaussian input: its moments by quadrature over the input law, split at its breakpoints."""
    import torch
    from ..activations import resolve
    leaf = STEPS[fn]

    def f(v):
        return resolve(leaf.torch)(torch.as_tensor(v, dtype=torch.float64)).numpy()

    points = leaf.breakpoints(constants.TAIL * x.rms)
    moments = {k: constants.scalar_moments(op.output.name, f, x.rms, g.rho, points) for k, g in x.gram.items()}
    return Law(next(iter(moments.values()))[0], {k: Gram(rho) for k, (_, rho) in moments.items()})


def predict(out, op, xs, ctx):
    state = getattr(ctx, "moments", None)
    inputs = [state[x] for x in op.inputs] if state is not None else list(map(opaque, xs))
    # Only externally specified port RMSs are declarations, not estimated graph moments.
    law = evaluate(out, op, inputs, ctx, supplied=state is None and getattr(ctx, "declared_moments", False))
    for x, law_x in zip(op.inputs, inputs):
        if law is law_x and x in ctx.notes:            # the identity carries its input's row law
            ctx.notes[op.output] = ctx.notes[x]
    if state is not None:
        state[op.output] = law
    return law.moments
