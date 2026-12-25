"""Reverse-mode differentiation of width series, and the layout of the limit's arrays.

Every value is a `Node` holding a `Series` and the axes of its arrays: "B" (batch), "P" (positions;
also the query positions of attention scores), "K" (key positions), or a graph `Dim`. A width-growing
dim (exponent 1 in width) has a *virtual* size (its particles); fixed dims keep their size.

Smooth-map VJPs are expanded over retained input orders; normalisers additionally have a closed-form radial-moment path.
Exponent bookkeeping:
* a sum over a width-growing dim of true size base * r is ``base * mean`` over its particles, one
  more power of r (moments, see `bilinear(..., moment=...)`);
* the derivative of such a sum with respect to one coordinate has no such factor;
* a broadcast over a width-growing dim in the forward pass is such a sum in the backward pass.

Fresh Gaussian readout contractions are conditionally Gaussian with the scaled empirical feature Gram as covariance.
Under the fresh-readout theorem's assumptions, the Monte Carlo error vanishes as particle count V grows
(the unit-variance linear witness has excess kurtosis 6/V).
"""
from __future__ import annotations

import itertools
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from fractions import Fraction

import torch

from .series import (ROUNDING, UNDETERMINED, Families, Floor, Origin, Saturated, Scalar, Series, Term,
                     bilinear as series_bilinear, derivation_origin, merged, moment_floor, par_mul, product_floor,
                     linear_floor, product_origin, smooth as series_smooth, sum_origin)
from .nulltest import Resolution
from .slices import Slices, SliceView, dense
from .updates import REACH, UNREACHED, crossover
from .claim_bridge import sum_power
from ..errors import LimitRefusal
from ..graph import Dim, Graph
from ..provenance import OWN, Parity, par_generic, source_mask


DERIVED = "@"         # a source restricted to some of its axes (`Layout.collapsed`)
VIEW = "#"            # a source carried onto other dims by a regroup (`Layout.regrouped`)
FOLDS = 1 << 16       # parities `Layout._folded` keeps folded (a fold is a function of the parity)
CONDITION = 1e-6    # |sum_c w_c| / sum_c |w_c| below which 1 / S amplifies rounding: executed slices (`_weighted`)


@dataclass(frozen=True)
class Unknown:
    """Noise not tracked (`Node.noise`): ``where`` names the value that does not carry it."""
    where: str


@dataclass(frozen=True)
class Exact:
    """No sampled LLN coefficient entered this value."""


def exact() -> Exact:
    return Exact()


def noises(nodes) -> Exact | Unknown:
    """Keep the first unproved uncertainty; exact operands introduce none."""
    for x in nodes:
        n = x.noise()
        if isinstance(n, Unknown):
            return n
    return exact()


def check_regroups(graph: Graph, base: dict) -> None:
    """Refuse base sizes under which an op that keeps its input's entries (a regroup) changes their number."""
    from ..primitives import of
    for op in graph.ops:
        if op.inputs and of(op).keeps_entries(op):
            before, after = (math.prod(base[d.name] for d in t.dims) for t in (op.inputs[0], op.output))
            if not math.isclose(before, after):
                raise ValueError(f"{op.output.name}: base sizes {({d.name: base[d.name] for d in op.inputs[0].dims})} "
                                 f"hold {before} entries, but {({d.name: base[d.name] for d in op.output.dims})} "
                                 f"hold {after}")


def regroup(op, base: dict) -> tuple[tuple[frozenset[str], frozenset[str]], ...]:
    """The growing dims of each factor segment (`_segments`) of a regroup (an op keeping its input's entries, on other
    dims), as (input's, output's): an entry varying along one of a segment's input dims varies along its output dims.
    () for any other op, and for one whose output has its input's dims (a scale, a permutation)."""
    from ..primitives import of
    before, after = op.inputs[0].dims, op.output.dims
    if not of(op).keeps_entries(op) or sorted(d.name for d in before) == sorted(d.name for d in after):
        return ()
    return tuple(tuple(frozenset(d.name for d in run if Layout.grows(d)) for run in pair)
                 for pair in _segments(before, after, base))


def _segments(before, after, base: dict) -> list[tuple[list[Dim], list[Dim]]]:
    """The factor segments of a row-major regroup of ``before`` into ``after``: paired minimal runs of each whose sizes
    agree in base product and in growth (the rest of a side, if they never do, is one segment)."""
    def size(dims):
        return math.prod(base[d.name] for d in dims), sum(Layout.grows(d) for d in dims)
    segments, i, j = [], 0, 0
    while i < len(before) or j < len(after):
        k, m = i, j
        while True:
            (pb, gb), (pa, ga) = size(before[i:k]), size(after[j:m])
            if k > i and m > j and gb == ga and math.isclose(pb, pa) or (k == len(before) and m == len(after)):
                break
            if m == len(after) or k < len(before) and (gb, pb) < (ga, pa):     # the smaller side at large width
                k += 1
            else:
                m += 1
        segments.append((before[i:k], after[j:m]))
        i, j = k, m
    return segments


class Layout:
    """Base and virtual sizes of a graph's dims. ``virtual``: particles per unit of base size of a
    width-growing dim (a virtual width ratio). A growing dim's base size is any positive real (its size is base * r, so
    two growing dims may have an irrational ratio); a fixed dim's is its integer size."""

    def __init__(self, graph: Graph, base: dict, virtual: int):
        self.graph, self.base, self.virtual = graph, dict(base), virtual
        self.sources: dict[str, frozenset[str]] = {}    # parity source -> the growing dims its random entries vary along
        self.derived: dict[str, tuple[str, frozenset[str]]] = {}    # derived key (`collapsed`) -> (its source, dims)
        self.views: dict[str, tuple[str, frozenset[str]]] = {}      # view key (`regrouped`) -> (its source, dims)
        self._view_bits = 0     # the bits of the view keys only
        self._viewed = 0        # the view keys' and their sources' bits: the keys `_fold` can change
        self._folds: dict[Parity, Parity] = {}      # `_folded`, by parity (bounded: `FOLDS`)
        self._along_masks: dict[frozenset, tuple[int, int]] = {}    # summed dims -> `_masks`
        for d in graph.dims.values():
            b = self.base[d.name]
            d.validate_extent(b)
            if DERIVED in d.name or VIEW in d.name:
                raise LimitRefusal(f"dim {d.name}: {DERIVED!r} and {VIEW!r} separate a derived source's or a view's "
                                   "dims")
            w = d.size.get("width")
            if w not in (0, 1):
                raise LimitRefusal(f"dim {d.name} grows like width^{w}; only fixed or linear dims are supported")
            if w == 1 and not (b > 0 and round(b * virtual) >= 1):
                raise ValueError(f"growing dim {d.name}: base size {b!r} must be positive with at least one particle")
            if w == 0 and not (isinstance(b, int) and not isinstance(b, bool) and b > 0):
                raise ValueError(f"fixed dim {d.name}: base size {b!r} must be a positive integer")

    def dim_size(self, d) -> int:
        return self.base[d.name]

    @staticmethod
    def grows(d: Dim) -> bool:
        return d.size.get("width") == 1

    def add_source(self, key: str, dims) -> None:
        """Register a random init (a parity source, `provenance.source`) with the dims of its entries."""
        if DERIVED in key or VIEW in key:
            raise ValueError(f"source {key}: {DERIVED!r} and {VIEW!r} mark a derived source and a view")
        self.sources[key] = frozenset(d.name for d in dims if isinstance(d, Dim) and self.grows(d))
        self._along_masks = {}

    def dims(self, key: str) -> frozenset[str] | None:
        """The growing dims a parity key's source varies along (a derived one's or a view's: its own); None if
        unregistered."""
        name = key.removesuffix(OWN)
        keyed = self.derived.get(name) or self.views.get(name)
        return self.sources.get(name) if keyed is None else keyed[1]

    def root(self, key: str) -> str:
        """The registered source a parity key reads (itself, or the one a derived key or a view reads)."""
        name = key.removesuffix(OWN)
        keyed = self.derived.get(name) or self.views.get(name)
        return name if keyed is None else keyed[0]

    def along(self, parity: dict, dims, kept) -> Parity:
        """The part of ``parity`` that can zero a sum over the particles of ``dims`` whose summands also vary along the
        growing axes ``kept``: the sources varying along a summed dim and those summed out before (`_masks`); unregistered
        keys are kept. A source varying only along ``kept``, or of fixed size, is one draw shared by every particle: its
        flip zeroes only the mean over draws, not the sum."""
        names = self._names(dims)
        folded = self._folded(parity)      # first: folding can register a view `_masks` must see
        drop, derived, summed_out = self._masks(names, self._names(kept))
        out = folded.without(drop)
        if (out.odd | out.mixed) & derived:
            self._reject_shared_draws(out.without(summed_out), names)
        return out

    def _names(self, dims) -> frozenset[str]:
        return frozenset(d.name for d in dims if isinstance(d, Dim) and self.grows(d))

    def _masks(self, names: frozenset[str], kept: frozenset[str]) -> tuple[int, int, int]:
        """(the bits `along` drops for a sum over ``names`` with summands varying along ``kept``, the bits of every derived
        key, the bits of the sources summed out before). Summed out: varying along growing dims neither summed nor kept,
        so read only through earlier sums over its entries (W u of u), whose law its flip preserves: a part odd under it
        has an exactly zero LLN limit (`sum_of`). Only a sum drops a source's dims (`keeps_unmapped_axes`)."""
        masks = self._along_masks.get((names, kept))
        if masks is None:
            varying = (*self.sources.items(), *((key, dims) for key, (_, dims) in (*self.derived.items(),
                                                                                  *self.views.items())))
            summed_out = source_mask(k for source, varies in varying if varies and not varies & (names | kept)
                                     for k in (source, source + OWN))
            drop = source_mask(k for source, varies in varying if not varies & names
                               for k in (source, source + OWN)) & ~summed_out
            derived = source_mask(k for d in self.derived for k in (d, d + OWN))
            masks = self._along_masks[names, kept] = (drop, derived, summed_out)
        return masks

    def keeps_derived_axes(self, parity: dict, axes, name: str) -> None:
        """Raise if a map onto ``axes`` drops or renames the axes of a derived source (``along`` matches dims by name; a
        regroup maps them first, `regrouped`). Base sources are not checked."""
        parity = Parity.of(parity)
        if not (parity.odd | parity.mixed) & self._masks(frozenset(), frozenset())[1]:
            return
        names = {d.name for d in axes if isinstance(d, Dim)}
        lost = sorted(k for k in parity if k.removesuffix(OWN) in self.derived and not self.dims(k) <= names)
        if lost:
            raise LimitRefusal(f"{name}: the map drops or renames the axes of CLT-fluctuation sources {lost}")

    def keeps_unmapped_axes(self, value: Series, lost: frozenset[str], name: str) -> None:
        """Raise if an op loses the growing dims ``lost`` that a source in ``value`` varies along without summing them:
        its keys are not mapped, and `_masks` would read it as summed out, which only a sum does.
        Dims are matched by name, as everywhere in the layout (`along`, `_masks`: a name is one `Dim`, and a map that keeps
        the dim keeps its name). An unregistered key raises."""
        if not lost:
            return
        parities = [p for t in value.terms.values() for _, p, _ in t.parts()] + (
            [] if value.floor is None else [value.floor.parity])      # its unknown part's too
        for parity in parities:
            for k in Parity.of(parity):
                if self.dims(k.removesuffix(OWN)) is None:
                    raise ValueError(f"parity key {k}: not a registered source (`add_source`) or a derived one")
            hit = sorted(k for k in Parity.of(parity) if self.dims(k.removesuffix(OWN)) & lost)
            if hit:
                raise LimitRefusal(f"{name}: the op loses {sorted(lost)} without summing them, and the "
                                   f"sources {hit} vary along them: they are not mapped")

    def collapsed(self, parity: dict, kept) -> Parity:
        """The parity of the CLT fluctuation of a sum with output axes ``kept``: per output coordinate a global variable
        of the draws it sums over. A source stays one only along the output's growing axes it varies along (derived
        ``S@axes``, `dims`: a later sum over them is again a CLT) and is dropped when none remain. A derived source is
        correlated with its base (`_reject_shared_draws`)."""
        out_names = {d.name for d in kept if isinstance(d, Dim) and self.grows(d)}
        out = Parity()
        for key, value in self._folded(parity).items():
            base = key.removesuffix(OWN)
            dims = self.dims(base)
            if dims is None:
                raise ValueError(f"parity key {key}: not a registered source (`add_source`) or a derived one")
            remaining = dims & out_names
            if not remaining:
                continue
            if remaining != dims:
                key = self._derive(self.root(base), remaining) + key[len(base):]
            out = par_mul(out, {key: value})        # two sources can collapse into one derived key
        return out

    def regrouped(self, parity: dict, segments) -> Parity:
        """``parity`` carried through a regroup (`regroup`'s ``segments``): each key varies along the output dims of the
        segments whose input dims it varies along (a source of ``heads`` along the ``d_model`` a reshape merges them
        into): a derived key as another derived one, a source or a view as a view (`_view`); a key along none of the
        regrouped dims is unchanged. Only the values a regroup carries are mapped (`Tape.linear_map`)."""
        moved = frozenset().union(*(before for before, _ in segments))
        out = Parity()
        for key, value in Parity.of(parity).items():
            base = key.removesuffix(OWN)
            dims = self.dims(base)
            if dims is not None and dims & moved:
                mapped = (dims - moved).union(*(after for before, after in segments if before & dims))
                keyed = self._derive if base in self.derived else self._view
                key = keyed(self.root(base), mapped) + key[len(base):]
            out = par_mul(out, {key: value})
        return out

    def _view(self, source: str, dims: frozenset[str]) -> str:
        """The key of ``source`` carried onto ``dims`` (``S#a#b``; ``source`` itself on its own dims)."""
        if dims == self.sources[source]:
            return source
        key = VIEW.join((source, *sorted(dims))) if dims else source + VIEW
        if key not in self.views:
            self.views[key] = source, dims
            self._view_bits |= source_mask((key, key + OWN))
            self._viewed |= source_mask((key, key + OWN, source, source + OWN))
            self._along_masks = {}
        return key

    def _folded(self, parity: dict) -> Parity:
        """``parity`` with each source's views and the source itself (one draw, flipped together) folded into one key:
        their product's parity, along the union of their dims (even: none)."""
        parity = Parity.of(parity)
        if not (parity.odd | parity.mixed) & self._view_bits:
            return parity
        folded = self._folds.get(parity)
        if folded is None:
            if len(self._folds) >= FOLDS:
                self._folds.clear()
            folded = self._folds[parity] = self._fold(parity)
        return folded

    def _fold(self, parity: Parity) -> Parity:
        """`_folded`'s fold; a key of a source without views is its own fold, so only `_viewed` keys are walked."""
        out, groups = parity.without(self._viewed), {}
        for key, value in Parity(parity.odd & self._viewed, parity.mixed & self._viewed).items():
            base = key.removesuffix(OWN)
            groups.setdefault((self.root(base), key[len(base):]), []).append((base, value))
        for (source, suffix), members in groups.items():
            flip = Parity()
            for _, value in members:
                flip = par_mul(flip, {source: value})
            if flip:
                dims = frozenset().union(*(self.dims(base) for base, _ in members))
                out = par_mul(out, {self._view(source, dims) + suffix: flip[source]})
        return out

    def _derive(self, source: str, dims: frozenset[str]) -> str:
        """The key of ``source`` restricted to ``dims`` (``S@a@b``), registered so `along` masks it by bits."""
        key = DERIVED.join((source, *sorted(dims))) if dims else source + DERIVED
        if key not in self.derived:
            self.derived[key] = source, dims
            self._along_masks = {}
        return key

    def _reject_shared_draws(self, parity: dict, names) -> None:
        """A sum over ``names`` of a term depending on one source through two keys that both vary along them (S and a
        CLT fluctuation S@i of a sum over S, or two such): the fluctuation contains the summands it is multiplied by
        (sum_ij S_ij x_j Y_i = sum_i Y_i^2 for Y_i = sum_j S_ij x_j), a correlation neither the parity nor the particle
        sum's exponent represents."""
        roots: dict = {}
        for key in parity:
            roots.setdefault(self.root(key), set()).add(key.removesuffix(OWN))
        shared = sorted(keys for keys in map(sorted, roots.values()) if len(keys) > 1)
        if shared:
            raise LimitRefusal(f"a sum over {sorted(names)} reads one source through {shared[0]}: the "
                               "correlation of a CLT fluctuation with its own summands is not represented")

    def vsize(self, d: Dim, virtual: int | None = None) -> int:
        return round(self.base[d.name] * (self.virtual if virtual is None else virtual)) if self.grows(d) \
            else self.base[d.name]

    def shape(self, axes, batch: int, positions: int) -> tuple:
        sizes = {"B": batch, "P": positions, "K": positions}
        return tuple(sizes[a] if isinstance(a, str) else self.vsize(a) for a in axes)

    def sum_factor(self, dims) -> tuple[float, int]:
        """(coefficient, power of r) turning a sum over the particles of these dims into the true sum."""
        coef, power = 1.0, 0
        for d in dims:
            if isinstance(d, Dim) and self.grows(d):
                coef *= self.base[d.name] / self.vsize(d)
                power += 1
        return coef, power

    def sum_of(self, parity: dict, dims, kept) -> tuple[float, Fraction, bool]:
        """(coefficient, power of r, CLT) turning a sum over the particles of ``dims`` of a part of this parity (summands
        also varying along the growing axes ``kept``) into the true sum: a CLT (sqrt(base / V), r^1/2) along the dims an
        odd source (`along`) varies along, a law of large numbers (base / V, r^1) along the others. A part odd only under
        sources summed out before (`_masks`) has coefficient 0 and its CLT's power: that CLT is not the particle sum (for
        x = W u, y = W v with one W, d^-1/2 x . y has variance 2, its particle sum 1). An odd source of unknown dims splits
        only a sum over one growing dim."""
        growing = [d for d in dims if isinstance(d, Dim) and self.grows(d)]
        names = self._names(growing)
        varying: set = set()
        summed_out = False
        for key in Parity.of(self.along(parity, growing, kept)).odd_keys():
            source_dims = self.dims(key)
            if source_dims is None and len(growing) > 1:
                raise LimitRefusal(f"odd source {key} of unknown dims in a sum over "
                                   f"{sorted(d.name for d in growing)}: its CLT and LLN dims are not determined")
            if source_dims is None or source_dims & names:
                varying |= names if source_dims is None else source_dims
            else:
                summed_out = True
        coef, power = 1.0, Fraction(0)
        for d in growing:
            ratio = self.base[d.name] / self.vsize(d)
            clt = d.name in varying
            coef *= math.sqrt(ratio) if clt else ratio
            power += sum_power(1, zero_mean=clt)
        if growing and summed_out and not varying:      # the power of the unrepresented CLT
            coef, power = 0.0, sum_power(len(growing), zero_mean=True)
        return coef, power, bool(varying)

    def particles(self, dims) -> int:
        """The number of particles a sum over these dims has: the terms of one entry of its gradient."""
        return math.prod(self.vsize(d) for d in dims if isinstance(d, Dim))

    def space(self, dims, virtual: int | None = None) -> tuple[int, float, int]:
        """(virtual size, base size, number of growing dims) of the flattened dims, at ``virtual`` (default: the run's)."""
        c = math.prod(self.vsize(d, virtual) for d in dims)
        b = math.prod(self.base[d.name] for d in dims)
        return c, b, sum(1 for d in dims if self.grows(d))


class Node:
    """A tape value with its series, physical layout, mask, accumulated cotangent, noise (`noise`), and the refusals
    its value and its cotangent read (`Tape.refuse`)."""
    __slots__ = ("value", "axes", "shape", "grad", "cov", "rad", "over", "split", "name", "mask", "_noise_of", "_noise",
                 "refused", "grad_refused", "undetermined")

    def __init__(self, value: Series, axes: tuple, shape: tuple, name: str = "", mask: torch.Tensor | None = None):
        axes, shape = tuple(axes), tuple(shape)
        if len(axes) != len(shape):
            label = f"{name}: " if name else ""
            raise ValueError(f"{label}TP physical rank {len(shape)} does not match axes {axes}")
        self.value, self.axes, self.shape, self.name, self.mask = value, axes, shape, name, mask
        self.refused: frozenset[str] = frozenset()

        def unset():
            raise RuntimeError(f"{name}: no noise state (its producer never called `Node.set_noise`)")
        self.set_noise(unset)
        self.clear()

    @property
    def pairwise(self) -> bool:
        """Whether it is a (query, key) tensor: the tape's "K" axis, never a graph dim."""
        return "K" in self.axes

    @classmethod
    def leaf(cls, value: Series, axes: tuple, shape: tuple, name: str = "") -> "Node":
        """A value that samples no mean (an input, a constant, a parameter at init, a drawn mask): exact noise."""
        node = cls(value, axes, shape, name)
        node.set_noise(exact)
        return node

    def set_noise(self, fn) -> None:
        """``fn()`` gives `noise` (a leaf's: `exact`); every producer sets it."""
        self._noise_of, self._noise = fn, None

    def noise(self) -> Exact | Unknown:
        """Exact or an unproved sampled coefficient, cached once per node; its producer's closure (which holds the
        operand nodes) is then dropped."""
        if self._noise is None:
            result = self._noise_of()
            if not isinstance(result, (Exact, Unknown)):
                raise TypeError("noise_state_unsupported: expected Exact or Unknown")
            self._noise, self._noise_of = result, None
        return self._noise

    def clear(self) -> None:
        self.clear_arrays()
        self.grad_refused: frozenset[str] = frozenset()
        self.undetermined: str | None = None      # its own undetermined cotangent's refusal (`Tape.backward`)

    def release(self) -> None:
        """Drop the cotangent's arrays once pulled; its refusals stay, and a nonzero one stays marked as an empty series
        (a reader of its refusals, `GrownMatrix.step`, keeps reading them)."""
        pulled = self.cotangent() is not None
        self.clear_arrays()
        self.grad = Series() if pulled else None

    def clear_arrays(self) -> None:
        self.grad: Series | None = None
        self.cov: Series | None = None
        self.rad: list = []
        self.over: tuple | None = None
        self.split: tuple | None = None

    def cotangent(self) -> Series | None:
        """The loss gradient (``grad`` + ``cov``)."""
        if self.cov is None:
            return self.grad
        return self.cov if self.grad is None else self.grad + self.cov

    def accept(self, pull: "Pull") -> None:
        """Add what a consumer passed back: its contributions (each flushed against its reference, then the window), and a
        covered part with its radial moment, kept as such if it is over the same axes as the one already held."""
        total = Series()
        for series, reference in pull.terms:
            total = total + (series if reference is None else series.flush(reference))
        if total.prune().top is not None:
            self.grad = total if self.grad is None else self.grad + total
        if pull.cov is None or pull.cov.prune().top is None:
            return
        if self.over is not None and (self.over, self.split) != (pull.over, pull.split):
            self.grad = pull.cov if self.grad is None else self.grad + pull.cov
            return
        self.cov = pull.cov if self.cov is None else self.cov + pull.cov
        self.rad = self.rad + pull.rad
        self.over = pull.over
        self.split = pull.split

    def zeros(self, dtype) -> torch.Tensor:
        return torch.zeros(self.shape, dtype=dtype)

    def __repr__(self) -> str:
        return f"Node({self.name}: {self.value})"


@dataclass
class Pull:
    """What a backward step passes to one input: ``terms`` (series, flush reference: the scale of the cotangent it was
    computed from, `Series.flush`; None for an exact closed form, never flushed) and a covered part (`Node`)."""
    terms: list
    cov: Series | None = None
    rad: list = field(default_factory=list)
    over: tuple | None = None
    split: tuple | None = None


@dataclass
class _Entry:
    out: Node
    inputs: list
    vjp: object
    exact: bool = False         # vjp reads the output node (its covered part) and returns `Pull`s
    reads: bool | str = True    # vjp reads the inputs' values (a linear map's does not; "others": a bilinear's, only the
                                # other operand's for each input)
    closes: frozenset = frozenset()     # the refusals of the data its vjp closes over (a selection's mask)
    pure: bool = False          # vjp only pulls: no null test (`nulltest.Resolution`), no other effect


def _signs(c: torch.Tensor) -> torch.Tensor:
    """Fixed random signs of ``c``'s shape: a linear map of a cotangent with its entries' signs flipped is, in size, at
    most the sum of the |terms| the map of the cotangent sums (`_sizes`), and cancels nothing the map's structure does."""
    return (2 * torch.randint(2, c.shape, generator=torch.Generator().manual_seed(0)) - 1).to(c.dtype)


def _sizes(twin: Series, orders: list) -> dict:
    """Per order of a VJP, a lower bound of the sum of the |terms| it sums (`Series.flush`): ``twin`` is the same
    expansion of the sign-flipped cotangents (`_signs`), stacked along its first axis, each at its entry of ``orders``."""
    sizes: dict = {}
    for k, e in enumerate(orders):
        for d, t in twin.terms.items():
            sizes[e + d] = sizes.get(e + d, 0) + t.coef[k].abs()
    return sizes


def _scale(g: Series) -> float:
    """The scale of a series' leading order (lower ones may be huge): the reference of `Series.flush`; 0 for one with no
    term (an undetermined cotangent: nothing to flush)."""
    return 0.0 if g.lead is None else float(g.terms[g.lead].coef.abs().max())


def _linear_vjp(fn, at: torch.Tensor):
    """``torch.func.vjp(fn, at)[1]`` by plain autograd, the same backward kernels (measured: 40 us per call against
    176 us, a 64 x 32 matmul VJP)."""
    u = at.detach().requires_grad_()
    with torch.enable_grad():
        out = fn(u)
    if not out.requires_grad:           # fn ignores its input (a constant): zero gradient, as torch.func returns
        return lambda g: (torch.zeros_like(u),)
    return lambda g: torch.autograd.grad(out, u, g, retain_graph=True, allow_unused=True, materialize_grads=True)


def _selects(fn, zeros: torch.Tensor, axes: list) -> bool:
    """Whether every output of the linear ``fn`` has a nonzero coefficient on at most one coordinate of each of
    ``axes``: its matrix's rows, read exactly by the VJP of each one-hot output (``fn`` is linear, as `Tape.linear_map`
    requires; a nonlinear one, as max, is outside the contract). Cost: one VJP per output entry."""
    back, shape = _linear_vjp(fn, zeros), fn(zeros).shape
    out = torch.zeros(shape, dtype=zeros.dtype)
    for j in range(out.numel()):
        out.view(-1)[j] = 1
        reads = back(out)[0] != 0
        out.view(-1)[j] = 0
        if any(int(reads.movedim(axis, 0).reshape(zeros.shape[axis], -1).any(1).sum()) > 1 for axis in axes):
            return False
    return True


def _broadcast_dims(out_axes, in_axes) -> list:
    """Dims of the output that an input was broadcast along (summed in its gradient)."""
    present = {a for a in in_axes if isinstance(a, Dim)}
    return [a for a in out_axes if isinstance(a, Dim) and a not in present]


class Tape:
    def __init__(self, layout: Layout, dtype=torch.float64, fluctuations: bool = True,
                 resolution: Resolution | None = None):
        self.layout, self.dtype, self.fluctuations = layout, dtype, fluctuations
        self.entries: list[_Entry] = []
        self.reached: dict = {}             # the running backward pass's unsettled nodes (`_propagate`'s ``touched``)
        self.recording = True
        self.resolution = resolution or Resolution()    # the null tests of the run's law-of-large-numbers sums (`_split_null`)
        self.dropped: set[str] = set()      # this pass's sums whose nonzero CLT part was dropped (no ``fluctuations``)
        self.cancelled: set[str] = set()    # where a sum was read as exactly zero (`_cancelled`), over the tape's life
        self.refusals: list[str] = []       # what the limit could not determine, once each (`Trace.refusals`)
        self.pending: set[str] = set()      # refusals raised since the last `record` (or backward step)
        self.unread: frozenset = frozenset()    # the running backward pass's unread node ids (`backward`)

    def refuse(self, message: str) -> None:
        """Record something the limit could not determine: the value being computed (`record`) or the gradient being
        pulled (`backward`) reads it, and so does everything computed from them (`Node.refused`)."""
        self.pending |= self.refusal(message)

    def refusal(self, message: str) -> frozenset[str]:
        """Record ``message`` in `refusals` once; returned for the reader that holds it (a cotangent, an update)."""
        if message not in self.refusals:
            self.refusals.append(message)
        return frozenset({message})

    def refuse_gradient(self, node: Node, message: str) -> None:
        """Record that the gradient pulled back through ``node`` (to what produced it) cannot be determined: every
        cotangent it reaches reads ``message``; its value does not."""
        node.grad_refused |= self.refusal(message)

    def record(self, out: Node, inputs: list, vjp, exact: bool = False, reads: bool | str = True,
               closes: frozenset = frozenset(), pure: bool = False) -> Node:
        """Record ``out``, which reads its inputs' refusals and those raised since the last record (its op's own), and is
        refused if undetermined (`Series.undetermined`)."""
        if out.value.undetermined:
            named = out.name or "an op on " + (", ".join(x.name for x in inputs if x.name) or "unnamed values")
            self.refuse(f"{named}: {UNDETERMINED}")
        out.refused = out.refused.union(self.pending, *(x.refused for x in inputs))
        self.pending.clear()
        if self.recording:
            self.entries.append(_Entry(out, inputs, vjp, exact, reads, closes, pure))
        return out

    def clear(self) -> None:
        self.entries = []
        self.dropped = set()
        self.pending.clear()

    def backward(self, seeds: list[tuple[Node, Series]], unread: frozenset = frozenset()) -> None:
        """Seed each node with its cotangent (it reads the refusals the caller put in its ``grad_refused``) and pull
        back: an input's cotangent reads its consumer's, the data the VJP closes over, the refusals raised while pulling
        and the inputs' values the VJP reads (`_Entry.reads`); an exactly zero cotangent reading a refusal passes it on.
        An undetermined cotangent (`Series.undetermined`) is pulled back as its floor: it refuses the node's own gradient,
        once whole (an unnamed node is named by its consumer), not its inputs'. Each entry is dropped once pulled (with
        its operands' arrays). ``unread``: ids of nodes whose cotangent nothing reads; a pure entry whose inputs
        are all among them is not pulled (its refusals still pass on; an undetermined cotangent it would pull into them
        is not refused): every null test runs as unpruned, in the same epochs."""
        self.unread = unread
        for node, g in seeds:
            node.accept(Pull([(g, None)]))
        touched = {id(node): (node, node.name) for node, _ in seeds}
        try:
            self._propagate(touched)
        finally:
            self.unread = frozenset()
        for node, name in touched.values():        # nodes no entry produced (leaves): their cotangents are whole now
            self._settle(node, name)

    def _propagate(self, touched: dict, release: bool = False) -> None:
        """Pull back every entry, newest first; ``touched`` (id -> (node, name)) collects the nodes reached and keeps
        those not yet settled (`_settle`); ``release`` (a checkpoint's replay): each output's gradient arrays are dropped
        as pulled (`Node.release`)."""
        outer, self.reached = self.reached, touched
        try:
            while self.entries:
                entry = self.entries.pop()
                g = entry.out.cotangent()
                self.pending.clear()
                pulled = g is not None and g.top is not None and (not entry.pure or any(
                    x is not None and id(x) not in self.unread for x in entry.inputs))
                pulls = self._pull(entry, g) if pulled else [None] * len(entry.inputs)
                if pulled or entry.out.grad_refused:
                    self._pass_on(entry, pulls, touched)
                # every consumer is pulled, so its cotangent is whole: settled after its inputs read its refusals
                if (reached := touched.pop(id(entry.out), None)) is not None:
                    self._settle(*reached)
                if release:
                    entry.out.release()
        finally:
            self.reached = outer

    def _pass_on(self, entry: _Entry, pulls: list, touched: dict) -> None:
        """Accumulate ``entry``'s pulls into its inputs, which read its output's refusals and those raised pulling."""
        read = entry.out.grad_refused.union(entry.closes, self.pending)
        self.pending.clear()
        for i, (node, pull) in enumerate(zip(entry.inputs, pulls)):
            if node is None:
                continue
            if pull is not None:
                node.accept(pull)
                touched.setdefault(id(node), (node, node.name or f"an input of {entry.out.name or 'an unnamed op'}"))
            values = [x.refused for j, x in enumerate(entry.inputs)
                      if entry.reads is True or entry.reads == "others" and j != i]
            node.grad_refused = node.grad_refused.union(read, *values)

    def _settle(self, node: Node, name: str) -> None:
        """Refuse ``node``'s own gradient if its whole cotangent is undetermined."""
        g = node.cotangent()
        if g is not None and g.undetermined:
            node.undetermined = f"{name} (gradient): {UNDETERMINED}"
            node.grad_refused |= self.refusal(node.undetermined)

    def checkpoint(self, fn, inputs: list[Node]) -> Node:
        """``fn(*inputs)``, a deterministic composition of this tape's operations, run without recording: its
        intermediate arrays are not kept. Its backward re-runs it recorded on copies of the inputs (with their
        refusals) and differentiates that, passing back each input's cotangent (its floor included) and its refusals
        as the inner pass accumulated them; the outer pass settles the inputs and the nodes ``fn`` closes over."""
        if not self.recording:
            return fn(*inputs)
        self.recording = False
        try:
            out = fn(*inputs)
        finally:
            self.recording = True

        def vjp(node: Node):
            outer, self.entries = self.entries, []
            # the replay's fresh nodes may take a released node's id: none is unread
            unread, self.unread = self.unread, frozenset()
            try:
                copies = [Node(x.value, x.axes, x.shape, x.name, x.mask) for x in inputs]
                for c, x in zip(copies, inputs):
                    c.refused = x.refused
                    c.set_noise(x.noise)
                again = fn(*copies)
                again.grad, again.cov, again.rad, again.over, again.split = (node.grad, node.cov, node.rad, node.over,
                                                                             node.split)
                again.grad_refused = node.grad_refused
                inner = {id(again): (again, node.name)}
                self._propagate(inner, release=True)
                for c in copies:
                    inner.pop(id(c), None)
                for key, reached in inner.items():      # closed over by ``fn``: settled with its outer consumers
                    self.reached.setdefault(key, reached)
            finally:
                self.entries, self.unread = outer, unread
            for c, x in zip(copies, inputs):
                x.grad_refused |= c.grad_refused
            return [Pull([] if c.grad is None else [(c.grad, None)], c.cov, c.rad, c.over, c.split) for c in copies]
        return self.record(out, inputs, vjp, exact=True, reads=False)    # the inner pass tracks what each reads

    def _pull(self, entry: _Entry, g: Series) -> list:
        """The `Pull` per input of ``entry``'s VJP of its cotangent ``g``."""
        if entry.exact:
            return entry.vjp(entry.out)
        reference = _scale(g)
        return [None if gi is None else Pull([(gi, reference)]) for gi in entry.vjp(g)]

    # ----- helpers --------------------------------------------------------------------------
    def _unbroadcast(self, g: torch.Tensor, shape: tuple) -> torch.Tensor:
        while g.dim() > len(shape):
            g = g.sum(0)
        for i, s in enumerate(shape):
            if s == 1 and g.shape[i] != 1:
                g = g.sum(i, keepdim=True)
        return g

    def _rescale_broadcast(self, gs: Series, out: Node, inp: Node) -> Series:
        return self._summed(gs, _broadcast_dims(out.axes, inp.axes), inp.axes)

    def _summed(self, gs: Series, dims, kept) -> Series:
        """``gs``, a sum over the particles of ``dims``, as the true sum over their n = base r coordinates
        (`_add_sum`, without a null test)."""
        return self._summed_map(gs, None, dims, kept)

    def _summed_map(self, g: Series, mapfn, dims, kept, name: str = "", collapse=None, fluctuations: bool = True,
                    kind: str = "tensor") -> Series:
        """``g`` summed by the linear map ``mapfn`` over the particles of ``dims`` (None: already summed), as the
        true sum (`_add_sum`): ``mapfn`` of the squared entries (which a map with 0/1 entries sums) gives each part its
        null test.
        ``collapse``: the parity of a CLT part (`Layout.collapsed`; default none); without ``fluctuations`` it is
        dropped (its LLN limit is exactly zero). ``kind``: its null tests' family (`Resolution.resolved`)."""
        out = Series(floor=self._sum_floor(g.floor, dims, kept, collapse))
        for e, t in g.terms.items():
            for c, p, d in t.parts():
                total, second = (c, None) if mapfn is None else (
                    self._cancelled(name, mapfn(c), mapfn(c.abs())), mapfn(c * c))
                self._add_sum(out, e, total, p, dims, kept, second, name, d, t.origin, collapse, fluctuations, kind)
        return out.prune()

    def _cancelled(self, name: str, total: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
        """``total`` with its nonzero entries within `ROUNDING` of ``size`` exactly zero, recorded in `cancelled`:
        ``size`` is at most the sum of the |terms| ``total`` sums (the same map of them with nonnegative weights, or of
        a sign-flipped twin, `_signs`). A float criterion, stated wherever it decides (`program.ROUNDING_READ_AS_ZERO`)."""
        rounding = (total != 0) & (total.abs() <= ROUNDING * size.abs())
        if bool(rounding.any()):
            self.cancelled.add(name or "an unnamed sum")
        return torch.where(rounding, torch.zeros_like(total), total)

    def _flushed(self, name: str, series: Series, reference: float, sizes: dict) -> Series:
        """`Series.flush` against ``sizes``, an entry it reads as exactly zero recorded in `cancelled`."""
        if any(bool(series.cancelled(e, sizes).any()) for e in series.small(reference)):
            self.cancelled.add(name)
        return series.flush(reference, sizes)

    def _sum_floor(self, floor: Floor | None, dims, kept, collapse=None) -> Floor | None:
        """``floor`` through a sum over the particles of ``dims`` (`_add_sum`)."""
        return moment_floor(floor, lambda parity: self.layout.sum_of(parity, dims, kept), collapse)

    # ----- primitives -----------------------------------------------------------------------
    def add(self, a: Node, b: Node, name: str = "") -> Node:
        shape = torch.broadcast_shapes(a.shape, b.shape)
        axes = a.axes if len(a.axes) >= len(b.axes) else b.axes
        out = Series(floor=merged(a.value.floor, b.value.floor))
        for x in (a.value, b.value):
            for e, t in x.terms.items():
                out.add_parts(e, [(c.expand(shape), p, d) for c, p, d in t.parts()], t.origin)
        node = Node(out.prune(), axes, shape, name)
        if a.mask is not None or b.mask is not None:
            node.mask = torch.zeros(shape, dtype=torch.bool)
            for x in (a, b):
                if x.mask is not None:
                    node.mask |= x.mask.expand(shape)
        node.set_noise(lambda: noises((a, b)))

        def vjp(g: Series):
            return [self._summed_map(g, lambda c: self._unbroadcast(c, x.shape), _broadcast_dims(node.axes, x.axes), x.axes,
                                     x.name) for x in (a, b)]
        return self.record(node, [a, b], vjp, reads=False)

    def scale(self, x: Node, s: Scalar, name: str = "") -> Node:
        if x.mask is not None and (not math.isfinite(s.coef) or s.coef <= 0):
            raise LimitRefusal(f"{name}: masked scores require a finite positive scale")
        node = Node(x.value.times(s), x.axes, x.shape, name, x.mask)
        node.set_noise(x.noise)

        def vjp(out: Node):     # x . g is unchanged: s x . g / s (a covered part stays covered)
            plain = [] if out.grad is None else [(out.grad.times(s), abs(s.coef) * _scale(out.cotangent()))]
            if out.cov is None:
                return [Pull(plain)]
            return [Pull(plain, out.cov.times(s), out.rad, out.over, out.split)]
        return self.record(node, [x], vjp, exact=True, reads=False, pure=True)

    def linear_map(self, x: Node, fn, axes: tuple, name: str = "", sums: tuple = (), segments: tuple = (),
                   data: tuple = (), selection: Series | None = None) -> Node:
        """A fixed linear map of the arrays (reshape, rope, ...). ``sums``: the dims whose coordinates the map copies x
        into (new axes of copies), which its gradient sums over (`_summed`). ``segments``: a regroup's (`regroup`): it
        maps its keys' dims forward and its gradient's back (`Layout.regrouped`). A map dropping growing dims must
        select one coordinate of them per output (`_selects`; a sum is `reduce`), else it is refused. Adding none but
        copies, its keys along them become keys along the rest, one draw shared by every particle of a later sum, not
        summed out (`Layout._masks`); a map onto other growing dims (a slice, a rename) that loses a source's dims is
        refused (`keeps_unmapped_axes`). ``data``: the nodes ``fn`` was built from (a selection's scores): its value and
        gradient read their refusals and the op's own so far. ``selection``: the series whose orders chose a
        piecewise-linear gather; an output order e depends on its orders >= e forward, and on all of them backward."""
        closes = frozenset(self.pending).union(*(d.refused for d in data)) if data else frozenset()
        names = self.layout._names
        moved = frozenset().union(*(before for before, after in segments), *(after for before, after in segments))
        dropped = names(x.axes) - names(axes) - moved
        lost = frozenset(self._grown(x.axes) - self._grown(axes)) - moved     # by count: (d, d) onto (d) drops a d
        if lost and not _selects(fn, x.zeros(self.dtype), [i for i, a in enumerate(x.axes)
                                                            if isinstance(a, Dim) and a.name in lost]):
            raise LimitRefusal(f"{name}: the map drops {sorted(lost)} without selecting one coordinate of them per "
                               "output (a sum is `reduce`)")
        if names(axes) - names(x.axes) - names(sums) - moved:
            self.layout.keeps_unmapped_axes(x.value, dropped, name)
        if dropped and not names(axes) - names(x.axes) - names(sums) - moved:
            segments = (*segments, (dropped, frozenset()))

        def selected(series, forward=False):
            if selection is None:
                return series
            floor = series.floor            # the gather's own unknown part, through every key
            out = Series(floor=None if floor is None else replace(
                floor, parity=par_mul(floor.parity, par_generic(selection.parity))))
            for e, term in series.terms.items():
                keys = [t for exponent, t in selection.items() if not forward or exponent >= e]
                parity = par_generic(*(t.parity for t in keys))
                dependencies = Families().union(*(t.dependencies for t in keys))
                out.terms[e] = Term.of([(c, par_mul(p, parity), d | dependencies) for c, p, d in term.parts()], term.origin)
            return out

        out = selected(self._regrouped(x.value.map(fn), segments), forward=True)
        mapped = next(iter(out.terms.values()), None)      # its shape, else a zero's (no full-size probe)
        shape = tuple((fn(x.zeros(self.dtype)) if mapped is None else mapped.coef).shape)
        for parity in [p for t in out.terms.values() for _, p, _ in t.parts()] + (
                [] if out.floor is None else [out.floor.parity]):
            self.layout.keeps_derived_axes(parity, axes, name)
        node = Node(out, axes, shape, name)
        node.set_noise(x.noise)
        node.refused = closes
        inverse = tuple((after, before) for before, after in segments)

        def vjp(g: Series):
            back = _linear_vjp(fn, x.zeros(self.dtype))
            return [selected(self._summed_map(self._regrouped(g, inverse), lambda c: back(c)[0], sums, x.axes, x.name))]
        # no growing dim summed: no null test
        return self.record(node, [x], vjp, reads=False, closes=closes, pure=not self._grown(sums))

    def _regrouped(self, series: Series, segments: tuple) -> Series:
        if not segments:
            return series
        floor = series.floor
        out = Series(floor=None if floor is None else replace(floor, parity=self.layout.regrouped(floor.parity, segments)))
        for e, t in series.terms.items():
            out.add_parts(e, [(c, self.layout.regrouped(p, segments), d) for c, p, d in t.parts()], t.origin)
        return out

    def reduce(self, x: Node, dims: tuple, axes: tuple, name: str = "", keepdim: bool = False) -> Node:
        """The sum of x over its array dims ``dims`` (feature dims; ``keepdim`` as `torch.sum`) onto ``axes``, as the true
        sum over the coordinates of the growing ones (`_summed_map`, its CLT parts collapsed onto ``axes``).
        Its gradient copies g along the summed dims."""
        summed = tuple(sorted(i % len(x.axes) for i in dims))
        kept = [a for i, a in enumerate(x.axes) if i not in summed]
        if (len(set(summed)) != len(dims) or not all(isinstance(x.axes[i], Dim) for i in summed)
                or len(axes) != (len(x.axes) if keepdim else len(kept)) or self._grown(kept) != self._grown(axes)):
            raise ValueError(f"{name}: a sum of {x.axes} over {dims} is not onto {axes}")
        over = tuple(x.axes[i] for i in summed if self.layout.grows(x.axes[i]))

        def fn(c):
            return c.sum(summed, keepdim=keepdim) if summed else c
        value = self._summed_map(x.value, fn, over, axes, name, lambda p: self.layout.collapsed(p, axes), self.fluctuations,
                                 "forward")
        node = Node(value, axes, tuple(fn(x.zeros(self.dtype)).shape), name)
        if over:        # a sum over growing dims samples means
            node.set_noise(lambda: Unknown(name))
        else:
            node.set_noise(x.noise)

        def vjp(g: Series):
            back = _linear_vjp(fn, x.zeros(self.dtype))
            return [g.map(lambda c: back(c)[0])]
        return self.record(node, [x], vjp, reads=False)

    def _grown(self, axes) -> Counter:
        return Counter(a.name for a in axes if isinstance(a, Dim) and self.layout.grows(a))

    def detach(self, x: Node, name: str = "") -> Node:
        """The same value with no gradient flowing back through it (the executor's ``detach``)."""
        node = Node(x.value, x.axes, x.shape, name, x.mask)
        node.set_noise(x.noise)
        node.refused = x.refused
        return node

    def _keeps_axes(self, xs, axes: tuple, name: str, summed=()) -> None:
        """Refuse an op onto ``axes`` that loses growing dims a source of an input varies along other than by ``summed``
        (`Layout.keeps_unmapped_axes`): a drop that is no sum, whatever it gains."""
        names = self.layout._names
        for x in xs:
            self.layout.keeps_unmapped_axes(x.value, names(x.axes) - names(axes) - names(summed), name)

    def concat(self, xs: list[Node], dim: int, axes: tuple, name: str = "") -> Node:
        """Concatenation along array dimension ``dim``: every order and (parity, dependencies) part, and every unknown
        part (`Floor`), is the parts' side by side (zeros where an input lacks it)."""
        shape = list(xs[0].shape)
        shape[dim] = sum(x.shape[dim] for x in xs)
        starts = list(itertools.accumulate((x.shape[dim] for x in xs), initial=0))

        def place(i: int, a: torch.Tensor) -> torch.Tensor:
            before, after = list(a.shape), list(a.shape)
            before[dim], after[dim] = starts[i], shape[dim] - starts[i + 1]
            return torch.cat([a.new_zeros(before), a, a.new_zeros(after)], dim)
        out = Series(floor=merged(*(x.value.floor and x.value.floor.mapped(
            lambda a, i=i: place(i, a), [x.shape], self.dtype) for i, x in enumerate(xs))))
        for e in sorted({e for x in xs for e in x.value.terms}, reverse=True):
            keyed: dict = {}
            origins = []
            for i, x in enumerate(xs):
                if e in x.value.terms:
                    origins.append(x.value.terms[e].origin)
                    for c, p, d in x.value.terms[e].parts():
                        cs = keyed.setdefault((Parity.of(p), Families.of(d)), {})
                        cs[i] = cs[i] + c if i in cs else c
            parts = [(torch.cat([cs[i].expand(x.shape) if i in cs else x.zeros(self.dtype) for i, x in enumerate(xs)],
                                dim), p, d) for (p, d), cs in keyed.items()]
            out.add_parts(e, parts, sum_origin(*origins))
        out.prune()
        for parity in [p for t in out.terms.values() for _, p, _ in t.parts()] + (
                [] if out.floor is None else [out.floor.parity]):
            self.layout.keeps_derived_axes(parity, axes, name)
        node = Node(out, axes, tuple(shape), name)
        node.set_noise(lambda: noises(xs))

        def vjp(g: Series):
            return [self._summed_map(g, lambda c, i=i, x=x: c.narrow(dim, starts[i], x.shape[dim]), (), x.axes, x.name)
                    for i, x in enumerate(xs)]
        return self.record(node, xs, vjp, reads=False)

    def bilinear(self, fn, a: Node, b: Node, axes: tuple, moment: tuple = (), shift=0, name: str = "",
                 weighted: int | None = None) -> Node:
        """``fn(A, B)`` bilinear. ``moment``: the growing dims fn sums over (an inner product): the true
        sum is base * mean (one power of r each); odd integrands vanish exactly in the LLN limit, and their scaled
        particle contraction (per output coordinate, `series.bilinear`) is kept at CLT order instead. ``weighted``: fn
        is the weighted sum sum_c w_c v_c with that operand the weights, over its dims the output lacks (none: one
        weight per output entry), broadcast along the rest (`_weighted`)."""
        terms = self.layout.particles(moment)
        self._keeps_axes((a, b), axes, name, moment)
        value = series_bilinear(fn, a.value, b.value, shift=shift,
                                moment=(lambda p: self.layout.sum_of(p, moment, axes)) if moment else None,
                                fluctuations=self.fluctuations, collapse=lambda p: self.layout.collapsed(p, axes),
                                nonzero=lambda total, second: self.resolution.nonzero(name, total, second, terms),
                                dropped=lambda: self.dropped.add(name), sliced=self._sliced(fn, a, b, axes))
        shape = tuple(fn(a.zeros(self.dtype), b.zeros(self.dtype)).shape)
        node = Node(value, axes, shape, name)
        node.set_noise(lambda: self._bilinear_noise(a, b, moment, axes, name))
        operands = (a, b)

        def pull(i: int, g: Series, other: Series | None = None) -> Series:
            """The gradient of operand i from the cotangent g (the other operand's value: ``other``, default its own)."""
            inp, other = operands[i], operands[1 - i].value if other is None else other
            floor = self._sum_floor(product_floor(g, other, shift=shift), _broadcast_dims(node.axes, inp.axes), inp.axes)
            out = Series(floor=floor)
            split = {}      # keyed by id(): per call, while the operands it names are held
            squares = any(self.layout.grows(d) for d in _broadcast_dims(node.axes, inp.axes))   # else `_add_sum` ignores them

            def through(c):
                """cg -> the VJP of cg through fn at the other operand's part ``c`` (a view densified: fn's pointwise
                ops would meet the traced operand, `slices._pointwise`)."""
                c = dense(c)
                return _linear_vjp(lambda u: fn(u, c) if i == 0 else fn(c, u), inp.zeros(self.dtype))

            def sliced(co, cg, square):
                """That VJP (of cg^2 at co^2 with ``square``) at a slice view, a view of one VJP (`_split`), or None."""
                return self._split_view(split, lambda u, w: through(u)(w)[0], co, cg, square, inp.axes)
            for eo, to in other.terms.items():
                for co, po, do in to.parts():
                    once = squared = None
                    peak = float(dense(co).abs().max())
                    for eg, tg in g.terms.items():
                        for cg, pg, dg in tg.parts():
                            sides = (False, True) if squares else (False,)
                            back = [sliced(co, cg, s) if isinstance(co, SliceView) else None for s in sides]
                            if None in back:
                                once = once or through(co)
                                back = [once(cg)[0]]
                                if squares:
                                    squared = squared or through(co * co)
                                    back.append(squared(cg * cg)[0])
                            if bool(((back[0] != 0) & (back[0].abs() <= ROUNDING * peak * float(cg.abs().max()))).any()):
                                once = once or through(co)      # a sum over rows that cancel: certified by its twin
                                back[0] = self._cancelled(inp.name, back[0], once(cg * _signs(cg))[0])
                            origin = derivation_origin((eg, g, tg), (eo, other, to))
                            self._add_gradient(out, node, inp, eg + eo + shift, back[0], pg, po,
                                               back[1] if squares else None, dg | do, origin)
            return out.prune()

        if weighted is None:
            return self.record(node, [a, b], lambda g: [pull(0, g), pull(1, g)], reads="others")

        def vjp(out: Node):
            g = out.cotangent()
            exact = None if out.cov is None else self._weighted(fn, out, operands, weighted, pull)
            return [exact if i == weighted and exact is not None else Pull([(pull(i, g), _scale(g))]) for i in range(2)]
        return self.record(node, [a, b], vjp, exact=True)

    def _sliced(self, fn, a: Node, b: Node, axes: tuple):
        """`series.bilinear`'s ``sliced``: zero for the slices of an operand's init the other is zero on along their
        dims (`_unread`), else a view of one product at all slices where certified (`_split`)."""
        unread, split, blank = {}, ({}, {}), []     # id()-keyed (``split`` per side): per bilinear, while its operands are held
        for k, (x, y) in enumerate(((a, b), (b, a))):
            for s in {c.slices for t in x.value.terms.values() for c, _, _ in t.parts() if isinstance(c, SliceView)}:
                unread[k, id(s)] = self._unread(fn if k == 0 else (lambda u, v: fn(v, u)), s, y)

        def sliced(ca, cb, square):
            for k, (c, other) in enumerate(((ca, cb), (cb, ca))):
                if not isinstance(c, SliceView):
                    continue
                if unread[k, id(c.slices)].issuperset(c.ids):
                    if not blank:
                        blank.append(torch.zeros_like(fn(a.zeros(self.dtype), b.zeros(self.dtype))))
                    return blank[0]
                view = self._split_view(split[k], fn if k == 0 else (lambda u, w: fn(w, u)), c, other, square, axes)
                if view is not None:
                    return view
            return None
        return sliced

    def _split_view(self, cache: dict, linear, c: SliceView, other: torch.Tensor, square: bool, axes: tuple):
        """``linear(c, other)`` (both squared with ``square``) at the slices ``c`` views, as a view of one `_split` of
        it at their whole init, cached per slices and ``other``; None if not certified."""
        key = id(c.slices), id(other), square
        if key not in cache:
            w, full = (other * other, c.slices.value * c.slices.value) if square else (other, c.slices.value)
            cache[key] = self._split(lambda u: linear(u, w), c.slices, axes, full)
        return None if cache[key] is None else SliceView(cache[key], c.ids)

    def _unread(self, fn, slices: Slices, y: Node) -> frozenset:
        """The slices ``y`` (holding their dims) is zero at in every part, certified by fn of a random probe on them and
        each part (and its square) being exactly zero: almost surely only if fn of each slice is, whatever the init."""
        index = slices.index_on(y.axes, y.shape)
        if index is None or y.value.is_zero:
            return frozenset()
        live = torch.zeros(y.shape, dtype=torch.bool)
        parts = [c for t in y.value.terms.values() for c, _, _ in t.parts()]
        for c in parts:
            live |= (c != 0).expand(y.shape)
        ids = frozenset(range(slices.count)) - frozenset(index.expand(y.shape)[live].unique().tolist())
        if not ids:
            return ids
        on = torch.zeros(slices.count, dtype=torch.bool)
        on[list(ids)] = True
        probe = self._probe(slices.value) * on[slices.index]
        return frozenset() if any(bool(fn(probe, w).any()) for c in parts for w in (c, c * c)) else ids

    def _split(self, linear, slices: Slices, axes: tuple, full: torch.Tensor) -> Slices | None:
        """``linear(full)`` as `Slices` along ``axes``, its result's, when the map (linear in the init) keeps each slice
        on that slice's coordinates there: then each slice's image is exactly its slice of that one (disjoint supports).
        Certified per bit of the slice index: a random probe on the slices with the bit set (clear) maps to exactly zero
        on the coordinates of those with it clear (set), almost surely only if no slice reaches another's; else None."""
        probe, ids = self._probe(slices.value), torch.arange(slices.count)
        for bit in range(max(1, (slices.count - 1).bit_length())):
            side = (ids >> bit) & 1 == 1
            for on in (side, ~side):
                image = linear(probe * on[slices.index])
                index = slices.index_on(axes, image.shape)
                if index is None or bool((image * ~on[index]).any()):
                    return None
        return Slices(linear(full), index, slices.count, slices.dims)

    def _probe(self, like: torch.Tensor) -> torch.Tensor:
        """A standard Gaussian draw shaped like ``like``, independent of the run's inits (fixed seed)."""
        return torch.randn(like.shape, generator=torch.Generator().manual_seed(0), dtype=self.dtype)

    def _bilinear_noise(self, a: Node, b: Node, moment: tuple, axes: tuple, name: str) -> Exact | Unknown:
        n = noises((a, b))
        if isinstance(n, Unknown):
            return n
        sampled = self._sampled(a.value, b.value, moment, axes) if moment else exact()
        return Unknown(f"{name}: {sampled.where}") if isinstance(sampled, Unknown) else sampled

    def _sampled(self, a: Series, b: Series, moment: tuple, axes: tuple) -> Exact | Unknown:
        """Parity-proved CLT terms sample no LLN coefficient. Other contractions need a covariance certificate:
        axis counts and sign parity cannot identify repeated coordinates, even within a single growing axis.
        An empty sampled operand carries no proof of an exactly zero population coefficient."""
        unproved = Unknown("sampled_contraction_covariance: independent coordinate samples are not certified")
        if a.is_zero or b.is_zero:
            return unproved
        for ta in a.terms.values():
            for tb in b.terms.values():
                for _, pa, _ in ta.parts():
                    for _, pb, _ in tb.parts():
                        coef, _, clt = self.layout.sum_of(par_mul(pa, pb), moment, axes)
                        if not clt and coef != 0:
                            return unproved
        return exact()

    def _weighted(self, fn, out: Node, operands: tuple, k: int, pull) -> Pull | None:
        """The gradient of the weights w (operand k) of out = sum_c w_c v_c when out carries a covered part G with its
        radial moment R = sum_D out . G (`Node`), D the covered axes, along which w is broadcast: since out = S x (mean_w v),
        S = sum_c w_c, pointwise in the other axes,

            sum_D G . v_c = sum_t (w_t / S) sum_D G . (v_c - v_t) + R / S,

        Use the radial identity on well-conditioned slices; evaluate other slices normally. None when the covered axes
        are not all ones w is broadcast along."""
        from ..torch_ops import per_group
        w, v = operands[k], operands[1 - k]
        covered = [out.axes[i] for i in out.over]
        if any(d in w.axes for d in covered):
            return None
        summed = [d for d in w.axes if isinstance(d, Dim) and d not in out.axes]      # the weighted dims c
        if summed and (any(a not in v.axes for a in w.axes) or any(w.axes.count(d) > 1 or v.axes.count(d) > 1
                                                                  for d in summed)):      # (values not matched by dim)
            return None
        on_w, on_v = [w.axes.index(d) for d in summed], [v.axes.index(d) for d in summed]

        def total(c):           # S in the output's layout
            ones = torch.ones(v.shape, dtype=self.dtype)
            return fn(c, ones) if k == 0 else fn(ones, c)
        if w.value.is_zero:
            return None
        lead = w.value.terms[w.value.lead].coef          # S's leading order is w's where conditioned
        good = total(lead).abs() > CONDITION * total(lead.abs())
        if not bool(good.any()):
            return None
        s_out = w.value.map(total)
        cov_good = out.cov.map(lambda c: c * good)
        cov_bad = Series() if bool(good.all()) else out.cov.map(lambda c: c * ~good)       # (its floor too)
        executed = cov_bad if out.grad is None else out.grad + cov_bad
        terms = [] if executed.top is None else [(pull(k, executed), _scale(executed))]
        if summed and cov_good.top is not None:
            share = series_smooth(lambda c: _ratio(c, c.sum(on_w, keepdim=True)), [w.value], [0])
            deviation = Series()            # v_c - mean_w v as sum_t (w_t / S)(v_c - v_t): copies exactly zero
            for t in itertools.product(*(range(w.shape[i]) for i in on_w)):
                deviation = deviation + series_bilinear(lambda a, b: _into(a, w.axes, v.axes, b.shape) * b,
                                                        share.map(lambda c, t=t: _at(c, on_w, t)),
                                                        v.value.map(lambda c, t=t: c - _at(c, on_v, t)))
            terms.append((pull(k, cov_good, deviation), _scale(out.cov)))
        rad = sum((moment() for moment in out.rad), Series())
        if rad.top is not None:
            def first(c):           # (R and S are constant along the covered axes)
                return per_group(c, out.over, out.split, lambda a, ds: _at(a, ds, (0,) * len(ds)))
            moment = series_smooth(_ratio, [rad.map(lambda c: c * first(good)), s_out.map(first)], [1, -1],
                                   roles=["linear", None], like=[first(out.zeros(self.dtype)), None])
            dropped = [d for d in out.axes if d not in w.axes and d not in covered]
            radial = self._summed_map(moment, lambda c: _into(c, out.axes, w.axes, w.shape), dropped, w.axes, w.name)
            rest = sum((series for series, _ in terms), Series())
            terms.append((_diagnose_radial(radial, rest), None))
        return Pull(terms)

    def _add_gradient(self, out: Series, node: Node, inp: Node, exponent, array: torch.Tensor, par_g: dict,
                      par_other: dict, second: torch.Tensor | None = None, dependencies=Families(),
                      origin: Origin = Origin.ALGEBRAIC) -> None:
        """One term of the gradient of ``inp`` (``array``: the vjp summed over every dim the input was broadcast along;
        ``second``: the same sum of the squared terms, for `_split_null`), a sum over those dims (`_add_sum`)."""
        self._add_sum(out, exponent, array, par_mul(par_g, par_other), _broadcast_dims(node.axes, inp.axes), inp.axes,
                      second, inp.name, dependencies, origin)

    def _add_sum(self, out: Series, exponent, array: torch.Tensor, parity: dict, summed, kept, second: torch.Tensor | None,
                 name: str, dependencies=Families(), origin: Origin = Origin.ALGEBRAIC, collapse=None,
                 fluctuations: bool = True, kind: str = "tensor", groups: int = 1) -> None:
        """A sum over the particles of ``summed`` (``array``; ``second`` the sum of the squared terms) as the true sum
        (`Layout.sum_of`; ``groups``: one statistic per group, each over its share of the particles). A part odd
        along a summed growing dim (exactly zero mean in the limit: independent mean-zero programs) is its particle
        sum at CLT order there (`_add_clt`); otherwise a law of large numbers, tested against zero (`_split_null`); one
        odd only under sources summed out before is exactly zero, its CLT not represented: an unknown part at that
        order (the floor, of its CLT's parity). ``kept``: the axes of the sum. Fresh Gaussian readouts
        use the empirical Gram as a Monte Carlo covariance estimate (`series.bilinear`)."""
        coef, shift, clt = self.layout.sum_of(parity, summed, kept)
        terms = self.layout.particles(summed) // groups
        if shift == 0:
            out.add_term(exponent, array, parity, origin, dependencies=dependencies)
        elif coef == 0:
            if bool(array.any()):
                out.floored(Floor(exponent + shift, Parity.of({} if collapse is None else collapse(parity)), array != 0))
        elif clt:
            self._add_clt(out, exponent + shift, array, second, coef, parity, name, terms,
                          dependencies, collapse, fluctuations)
        else:
            self._split_null(out, exponent, array, second, coef, self.layout.sum_factor(summed)[1], parity, origin,
                             name, terms, dependencies, collapse, fluctuations, kind)

    def _add_clt(self, out: Series, exponent, array: torch.Tensor, second: torch.Tensor | None, coef: float,
                 parity: dict, name: str, terms: int, dependencies=Families(), collapse=None,
                 fluctuations: bool = True) -> None:
        """A CLT sum's particle sum ``array`` (``second`` the sum of its squared terms), times ``coef``: entries that are
        roundoff of an exact zero (`Resolution.nonzero`) are zero; without ``fluctuations`` it is dropped (recorded in
        `dropped`); its parity is ``collapse``'s (default none)."""
        if second is not None:
            array = array * self.resolution.nonzero(name, array, second, terms)
        if not bool(array.any()):
            return
        if not fluctuations:
            self.dropped.add(name)
            return
        out.add_term(exponent, array * coef, {} if collapse is None else collapse(parity), Origin.CLT,
                     dependencies=dependencies)

    def _split_null(self, out: Series, exponent, array: torch.Tensor, second: torch.Tensor | None, coef: float,
                    power: int, parity: dict, origin: Origin = Origin.ALGEBRAIC, name: str = "", terms: int = 0,
                    dependencies=Families(), collapse=None, fluctuations: bool = True, kind: str = "tensor") -> None:
        """A law-of-large-numbers sum (base * mean, r^power) whose mean parity cannot prove zero, nor an exact fact
        remove (`_weighted`). Its sample mean over the V particles has standard error sqrt(second) (the sum of squares: the
        sum of V terms of zero mean has exactly that spread), so an entry within the threshold z (`nulltest.threshold`)
        standard errors of zero is *not resolved from a zero-mean sum* at this particle count; the Monte Carlo residue of
        such a sum, scaled by r^power, would otherwise be read as a growing term of the limit (e.g. Stein's
        E[g x] = sigma^2 E[g'] for a gradient against the activation it is a function of). Those entries are taken as
        zero-mean sums, their CLT fluctuation (r^(power/2)) kept; the resolution is the stated limitation (`nulltest`: the
        threshold is derived from a family-wise false-alarm rate, the floor reported per tensor ``name`` for sums of
        ``terms`` particles). Entries beyond it are the law of large numbers. ``second`` None: no test (every entry is the
        LLN). The unresolved entries go through `_add_clt` (``collapse``, ``fluctuations``)."""
        lln = exponent + sum_power(power, zero_mean=False)
        if second is None:
            out.add_term(lln, array * coef, parity, origin, dependencies=dependencies)
            return
        resolved = self.resolution.resolved(kind, name, array, second, terms, lln)
        if bool(resolved.any()):
            out.add_term(lln, array * resolved * coef, parity, origin, dependencies=dependencies)
        if not bool(resolved.all()):
            self._add_clt(out, exponent + sum_power(power, zero_mean=True), array * ~resolved, second * ~resolved,
                          math.sqrt(coef), parity, name, terms, dependencies, collapse, fluctuations)

    def smooth(self, fn, inputs: list[Node], degrees: list, axes: tuple, shift=0, odd: bool = False,
               name: str = "", linear: int | None = None, radial: tuple | None = None,
               active: list[bool] | None = None, all_orders: bool = False, smoothness: list | None = None) -> Node:
        """Expand a smooth map and its VJP; ``radial`` supplies a normaliser's closed-form radial identity and
        ``active`` (`series.smooth`) the inputs whose Gaussian families the result depends on; ``smoothness``
        (`series.smooth`): the VJP has one continuous derivative fewer."""
        self._keeps_axes(inputs, axes, name)
        likes = [x.zeros(self.dtype) for x in inputs]
        roles = [None] * len(inputs)
        if odd:
            roles[0] = "odd"
        if linear is not None:
            roles[linear] = "linear"
        value = series_smooth(fn, [x.value for x in inputs], degrees, shift=shift, like=likes, roles=roles,
                              all_orders=all_orders or radial is not None, name=name, active=active,
                              smoothness=smoothness)
        shape = tuple(fn(*likes).shape)
        node = Node(value, axes, shape, name)
        node.set_noise(lambda: noises(inputs))
        if radial is not None and shift != 0:
            raise ValueError(f"{name}: a normaliser's radial identity is for an unshifted map")
        if radial is not None and inputs[0].value.lead == 0:
            return self.record(node, list(inputs), lambda out: self._radial(fn, inputs[0], out, *radial), exact=True)
        active = [True] * len(inputs) if active is None else active
        rougher = None if smoothness is None else [None if k is None else k - 1 for k in smoothness] + [None]

        def vjp(g: Series):
            outs = [Series() for _ in inputs]
            parts = [(e, c, p, d, t.origin) for e, t in g.terms.items() for c, p, d in t.parts()]
            values = [x.value for x in inputs]
            for i in range(len(inputs)):
                def pull(*args):
                    xs, gs = args[:-1], args[-1]
                    _, back = torch.func.vjp(fn, *xs)
                    return torch.func.vmap(back)(gs)[i]

                derivative_degrees = list(degrees)
                if derivative_degrees[i] is not None:
                    derivative_degrees[i] -= 1
                derivative_roles = [None] * len(inputs) + ["linear"]
                if odd and len(inputs) == 1:
                    derivative_roles[0] = "even"
                if linear is not None:
                    derivative_roles[linear] = "independent" if i == linear else "linear"
                outs[i].floored(linear_floor(g.floor, values, derivative_degrees + [1], derivative_roles, shift))
                if not parts:
                    continue
                def pulled(cotangents: torch.Tensor) -> Series:
                    return series_smooth(pull, values + [Series.of(cotangents)], derivative_degrees + [1], shift=shift,
                                         roles=derivative_roles, all_orders=True, like=likes + [cotangents],
                                         name=f"{name} VJP input {i}", active=active + [True], smoothness=rougher)
                stacked = torch.stack([c for _, c, *_ in parts])
                batch = pulled(stacked)
                for k, (eg, _, pg, dg, source_origin) in enumerate(parts):
                    for e, term in batch.terms.items():
                        origin = source_origin if e == batch.lead else product_origin(source_origin, term.origin)
                        outs[i].add_parts(eg + e, [(c[k], par_mul(p, pg), dg | d) for c, p, d in term.parts()], origin)
                outs[i].floored(product_floor(Series(g.terms), batch))
                if outs[i].small(_scale(g)):
                    self._flushed(inputs[i].name, outs[i], _scale(g),
                                  _sizes(pulled(stacked * _signs(stacked)), [eg for eg, *_ in parts]))
            # Keep each cotangent part's retained window here; Node.accept combines and prunes the total gradient.
            return [self._rescale_broadcast(o, node, x) for o, x in zip(outs, inputs)]
        return self.record(node, list(inputs), vjp)

    def _radial(self, fn, x: Node, out: Node, share, over: tuple, split: tuple | None = None) -> list:
        """The input gradient of a normaliser: J(x)^T g expanded at x's full series (every order, not only the leading
        one; even in x, linear in g), passed back as covered with its radial moment R = share(x) sum_over f(x) . g, both
        closed forms of the executed map (eps included; ``share`` None: identically zero); R, a moment of its own, is
        computed only if read."""
        from ..torch_ops import per_group
        g = out.cotangent()
        parts = [(e, c, p, d, t.origin) for e, t in g.terms.items() for c, p, d in t.parts()]

        def back(xs, gs):
            return torch.func.vjp(fn, xs)[1](gs)[0]

        def pulled(c, origin=Origin.ALGEBRAIC, dependencies=Families()) -> Series:
            cotangent = Series.of(c, origin=origin, dependencies=dependencies)
            return series_smooth(back, [x.value, cotangent], [None, 1], roles=["even", "linear"], all_orders=True)
        cov = Series(floor=linear_floor(g.floor, [x.value], [None, 1], ["even", "linear"]))
        for e, c, p, dependencies, source_origin in parts:
            batch = pulled(c, source_origin, dependencies)
            for d, t in batch.terms.items():
                origin = source_origin if d == batch.lead else product_origin(source_origin, t.origin)
                cov.add_parts(e + d, [(value, par_mul(q, p), td) for value, q, td in t.parts()], origin)
            cov.floored(product_floor(Series.of(c, e, p), batch))
        sizes: dict = {}
        if cov.small(_scale(g)):
            for e, c, *_ in parts:
                for d, t in pulled(c * _signs(c)).terms.items():
                    sizes[e + d] = sizes.get(e + d, 0) + t.coef.abs()

        x_value, name, out_value, out_axes = x.value, x.name, out.value, out.axes    # x.rad holds radial: no nodes

        def radial() -> Series:
            if share is None:
                return Series()
            rho = series_smooth(share, [x_value], [None], roles=["even"], all_orders=True)
            if rho.is_zero:
                return rho
            def total(a):
                return per_group(a, over, split, lambda t, ds: t.sum(ds, keepdim=True))
            dims = [out_axes[i] for i in over]
            kept = [a for i, a in enumerate(out_axes) if i not in over]
            moment = Series(floor=self._sum_floor(product_floor(out_value, g), dims, kept))
            for ef, tf in out_value.terms.items():
                for cf, pf, df in tf.parts():
                    for eg, tg in g.terms.items():
                        for cg, pg, dg in tg.parts():
                            origin = derivation_origin((ef, out_value, tf), (eg, g, tg))
                            self._add_sum(moment, ef + eg, total(cf * cg), par_mul(pf, pg), dims, kept,
                                          total(cf * cf * cg * cg), name, df | dg, origin,
                                          groups=1 if split is None else split[1])
            return series_bilinear(lambda r, m: r * m, rho, moment.prune())
        return [Pull([], self._flushed(name, cov, _scale(g), sizes).prune(), [radial], over, split)]


def _diagnose_radial(radial: Series, rest: Series) -> Series:
    """Report a norm-epsilon crossover beyond ``REACH`` and return the exact radial series."""
    if radial.is_zero or rest.top is None or not rest.is_zero and radial.lead <= rest.lead:
        return radial
    reach = _leading_crossover(radial, rest)
    if reach > REACH:
        UNREACHED.append(reach)
    return radial


def _leading_crossover(radial: Series, rest: Series) -> float:
    """Return the earliest entrywise crossing of the leading radial and remaining monomials (their decided orders; an
    undetermined rest may cross at once)."""
    if radial.is_zero:
        return math.inf
    if rest.is_zero:
        return 0.0

    def decided(series: Series) -> dict:
        return {e: t for e, t in series.terms.items() if e > series.floor.order} if series.floor else series.terms
    radial_terms, rest_terms = decided(radial), decided(rest)
    exponents = sorted(set(radial_terms) | set(rest_terms), reverse=True)
    coefficients = [terms[e].coef for terms in (radial_terms, rest_terms) for e in terms]
    shape = torch.broadcast_shapes(*(coefficient.shape for coefficient in coefficients))

    def leading(terms: dict) -> dict:
        unseen = torch.ones(shape, dtype=torch.bool, device=coefficients[0].device)
        out = {}
        for exponent in exponents:
            term = terms.get(exponent)
            if term is None:
                continue
            coefficient = torch.broadcast_to(term.coef, shape)
            mask = unseen & (coefficient != 0)
            if bool(mask.any()):
                out[exponent] = (mask, coefficient)
                unseen &= ~mask
        return out

    radial_leads, rest_leads = leading(radial_terms), leading(rest_terms)
    radial_support = torch.zeros(shape, dtype=torch.bool, device=coefficients[0].device)
    rest_support = torch.zeros_like(radial_support)
    for mask, _ in radial_leads.values():
        radial_support |= mask
    for mask, _ in rest_leads.values():
        rest_support |= mask
    if bool((radial_support & ~rest_support).any()):
        return 0.0

    first = math.inf
    for radial_exponent, (radial_mask, radial_coefficient) in radial_leads.items():
        for rest_exponent, (rest_mask, rest_coefficient) in rest_leads.items():
            mask = radial_mask & rest_mask
            if not bool(mask.any()):
                continue
            if radial_exponent <= rest_exponent:
                return 0.0
            ratio = float((rest_coefficient[mask].abs().double()
                           / radial_coefficient[mask].abs().double()).min())
            first = min(first, crossover(ratio, 1 / float(radial_exponent - rest_exponent)))
    return first


def _ratio(r: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """r / s, 0 where s is (zero slices are read on the executed path)."""
    return torch.where(s != 0, r / torch.where(s != 0, s, torch.ones_like(s)), torch.zeros_like(r))


def _at(c: torch.Tensor, axes, index) -> torch.Tensor:
    """The entries of c at ``index`` along ``axes``, kept as size-1 axes."""
    for axis, i in zip(axes, index):
        c = c.narrow(axis, i, 1)
    return c


def _into(c: torch.Tensor, axes: tuple, to: tuple, shape: tuple) -> torch.Tensor:
    """c (laid out along ``axes``) summed over the axes ``to`` lacks, laid out along ``to`` and broadcast to ``shape``."""
    kept = [a for a in axes if a in to]
    c = c.sum([i for i, a in enumerate(axes) if a not in to]) if len(kept) < len(axes) else c
    c = c.permute([kept.index(a) for a in to if a in kept])
    for i, a in enumerate(to):
        if a not in kept:
            c = c.unsqueeze(i)
    return c.expand(shape)


__all__ = ["Layout", "Node", "Tape", "Saturated", "Scalar", "Series", "Term"]
