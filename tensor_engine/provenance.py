"""Tensor Programs bookkeeping over a Graph: where every vector came from, and what that implies.

Symbolic, no numbers. Every random init object is a *source*: a matrix whose two sides grow is a
Gaussian matrix W (products W x and W^T y), a matrix with a fixed side is a set of i.i.d. initial
vectors (its columns or rows); gains, biases and residual steps are deterministic at init. Flipping a
source's sign is a symmetry of the init distribution, so every tensor has a *parity* per source
(odd -1, mixed 0, even when absent): an inner product (moment) of two tensors whose product is odd
under some source is exactly zero in the infinite-width limit.

From that the module derives what the engine otherwise configures:

* `init_coherence`: for every contraction over a growing dim (a linear map summing over its growing
  side, or `contract` over a growing dim), whether it is coherent at init: E[w x] (or E[a b]) can be
  nonzero, a law-of-large-numbers sum (size n), or exactly zero, leaving a CLT fluctuation (size
  sqrt(n)). The engine reads this analysis (`rules.Assumptions.init_coherent` defaults to it with the coherent
  averages' counts, `coherent_reads`, filled in by `solve.resolve_assumptions` as output tensors): the CLT case
  unless weight reuse makes a contraction coherent, as when a tied head acts on a stream that contains its own
  columns, or shared query/key projections
  give E[q k] = E[a a'] != 0 (``contract(a, a)`` is read as coherent whatever this says); a sum no record decides
  is read coherent (`undecided_sums`). Operands that read one
  source only at distinct coordinates (the rows of a packed projection, `lineage`) are odd under flipping the
  entries one of them reads (`apart`).
* `correlated_operands`: the ops whose rules read two operands as independent that read one source entry at one
  coordinate (each tensor's `lineage`, tracked in the same sweep): their exponents rest on a stated non-cancellation
  (`solve.derive`), every constant read from their independence is refused (`Correlated.refusal`), except the
  init moment of a scalar function of one Gaussian tensor (`scalar_maps`) and of a use reading its weight's own rows
  (`own_rows`).
* `transpose_history`: for matrices with two growing sides, whether a product W x sees an input that
  passed through W^T (TP's Z-dot term): a coherent part of the init action. (Same order as the
  Gaussian part for a matrix whose sides grow alike, so no exponent changes.)
* `update_structures`: the structure of each matrix's update in the Tensor Programs limit (fixed
  batch x positions): SGD and Muon give finite-rank updates built from the uses' own inputs, Adam an
  entrywise function of them; all act coherently ("aligned") on the use's current input, because
  that input is correlated with its own past inputs. Compared with the optimizer's configured
  structure: a "flat" update of uncapped rank (e.g. Muon's) assumes rank ~ n (batch x positions >~ n),
  which the TP limit is not in.
* `first_steps`: exact-zero dataflow over steps: from which step each tensor changes and each
  parameter updates (e.g. a zero-init readout leaves the hidden layers' first update exactly zero).
* `built_parts` / `derive_propagation`: for every contraction (a linear use with fan_in > fan_out), the SIZE of the part
  of its input's change that was built through its own weight's transpose (the Z-dot term of a product W x), which
  gets the coherent gain while the rest gets the CLT gain (`rules.propagation_gain`, claims.PROPAGATION_SPLIT).

The numerical limit (`tensor_engine.tp`) uses the same parity algebra and checks these predictions.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from enum import Enum
from collections import Counter
from collections.abc import Iterable, Mapping
from fractions import Fraction
from functools import reduce
from itertools import product
from types import MappingProxyType

from . import core, exponents, fixpoint, lineage, rule_memo
from .assumptions import (BroadcastMean, OWN_ROW, Checked, FINITE_PRODUCT_MOMENTS, GRAM_ACROSS_POSITIONS,
                          GradientScale, NESTED_SHARE, Propagation, Stated, Structure,
                          Verdict)
from .claims.core import regimes_active
from .errors import DerivationError, ScaleTooComplex, SearchExhausted, UnlinkedAxes
from .exponents import ONE, Envelope, Mono, Scale, _groups, exact_key, is_mono, message, mono_max
from .bitmask import Registry
from .graph import AVERAGED, DENSE, LAW_RHO, Dim, Graph, Op, Param, Tensor, along_scale, graph_inputs, total_size
from .defn import memo as structural
from .overlap import decide, premises
from .param_geometry import is_lookup_input

# ----- parity algebra (absent = even, -1 odd, 0 mixed) ------------------------------------------

OWN = "~"
_SOURCES = Registry(mark=lambda name: name.endswith(OWN))      # marked: the own-values keys (`without_own`)


class Parity(Mapping):
    """An immutable parity: source -> -1 (odd) or 0 (mixed), even where absent, held as two bit masks over the source
    names (`bitmask.Registry`). A deep network's tensors carry O(depth) sources each, so the algebra below is word
    arithmetic rather than a walk over them. Built from any such mapping by `of`; equal to any mapping of the same entries
    (safe for hashing: a dict is unhashable); pickled by its entries."""
    __slots__ = ("odd", "mixed", "_hash")

    def __init__(self, odd: int = 0, mixed: int = 0):
        self.odd, self.mixed = odd, mixed
        self._hash = None

    @staticmethod
    def of(p: Mapping) -> "Parity":
        if isinstance(p, Parity):
            return p
        if any(not isinstance(s, str) or isinstance(v, bool) or v not in (-1, 0) for s, v in p.items()):
            raise ValueError(f"a parity maps source names to -1 (odd) or 0 (mixed), got {dict(p)}")
        return Parity(_SOURCES.mask(s for s, v in p.items() if v == -1), _SOURCES.mask(s for s, v in p.items() if v == 0))

    def __getitem__(self, s: str) -> int:
        if _SOURCES.has(self.odd, s):
            return -1
        if _SOURCES.has(self.mixed, s):
            return 0
        raise KeyError(s)

    def __iter__(self):
        return iter(_SOURCES.members(self.odd | self.mixed))

    def __len__(self) -> int:
        return (self.odd | self.mixed).bit_count()

    def __eq__(self, other) -> bool:
        if isinstance(other, Parity):
            return self.odd == other.odd and self.mixed == other.mixed
        return dict(self) == dict(other) if isinstance(other, Mapping) else NotImplemented

    def __hash__(self) -> int:
        """Of the masks' bytes, cached: an int hashes mod 2^61 - 1, so slice bits would collide every 61 (a collision
        only costs lookups: equality decides)."""
        if self._hash is None:
            self._hash = hash(tuple(m.to_bytes((m.bit_length() + 7) // 8, "little") for m in (self.odd, self.mixed)))
        return self._hash

    def __reduce__(self):
        return Parity.of, (dict(self),)

    def __repr__(self) -> str:
        return repr(dict(self))

    def odd_keys(self) -> list[str]:
        """The sources it is odd under."""
        return _SOURCES.members(self.odd)

    def without(self, mask: int) -> "Parity":
        """The parity with the sources of ``mask`` dropped."""
        return Parity(self.odd & ~mask, self.mixed & ~mask)


def par_mul(p: Mapping, q: Mapping) -> Parity:
    """Parity of a product (0 absorbs)."""
    p, q = Parity.of(p), Parity.of(q)
    mixed = p.mixed | q.mixed
    return Parity((p.odd ^ q.odd) & ~mixed, mixed)


def par_merge(p: Mapping, q: Mapping) -> Parity:
    """Parity of a sum: the common parity per source, else mixed."""
    p, q = Parity.of(p), Parity.of(q)
    mixed = p.mixed | q.mixed | (p.odd ^ q.odd)
    return Parity(p.odd & q.odd & ~mixed, mixed)


def par_generic(*ps: Mapping) -> Parity:
    """Parity of a general nonlinear function of the arguments: even only where all are even."""
    mixed = 0
    for p in map(Parity.of, ps):
        mixed |= p.odd | p.mixed
    return Parity(0, mixed)


def par_even(p: Mapping) -> Parity:
    """Parity of f'(x) for an odd function f: odd sources become even, mixed stay mixed."""
    return Parity(0, Parity.of(p).mixed)


def _odd_mask(p: Mapping, q: Mapping) -> int:
    p, q = Parity.of(p), Parity.of(q)
    return (p.odd ^ q.odd) & ~(p.mixed | q.mixed)


def odd_product(p: Mapping, q: Mapping) -> bool:
    """Whether a * b is odd under some source, so that E[a b] = 0 exactly."""
    return bool(_odd_mask(p, q))


def odd_sources(p: Mapping, q: Mapping) -> list[str]:
    return sorted(_SOURCES.members(_odd_mask(p, q)))


def coherent_reason(subject: str, p: Mapping, q: Mapping, pretrained: frozenset) -> str:
    """Why a moment of two operands may be nonzero: the random sources they share, and the pretrained ones they read
    (whose law has no sign symmetry)."""
    def tagged(names):
        return ", ".join("pretrained " * (k in pretrained) + k for k in names)
    shared = [k for k in shared_sources(p, q) if not k.endswith(OWN)]
    held = sorted({k for k in p.keys() | q.keys() if k in pretrained} - set(shared))
    parts = [f"{subject} share {tagged(shared)}"] * bool(shared) + [f"{subject} read {tagged(held)}"] * bool(held)
    return "; ".join(parts) or f"{subject} share no random source (deterministic)"


def zero_mean(name: str, out) -> bool:
    """Whether tensor ``name``'s entries have mean zero at init: odd under a random source's flip, a Gaussian of a
    random matrix (`Primitive.law`), or a sum over growing dims read CLT along one (a `Contraction` of the output: terms
    sharing a nonzero mean would make every dim coherent). The data's flips are not read (`feature_mean`)."""
    records = [c.clt for c in out.contractions if c.op == name and c.of_output]
    return (out.law.get(name) == "gaussian" or bool(records) and all(records)
            or odd_product(without_sources(out.parity[name], out.pretrained), {}))


ZERO, SHARED, UNDECIDED = "zero", "shared", "undecided"


def _data(ts: tuple[Tensor, ...], out) -> dict:
    """The data parity of the product of ``ts``' entries at one coordinate (pretrained sources dropped)."""
    return without_sources(reduce(par_mul, (out.data_parity[t.name] for t in ts), Parity()), out.pretrained)


def feature_mean(t: Tensor, out) -> tuple[str, list[str], tuple[Stated, ...]]:
    """ZERO (and the flips that make it so) where a flip makes ``t``'s entries odd along a feature sum: a random
    source's (`zero_mean`, derived) or, reading only data, a data input's (resting on `INDEPENDENT_DATA`); else
    UNDECIDED (coherent). The last item: the premises the verdict rests on."""
    read, data = out.lineage[t.name].keys(), _data((t,), out)
    flips = [k for k in Parity.of(data).odd_keys() if not k.endswith(OWN)]
    if zero_mean(t.name, out):
        return ZERO, flips, ()
    if odd_product(data, {}) and read <= out.inputs:
        return ZERO, flips, (INDEPENDENT_DATA,)
    return UNDECIDED, sorted(read), ()


def position_mean(ts: tuple[Tensor, ...], out) -> tuple[str, list[str], tuple[Stated, ...]]:
    """How the product of ``ts``' entries at one position is shared across positions. A parameter is one draw every
    position shares, so only data flips decide. ZERO: odd under a sign-symmetric data input (`INDEPENDENT_DATA`) that
    every factor reading it reads position-wise (`InitProvenance.mixed`), so distinct positions are orthogonal. SHARED:
    every input read is such data (a draw's mean, or a mix's common part: an upper bound where independent draws leave
    a fraction, tanh(W x) tanh(V x)). UNDECIDED: an undeclared input (ids, position indices, fixed maps) or none. The
    last item: the premises the verdict rests on."""
    data = _data(ts, out)
    odd = [k for k in Parity.of(data).odd_keys() if k in out.inputs]
    unmixed = [k for k in odd if not any(k in out.mixed[t.name] for t in ts)]
    if unmixed:
        return ZERO, unmixed, (INDEPENDENT_DATA,)
    # through a norm the lineage drops its input; the data parity keeps a symmetric one's key
    read = set().union(*(out.lineage[t.name].keys() for t in ts))
    inputs = sorted((read | {k.removesuffix(OWN) for k in data}) & out.inputs)
    declared = bool(inputs) and all(out.data_parity[k] for k in inputs)
    return SHARED if declared else UNDECIDED, inputs, ()


def record_sum(op, out, over: tuple[Dim, ...], along: tuple[bool, ...], repeated: tuple, mean: tuple) -> None:
    """Records ``op``'s sum of its first input's entries over growing dims ``over`` (a count's too,
    `Primitive.count_dims`; a dim may repeat) as a `Contraction`, coherent (an LLN sum) along the entries of ``over``
    ``along`` marks: ``repeated`` lists per entry the sources read at several coordinates along it, ``mean``
    (`feature_mean`, `position_mean`) how its entries share a mean and the premises a zero one rests on, which a CLT
    verdict carries (`Contraction.premises`)."""
    reading, sources, premises = mean
    coherent = tuple(d for d, on in zip(over, along) if on)
    read = sorted(set().union(*(shared for shared, on in zip(repeated, along) if on)))
    names = "" if coherent == over else " along " + ", ".join(dict.fromkeys(d.name for d in coherent))
    named = ", ".join(sources)
    reason = (f"its entries read {', '.join(read)} at several coordinates{names}" if read else
              f"its positions share a mean or mix of the sign-symmetric data {named}" if coherent and reading == SHARED
              else f"no flip of {named} makes its entries odd" if coherent and named else
              "it reads no source: its entries are not derived to differ across the sum" if coherent else
              "odd under the own values of a source it reads at distinct coordinates" if reading != ZERO else
              f"odd under {named}" if named else "a sum or Gaussian of mean zero at init")
    out.contractions.append(Contraction(op.output.name, op.kind, over, coherent, coherent, reason, lineage=True,
                                        operands=(0,), premises=premises * (coherent != over)))


def _source_lists(*groups):
    """Intern labels together across all operands of one core query."""
    from .defn.scalar import _list
    ids = {}
    return " ".join(_list(ids.setdefault(k, len(ids)) for k in group) for group in groups)


def correlated(t: Tensor, parity: Mapping, shared, out) -> bool:
    """Whether ``t``'s terms differing along a summed axis it reads the sources ``shared`` at several coordinates along
    (`repeated_axes`) may correlate (E[t_i t_j] != 0), so a sum over it is coherent: they share a source or their mean
    is not derived zero (`feature_mean`), unless ``parity`` (``t``'s, as `summed_parity` reads it) is odd under the own
    values of a source ``t`` reads at distinct coordinates along it, which flips t_i and not t_j."""
    read = out.lineage[t.name]
    own = {k.removesuffix(OWN) for k in Parity.of(parity).odd_keys() if k.endswith(OWN)}
    from .defn.init import ask
    if not core.available():
        return True
    zero = feature_mean(t, out)[0] == ZERO
    return ask(f"uncorrelated {int(zero)} {_source_lists(read, own, shared)}") != "1"


def repeated_axes(read: dict, t: Tensor, axes) -> tuple[list[str], ...]:
    """Per summed feature axis of ``t`` (``axes``, `attr_axes`), the sources ``read`` (``t``'s lineage, or one laid out
    as ``t``) reads one entry of at two coordinates differing along it, whatever their other summed coordinates
    (`lineage.repeated_along`)."""
    return tuple(lineage.repeated_along(read, axis, t.dims[axis].extent, tuple(axes)) for axis in axes)


def product_coherence(operands, lineages, parities, axes, out) -> tuple[tuple[bool, ...], tuple[frozenset, ...],
                                                                       frozenset, tuple[bool, ...]]:
    """Per summed axis of a sum of the ``operands``' products (``axes``: (dim, axis) pairs in the one layout of their
    ``lineages``, `attr_axes`), whether it is read coherent: CLT only where the product (``parities``: the operands'
    `summed_parity`, the second's sources `apart` from the first renamed, `apart_read`) stays odd under a source each
    term shares entries with boundedly many others of. Dropped along an axis: the sources read one entry of at two such
    terms (`lineage.repeated_along`), but not those read at boundedly many (`lineage.bounded_along`: a term's flip block
    meets a bounded number of others, so the sum stays CLT) or through reads diluted over at least all the terms
    (`lineage.diluted`: they add at most the CLT size; the oddness is then read with those diluted factors held fixed);
    those no lineage reads (a Gaussian product reads its input only through its Gram); every key of an operand whose
    lineage reads such a shared source its own parity omits (its oddness may rest on a joint flip with it,
    `Bias.init_parity`). Returns per axis whether it is coherent, the sources shared along it and whether it is read CLT
    only through a dilution (`DILUTED_READS`), and the unread sources."""
    read = lineage.merged(lineages)

    def name(key):          # an `apart` key the lineage does not rename reads the source's entries
        k = key.removesuffix(OWN)
        return k if k in read else k.removeprefix(APART)
    unread = frozenset(name(k) for p in parities for k in p if name(k) not in read)
    silent = []
    for t, read_t in zip(operands, lineages):
        keys = {key.removesuffix(OWN) for key in out.parity[t.name]}
        silent.append({k for k in read_t if k.removeprefix(APART) not in keys} - out.inputs)
    free = tuple(axis for _, axis in axes)

    def shared_along(terms, factors, d, axis):
        """The sources ``terms`` shares along ``d``, and whether the product of ``factors`` is coherent along it."""
        shared = frozenset(lineage.repeated_along(terms, axis, d.extent, free)) - lineage.bounded_along(terms, axis)
        dropped = shared | unread
        kept = [par_generic(p) if quiet & shared else {k: v for k, v in p.items() if name(k) not in dropped}
                for p, quiet in zip(factors, silent)]
        return shared, not odd_product(*kept)
    extent = dilution_extent(d for d, _ in axes)
    terms = lineage.undiluted(read, extent) if extent else read

    def factored(p, read_t):    # beside its diluted factors held fixed: even in what only they read, mixed in the rest
        kept = lineage.undiluted(read_t, extent)
        partly = {n for n, pieces in kept.items() if pieces != read_t[n]}
        held = {k: v for k, v in p.items() if name(k) in kept or name(k) not in read_t}
        return {**held, **{k: 0 for n in partly for k in (n, n + OWN)}}
    factors = parities if terms == read else [factored(p, read_t) for p, read_t in zip(parities, lineages)]
    shared, coherent = zip(*(shared_along(terms, factors, d, axis) for d, axis in axes))
    diluted = tuple(not along and terms != read and shared_along(read, parities, d, axis)[1]
                    for along, (d, axis) in zip(coherent, axes))
    return coherent, shared, unread, diluted


def shared_sources(p: Mapping, q: Mapping) -> list[str]:
    """Sources both depend on (non-even in both): what can make E[a b] nonzero."""
    p, q = Parity.of(p), Parity.of(q)
    return sorted(_SOURCES.members((p.odd | p.mixed) & (q.odd | q.mixed)))


def source_mask(names) -> int:
    """The bits of these source names (`Parity.without`)."""
    return _SOURCES.mask(names)


def dilution_extent(dims) -> Fraction:
    """The width exponent a sum over ``dims`` dilutes its terms by (`lineage.diluted`, width-measured): credited only
    where every dim grows along width alone, else 0 (conservative)."""
    dims = tuple(dims)
    return sum((d.size.get("width") for d in dims), Fraction(0)) if all(d.size.axes <= {"width"} for d in dims) \
        else Fraction(0)


def grows(dims) -> bool:
    """Whether some dim grows along a scaling axis (`count_grows`)."""
    return any(count_grows(d.size) for d in dims)


def count_grows(count: Mono) -> bool:
    """Whether a count (of positions, keys, entries) grows along some axis."""
    return any(count.get(axis) > 0 for axis in count.axes)


def kind_of(p: Param) -> str:
    """"nn": both sides grow (a Gaussian matrix); "nf" / "fn": one side grows (initial vectors); "ff";
    "vector": a gain / bias."""
    if not p.is_matrix:
        return "vector"
    return ("n" if grows(p.out_dims) else "f") + ("n" if grows(p.in_dims) else "f")


# ----- init parities and coherence --------------------------------------------------------------

def dims_without(dims, removed) -> tuple:
    """``dims`` less ``removed``, as multisets (a dim held by several summed axes counts once per axis)."""
    left = Counter(removed)
    kept = []
    for d in dims:
        if left[d]:
            left[d] -= 1
        else:
            kept.append(d)
    return tuple(kept)


@dataclass
class Contraction:
    """A sum over growing dims at init (a linear use summing over its growing side, a contract, a feature reduction, a
    mix), its verdict per summed dim: coherent (LLN, size n) or CLT (size sqrt(n)). A dim is read CLT only where any
    two terms whose coordinates differ along it (whatever their other summed coordinates) are uncorrelated, and terms
    sharing a nonzero mean make every dim coherent: Var(sum) <= s^2 prod_coherent n^2 prod_CLT n."""
    op: str                  # output tensor name
    kind: str                # the op kind ("linear", "contract")
    over: tuple[Dim, ...]    # the growing dims it sums over, one per summed axis
    coherent: tuple[Dim, ...]   # those read coherent (the others CLT): a nonempty one makes E[...] possibly nonzero
    engine: tuple[Dim, ...]  # those the engine's forward rule reads coherent: the derived ones by default
                             # (Assumptions.init_coherent), or every one of contract(a, a)
    reason: str
    self_contraction: bool = False   # contract(a, a): the engine reads its diagonal whatever init_coherent says
    lineage: bool = False            # the verdict reads the operands' lineages (`apart`), not only their parities
    operands: tuple[int, ...] = (0, 1)  # the op's inputs it sums the products of (a coherent verdict covers them)
    of_output: bool = True           # the sum is the op's output (False: an intermediate, e.g. delta_rule's scores)
    diluted: tuple[Dim, ...] = ()    # dims read CLT only through a diluted read (`product_coherence`, `DILUTED_READS`)
    premises: tuple = ()             # the Stated its CLT dims rest on (a data flip's `INDEPENDENT_DATA`; none: derived)

    @property
    def clt(self) -> tuple[Dim, ...]:
        """The summed dims read CLT (``over`` less ``coherent``, a dim counted once per axis)."""
        return dims_without(self.over, self.coherent)

    def __str__(self) -> str:
        def verdict(coherent):
            return ("coherent (LLN)" if not dims_without(self.over, coherent) else "independent (CLT)" if not coherent
                    else "coherent along " + ", ".join(d.name for d in coherent) + ", else CLT")
        flag = "" if Counter(self.coherent) == Counter(self.engine) else "   <-- engine assumes " + verdict(self.engine)
        return f"{self.op:14s} {self.kind:8s} {verdict(self.coherent):18s} {self.reason}{flag}"


@dataclass
class InitProvenance:
    parity: dict[str, Parity] = field(default_factory=dict)          # tensor -> parity at init
    data_parity: dict[str, Parity] = field(default_factory=dict)     # tensor -> parity with the data's flips too
    transposes: dict[str, set] = field(default_factory=dict)         # tensor -> W^T products it depends on
    lineage: dict[str, dict] = field(default_factory=dict)           # tensor -> the source entries it reads (`lineage`)
    contractions: list[Contraction] = field(default_factory=list)
    zdot: dict[str, tuple[str, ...]] = field(default_factory=dict)   # W x products with a W^T input (TP's Z-dot): the
                                                                     # vectors fed to W's other side
    pretrained: frozenset = frozenset()                              # pretrained parameters (rows not independent)
    reread: frozenset = frozenset()     # parameters whose entries more than one read sees (`reread_params`)
    inputs: frozenset = frozenset()                                  # graph inputs (sources of the data law)
    law: dict[str, str] = field(default_factory=dict)                # tensor -> its law at init, if known (`Primitive.law`)
    zero: frozenset = frozenset()                                    # parameters exactly zero at init (`zero_params`)
    fixed: frozenset = frozenset()                                   # parameters of no growing dim (fixed-size draws)
    mixed: dict[str, frozenset] = field(default_factory=dict)        # tensor -> inputs it reads across positions
    deterministic: frozenset = frozenset()  # tensors fixed at init: zero, or of such by an op adding no lineage
                                            # source and reading no random parameter (dropout masks are not read)
    zeros: frozenset = frozenset()          # tensors exactly zero at init (`onset.zero_at_init`)
    reads: dict[str, frozenset] = field(default_factory=dict)        # tensor -> the graph inputs it reads (by edges)
    writes: dict[str, dict] = field(default_factory=dict)            # stream -> the sources every layer writes into it
    unsettled: dict[str, list] = field(default_factory=dict)         # stream -> sources still changing at SWEEP_BUDGET
    moving: list = field(default_factory=list)                       # sources whose parity still changes then

    @property
    def undetermined(self) -> frozenset:
        """Every unsettled source: any tensor may read it (by graph edges or W^T feeds)."""
        return frozenset(k for keys in self.unsettled.values() for k in keys)


@dataclass
class Sweep:
    """The state of `init_provenance` a primitive's `init_parity` and `lineage` read and extend: the result so far, the
    vectors fed to each weight (by (parameter, transposed use)), and the current op's transpose history (the W^T
    products its inputs depend on; a rule adds its own use)."""
    out: InitProvenance
    fed: dict[tuple, list[Tensor]] = field(default_factory=dict)
    hist: set = field(default_factory=set)
    data: bool = False      # the data-parity shadow: the data's flips alone, every parameter one fixed draw


def zero_params(graph: Graph, init: dict) -> frozenset:
    """The parameters exactly zero at init: zero-initialised or given "zero" (`derive`'s ``init``), not pretrained."""
    def compute():
        return frozenset(name for name, p in graph.params.items() if _zero(p, init))

    # Only the enclosing snapshot is immutable. Explicit overrides can change between calls.
    memo = _memo.get()
    if memo is not None and init is memo["init"]:
        return once_in_scope("zero params", id(graph), graph, compute, attrs=False)
    return compute()


def _zero(p: Param, init: dict) -> bool:
    return (p.zero_init or init.get(p.name) == "zero") and not p.pretrained


_memo: ContextVar[dict | None] = ContextVar("provenance_memo", default=None)


def zero_at_init(p: Param) -> bool:
    """Whether ``p`` is exactly zero at init (`zero_params`, with the enclosing `memoized`'s ``init``)."""
    return _zero(p, (_memo.get() or {}).get("init", {}))


def drawn(p: Param) -> bool:
    """Whether ``p``'s init is an i.i.d. zero-mean draw: not a constant or a module's kept tensor (`init_law.base_law`)."""
    return p.init_law in (None, "normal")


def memoized_state() -> dict | None:
    """The enclosing `memoized`'s state (its ``init``: a zero set the rules read without an argument), or None."""
    return _memo.get()


@contextmanager
def scoped(init: dict):
    """`memoized` at ``init`` unless a scope at that zero set is open (its memo reused)."""
    state = _memo.get()
    if state is not None and state["init"] == init:
        yield
        return
    with memoized(init):
        yield


def zero_set(d) -> dict:
    """The zero set derivation ``d`` was derived under (`derive`'s ``init``; an evaluation's own,
    `Derivation.evaluated_zero`)."""
    return d.derived_with[1] if d.derived_with else d.evaluated_zero


@contextmanager
def memoized(init: dict):
    """Within it (one derive, the graph unchanged), `init_provenance` and `correlated_operands` run once per graph, for
    the parameters ``init`` zeroes. Op attributes are frozen inside it (`refreshing` checks only those a refresh writes);
    its memos (`once_in_scope`) hold their keys' objects, per-ray `Graph.along` copies included, until it exits."""
    token = _memo.set({"init": MappingProxyType(dict(init))})
    try:
        yield
    finally:
        _memo.reset(token)


def mark_read(memo: dict, kept) -> None:
    """Record that a memo of the open `memoized` scope (``memo``, its state) reads ``kept`` (a graph, op or tensor),
    kept so its id is not reused: `refreshing` then checks every refresh of a graph holding it."""
    memo.setdefault("read", {})[id(kept)] = kept


def once_in_scope(name: str, key, kept, compute, attrs: bool = True):
    """``compute()`` once per ``name`` and ``key`` within the open `memoized` scope; ``kept``, the object ``key``'s
    id names, is read (`mark_read`) where ``compute`` reads op attributes (``attrs``)."""
    memo = _memo.get()
    if memo is None:
        return compute()
    held = memo.setdefault(name, {})
    if key not in held:
        if attrs:
            mark_read(memo, kept)
        held[key] = compute(), kept
    return held[key][0]


@contextmanager
def refreshing(graph: Graph, attrs: tuple[str, ...]):
    """A refresh of ``graph``'s op attributes ``attrs``: once the open `memoized` scope's memos read the graph or one
    of its ops or tensors (`mark_read`), assuming them unchanged, it must leave those attributes as it found them."""
    memo = _memo.get()
    seen = {} if memo is None else memo.get("read", {})
    if id(graph) not in seen and not any(id(x) in seen for op in graph.ops for x in (op, op.output, *op.inputs)):
        yield
        return
    before = _held_attrs(graph, attrs)
    yield
    _refreshed(graph, attrs, before)


def _held_attrs(graph: Graph, attrs: tuple[str, ...]) -> list[dict]:
    return [{a: op.attrs[a] for a in attrs if a in op.attrs} for op in graph.ops]


def _refreshed(graph: Graph, attrs: tuple[str, ...], before: list[dict]) -> None:
    """Refuse a refresh that left ``graph``'s op attributes ``attrs`` other than ``before`` (`refreshing`)."""
    if _held_attrs(graph, attrs) != before:
        raise RuntimeError(f"a refresh changed the ops' {', '.join(attrs)} inside a memoized derive that read them")


def _cached(kind: str, graph: Graph, init: dict | None, compute):
    """``compute(init)`` once per kind, graph and zero set. ``init`` None: the enclosing `memoized`'s; outside one, the
    graph's declared zero set (no derive's overrides: a consumer of a derivation opens its scope, `scoped`)."""
    memo = _memo.get()
    if init is None:
        init = {} if memo is None else memo["init"]
    if memo is None:
        return compute(init)
    mark_read(memo, graph)
    key = (kind, id(graph), zero_params(graph, init), core.available())
    if key not in memo:
        memo[key] = (graph, compute(init))          # the graph is kept so its id is not reused
    return memo[key][1]


def cached(kind: tuple, graph: Graph, compute):
    """``compute()`` once per ``kind``, graph and enclosing `memoized`'s zero set (outside one: every time)."""
    return _cached(kind, graph, None, lambda _: compute())


def init_provenance(graph: Graph, init: dict | None = None) -> InitProvenance:
    """Parities and lineages of every tensor at init (`Primitive.init_parity`, `Primitive.lineage`; ``init``: `derive`'s,
    default the enclosing `memoized`'s) and the coherence of every growing contraction. A graph input is a source of its
    lineage only; a zero-init matrix is the source its updates build. A stream's start also carries what its other layers
    wrote, swept to a fixed point (`_layers`)."""
    out = _cached("init", graph, init, lambda given: _init_provenance(graph, zero_params(graph, given)))
    _refuse_undetermined(out)
    return out


SWEEP_BUDGET = 16           # sweeps a stream's lineage gets to settle in (the zoo needs at most 3, a half-stream
                            # rotation by d/16 7); what still changes is undetermined


def _init_provenance(graph: Graph, zero: frozenset) -> InitProvenance:
    from . import onset                     # cycle: onset reads provenance
    from .roles import blocks
    graph = graph.executed()                # a stream start read after its block is its final stream
    zeros = frozenset(name for name, flag in onset.zero_at_init(graph, zero)[1].items() if flag)
    streams = blocks(graph)
    local = {name: local_sources(graph, block) for name, block in streams.items()}
    written: dict[str, tuple[dict, dict, dict]] = {}
    mixed = _position_mixed(graph, streams)
    for sweeps in range(SWEEP_BUDGET + 1):  # monotone over pieces the graph's own fractions form: finite, but a roll
        out = _sweep(graph, written, zero, zeros, mixed)    # of the stream moves one feature per sweep
        settled = {name: _layers(block, out, local[name]) for name, block in streams.items()}
        if settled == written or sweeps == SWEEP_BUDGET:
            changed = {} if settled == written else {
                name: [_changed(before, after) for before, after in zip(written[name], settled[name])]
                for name in streams}
            out.moving = sorted({k for parity, _, data in changed.values() for k in parity | data})
            out.unsettled = {name: sorted(lin) for name, (_, lin, _) in changed.items() if lin}
            out.writes = {name: without_sources(lineage.merged(out.lineage[t.name] for op in block.ops
                                                               if op.stream_role == "update"
                                                               for t in op.inputs[1:]), local[name])
                          for name, block in streams.items()}
            out.reads = _reads(graph, streams, out.deterministic)
            return out
        written = settled


def _reads(graph: Graph, streams: dict, deterministic: frozenset) -> dict[str, frozenset]:
    """The graph inputs each tensor reads at init by graph edges (none through a tensor deterministic at init, e.g. a
    zero-init map), a stream's start also those its other layers write (a fixed point: the sets only grow)."""
    reads = {t.name: frozenset({t.name}) for t in graph.tensors.values() if t.producer is None}
    layers: dict[str, frozenset] = {}
    while True:
        for op in graph.ops:
            reads[op.output.name] = frozenset() if op.output.name in deterministic else frozenset().union(
                layers.get(op.output.name, frozenset()), *(reads[t.name] for t in op.inputs))
        settled = {name: reads[block.output.name] for name, block in streams.items()}
        if settled == layers:
            return reads
        layers = settled


def _changed(before: dict, after: dict) -> set[str]:
    """The sources whose entry a sweep changed."""
    return {k.removesuffix(OWN) for k in before.keys() | after.keys() if before.get(k) != after.get(k)}


def _refuse_undetermined(out: InitProvenance) -> None:
    """Raise where the sweep budget left a verdict undetermined: a parity still changing (every verdict reads parities;
    argued to settle within two sweeps, not proved), or a contraction read through `apart`'s lineage while a source
    does not settle (it can reach any tensor, by graph edges or W^T feeds; more entries can turn either verdict)."""
    if out.moving:
        raise DerivationError(f"init parities of {', '.join(out.moving)} do not settle within {SWEEP_BUDGET} sweeps: "
                              "the derivation's coherence verdicts are undetermined")
    c = next((c for c in out.contractions if c.lineage), None) if out.undetermined else None
    if c is not None:
        raise DerivationError(f"lineage of stream {', '.join(sorted(out.unsettled))} does not settle within "
                              f"{SWEEP_BUDGET} sweeps: sources {', '.join(sorted(out.undetermined))} undetermined, "
                              f"which {c.op}'s coherence may read")


def local_sources(graph: Graph, block) -> set[str]:
    """The block's own parameters: a copy per layer, each a source of its own (not depth-tied, not read outside)."""
    inside = {id(op) for op in block.ops}
    outside = {op.param.name for op in graph.ops if op.param is not None and id(op) not in inside}
    return {op.param.name for op in block.ops if op.param is not None} - graph.depth_tied - outside


def _layers(block, out: InitProvenance, local: set[str]) -> tuple[dict, dict, dict]:
    """The parity, lineage and data parity the block's stream carries from its other layers: its output's, without the
    block's own parameters."""
    name = block.output.name
    return tuple(without_sources(d[name], local) for d in (out.parity, out.lineage, out.data_parity))


def _position_mixed(graph: Graph, streams: dict) -> dict[str, frozenset]:
    """The graph inputs each tensor reads across positions: through an op not position-wise (`PositionMap.rows` None:
    it reads another position, or declares no map), a stream's start carrying its layers' (a fixed point)."""
    from .index_maps import position_map
    carried: dict[str, tuple[frozenset, frozenset]] = {}
    while True:
        reads = {t.name: frozenset((t.name,)) for t in graph.tensors.values() if t.producer is None}
        mixed = dict.fromkeys(reads, frozenset())
        for op in graph.ops:
            read, mix = carried.get(op.output.name, (frozenset(), frozenset()))
            reads[op.output.name] = read.union(*(reads[t.name] for t in op.inputs))
            mixed[op.output.name] = (reads[op.output.name] if position_map(op).rows is None
                                     else mix.union(*(mixed[t.name] for t in op.inputs)))
        settled = {name: (reads[block.output.name], mixed[block.output.name]) for name, block in streams.items()}
        if settled == carried:
            return mixed
        carried = settled


def _sweep(graph: Graph, written: dict[str, tuple[dict, dict, dict]], zero: frozenset,
           zeros: frozenset, mixed: dict[str, frozenset]) -> InitProvenance:
    """One sweep of `init_provenance`, each stream's start also reading ``written`` (by stream name). The data parity
    runs the same `init_parity` rules on a shadow sweep sharing the rest of the state (its verdicts are dropped)."""
    from .primitives import differs_at_init, of
    out = InitProvenance(pretrained=frozenset(name for name, p in graph.params.items() if p.pretrained), zero=zero,
                         reread=reread_params(graph),
                         inputs=frozenset(t.name for t in graph.tensors.values() if t.producer is None),
                         fixed=frozenset(name for name, p in graph.params.items() if not grows(p.shape)),
                         mixed=mixed, zeros=zeros)
    deterministic = set(zeros)
    par, data, trans, lin = out.parity, out.data_parity, out.transposes, out.lineage
    sweep, shadow = Sweep(out), Sweep(replace(out, parity=data, contractions=[], zdot={}), data=True)
    for t in graph.tensors.values():
        if t.producer is None:
            par[t.name], trans[t.name], lin[t.name] = Parity(), set(), lineage.source(t.name, t.dims)
            data[t.name] = source(t.name) if _symmetric(t) else Parity()
            if grows(t.dims) and not is_lookup_input(t):    # i.i.d. data coordinates (INDEPENDENT_DATA): an LLN norm
                out.law[t.name] = "steady"
    for op in graph.ops:
        hist = set().union(*(trans[t.name] for t in op.inputs)) if op.inputs else set()
        sweep.hist, shadow.hist = hist, set(hist)
        layers_parity, layers_lineage, layers_data = written.get(op.output.name, (None, {}, None))
        for s, parities, layers in ((sweep, par, layers_parity), (shadow, data, layers_data)):
            parity = Parity.of(of(op).init_parity(op, [parities[t.name] for t in op.inputs], s))
            parities[op.output.name] = parity if layers is None else par_merge(parity, layers)
        trans[op.output.name] = sweep.hist
        law = of(op).law(op, [out.law.get(t.name) for t in op.inputs], sweep)
        if law is not None and layers_parity is None:          # a stream also holds its other layers' writes
            out.law[op.output.name] = law
        lin[op.output.name] = lineage.merged([of(op).lineage(op, summed_reads(op, [lin[t.name] for t in op.inputs]),
                                                             sweep), layers_lineage])
        # ``zero`` also holds derive's init overrides, which `differs_at_init` (graph-level zero_init only) misses
        random_param = op.param is not None and op.param.name not in zero and differs_at_init(op)
        if (not layers_lineage and not random_param and all(t.name in deterministic for t in op.inputs)
                and not of(op).lineage(op, [{} for _ in op.inputs], sweep)):
            deterministic.add(op.output.name)
    out.deterministic = frozenset(deterministic)
    return out


def summed_reads(op, ins: list[dict]) -> list[dict]:
    """``ins`` (``op``'s inputs' lineages) as its output reads them where it sums over growing dims into no growing dim:
    the sources an input holding every such summed axis reads at distinct entries along them (`lineage.repeated_along`,
    its inputs of one layout together) are read only through that fixed number of sums (`lineage.diluted`)."""
    from . import rules
    from .primitives import of
    from .primitives.base import Sums
    if of(op).sums is Sums.NONE or grows(op.output.dims):
        return ins
    links = [ends for ends in rules.summed_links(op) if grows((rules.slot_dim(op, ends[0]),))]
    if not links or grows(rules.unanchored_summed_dims(op)):
        return ins
    extent = dilution_extent(rules.slot_dim(op, ends[0]) for ends in links)
    if not extent:
        return ins
    held = {i: tuple(next((end[2] for end in ends if end[:2] == ("in", i)), None) for ends in links)
            for i in range(len(ins))}
    summing = {i: (op.inputs[i].dims, axes) for i, axes in held.items() if None not in axes}
    repeated = set()
    for dims, axes in set(summing.values()):
        read = lineage.merged(ins[i] for i, layout in summing.items() if layout == (dims, axes))
        repeated.update(name for axis in axes
                        for name in lineage.repeated_along(read, axis, dims[axis].extent, axes))
    return [lineage.diluted(l, l.keys() - repeated, extent) if i in summing else l for i, l in enumerate(ins)]


def _symmetric(t: Tensor) -> bool:
    """Whether graph input ``t``'s law is declared sign-symmetric (`INDEPENDENT_DATA`): dense data features."""
    return t.encoding == DENSE and t.origin == "data"


def reread_params(graph: Graph) -> frozenset:
    """The parameters whose entries more than one read sees: shared by every layer (`Graph.tie_depth`), or read by ops
    whose slices (``param_slice``, None: all of it) overlap; disjoint slices of one parameter are different entries."""
    slices: dict[str, list] = {}
    for op in graph.ops:
        if op.param is not None:
            slices.setdefault(op.param.name, []).append(op.attrs.get("param_slice") or (0, 1))
    overlapping = {name for name, parts in slices.items()
                   if any(a[0] < b[1] and b[0] < a[1] for i, a in enumerate(parts) for b in parts[i + 1:])}
    return frozenset(overlapping | graph.depth_tied)


def source(name: str) -> Parity:
    """Parity of a random init object: odd under flipping it (key ``name``: the exact symmetry, which propagates
    through everything computed from it) and under flipping its own values only (key ``name~``). In the
    infinite-width limit the Gaussian part Z-hat^{Wx} of a product with a two-sided growing W is a leaf of W's
    Gaussian family, whose joint law depends on its inputs only through deterministic Gram entries E[x x'] (not on
    x's coordinates; Z-hat^{Wx} need not be independent of x: for x = phi(Z-hat^{Wh}), Cov(Z-hat^{Wx}, Z-hat^{Wh}) =
    E[h x]). So the own-values flip of a source K != W fixes every W-leaf, and that of W negates all of them; both
    preserve the joint law, and the own-values flip does not pass through such products (`init_provenance`). Both
    keys are symmetries of the limit; a moment odd under either is exactly zero there."""
    return Parity(_SOURCES.mask((name, name + OWN)))


def without_own(p: Mapping) -> Parity:
    """The parity with its own-values keys dropped (what a Gaussian product W x keeps of x)."""
    return Parity.of(p).without(_SOURCES.marked)


def own_mixed(p: Mapping) -> Parity:
    """The parity with its odd own-values keys mixed: a part added alike at several coordinates (a broadcast draw) is
    flipped by no one coordinate's own values. Also a sum's over a growing dim, CLT or coherent: a source's flip maps it
    to plus or minus itself exactly, so it keeps its terms' exact keys."""
    p = Parity.of(p)
    own = p.odd & _SOURCES.marked
    return Parity(p.odd & ~own, p.mixed | own)


def without_fixed(parity: Mapping, out: InitProvenance) -> Parity:
    """The part of ``parity`` that can zero a sum over a growing dim: a fixed-size parameter is one draw shared by every
    term (whatever reshapes or broadcasts follow), so a part odd under it keeps a nonzero mean for that draw. Only
    those are dropped: a growing source is kept even when the sum's dims do not name it (a reshape renames dims), and
    keys of other sources are always kept (conservative: CLT)."""
    return Parity.of(parity).without(source_mask(k for s in out.fixed for k in (s, s + OWN)))


def summed_parity(parity: Mapping, out: InitProvenance) -> Parity:
    """An operand's parity as a coherence verdict over a growing dim reads it: without its pretrained sources (their
    sign flip is no symmetry of their law) and its fixed-size ones (`without_fixed`)."""
    return without_fixed(without_sources(parity, out.pretrained), out)


def zdot_parity(fed: Mapping, x: Mapping, fed_leaf: Mapping) -> Parity:
    """Parity of a Z-dot term of W x (x passed through W^T): sum_f f E[dZ^x / dZ-hat^{W^T f}], a fed vector f times a
    coefficient that flips with x and with the Gaussian Z-hat^{W^T f} (parity ``fed_leaf``). Under an exact flip this is
    x's parity times W's (as the Gaussian part); under an own-values flip it is f's times x's, which the fed vector's
    parity alone would miss."""
    return par_mul(par_mul(fed, x), fed_leaf)


def init_coherence(graph: Graph, init: dict | None = None) -> list[Contraction]:
    return init_provenance(graph, init).contractions


# ----- lineage: which source entries each tensor reads, coordinate by coordinate --------------------------------------

PROJECTION_MOMENTS = Stated(
    "conditional projection moments",
    "Given the input, fresh symmetric projection rows have the declared variance and bounded kurtosis; "
    "their row-average squared norm has relative variance O(1/row count), giving the conditional "
    "Chebyshev and Paley-Zygmund floors. For a growing fan with an index without broadcast sources its mean square "
    "concentrates conditional on the retained norm sources (no other common random scale). "
    "At that limit uncorrelated queries of a random matrix have independent Gaussian images; "
    "across C uncorrelated uses, pair contributions are O(C²/fan-in). These stochastic laws, "
    "the slice and flip symmetries and the STREAM_MEAN_RETENTION transport estimates are premises, "
    "not consequences of growth.")


INDEPENDENT_DATA = Stated(
    "independent data coordinates",
    "operands an op reads as independent that read distinct graph inputs, or one graph input at distinct coordinates "
    "(e.g. the halves of a rotation), are taken as independent; a dense data input's coordinates are independent and "
    "sign-symmetric (its law unchanged by a flip), so an odd map of it, summed, keeps mean zero (ids, fixed maps and "
    "non-odd maps of data may share a mean and are read coherent): a property of the data law, not derived")

PRETRAINED_SOURCES = Stated(
    "pretrained weights as sources",
    "a pretrained weight's output is read as a source of its own, independent of what its input does not read: exact "
    "for its random init part; its grown part (`Graph.freeze`: built from pretraining's inputs and output gradients "
    "at the weight) is taken to add no correlation with the other operand, which the engine's model of it (a size "
    "and an alignment with its own inputs) does not determine")


def opposite_in(a: Parity, b: Parity, local: set[str] | None = None) -> bool:
    """Restrict the candidate flips, never the seen sets: a mixed occurrence also blocks a flip."""
    from .defn.init import ask
    if not core.available():
        return False

    def candidates(p):
        return (k for k in p.odd_keys() if local is None or k in local)

    return ask("opposite " + _source_lists(candidates(a), a, candidates(b), b)) == "1"


def distinct_uses(p: lineage.Piece, q: lineage.Piece) -> bool:
    """Whether two pieces read independent uses of one matrix: in the width limit its Gaussian products W x and W y
    with E[x y] = 0 there (an odd product, `source`) are independent; over a fixed summed side or of a pretrained
    matrix (``via`` None) they stay dependent (E[(w.x)^2 (w.y)^2] carries (x.y)^2; its rows are not independent)."""
    if p.via is None or q.via is None:
        return False
    return opposite_in(Parity.of(dict(p.via)), Parity.of(dict(q.via)))


def met_sources(a: Tensor, b: Tensor, la: dict, lb: dict) -> list[str]:
    """The sources tensors ``a`` and ``b`` (lineages ``la``, ``lb``) read one entry of at one coordinate (of different
    dims: at any)."""
    if a.dims != b.dims:
        la, lb = lineage.spread(la, ()), lineage.spread(lb, ())
    return sorted(name for name in la.keys() & lb.keys()
                  if any(lineage.meet(p, q) and not distinct_uses(p, q) for p, q in product(la[name], lb[name])))


APART = "other entries of "


def apart(a: Tensor, b: Tensor, pb: dict, out: InitProvenance) -> dict:
    """``b``'s parity ``pb`` with each random source that ``a`` and ``b`` both read but never at one coordinate renamed:
    at each coordinate, flipping the entries of it that ``a`` reads is an init symmetry that fixes ``b`` (the rows of a
    packed projection), so a moment of the two is odd where ``a`` or ``b`` is odd in that source. A pretrained
    weight's rows are not independent: it is never renamed."""
    distinct = _apart_sources(a, b, out)
    return {(APART + k if k.removesuffix(OWN) in distinct else k): v for k, v in pb.items()}


def _apart_sources(a: Tensor, b: Tensor, out: InitProvenance) -> set[str]:
    """The random sources ``a`` and ``b`` both read but never at one coordinate (`apart`)."""
    la, lb = out.lineage[a.name], out.lineage[b.name]
    return (la.keys() & lb.keys()) - set(met_sources(a, b, la, lb)) - out.pretrained


def apart_read(a: Tensor, b: Tensor, out: InitProvenance) -> dict:
    """``b``'s lineage with the sources `apart` renames in its parity renamed alike where ``a`` and ``b`` read disjoint
    entries of them (`lineage.read_overlap`): a flip of the entries one reads then never touches the other's."""
    la, lb = out.lineage[a.name], out.lineage[b.name]
    disjoint = {k for k in _apart_sources(a, b, out)
                if not any(lineage.read_overlap(p, q) for p in la[k] for q in lb[k])}
    return {APART + k if k in disjoint else k: pieces for k, pieces in lb.items()}


NONCANCELLING = Stated(
    "correlated operands do not cancel",
    "ops reading operands that share a source as independent (`provenance.correlated_operands`): a sum's or "
    "product's exponent is read as not cancelling at leading order (a sum's the larger, a product's the sum); an "
    "average keeps its exponent over a fixed count or under random weights (a convex bound), over a growing one it is "
    "read coherent (`COHERENT_AVERAGE`); every constant read from their independence rejects, but the init moment of "
    "a scalar function of one Gaussian tensor (`scalar_maps`)")

DILUTED_READS = Stated(
    "diluted reads do not saturate",
    "contractions read CLT along dims whose terms meet only through a source one operand reads through a fixed number "
    "of sums over n growing terms (`lineage.diluted`): one source entry moves those sums by O(n^-1/2) relative, and "
    "every function of them on the way to the product likewise only where those functions neither saturate nor cancel "
    "(a relative derivative O(1)); not derived from the graph")

GIVEN_INPUT = Stated(
    "operands read given their shared input",
    "ops whose rules read two operands given an input both read only through its norm, a fixed-size input of random "
    "maps (`Dependence.given_input`, `lineage.normed`): their marginal moments carry that norm's spread, which is not "
    "derived (a self-score's E|x|^4 / E[|x|^2]^2, 1 + 2/k for Gaussian x of k features; an attention's covariance of "
    "its weights with its values' norms); over a fixed count of positions, also their meeting across positions "
    "through x_s . x_s', an O(1) constant that depends on the count")

UNCORRELATED_COORDINATES = Stated(
    "operand coordinates uncorrelated",
    "ops reading an operand's coordinates along a fixed dim as uncorrelated where its lineage reads one source entry "
    "at several of them, or no flip makes them odd so they may share a nonzero mean (`Dependence.uncorrelated`): a "
    "rotation of each pair keeps them uncorrelated, a copy or a shared mean does not (k copies multiply a "
    "contraction's second moment by k); lineage cannot tell them apart, so it is stated unless a sign flip certifies "
    "the coordinates uncorrelated (`measurable.uncorrelated_along`)")


def noncancelling(found: list[Correlated]) -> Stated:
    """NONCANCELLING for the ops ``found`` whose exponents it covers."""
    return replace(NONCANCELLING, at=tuple(dict.fromkeys(c.op for c in found if c.premised)))


@dataclass(frozen=True)
class Correlated:
    """An op whose rules read a dependence of its operands as absent (``reason``) through ``sources``. ``derived``: its
    exponents account for it (a coherent contraction or average); ``growing``: the axes the count it averages them
    over grows along (a coherent average, `COHERENT_AVERAGE`); ``uncorrelated``: their cross moments vanish (a product
    odd under a source flip; an own-value flip is a symmetry of the width limit only), so a sum of their second moments
    (`Dependence.sum`) holds. ``issue``: what its reading leaves undetermined, reported with the derivation;
    ``repeated_ids``: through ids that may repeat, whose Gram stays Theta(1) where the values do not decorrelate
    (value_independence 0), which settles it; ``logits``: an across meeting's `Dependence.logits`, over ``count``;
    ``across``: a meeting only across positions (not at the same ones); ``overlap``: the structural contribution to
    P^1/2 (finite-count noise separate), even for a same-coordinate meeting; None where not derived (`overlap.decide`).
    ``along``: (operand, dim) read as uncorrelated along that dim; ``law_mean``: averaged terms sharing a possible mean
    (`Dependence.means`), carried by the op's `Dependence.across_moment` rule through its inputs' law rho
    (`graph.LAW_RHO`)."""
    op: str
    kind: str
    reason: str
    sources: tuple[str, ...] = ()
    derived: bool = False
    growing: tuple[str, ...] = ()
    uncorrelated: bool = False
    issue: str | None = None
    repeated_ids: bool = False
    logits: str | None = None
    count: Mono | None = None
    across: bool = False
    law_mean: bool = False
    overlap: Mono | None = None
    along: tuple[int, str] | None = None
    cancels: bool = False     # its output is identically zero: NONCANCELLING fails
    incomplete: bool = False  # nominal cancellation or budget overflow, not a proof of zero

    @property
    def premised(self) -> bool:
        """Whether its exponents rest on NONCANCELLING."""
        return (not self.derived or self.growing) and not self.cancels

    def __str__(self) -> str:
        return f"{self.op}: {self.kind} {self.reason}"

    def refusal(self, what: str) -> str:
        return f"{self}: its {what} has no rule for correlated operands"


def _dim_names(dims) -> str:
    return ", ".join(d.name for d in dims)


def _names(sources) -> str:
    return ", ".join(map(repr, sources))


def without_sources(parity: dict, names: set | frozenset) -> dict:
    """``parity`` with the keys of ``names`` dropped (a pretrained weight's sign flip is no symmetry of its law)."""
    return {k: v for k, v in parity.items() if k.removesuffix(OWN) not in names}


@structural.scope()
def correlated_operands(graph: Graph, init: dict | None = None) -> tuple[list[Correlated], tuple[Stated, ...]]:
    """The ops whose rules read a dependence of their operands as absent (`Primitive.dependence`, the contractions
    `init_coherence` derives coherent), and the assumptions their exponents and the other operands rest on (``init``:
    as for `init_provenance`). A contraction reads every entry of its operands' sources (`lineage.spread`): an
    attention whose scores read its values is correlated even over a growing contracted dim (a deliberate
    over-approximation). Every consumer of these records reads the operands at init, where a deterministic operand
    (`InitProvenance.deterministic`: a zero-init map, zero-init queries' uniform softmax weights) meets nothing; in
    training they meet through the ops' change rules (`Assumptions.activation_alignment`, aligned by default)."""
    return _cached("correlated", graph, init, lambda given: _correlated_operands(graph, given))


def _correlated_operands(graph: Graph, init: dict) -> tuple[list[Correlated], tuple[Stated, ...]]:
    from . import affine_lineage, measurable        # cycle: both read provenance
    from .primitives import of
    graph = graph.executed()                # a stream start read after its block is its final stream
    from .defn.signed_reads import zero_values
    zeros = zero_values(graph)
    prov = init_provenance(graph, init)
    facts = measurable.analyse(graph, init)
    lineages, pretrained, inputs = prov.lineage, prov.pretrained, prov.inputs

    found, stated, given, rotated, gram = [], [], [], [], []
    overlaps = None
    contracted = {}
    for c in prov.contractions:
        if c.coherent and not c.clt:
            contracted.setdefault(c.op, set()).update(c.operands)
    pending = {}
    for op in graph.canonical_ops():
        first = len(found)
        dependence = of(op).dependence(op)
        coherent = contracted.get(op.output.name, set())
        averaged = dependence.averaged if dependence.weights is None or dependence.weights in prov.zero else None
        growing = () if averaged is None else tuple(sorted(a for a in averaged.axes if averaged.get(a) > 0))

        def record(reason, sources, **kw):
            if growing:     # read coherent (`COHERENT_AVERAGE`): the exponent derives, its constant does not
                reason += (f", averaged over a count growing along {', '.join(growing)}: read as a coherent (LLN) sum "
                           "whose size, the operands' cross moment, is a statistic of the data and init laws")
            found.append(Correlated(op.output.name, op.kind, reason, tuple(sources), derived=bool(growing),
                                    growing=growing, **kw))
        met_pairs = {}                      # pair -> its record in found
        for i, j in dependence.pairs:
            if {i, j} <= coherent:          # read as a coherent sum, not as independent operands: its own record
                continue
            a, b = op.inputs[i], op.inputs[j]
            if {a.name, b.name} & prov.deterministic:
                continue                    # a deterministic operand meets nothing at init
            la, lb = (lineage.unnormed(lineages[t.name]) if dependence.given_input else lineages[t.name]
                      for t in (a, b))
            if pretrained & (la.keys() | lb.keys()):
                stated.append(PRETRAINED_SOURCES)
            met = met_sources(a, b, la, lb)
            through_norm = sorted(set(met_sources(a, b, lineages[a.name], lineages[b.name])) - set(met))
            if through_norm:
                given.append((op.output.name, _names(through_norm)))
            coupled = sorted(name for name in la.keys() & lb.keys() if any(p.coupled for p in la[name] | lb[name]))
            unknown = sorted(prov.undetermined)
            if met or coupled or unknown:
                but = (f"both read {_names(met)} at the same coordinates" if met else
                       f"both read {_names(coupled)} within one group a fixed-size statistic couples" if coupled else
                       f"they read {_names(unknown)}, which do not settle within {SWEEP_BUDGET} sweeps")
                odd = not unknown and odd_product(without_sources(prov.parity[a.name], pretrained),
                                                  without_sources(apart(a, b, prov.parity[b.name], prov), pretrained))
                record(f"reads {a.name} and {b.name} as independent at init, but {but}",
                       sorted(set(met or coupled) | set(unknown)), uncorrelated=odd,
                       cancels=op.output.name in zeros)
                if core.available() and op.output.name not in zeros:
                    pending[len(found) - 1] = op.output
                met_pairs[i, j] = len(found) - 1
            elif inputs & la.keys() and inputs & lb.keys():
                stated.append(INDEPENDENT_DATA)
        for i, j in dependence.across if growing else ():
            a, b = op.inputs[i], op.inputs[j]
            shared = sorted(prov.reads[a.name] & prov.reads[b.name])
            if {a.name, b.name} & prov.deterministic or not shared:
                continue
            # a fixed-size input's Gram across positions has a fixed rank, which bounds the sum below
            # (GRAM_ACROSS_POSITIONS); inputs whose features grow leave it to the data law; ids' Gram is its own mean
            pair, issue = a.name if a is b else f"{a.name} and {b.name}", None
            ids = all(is_lookup_input(graph.tensors[name]) for name in shared)
            repeats = ids and any(graph.tensors[name].encoding == "one_hot" for name in shared)
            if all(count_grows(graph.tensors[name].size) for name in shared):
                issue = (f"{op.output.name}: {op.kind} reads {pair} across its growing count through "
                         f"{_names(shared)} only, whose features grow: their Gram across positions, and so the sum's "
                         "growth (the count's square for repeated positions; count + count^2 / features, at least the "
                         "count, for independent ones), is a statistic of the data law; read coherent, an upper bound "
                         "(the output may fall below it)")
            elif ids:
                issue = (f"{op.output.name}: {op.kind} reads {pair} across its growing count through "
                         f"{_names(shared)} only: ids, whose Gram across positions is its own mean (C o C = C), "
                         "count^-beta (value_independence; position ids: count^-1); past it the operands meet only "
                         "through their maps' overlap, ~ max(1 / vocab, 1 / width): read coherent, exact along the count at a fixed "
                         "width past the crossover, an upper bound below it and where the width grows with the count "
                         "(a rule reading the score-value covariance decides it where `overlap.decide` derives P: "
                         "every op from one normed shared input declares its carry, `Primitive.overlap_carry`)")
            if a is b and (i, j) not in met_pairs:    # aligned self-contraction, not an average
                if issue:
                    found.append(Correlated(op.output.name, op.kind, f"reads {a.name}'s Gram across positions aligned",
                                            tuple(shared), derived=True, issue=issue, repeated_ids=repeats))
                continue
            # The Gram read conditions on the shared input, so meeting at the same coordinates does not invalidate it.
            if overlaps is None:
                overlaps = core_overlaps(graph, init)
            across = dict(issue=issue, repeated_ids=repeats, count=averaged,
                          logits=None if dependence.logits is None else dependence.logits.name,
                          overlap=overlaps.get(op.output.name, (None, None))[0])
            if (i, j) in met_pairs:     # met at the same positions too: one record, carrying the across read's checks
                found[met_pairs[i, j]] = replace(found[met_pairs[i, j]], **across)
            else:
                record(f"reads {a.name} and {b.name} as uncorrelated across positions at init, but both read "
                       f"{_names(shared)}: the products of their covariances across positions do not cancel", shared,
                       across=True, **across)
            gram.append((op.output.name, None))
        means = tuple(op.inputs[i] for i in dependence.means)
        read_coherent = any(c.growing for c in found[first:])   # one coherent record per average
        if (growing and means and not read_coherent and op.output.name not in prov.zeros     # 0 shares no mean
                and (mean := position_mean(means, prov))[0] != ZERO):
            shares = (f"they share a mean or mix of the sign-symmetric data {_names(mean[1])}" if mean[0] == SHARED
                      else "no flip of declared sign-symmetric data makes them odd across positions"
                           + f" ({_names(mean[1])})" * bool(mean[1]) + ": they may share a mean")
            fed = graph_inputs(means)   # the mean an across_moment rule carries through its inputs' law rho
            carried = dependence.across_moment and bool(fed) and all(t.encoding in LAW_RHO for t in fed)
            record(f"reads its averaged terms ({', '.join(t.name for t in means)}) as uncorrelated across positions at "
                   f"init, but {shares}", mean[1], law_mean=carried)
            gram += [(op.output.name, None)] * carried
        for i, axis in dependence.along:   # a deterministic input has no lineage: only an unsettled sweep records it
            t = op.inputs[i]
            dim = t.dims[axis]
            if i in coherent or dim.extent == 1:    # one entry: nothing to correlate (`lineage.repeated_along`)
                continue
            repeated = sorted(set(lineage.repeated_along(lineages[t.name], axis, dim.extent))
                              | prov.undetermined)
            if repeated:
                record(f"reads the entries of {t.name} along {dim.name} as uncorrelated at init, but they read "
                       f"{_names(repeated)} at more than one coordinate along it", repeated, along=(i, dim.name))
            elif (mean := feature_mean(t, prov))[0] != ZERO:
                record(f"reads the entries of {t.name} along {dim.name} as uncorrelated at init, but no flip of "
                       f"{_names(mean[1]) or 'a source'} makes them odd: they may share a nonzero mean", mean[1], along=(i, dim.name))
            elif inputs & lineages[t.name].keys():
                stated.append(INDEPENDENT_DATA)
        for i, axis in dependence.uncorrelated:
            t = op.inputs[i]
            if t.name in prov.deterministic:     # fixed at init: its coordinates correlate nothing
                continue
            dim = t.dims[axis]
            repeated = lineage.repeated_along(lineages[t.name], axis, dim.extent)
            if not (repeated or (mean := feature_mean(t, prov))[0] != ZERO):
                continue
            if measurable.uncorrelated_along(facts, t, axis):     # a flip certifies them, on finite moments
                stated.append(FINITE_PRODUCT_MOMENTS)
            else:
                shared = _names(repeated or mean[1]) or "a shared mean"
                rotated.append((op.output.name, f"{t.name} along {dim.name}: {shared}"))
        for i in dependence.layers:
            t = op.inputs[i]
            repeated = sorted(prov.writes.get(graph.stream_of(t).name, {}).keys() | prov.undetermined)
            if repeated:
                record(f"reads the entries of {t.name} over its stream's layers as independent at init, but every "
                       f"layer writes {_names(repeated)}", repeated)
    if pending:
        # Outside the verified fragment the nominal check can only withhold
        # a coefficient: e.g. unit gains may break an unscaled equality.
        unresolved = affine_lineage.fixed_refusals(graph, set(pending.values()))
        for i, t in pending.items():
            if t in unresolved:
                found[i] = replace(found[i], incomplete=True)
    found += [Correlated(c.op, c.kind, ("reads its sum as a CLT sum, but it is coherent at init" if not c.clt else
                                        f"reads its sum as coherent at init along {_dim_names(c.coherent)} of CLT sums "
                                        f"along {_dim_names(c.clt)}") + f" ({c.reason})", derived=True)
              for c in prov.contractions if c.coherent]
    if any(c.premised for c in found):     # a coherent average reads its terms' products too
        from .scalar_maps import GAUSSIAN_SOURCE, scalar_maps     # cycle: scalar_maps reads provenance
        stated += [noncancelling(found)] + [GAUSSIAN_SOURCE] * bool(scalar_maps(graph, prov, {c.op for c in found}))
    from .own_rows import own_rows                         # cycle: own_rows reads provenance
    stated += [OWN_ROW] * any(row.missing is None for row in own_rows(graph, prov).values())
    stated += [stated_for(s, labels) for s, labels in ((GIVEN_INPUT, given), (UNCORRELATED_COORDINATES, rotated),
                                                       (GRAM_ACROSS_POSITIONS, gram)) if labels]
    return found, tuple(dict.fromkeys(stated))


def score_readers(graph: Graph) -> tuple[str, ...]:
    """The averages whose rules read their score-value covariance (`rulelang.RuleSet.reads_logits`)."""
    from .primitives import of
    return tuple(name for name in averages(graph)
                 if (rule_set := of(graph.tensors[name].producer).rule_set) is not None and rule_set.reads_logits)


@structural.scope()
def core_overlaps(graph: Graph, init: dict | None = None) -> dict[str, tuple[Mono | None, Mono | None]]:
    """The core's overlap decision for ``graph`` (`overlap.decide`; ``init``: as for `init_provenance`), once per graph
    and zero set within a `memoized` scope."""
    return _cached("overlaps", graph, init, lambda given: decide(graph, zero_params(graph, given)))


def core_fresh(graph: Graph, init: dict | None = None) -> dict[str, str]:
    """The core's fresh draws for ``graph`` (`core.fresh_draws`: output -> parameter), once per graph and zero set."""
    from .certificate import overlap_lines
    return _cached("fresh", graph, init, lambda given: core.fresh_draws("\n".join(overlap_lines(graph, zero_params(
        graph, given)))))


def overlap_premises(graph: Graph, assumptions) -> tuple[Stated, ...]:
    """The lookup laws the core's overlap decisions read by ``assumptions`` (`Assumptions.across_overlaps`,
    `hidden_diagonals`) rest on (`overlap.premises`), each at the ops reading it."""
    read = [name for name, _ in (assumptions.across_overlaps or ()) + (assumptions.hidden_diagonals or ())]
    if not read:
        return ()
    found = _cached("overlap premises", graph, None, lambda given: premises(graph, zero_params(graph, given)))
    sites: dict[Stated, list] = {}
    for name in dict.fromkeys(read):
        for stated in found.get(name, ()):
            sites.setdefault(stated, []).append((name, None))
    return tuple(stated_for(stated, at) for stated, at in sites.items())


@structural.scope()
def across_overlaps(graph: Graph) -> tuple[tuple[str, Mono], ...]:
    """`Assumptions.across_overlaps` derived from structure: the score readers meeting across positions through an
    input whose overlap is derived."""
    readers = frozenset(score_readers(graph))
    return tuple(sorted((c.op, c.overlap) for c in correlated_operands(graph)[0]
                        if c.overlap is not None and c.op in readers))


@structural.scope()
def averages(graph: Graph) -> tuple[str, ...]:
    """The output names of the ops that average over a count (`Dependence.averaged`)."""
    from .primitives import of
    return tuple(op.output.name for op in graph.ops if of(op).dependence(op).averaged is not None)


def coherent_averages(graph: Graph) -> tuple[str, ...]:
    """The output names of the averages over a growing count whose operands meet at init (`COHERENT_AVERAGE`)."""
    return tuple(dict.fromkeys(c.op for c in correlated_operands(graph)[0] if c.growing))


UNDECIDED_SUMS = Stated(
    "undecided init sums",
    "A growing sum whose init coherence an op's rules read and nothing decides (`provenance.undecided_sums`) is read "
    "coherent (LLN), the Cauchy-Schwarz upper bound: a CLT reading needs its terms pairwise orthogonal, which nothing "
    "derived. Attained only while its terms share a mean of their own size.")


def undecided_sums(graph: Graph) -> dict[str, tuple[str, ...]]:
    """Per op whose rules read its init coherence, the growing dims it sums over (with multiplicity) that no record and
    no parameter law decides (`UNDECIDED_SUMS`)."""
    return cached(("sum decisions",), graph, lambda: _sum_decisions(graph))[0]


def premised_sums(graph: Graph) -> dict[str, tuple[tuple[str, ...], tuple[Stated, ...]]]:
    """Per op, the growing dims read CLT under a stated premise, and those premises."""
    return cached(("sum decisions",), graph, lambda: _sum_decisions(graph))[1]


def _sum_decisions(graph: Graph) -> tuple[dict, dict]:
    """A sum is decided by a `Contraction` or by its parameter side: zero (exactly zero terms) or a matrix drawn
    i.i.d. zero-mean (a Gaussian product); a pretrained parameter stands in for a draw under `PRETRAINED_SOURCES`."""
    from .primitives import of
    from .primitives.base import sign_symmetric_draw
    from .rules import reads_init_coherence, slot_dim, summed_links, unanchored_summed_dims
    prov = init_provenance(graph)
    decided: dict[str, Counter] = {}
    premised: dict[str, tuple] = {}

    def premise(name, dims, premises):
        old_dims, old = premised.get(name, ((), ()))
        premised[name] = (old_dims + tuple(dims), tuple(dict.fromkeys(old + premises)))

    params = {op.output.name: op.param for op in graph.ops}
    for c in prov.contractions:
        decided[c.op] = decided.get(c.op, Counter()) + Counter(d.name for d in c.over)
        pretrained = params.get(c.op) is not None and params[c.op].name in prov.pretrained
        if c.clt and (c.premises or pretrained):
            premise(c.op, (d.name for d in c.clt), c.premises + (PRETRAINED_SOURCES,) * pretrained)
    undecided = {}
    for op in graph.ops:
        if not reads_init_coherence(op):
            continue
        p = op.param
        zero = p is not None and p.name in prov.zero
        pretrained = p is not None and p.name in prov.pretrained
        matrix = p is not None and kind_of(p) == "nn" and not zero
        by_param = zero or matrix and (pretrained or sign_symmetric_draw(op))
        summed = [(slot_dim(op, ends[0]), any(end[0] == "param" for end in ends)) for ends in summed_links(op)]
        summed += [(d, False) for d in unanchored_summed_dims(op)]
        summed += [(d, False) for d in of(op).coherence_count_dims(op) if d.name != AVERAGED]
        growing = [(d.name, on_param) for d, on_param in summed if grows((d,))]
        recorded = decided.get(op.output.name, Counter())
        if matrix and pretrained and (sides := Counter(name for name, on_param in growing if on_param) - recorded):
            premise(op.output.name, sides.elements(), (PRETRAINED_SOURCES,))
        left = Counter(name for name, on_param in growing if not (by_param and on_param)) - recorded
        if left:
            undecided[op.output.name] = tuple(left.elements())
    return undecided, premised


def coherent_reads(graph: Graph) -> tuple[tuple[Tensor, tuple[str, ...]], ...]:
    """`Assumptions.init_coherent` derived from structure: per op, the dims its sums are read coherent along at init
    (`coherent_at_init`) and its averaged count where its average is coherent (`coherent_averages`, `graph.AVERAGED`)."""
    named = coherent_at_init(graph)
    for name in coherent_averages(graph):
        named[name] = named.get(name, ()) + (AVERAGED,)
    return tuple((graph.tensors[name], dims) for name, dims in named.items())


def stated_for(stated: Stated, sites) -> Stated:
    """``stated`` at the ops ``sites`` name, each a (name, reason or None) pair, each once."""
    sites = tuple(dict.fromkeys(sites))
    return replace(stated, at=tuple(dict.fromkeys(name for name, _ in sites)),
                   reasons=tuple(f"{name}: {why}" for name, why in sites if why is not None))


def coherence_disagreements(graph: Graph, init_coherent: tuple[tuple[Tensor, tuple[str, ...]], ...] | None = None
                             ) -> list[Contraction]:
    """Growing contractions whose derived init coherence differs from the engine's per-dim override."""
    from .assumptions import Assumptions
    from .rules import canonical_coherence_dims, coherent_dims

    if init_coherent is not None:       # as `solve.resolve_assumptions` would canonicalise them
        init_coherent = tuple((output, canonical_coherence_dims(graph.tensors[output.name].producer, dims))
                              for output, dims in init_coherent if output.name in graph.tensors
                              and graph.tensors[output.name].producer is not None)
    assumptions = Assumptions(init_coherent=init_coherent)
    out = []
    for c in init_coherence(graph):
        dims = {d.name: d for d in c.over}
        named = [dims[name] for name in coherent_dims(graph.tensors[c.op].producer, assumptions) if name in dims]
        engine = (c.engine if init_coherent is None else c.over if c.self_contraction
                  else dims_without(c.over, dims_without(c.over, named)))
        if Counter(c.coherent) != Counter(engine):
            out.append(replace(c, engine=engine))
    return out


# ----- update structure ---------------------------------------------------------------------------

@dataclass
class UpdateStructure:
    param: str
    kind: str                # nn / nf / fn / ff / vector
    derived: str             # structure in the TP limit (fixed batch x positions)
    configured: str          # optimizer.structure_for(param, geometry)
    uses: list[str]          # its uses (output tensors) and how each is coherent
    rank: Mono | None        # counted rank exponent of a flat update
    note: str = ""

    @property
    def agrees(self) -> bool:
        """Whether the structures give the same gain exponent in the fixed-batch limit."""
        if self.configured == self.derived:
            return True
        if self.configured == Structure.SIGN and self.derived == Structure.ALIGNED:
            return True
        return self.configured == Structure.FLAT and self.derived == Structure.ALIGNED and self.rank == ONE

    def __str__(self) -> str:
        mark = "" if self.agrees else "   <-- differs"
        return f"{self.param:12s} {self.kind:6s} TP: {self.derived:8s} configured: {self.configured:8s}{mark}  {self.note}"


def update_structures(graph: Graph, optimizer, first: dict | None = None) -> list[UpdateStructure]:
    """Each matrix's update structure in the TP limit vs the optimizer's configured one.

    A use's update factors are its own inputs (out-side: its output gradients). Its current input is
    correlated with its past inputs (the same tensor at earlier steps: same parities), so Delta W acts
    coherently on it from the first step at which that use's gradient is nonzero, whatever the
    optimizer's entrywise or orthogonalising map: aligned. Uses whose inputs are independent of each
    other (odd product at init) only get coherence from their own factors."""
    from .calculus import counted_rank
    from .param_geometry import param_geometry
    from .primitives import of
    prov = init_provenance(graph)
    first = first or first_steps(graph, optimizer=optimizer)
    geometry = param_geometry(graph)
    out = []
    for name, p in graph.params.items():
        if not p.is_matrix or not p.trainable:      # a frozen matrix has no update
            continue
        uses = [op for op in graph.ops if op.param is p]
        notes = []
        for op in uses:
            x = prov.parity[op.inputs[0].name]
            others = [o for o in uses if o is not op and of(o).param_transposed(o) == of(op).param_transposed(op)]
            cross = [o.output.name for o in others if odd_product(prov.parity[o.inputs[0].name], x)]
            step = first["grad"].get(op.output.name)
            note = f"{op.output.name}: own inputs" + (f" from step {step}" if step and step > 1 else "")
            if cross:
                note += f"; independent of {', '.join(cross)}'s inputs"
            notes.append(note)
        configured = optimizer.structure_for(p, geometry[name])
        cap = optimizer.rank_for(p, geometry[name])
        g = geometry[name]
        rank = counted_rank(cap, g.read_fan_in, g.fan_out) if configured == Structure.FLAT else None
        msg = "; ".join(notes)
        if rank is not None and rank != ONE and cap is None:
            msg = "rank B*P, not min(n_in, n_out); " + msg
        out.append(UpdateStructure(name, kind_of(p), Structure.ALIGNED, configured, [o.output.name for o in uses],
                                   rank, msg))
    return out


# ----- exact-zero dataflow over steps -------------------------------------------------------------

class FirstSteps(dict):
    """First dates by quantity. Dates are conditional on ``stated`` where nonempty."""

    def __init__(self, dates, stated):
        super().__init__(dates)
        self.stated = stated

    def __repr__(self):
        dates = super().__repr__()
        return dates if not self.stated else f"{dates} (conditional on {', '.join(s.name for s in self.stated)})"


def first_steps(graph: Graph, steps: int = 4, orders=None, *, optimizer=None) -> FirstSteps:
    """First nonzero and steady-order steps on the trajectory used by ``orders``, when supplied."""
    from .onset import onset, zero_gradient_steps
    from .param_geometry import param_geometry
    if orders is not None and orders.onset is not None:
        on = orders.onset
    else:
        stepping = zero_gradient_steps(graph, optimizer, param_geometry(graph)) if optimizer is not None else ()
        on = onset(graph, strict=False, stepping=stepping)

    def within(d):
        return {k: v for k, v in d.items() if v is not None and v <= steps}
    out = {"delta": within(on.change), "grad": within(on.grad), "update": within(on.moved)}
    if orders is not None:
        for key, quantity in (("delta", "delta"), ("grad", "tensor_grad"), ("update", "update")):
            out[key + "_order"] = within({name: orders.first(quantity, name) for name in orders.steady[quantity]})
    return FirstSteps(out, on.stated if orders is None else tuple(dict.fromkeys(on.stated + orders.stated)))


# ----- training-time coherence (activation_alignment; the propagation reading is `built_parts`) -------

@dataclass
class ChangeCoherence:
    """How a growing contraction acts on *changes* during training, derived vs the engine's assumption."""
    op: str
    assumption: str          # Assumptions field it corresponds to
    derived: str
    configured: str
    reason: str

    def __str__(self) -> str:
        mark = "" if self.derived == self.configured else "   <-- differs"
        return f"{self.op:14s} {self.assumption:22s} TP: {self.derived:11s} configured: {self.configured:11s}{mark}  {self.reason}"


def trainable_upstream(graph: Graph) -> dict[str, bool]:
    """Whether each tensor depends on a trained parameter (so its change carries backpropagated signals)."""
    dep = {t.name: False for t in graph.tensors.values() if t.producer is None}
    for op in graph.ops:
        trained = op.param is not None and op.param.trainable
        dep[op.output.name] = trained or any(dep[t.name] for t in op.inputs)
    return dep


def change_coherence(graph: Graph, assumptions=None) -> list[ChangeCoherence]:
    """In training, a change dx reaching a fixed init weight W (or an operand b of a contraction) was
    produced by updates upstream, whose gradients passed through W^T (or contain b: dq = sum_k dS_qk k_k).
    So E[w dx] (E[dq b]) is generically nonzero: coherent, the "spectral" / "aligned" assumptions; it is
    "independent" (CLT) only if nothing upstream is trained. Matrices whose two sides grow alike act on a
    change with the same gain either way (Z-hat and Z-dot are both O(1)), so only contractions over a
    growing side are listed (`Primitive.change_coherence`, with the parameters zero at init)."""
    from .primitives import of
    from .rules import Assumptions
    a = assumptions or Assumptions()
    trained = trainable_upstream(graph)
    zero = zero_params(graph, {})
    out = []
    for op in graph.ops:
        c = of(op).change_coherence(op, trained, a, zero)
        if c is not None:
            out.append(c)
    return out


# ----- the regimes backward readings rest on, given to the parameters whose gradients pass them --------------------

# a probe scale for an input: a rule whose result changes with it reads that input's scale (`_gradient_flow`)
_PROBE = Mono.of(width=1)


def _gradient_flow(graph: Graph, assumptions, scales: dict, *, solve_axes=frozenset(), upstream_key=lambda name: name):
    """The loss gradient's flow: (per op, (input, the backward regimes its gradient rests on, at training gradient
    scale their trained readings, `Stated.trained`, each with its `Stated.summed`: the gradients upstream sum its
    vectors; at a use `backward_scale` certifies, its coefficient and route premises) for each input the gradient reaches; per
    trained parameter op, the regimes its own gradient reading (`rules.param_activation`) rests on; per op, the inputs
    whose forward scale its backward and its own gradient reading read; the tensors the loss's gradient reaches; per
    tensor, the trained parameters upstream of it along the flow, keyed by ``upstream_key`` (a constant if only
    nonemptiness matters; projection commutes with the unions below)). stop_gradient and frozen parameters cut it; a
    repeated block is upstream of its own stream. At init, a regime the op's certificates discharge
    (`measurable.discharged`) is not read, as its hooks' (`measurable.stated`) are not."""
    from . import backward_scale, measurable, rules
    from .claims.core import claims_used, regimes_read
    from .primitives import of
    from .roles import blocks
    training = assumptions.gradient_scale == GradientScale.TRAINING
    certified = backward_scale.budgets(graph, assumptions, solve_axes=solve_axes)
    facts = None if training else measurable.analyse(graph)

    def readings(regimes, use=None):
        """At training gradient scale their trained readings; a certified use retains its coefficient and route premises."""
        read = [backward_scale.reading((r.trained or r) if training else r, use, certified) for r in regimes]
        if use in certified and backward_scale.PRODUCT_SCALE_COEFFICIENT in read:
            read.extend(certified[use].premises)
        return tuple(dict.fromkeys(read + [r.summed for r in read if r.summed is not None]))

    flows, own, reads = {}, {}, {}      # flows: op -> (input, the regimes its gradient rests on) per input reached
    for op in graph.ops:                # at unit tensor scales: the regimes read and the flow do not depend on them
        p = scales[op.param.name] if op.param is not None else None
        factor = ONE if op.has_factor else None
        unit = [ONE] * len(op.inputs)
        with claims_used(), regimes_read(len(op.inputs)) as regimes:   # out of any enclosing log
            grads = rules.backward(op, unit, ONE, p, factor, assumptions)
        use = op.output.name if op.param is not None and of(op).applies_matrix(op) else None     # W0^T g reaches input 0
        held = () if facts is None else measurable.discharged(op, facts)
        flows[op] = [(t.name, readings((r for index, r in regimes if index == i and r not in held),
                                       use if i == 0 else None))
                     for i, (t, grad) in enumerate(zip(op.inputs, grads)) if grad is not None]
        trained = op.param is not None and op.param.trainable
        if trained:
            activation, regimes = own_reading(op, assumptions)
            own[op] = readings(r for r in regimes if r not in held)
        backward, param = set(), set()
        for i in range(len(op.inputs)):
            xs = unit[:i] + [_PROBE] + unit[i + 1:]
            with claims_used(), regimes_read(len(op.inputs)):
                if rules.backward(op, xs, ONE, p, factor, assumptions) != grads:
                    backward.add(i)
            if trained:
                with claims_used(), regimes_read(1):
                    if rules.param_activation(op, xs, assumptions) != activation:
                        param.add(i)
        reads[op] = (frozenset(backward), frozenset(param))
    repeated = blocks(graph).values()
    live, todo = set(), [t.name for t in graph.loss_inputs]
    while todo:                         # back from the loss along the flow; a block's output feeds its stream
        name = todo.pop()
        if name not in live:
            live.add(name)
            producer = graph.tensors[name].producer
            todo += ([t for t, _ in flows[producer]] if producer is not None else []) + [
                block.output.name for block in repeated if block.stream.name == name]
    entering: dict[str, frozenset[str | bool]] = {}
    while True:                         # a block's parameters enter at its stream, to a fixed point
        upstream = {t.name: entering.get(t.name, frozenset()) for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            mine = {upstream_key(op.param.name)} if op.param is not None and op.param.trainable else set()
            upstream[op.output.name] = frozenset(mine).union(entering.get(op.output.name, ()),
                                                             *(upstream[t] for t, _ in flows[op]))
        reached = {block.stream.name: upstream[block.output.name] for block in repeated}
        if reached == entering:
            break
        entering = reached
    return flows, own, reads, live, upstream


def own_reading(op, assumptions) -> tuple:
    """A trained parameter's own gradient reading (`rules.param_activation`) at unit scales, and the regimes it rests
    on: its rule's `rulelang.Under`s it reads at ``op`` (a sum over copies: where it grows and is read independent;
    the regimes read do not depend on the scales)."""
    from . import rules
    from .claims.core import claims_used, regimes_read
    with claims_used(), regimes_read(1) as regimes:      # one gradient: the parameter's
        activation = rules.param_activation(op, [ONE] * len(op.inputs), assumptions)
    return activation, tuple(dict.fromkeys(r for _, r in regimes))


@dataclass(frozen=True)
class ReadRegimes:
    """The backward regimes a reader's gradients rest on, by the parameter each is stated on (`backward_regimes_at`)."""
    by_param: dict[str, tuple[Stated, ...]]

    @property
    def flat(self) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys(r for regimes in self.by_param.values() for r in regimes))

    def added_to(self, stated: tuple[Stated, ...]) -> tuple[Stated, ...]:
        return tuple(dict.fromkeys(stated + self.flat))

    def merged(self, param_stated: Mapping[str, tuple[Stated, ...]]) -> dict[str, tuple[Stated, ...]]:
        return {**param_stated, **{name: tuple(dict.fromkeys(param_stated.get(name, ()) + regimes))
                                   for name, regimes in self.by_param.items()}}


def backward_regimes_at(graph: Graph, assumptions, scales: dict, gradient_scale: GradientScale,
                        parameters: Iterable[str], owner: Mapping[str, str] | None = None, *,
                        solve_axes=frozenset()) -> ReadRegimes:
    """The backward regimes at ``gradient_scale`` of the ``parameters`` a reader evaluates, each under its ``owner``
    (default itself; a slice's: its parameter)."""
    regimes = backward_regimes(graph, replace(assumptions, gradient_scale=gradient_scale), scales, solve_axes=solve_axes)
    by_param: dict[str, tuple[Stated, ...]] = {}
    for name in (name for name in parameters if name in regimes):
        key = name if owner is None else owner[name]
        by_param[key] = tuple(dict.fromkeys(by_param.get(key, ()) + regimes[name]))
    return ReadRegimes(by_param)


def backward_regimes(graph: Graph, assumptions, scales: dict, *, solve_axes=frozenset()) -> dict[str, tuple[Stated, ...]]:
    """The regimes each trained parameter's gradient rests on: an op's backward regimes (`claims.core.regimes_read`)
    whose input gradient the loss's gradient reaches, given to the trained parameters upstream of that input along the
    gradient's flow (`_gradient_flow`)."""
    flows, _, _, live, upstream = _gradient_flow(graph, assumptions, scales, solve_axes=solve_axes)
    out: dict[str, tuple[Stated, ...]] = {}
    for op in (op for op in graph.ops if op.output.name in live):
        for t, regimes in flows[op]:
            for name in sorted(upstream[t]) if regimes else ():
                out[name] = tuple(dict.fromkeys(out.get(name, ()) + regimes))
    return out


def gradient_premises(graph: Graph, assumptions, scales: dict, *, solve_axes=frozenset()) -> dict[str, tuple[Stated, ...]]:
    """Every premise each trained parameter's gradient readings rest on, wherever it is reported: the backward regimes
    of the ops on its backward path and of its own reading; where one of those readings reads an input's forward scale,
    the premises (`Primitive.stated`) of every op that input is computed from, and of a backward-path op its own (a
    LayerNorm's centring premise sets the divisor its backward reads); and a backward-path op's weight's own premises
    and its op's (the weight scale its backward reads, conservatively for every weighted op)."""
    from . import primitives
    from .primitives.base import SCALE
    from .roles import blocks
    flows, own, reads, live, upstream = _gradient_flow(graph, assumptions, scales, solve_axes=solve_axes)
    cones: dict[str, tuple[Stated, ...]] = {}
    repeated = blocks(graph).values()

    def cone(name: str) -> tuple[Stated, ...]:
        """The premises of every op ``name``'s scale is computed from (a repeated block's stream: its block's too); an
        input whose scale the op's output is exactly invariant to (`Primitive.invariance`'s `SCALE` on a slot its
        `Rescaling.stated` leaves bare: an eps-free norm's) adds nothing."""
        if name not in cones:
            cones[name] = ()            # a repeated block reaches its own stream: the cycle adds nothing
            producer = graph.tensors[name].producer
            sources = []
            if producer is not None:
                kinds = primitives.of(producer).invariance(producer, frozenset(), [frozenset()] * len(producer.inputs))
                stated = primitives.of(producer).rescaling(producer).stated
                sources = [t.name for i, (t, kind) in enumerate(zip(producer.inputs, kinds))
                           if SCALE not in kind or stated.get(i)]
            sources += [block.output.name for block in repeated if block.stream.name == name]
            here = primitives.of(producer).stated(producer, assumptions) if producer is not None else ()
            cones[name] = tuple(dict.fromkeys(here + tuple(s for t in sources for s in cone(t))))
        return cones[name]

    def read(op, inputs: frozenset[int]) -> tuple[Stated, ...]:
        return tuple(s for i in sorted(inputs) for s in cone(op.inputs[i].name))

    out: dict[str, tuple[Stated, ...]] = {}
    while True:                         # a weight's own premises reach the parameters upstream, to a fixed point
        before = dict(out)
        for op in (op for op in graph.ops if op.output.name in live):
            backward, param = reads[op]
            if op in own:               # its own reading's regimes are `own`'s
                out[op.param.name] = tuple(dict.fromkeys(out.get(op.param.name, ()) + own[op] + read(op, param)))
            passed = primitives.of(op).stated(op, assumptions) + read(op, backward) if backward else ()
            if op.param is not None:    # its backward reads the weight's scale, which its own premises set
                passed += primitives.of(op).stated(op, assumptions) + out.get(op.param.name, ())
            for t, regimes in flows[op]:
                for name in sorted(upstream[t]):
                    out[name] = tuple(dict.fromkeys(out.get(name, ()) + regimes + passed))
        if out == before:
            return {name: stated for name, stated in out.items() if stated}


def nonlinear_gradients(graph: Graph, assumptions, scales: dict) -> frozenset[str]:
    """The trained parameters whose gradient passes an op through an input it is not linear in
    (`Primitive.linear_inputs`): its derivative there reads that input's law at its value (a ReLU's live fraction at
    an offset input), which no scale reading shows; and those whose own gradient reads the scale of an input computed
    through such an op (a gain on a dead ReLU's output)."""
    from . import primitives
    flows, own, reads, live, upstream = _gradient_flow(graph, assumptions, scales)
    nonlinear: dict[str, bool] = {}     # tensors computed through an input some op is not linear in (ops in order)
    for op in graph.ops:
        linear = set(primitives.of(op).linear_inputs(op))
        nonlinear[op.output.name] = any(i not in linear or nonlinear.get(t.name, False) for i, t in enumerate(op.inputs))
    out: set[str] = set()
    for op in (op for op in graph.ops if op.output.name in live):
        linear = set(primitives.of(op).linear_inputs(op))
        for i, t in enumerate(op.inputs):
            if i not in linear and any(name == t.name for name, _ in flows[op]):
                out |= upstream[t.name]
        if op in own and any(i not in linear or nonlinear.get(op.inputs[i].name, False) for i in reads[op][1]):
            out.add(op.param.name)
    return frozenset(out)


# ----- the built part of a change: how a fixed init weight acts on it (`Assumptions.propagation`) -------------------

@dataclass
class BuiltPart:
    """The part of one contraction's input change that was built through the weight's transpose."""
    use: str                 # the use (its output tensor's name)
    param: str
    input: str
    change: Mono | None      # the input's change per step (None: it does not change)
    built: Mono | None       # the exponent of its built part (None: no part is built through this weight)
    settled: bool = True     # the evaluations it was read off reached their fixed points
    capped: str | None = None   # why its own evaluation is past a tractability bound (`built` is then the change)
    bounded: tuple[str, ...] = ()   # the streams `built` was read off above their least fixed point
    truncated: tuple[str, ...] = ()     # the ratios (an update's built part, the share) read above their value
    # the built part relative to the change: 0 (all of it, the operator-norm bound), negative (a vanishing part), None
    # (no built part, or no change)
    share: Scale | None = field(init=False)
    # the evaluated built part where it is not at most the change on every ray (the share's clip at 1 then acts)
    exceeds: Scale | None = field(init=False, default=None)

    def __post_init__(self):
        notes = []
        if self.capped is not None:   # no subtraction: even an empty reading may be unsupported
            self.share = ONE
        elif self.change is None or self.built is None:
            self.share = None
        else:
            self.share = _relative(self.built, self.change, notes)
            self.exceeds = None if self.built.le(self.change) else self.built
        self.truncated = tuple(dict.fromkeys((*self.truncated, *notes)))

    def __str__(self) -> str:
        share = "none" if self.share is None else str(self.share)
        return f"{self.use:14s} {self.param:12s} input {self.input:12s} change {self.change}  built share {share}"


def _contract_input(op):
    """The unique graph port in the value contracted with the weight, including through index maps."""
    from .defn import structure, term
    source = structure.use(op).source
    slots = set() if source is None else {x.index for x in term.walk(source) if isinstance(x, term.Input)}
    if len(slots) != 1:
        raise DerivationError(f"{op.output.name}: built share needs a single contracted input port")
    index, = slots
    return index, op.inputs[index]


def contractions(graph: Graph) -> list:
    """The linear uses whose weight has more fan-in than fan-out on some axis (readouts, tied heads, a shared K / V
    projection into fixed kv heads, LoRA's A, routers). Only they can act faster on a coherent (W^T-built) change than on
    an independent one: the coherent gain fan_in - fan_out/2 exceeds the CLT gain fan_in/2 exactly where fan_in >
    fan_out (`Primitive.propagation_fans`: a broadcast stack's is the stacked matrix's)."""
    from .primitives import of
    out = []
    for op in graph.ops:
        if op.param is not None and op.param.is_matrix and of(op).applies_matrix(op):
            fan_in, fan_out = of(op).propagation_fans(op)
            if not fan_in.le(fan_out):
                out.append(op)
    return out


def coherent_readouts(d, optimizer) -> dict[str, tuple[str, ...]]:
    """Contractions whose init weight acts on a built input change with a coherent gain above the CLT one
    (`claims.PROPAGATION_SPLIT`), each with the reasons its coherence coefficient may cancel at some base constants: the
    `coherence_sign` of the ops upstream, and trained parameters upstream that are reused or whose first step does not
    keep the gradient's signs (`Transform.keeps_sign`)."""
    from .param_geometry import param_geometry
    from .primitives import of
    from .rules import built_share
    graph, out = d.graph, {}
    geometry = param_geometry(graph)
    users: dict[str, list] = {}
    for op in graph.ops:
        if op.param is not None:
            users.setdefault(op.param.name, []).append(op)

    def once(name: str) -> bool:
        """One use, applied once per sample (a fixed number of samples or positions is not in the exponents)."""
        (op, *rest) = users[name]
        p = op.param
        return (not rest and op.attrs.get("uses", ONE) == ONE and graph.positions == ONE
                and {dim.name for dim in op.output.dims} <= {dim.name for dim in p.out_dims + p.in_dims + p.group_dims})

    def keeps(name: str) -> bool:
        p = graph.params[name]
        return (optimizer.transform_for(p, geometry[name]).keeps_sign
                and optimizer.manifold_for(p, geometry[name]) is None)
    matrices = [c for c in graph.ops if c.param is not None and c.param.trainable and c.param.is_matrix
                and of(c).applies_matrix(c)]
    for use in contractions(graph):
        _, x = _contract_input(use)
        share = built_share(d.assumptions, use)
        if share is None or d.scales[use.param.name].sigma is None or d.delta[x.name] is None:
            continue
        fan_in, fan_out = of(use).propagation_fans(use)
        if ((fan_in - fan_out) * Fraction(1, 2) + share).le(ONE):
            continue
        reasons, reused, unsigned = set(), set(), set()
        for op in Graph.upstream_ops((x,)):
            if d.delta[op.output.name] is None:
                continue
            reasons.add(of(op).coherence_sign(op, any(c is not use and op.output in c.inputs for c in matrices)))
            if op.param is not None and op.param.trainable:
                if not once(op.param.name):
                    reused.add(op.param.name)
                elif not keeps(op.param.name):
                    unsigned.add(op.param.name)
        if reused:
            reasons.add(f"{', '.join(sorted(reused))} used more than once per step (no one-use sign rule)")
        if unsigned:
            reasons.add(f"no sign rule for the first step of {', '.join(sorted(unsigned))}")
        out[use.param.name] = tuple(sorted(set(out.get(use.param.name, ())) | reasons - {None}))
    return out


def _size(channels: dict) -> Mono | None:
    return mono_max(v for v in channels.values() if v is not None)


# the normal-form search steps (`exponents.search_budget`) one built sweep may take, past which it is refused as one
# past the scale cap is: a tractability bound, not derived, that like `exponents.MAX_MONOMIALS` decides which uses are
# derived and which read coarser or capped (so DeepSeek-V4.1's rules depend on it: its over-cap expert sweeps ran
# 0.3-2.7M steps, one for hours). A replayed or cached search charges its steps, so the outcome is the computation's
# alone.
BUILT_SEARCH_STEPS = 1_000_000


# (graph, the assumptions a built sweep reads but the shares) -> use -> (the largest ratio budget to try, the refusal
# above it; 0: none fits), kept through a `built_ceilings` block: a built evaluation refused at a finer budget is not
# run there again (each refusal costs up to `BUILT_SEARCH_STEPS` steps) while the shares and the scales solved at them
# iterate (`_derive`'s cheap, final and held steps too): deliberately not keyed by those, so its later reads depend on
# the path, as a capped pin's do (keyed by them, DeepSeek-V4.1 / Adam retries every refusal per iterate: past 50 min)
_CEILINGS: ContextVar[dict | None] = ContextVar("built_ceilings", default=None)


@contextmanager
def built_ceilings():
    """`built_parts` inside keeps each use's refused ratio budgets (`_CEILINGS`), unless an enclosing block does."""
    if _CEILINGS.get() is not None:
        yield
        return
    token = _CEILINGS.set({})
    try:
        yield
    finally:
        _CEILINGS.reset(token)


def built_parts(d) -> list[BuiltPart]:
    """The built part of every contraction's input change, for the parameterization of a `solve.Derivation` ``d``.

    The change of the input x of a use u of weight W is re-evaluated with every upstream update V scaled by s_V, the
    part of the gradient at V's output that came through u's backward (W0^T times the gradient of u's output) relative
    to the whole (the Z-dot term of W x, claims.NETSOR_YANG_ZDOT): Adam, sign, Muon and SGD alike respond to a part of
    a gradient in proportion to its relative size. Every primitive propagates it by its own delta rule. Same-orientation
    uses of W all build; an opposite-orientation use builds by its forward pass (`_built_through_opposite_uses`); a
    built gradient stops at a fixed-size tensor (`solve._backward`). Two approximations lean to the operator-norm
    reading: a built part through a pooling or inner product into a growing tensor keeps its size, and a change built
    through another weight's transpose counts for this one too. Upper-bound reads: streams whose least fixed point
    jumps (`BuiltPart.bounded`, inside `fixpoint.bounded`), ratios past the scale cap (`_relative`,
    `BuiltPart.truncated`; a built sweep past it reads them coarser, `_coarsened`). A use is `capped` where no reading
    below the whole change fits the cap, or its gradient part or forward built part (which have none) outgrow it.
    Once per exact inputs and `_CEILINGS` entry within a `rule_memo` scope (its writes only add entries or lower
    budgets, so a hit's run wrote nothing); the parts are shared, never mutated."""
    graph = d.graph
    same, kept = rule_memo.token(d.assumptions), _CEILINGS.get()
    ceilings = None if kept is None else kept.get(_ceilings_key(d), {})
    key = ("built parts", graph, id(same), rule_memo.scales_key(d.scales),
           tuple((name, exact_key(m)) for name, m in d.evaluated_factors.items()), exponents.scale_context_key(),
           fixpoint.bounds() is not None, id(kept), None if ceilings is None else frozenset(ceilings.items()))
    # Direct audits need the same shared subterms as a propagation inside derive_for.
    with rule_memo.scope():
        return list(rule_memo.once(key, (graph, same, kept), lambda: tuple(_built_parts(d))))


def _ceilings_key(d) -> tuple:
    """``d``'s entry in `_CEILINGS`: its graph and assumptions but the propagation and the starts it reads grown."""
    return d.graph, replace(d.assumptions, propagation=None, grown_starts=None)


class _UnsupportedShare(str):
    """A pinned whole-change bound caused by a failed premise, rather than a search cap."""


def _built_parts(d) -> list[BuiltPart]:
    """`built_parts`' computation."""
    from . import rules, solve
    from .primitives import of
    graph, a, scales, factors = d.graph, d.assumptions, d.scales, d.evaluated_factors
    uses = contractions(graph)
    if not uses:
        return []
    # no regime stated here: the shares' sweeps; the evaluation at the derived shares states its own (`solve._resolved`)
    ctx, fwd, change, streams = solve._sweep(graph, scales, a, factors)
    acts = solve._activations(a, fwd, change)
    grad, _ = solve._backward(graph, acts, scales, ctx)
    support = ctx.failed_rows()
    settled = ctx.settled
    # scaled scales -> the sweep's settledness, changes and logs, or its refusal (its other inputs are this call's)
    swept = {}
    kept = _CEILINGS.get()
    # (the starts read at their change: only the solve's rows and statements read them, no sweep)
    unscaled = rule_memo.scales_key(scales)
    ceilings = {} if kept is None else kept.setdefault(_ceilings_key(d), {})
    parts = []
    for use in uses:
        _, x = _contract_input(use)
        whole = _size(change[x])

        def at_bound(error):     # this use alone is read at the bound
            return BuiltPart(use.output.name, use.param.name, x.name, whole, whole, settled, str(error))

        failed = list(support.get(("delta", x.name), ()))

        def unsupported():
            reason = _UnsupportedShare("; ".join(dict.fromkeys(v.issue for v in failed)))
            return BuiltPart(use.output.name, use.param.name, x.name, whole, whole, settled, reason)

        if failed or whole is None:
            parts.append(unsupported() if failed else BuiltPart(use.output.name, use.param.name, x.name, None, None))
            continue
        try:
            seeds, seed_support = {}, {}
            seeded = solve._EvalContext(graph, a, factors, like=ctx)
            seeded.deviations = ctx.deviations
            for v in graph.ops:
                if v.param is not use.param or of(v).param_transposed(v) != of(use).param_transposed(use):
                    continue
                index, source = _contract_input(v)
                problems = list(support.get(("grad", v.output.name), ()))
                if grad[v.output] is not None:
                    factor = ctx.factor(v) if v.has_factor else None
                    init_part = replace(scales[v.param.name], grown=None)   # W0^T g: no grown part
                    mark = len(seeded.violations)
                    gradients = solve._consume(seeded, v, [acts[t] for t in v.inputs], init_part, "backward",
                                               rules.backward, grad[v.output], init_part, factor, a, activations=acts)
                    problems.extend(seeded.violations[mark:])
                    if support:
                        training = a.gradient_scale == solve.GradientScale.TRAINING
                        for row in solve.activation_rows(v, rules.operands(v), training, ctx):
                            problems.extend(support.get(row, ()))
                    if gradients[index] is not None:
                        seeds.setdefault(source, []).append(gradients[index])
                # An absent seed also determines the update ratio. Carry its premises from the
                # contracted port through the restricted sweep, not to unrelated uses of the matrix.
                if problems:
                    seed_support.setdefault(("grad", source.name), []).extend(problems)
            through, _ = solve._backward(graph, acts, scales, seeded, seeds)
            partial = seeded.restricted_failures(ctx, {}, seed_support)
            # A ratio reads the seeded numerator and its full denominator. Only updates reaching x matter.
            bad_ratios = {}
            if partial or support:
                for o in graph.ops:
                    if o.param is None or scales[o.param.name].mu is None:
                        continue
                    key = ("grad", o.output.name)
                    problems = partial.get(key, ()) + (support.get(key, ()) if through[o.output] is not None else ())
                    if problems:
                        bad_ratios.setdefault(o.param.name, {}).update(dict.fromkeys(problems))
                bad_updates = {("delta", o.output.name): tuple(bad_ratios[o.param.name]) for o in graph.ops
                               if o.param is not None and o.param.name in bad_ratios}
                failed.extend(solve.rests_on(graph, bad_updates, a, structural_vjp=True, sweep=ctx).get(
                    ("delta", x.name), ()))
                if failed:
                    parts.append(unsupported())
                    continue

            def scaled_updates(budget: int):
                """(a key of the scales, (the scales, every trained update scaled by its built part of the gradient,
                each ratio within ``budget`` monomials; the ratios' notes))."""
                scaled, truncated = dict(scales), []
                for name, s in scales.items():
                    if s.mu is None or name in bad_ratios:   # irrelevant unsupported ratios stay at the whole
                        continue
                    built = mono_max(_relative(through[o.output], grad[o.output], truncated, budget)
                                     for o in graph.ops if o.param is graph.params[name]
                                     and through[o.output] is not None and grad[o.output] is not None)
                    scaled[name] = replace(s, mu=None if built is None else s.mu + built)
                return rule_memo.scales_key(scaled), (scaled, truncated)

            def built_sweep(key, scaled):
                if isinstance(swept.get(key), (ScaleTooComplex, SearchExhausted)):  # failed for an earlier use
                    raise swept[key].with_traceback(None)
                if key in swept and not regimes_active():   # (a replay would skip the regimes read in `regimes_read`)
                    swept[key][3].replay()
                else:
                    try:
                        with fixpoint.bounded() as raised, exponents.search_budget(BUILT_SEARCH_STEPS):
                            (built_ctx, _, built_change, _), logs = rule_memo.recorded(
                                lambda: solve._sweep(graph, scaled[0], a, factors, like=ctx, ceiling=streams))
                    except (ScaleTooComplex, SearchExhausted) as error:
                        swept[key] = error
                        raise
                    swept[key] = built_ctx.settled, built_change, tuple(raised), logs, built_ctx.failed_rows()
                return swept[key][:3], scaled[1], swept[key][4]

            start, refused = ceilings.get(use.output.name, (exponents.MAX_MONOMIALS, None))
            if start < 1:
                parts.append(at_bound(refused))
                continue
            try:
                ((built_settled, built_change, bounds), truncated, invalid), refused, budget = _coarsened(
                    scaled_updates, built_sweep, unscaled, start, refused)
            except (ScaleTooComplex, SearchExhausted) as error:
                ceilings[use.output.name] = 0, error
                parts.append(at_bound(error))
                continue
            if refused is not None:
                ceilings[use.output.name] = budget, refused
                truncated.append(_coarsened_note(refused, budget))
            built = _size(built_change[x])
            failed.extend(invalid.get(("delta", x.name), ()))
            forward, forward_settled, forward_bounds = _built_through_opposite_uses(d, use, ctx, fwd, change, failed)
            if failed:
                parts.append(unsupported())
                continue
        except (ScaleTooComplex, SearchExhausted) as error:
            parts.append(at_bound(error))
            continue
        parts.append(BuiltPart(use.output.name, use.param.name, x.name, whole,
                               mono_max(v for v in (built, forward) if v is not None),
                               settled and seeded.settled and built_settled and forward_settled,
                               bounded=bounds + forward_bounds, truncated=tuple(truncated)))
    return parts


def _coarsened(read, run, whole, start: int = exponents.MAX_MONOMIALS, refused: Exception | None = None):
    """(``run(*read(budget))``, the first refusal or None, the budget) at the largest monomial budget from ``start``
    (the scale cap, or below it after an earlier refusal) halved down to 1 at which ``run`` is not refused:
    ``read(budget)`` returns (a key, a value), each value at least the exact one (`_relative`; not ordered by the
    budget: its fold is greedy), so an upper bound where ``run`` is monotone. A key that outgrew the cap or its step
    budget (`BUILT_SEARCH_STEPS`) is not run again, nor, after a refusal (or ``refused``: an earlier evaluation's,
    above ``start``), the key ``whole`` (nothing read below the whole: no bound). The first refusal is raised where no
    budget is left."""
    budget, failed, error = start, set(), refused
    while budget >= 1:
        key = None
        try:
            key, value = read(budget)
            if key not in failed and (error is None or key != whole):
                return run(key, value), error, budget
        except (ScaleTooComplex, SearchExhausted) as outgrown:
            if key is not None:
                failed.add(key)
            error = error or outgrown
        budget //= 2
    raise error


def _coarsened_note(error: Exception, budget: int) -> str:
    return f"its evaluation is past a tractability bound ({error}): each ratio read within {budget} monomials"


def _relative(part: Scale, whole: Scale, truncated: list[str], budget: int | None = None) -> Scale:
    """``part`` relative to ``whole``, at most 1: min(1, min over whole's groups G of part / min G), exactly where that
    fits the scale cap (``budget`` monomials, if given). Past it each group that does not fit is read at a monomial
    below it (`solve._floor`, the group itself on every axis ray) or, where that does not fit either, dropped, the
    groups leading ``whole`` on an axis first: lowering or dropping a group raises the min, so an upper bound (sound
    where the sizes read off it are nondecreasing in it: a share's, and the built sweep's in each update's mu it
    scales), exact on every axis ray a kept group leads ``whole`` on, noted in ``truncated``. (No canonical choice
    exists: no budgeted rule is monotone in its operands.)"""
    from . import solve
    with exponents.budget(budget):
        try:
            return (part - whole).min(ONE)
        except ScaleTooComplex as error:
            why = error
        groups = [g[0] if len(g) == 1 else Envelope((g,)) for g in _groups(whole)]
        axes = sorted(part.axes | whole.axes)
        leading = [g for g in groups if any(g.get(a) == whole.get(a) for a in axes)]
        bound, kept, loosened = ONE, [], 0
        for g in leading + [g for g in groups if g not in leading]:
            for below in (g, solve._floor(g)):
                try:
                    bound = (part - below).min(bound)
                except ScaleTooComplex:
                    continue
                kept.append(g)
                break
            loosened += below is not g
    if loosened:
        off = [a for a in axes if not any(g.get(a) == whole.get(a) for g in kept)]
        with message():
            truncated.append(f"a part relative to its whole {whole} ({why}) read at {bound}: {loosened} of the "
                             f"whole's {len(groups)} parts lowered or dropped; exact on every axis ray"
                             + (f" but {', '.join(off)}" if off else ""))
    return bound


def _built_through_opposite_uses(d, use, ctx, fwd, change, failed) -> tuple[Mono | None, bool, tuple[str, ...]]:
    """The size of the change of ``use``'s input built by the forward pass through the weight's OTHER orientation,
    whether that evaluation settled, and where it is an upper bound (`BuiltPart.bounded`).

    A use v of the same weight in the opposite orientation (W^T z where ``use`` applies W) rotates every change of its
    input by the transposed matrix, and what it outputs then meets W in ``use``: W W^T z is the coherent sum, however the
    change z was made. So the random part of v acting on the whole change of its input is a built source (injected at v's
    output, with every update off), and the size it reaches ``use``'s input with is the forward built part. (The
    backward pass through such a v applies W, the same family as ``use``'s: it is no built source.)"""
    from . import rules, solve
    from .primitives import of
    graph, a, scales, factors = d.graph, d.assumptions, d.scales, d.evaluated_factors
    injected, failures = {}, []
    for v in graph.ops:
        if v.param is not use.param or of(v).param_transposed(v) == of(use).param_transposed(use):
            continue
        _, source = _contract_input(v)
        if all(m is None for m in change[source].values()):
            continue
        random = replace(scales[v.param.name], mu=None, grown=None)
        local = solve._EvalContext(graph, a, factors, like=ctx)
        local.deviations = ctx.deviations
        with local.rule(v, "delta"):
            terms = rule_memo.delta_terms(solve._delta_terms, v, [fwd[t] for t in rules.operands(v)], change,
                                          random, random, local)
        failures.extend(local.violations)
        size = _size({c: m for c, ms in terms.items() for m in [mono_max(ms) if ms else None]})
        if size is not None:
            injected[v.output] = size
    if not injected and not failures:
        return None, True, ()
    off = {name: replace(s, mu=None, grown=None) for name, s in scales.items()}
    with fixpoint.bounded() as raised:
        swept, _, via_forward, _ = solve._sweep(graph, off, a, factors, injected, like=ctx)
    _, target = _contract_input(use)
    failed.extend(swept.failed_rows(failures).get(("delta", target.name), ()))
    return _size(via_forward[target]), swept.settled, tuple(raised)


# how a built share read at an upper bound is noted (`Checked.BOUNDED`): its streams' pre-fixed point
# (`fixpoint.bounded`), a ratio past the scale cap (`_relative`), a built part evaluated above the change (clipped at
# it), the shares' last iterate above the ones it implies (`solve._derived_propagation`), or the whole change built
# where its evaluation does not settle or outgrows the scale cap
BOUND_READ = "read at a pre-fixed point of its streams above their least fixed point (an upper bound)"
RATIO_READ = "read with the whole's parts lowered or dropped (an upper bound)"
CLIP_READ = "read at the change (the built part is at most the change: the operator-norm bound)"
# (`assumptions.NESTED_SHARE`: the premise of every share's certificate, a fixed point's too)
PRE_FIXED_READ = f"read at shares at or above the ones they imply (an upper bound where {NESTED_SHARE})"
WHOLE_CHANGE_READ = "read as the whole change built (the operator-norm bound)"
UPPER_BOUND_READS = (BOUND_READ, RATIO_READ, CLIP_READ, PRE_FIXED_READ, WHOLE_CHANGE_READ)


def derive_propagation(d) -> Propagation:
    """The `Propagation` a derivation implies: the built share of every contraction's input change (`built_parts`), the
    whole change built (0) for every use not listed. A share read at an upper bound (one note per cause, the reads of
    `UPPER_BOUND_READS`) is sound but its maximality unchecked: a `Checked.BOUNDED` note in
    ``d.joint_optimality_unchecked``, owned by `share_owners`. A use whose own evaluation outgrows the scale cap is read
    as the whole change built and recorded in ``d.capped_shares`` (its note: `capped_share`, where it is pinned)."""
    parts = built_parts(d)
    shares = {p.use: p.share for p in parts if p.change is not None}
    d.capped_shares = {p.use: p.capped for p in parts if p.capped is not None}
    d.built_changes = {p.use: p.change for p in parts}
    for p in parts:
        if isinstance(p.capped, _UnsupportedShare):
            note = capped_share(d.graph, p.use, p.capped)
            if note not in d.joint_optimality_unchecked:
                d.joint_optimality_unchecked.append(note)
        if p.change is None or p.capped is not None:
            continue
        if p.settled:
            causes = ([f"its evaluation's streams jump inside the cone ({'; '.join(p.bounded)}): {BOUND_READ}"]
                      * bool(p.bounded)
                      + [f"a ratio outgrows the scale cap ({'; '.join(p.truncated)}): {RATIO_READ}"]
                      * bool(p.truncated)
                      + [f"its built part {p.exceeds} exceeds the change {p.change} on some ray: {CLIP_READ}"]
                      * (p.exceeds is not None))
        else:
            shares[p.use] = ONE
            causes = [f"its evaluation does not settle: {WHOLE_CHANGE_READ}"]
        for why in causes:
            note = Verdict(Checked.BOUNDED, share_owners(d.graph, p.use), f"built share of {p.use}: {why}")
            if note not in d.joint_optimality_unchecked:
                d.joint_optimality_unchecked.append(note)
    return Propagation(tuple((use, share) for use, share in shares.items() if share != ONE))


def share_owners(graph: Graph, use: str) -> tuple[str, ...]:
    """The coefficient owners whose rules may rest on ``use``'s built share (a sound superset): its weight, and every
    parameter and free multiplier of the ops upstream or downstream of any use of that weight (upstream gradients
    pass back through it, downstream tensors read changes its scales size)."""
    from .solve import upstream_ops
    weight = graph.tensors[use].producer.param.name
    uses = [op for op in graph.ops if op.param is not None and op.param.name == weight]
    consumers: dict[int, list] = {}
    for op in graph.ops:
        for t in op.inputs:
            consumers.setdefault(id(t), []).append(op)
    found = {id(op): op for op in [*uses, *upstream_ops([t for op in uses for t in op.inputs])]}
    todo = [op.output for op in uses]
    while todo:
        for op in consumers.get(id(todo.pop()), ()):
            if id(op) not in found:
                found[id(op)] = op
                todo.append(op.output)
    free = {id(o) for o in graph.free_scales}
    return tuple(sorted({o.param.name for o in found.values() if o.param is not None}
                        | {o.output.name for o in found.values() if id(o) in free}))


def capped_share(graph: Graph, use: str, why: str) -> Verdict:
    """The note of ``use``'s share pinned at the bound, its evaluation having outgrown the scale cap (``why``:
    `solve._derived_propagation`)."""
    reason = ("a required reading failed" if isinstance(why, _UnsupportedShare)
              else "its evaluation is past a tractability bound")
    return Verdict(Checked.BOUNDED, share_owners(graph, use),
                   f"built share of {use}: {reason} ({why}): {WHOLE_CHANGE_READ}")


@dataclass(frozen=True)
class _Along:
    """A derivation's evaluated parameterization along one ray, as the axis "t" (`Graph.along`): what `built_parts`
    and `solve._reach` read."""
    graph: Graph
    assumptions: object
    scales: dict
    evaluated_factors: dict


def along_ray(d, rates: dict[str, Fraction]) -> _Along:
    from . import solve
    from .rules import ParamScales
    if refusal := d.ray_refusal(rates):
        raise DerivationError(refusal.reason)
    with scoped(zero_set(d)):
        graph = solve.along_graph(d.graph, rates)
        assumptions = solve._along_assumptions(d.assumptions, rates, d.graph, graph)
    scales = {name: ParamScales(*(None if m is None else along_scale(m, rates) for m in (s.sigma, s.mu, s.grown)))
              for name, s in d.scales.items()}
    return _Along(graph, assumptions, scales, {name: along_scale(m, rates) for name, m in d.evaluated_factors.items()})


def damp_propagation(old: Propagation, new: Propagation, weight) -> Propagation:
    """``old`` moved the fraction ``weight`` of the way to ``new``, per use (exponents are averaged exactly; a use with no
    built part on either side takes ``new``)."""
    uses = [u for u, _ in old.shares] + [u for u, _ in new.shares if u not in dict(old.shares)]
    shares = []
    for use in uses:
        a, b = old.share(use), new.share(use)
        value = b if a is None or b is None else a + (b - a) * weight
        if value != ONE:
            shares.append((use, value))
    return Propagation(tuple(shares))


def extrapolate_propagation(trail: list[Propagation]) -> Propagation | None:
    """Aitken's extrapolation of three successive damped iterates to their limit, per use and per axis: exact when the
    shares move along one linear piece of the (piecewise linear) map, where the damped sequence is geometric. A use whose
    share is None or an envelope in any of the three, or does not move, keeps its latest value. None if nothing
    moves."""
    a, b, c = trail[-3:]
    uses = sorted({u for p in (a, b, c) for u, _ in p.shares})
    shares = []
    for use in uses:
        x0, x1, x2 = a.share(use), b.share(use), c.share(use)
        if not all(is_mono(x) for x in (x0, x1, x2)):
            shares.append((use, x2))
            continue
        d1, d2 = x1 - x0, x2 - x1
        limit = {}
        for axis in x2.axes | d1.axes | d2.axes:
            e1, e2 = d1.get(axis), d2.get(axis)
            limit[axis] = x2.get(axis) if e1 == e2 else x2.get(axis) - e2 * e2 / (e2 - e1)
        shares.append((use, Mono.from_dict(limit).min(ONE)))
    out = Propagation(tuple((u, m) for u, m in shares if m != c.default), c.default)
    return None if out == c else out


# ----- sums over copies: identical, mean-zero or with a training-built common part ----------------------------------

@dataclass(frozen=True)
class CopySum:
    """A sum over copies in a trained gradient (`copy_sums`)."""
    site: str                   # the summing op's output (an expand, a parameter use)
    count: Mono                 # the summed count
    over: tuple[Dim, ...]       # the summed axes' dims (`Assumptions.init_coherent` names them)
    identical: bool             # nothing on the copies' paths separates them: their gradients are identical
    common: bool = False        # training builds a common part (`Assumptions.copy_common`)
    bound: str | None = None    # why it is read coherent as an upper bound: neither identical nor mean-zero derived
    tied: tuple[str, ...] = ()  # depth sums: the trained depth-tied parameters the mean-zero copies are computed from
    members: bool = False       # a broadcast use's input gradient over its parameter's members (`member_axes`)


def _routed_members(op: Op) -> str | None:
    """Why identical members of a routed group (`Graph.route` set its ``support`` k over its group of G) are a bound:
    the gradient reaches k of them, so their coherent sum, sqrt(k G) times its RMS over all (claims.SPARSE_ALIGNED_SUM),
    is attained only by equal terms."""
    over = op.attrs.get("support_over")
    if over is None or over not in op.param.group_dims or op.attrs["support"] == op.param.group:
        return None
    return (f"{op.kind} {op.output.name}: its identical members are routed, {op.attrs['support']} of "
            f"{op.param.group}: their sum over all is an upper bound")


def copy_sums(graph: Graph) -> list[CopySum]:
    """The sums over copies a trained gradient reads (claims.BROADCAST_BACKWARD_SUM): an expand's (`Primitive.copy_axes`),
    a parameter use's (`broadcast_axes`), a broadcast use's input gradient over its members (`member_axes`). Identical
    where nothing separates the copies, mean zero where odd in their own draw on every path and read out (`separated`,
    `read_out`), else a ``bound``; ``common``: training builds a common part."""
    from .onset import gradient_tracked
    from .primitives import differs_at_init, of
    from .primitives.base import linked_slots

    def verdict(op, axes, count, paths, members) -> CopySum | None:
        over = tuple(op.output.dims[k] for k in axes)
        if not paths:
            return None                 # no live path: an identically zero sum
        if all(not p for p, _ in paths):
            routed = _routed_members(op) if members else None
            return CopySum(op.output.name, count, over, routed is None, bound=routed, members=members)
        reach = _reach(graph, op.output)
        inputs = {t.name for t in graph.tensors.values() if t.producer is None}
        separators = frozenset(s for p, _ in paths for s in p if not isinstance(s, Apart)) - inputs     # the weights
        unread = sorted(y.name for y in graph.loss_inputs
                        if y.name in reach and not read_out(graph, y, reach, separators))
        bound = None
        if count.powers and (not all(zero for _, zero in paths) or unread):     # at a fixed count the exponent is exact
            bound = (f"{op.kind} {op.output.name}: its copies' gradients are neither identical nor of mean zero "
                     "(on every path odd in each copy's own draw of a sign-symmetric weight, and every loss input "
                     "they reach read out by a contraction into fixed outputs; not "
                     f"{', '.join(unread) or 'odd on every path: unseparated, apart by data, or no draw flips one copy alone'}"
                     "), so their mean and its size are not derived")
        common = op.param is None and bound is None and _trained_after(graph, op)
        return CopySum(op.output.name, count, over, False, common, bound, members=members)

    def sums_of(op, axes, count, term_paths, members=False) -> list[CopySum]:
        growing = [k for k in axes if op.output.dims[k].size.powers] or list(axes)
        try:
            paths = set().union(*(term_paths(k) for k in growing))
        except UnlinkedAxes as e:       # what reads the copies apart is not derived: read coherent, a bound
            return [CopySum(op.output.name, count, tuple(op.output.dims[k] for k in axes), False,
                            bound=f"{op.kind} {op.output.name}: {e}", members=members)]
        found = verdict(op, axes, count, paths, members)
        return [found] if found is not None else []

    def compute() -> list[CopySum]:
        tracked, out = gradient_tracked(graph), []
        for op in (op for op in graph.ops if tracked[op.output.name]):
            if op.param is not None and op.param.group_dims and op.inputs:
                axes = member_axes(op, linked_slots(op, of(op).axis_links(op)))
                if axes and copy_sum_readers(graph, op.output.name, members=True):
                    apart = frozenset((op.param.name,)) if differs_at_init(op) else frozenset()
                    out += sums_of(op, axes, total_size(tuple(op.output.dims[k] for k in axes)),
                                   lambda k, op=op, apart=apart: separated(graph, op.output, k, apart), members=True)
            axes, linked = of(op).copy_axes(op, repeated=True), {}
            if axes:
                count = op.output.size - op.inputs[0].size
            else:
                if op.param is None or not op.param.trainable or not (op.param.is_matrix or op.has_copies):
                    continue
                linked = linked_slots(op, of(op).axis_links(op))
                axes = broadcast_axes(op, linked)
                count = total_size(tuple(op.output.dims[k] for k in axes))
                if not axes:
                    continue
                summed = _summed_count(op)
                if count != summed:         # what its own reading sums is not these axes: not derived
                    out.append(CopySum(op.output.name, count, tuple(op.output.dims[k] for k in axes), False,
                                       bound=f"{op.kind} {op.output.name}: its gradient sums over {summed}, its "
                                       f"unindexed output axes over {count}"))
                    continue
            out += sums_of(op, axes, count, lambda k, op=op, linked=linked: _term_paths(graph, op, k, linked))
        return out
    return cached(("copy sums",), graph, compute)      # its verdicts read the zero set (`init_provenance`)


def depth_copy_sums(graph: Graph) -> list[tuple[CopySum, tuple[str, ...]]]:
    """A depth-tied parameter's L uses in its block (`Graph.tie_depth`) as copies of one parameter
    (`roles.tied_gradient_means`): identical; mean zero at init, odd in the layer's own draws or zero through its zero
    parameters, with a common part once a parameter of the layer's own it is computed from trains (its update is built
    from the cotangent every layer shares; a depth-tied one's sums every layer's: ``tied``, decided by its step,
    `solve._tied_sources_stated`); else coherent, an upper bound
    (``bound``). With the block's stream updates. Not among `copy_sums`, which are indexed by summed feature dims and
    read by an op's own backward rule: a depth sum is read where the uses are summed (`solve._param_uses`)."""
    from .primitives import of
    from .roles import WHOLE, ZERO_MEAN, blocks, tied_gradient_means

    def compute():
        means, out = tied_gradient_means(graph), []
        for block in blocks(graph).values():
            depth = of(block.stream.producer).stream_depth(block.stream.producer)
            updates = tuple(op.output.name for op in block.updates)
            for op in (op for op in block.ops if op.output.name in means):
                m, odd = means[op.output.name]
                bound = None if m in (WHOLE, ZERO_MEAN) else (
                    f"the L layers' contributions to {op.param.name}'s gradient at {op.output.name} are neither "
                    f"identical nor of mean zero at init ({m.rest}): their common part's size is not derived")
                trained = {k for k in odd if graph.params[k].trainable}
                tied = tuple(sorted(k for k in trained if graph.params[k].depth_tied)) if m == ZERO_MEAN else ()
                common = m == ZERO_MEAN and len(tied) < len(trained)
                out.append((CopySum(op.output.name, depth, (), m == WHOLE, common, bound=bound, tied=tied), updates))
        return out
    return cached(("depth copy sums",), graph, compute)


def member_axes(op, linked: dict) -> tuple[int, ...]:
    """The output axes of a parameter use that only its parameter's group axes index (``linked``: its `linked_slots`):
    its input, read alike by every member, has its gradient summed over them."""
    return tuple(k for k in range(len(op.output.dims))
                 if any(s[:2] == ("param", "group_dims") for s in linked.get(("out", k), ()))
                 and not any(s[0] == "in" for s in linked[("out", k)]))


def broadcast_axes(op, linked: dict) -> tuple[int, ...]:
    """The output axes of a parameter use no parameter axis indexes (``linked``: its `linked_slots`; a sliced use's,
    ``param_slice``, through the attr holding its slice's dims): its gradient sums over them. An axis no link places (a
    pooled one, its entries each from several of its inputs') copies nothing."""
    index = ("param", "attr") if op.attrs.get("param_slice") is not None else ("param",)
    return tuple(k for k in range(len(op.output.dims)) if ("out", k) in linked
                 and not any(s[0] in index for s in linked[("out", k)]))


def _term_paths(graph: Graph, op, k: int, linked: dict) -> set[tuple[frozenset[str], bool]]:
    """`separated` for the gradient terms of copy axis ``k`` of ``op``'s output: a matrix's term g_k x_k^T is also
    separated by the sources its input reads apart along the linked axis (`read_apart`)."""
    if op.param is None or not op.param.is_matrix:
        return separated(graph, op.output, k)
    ins = [(op.inputs[s[1]], s[2]) for s in linked.get(("out", k), ()) if s[0] == "in"]
    return separated(graph, op.output, k, frozenset().union(*(read_apart(graph, y, j) for y, j in ins)))


def _summed_count(op) -> Mono:
    """The count a parameter's own gradient reading sums its copies over: its rule's `rulelang.Under` ``over`` (ONE if
    none)."""
    from .primitives import of
    from .rulelang import Under, semantics, walk
    counts = [semantics.quantity(n.over, op) for n in walk(of(op).rule_set.param_activation)
              if isinstance(n, Under) and n.over is not None]
    return mono_max(counts) if counts else ONE


def copy_common(graph: Graph) -> list[str]:
    """The sums over copies training builds a common part of (`CopySum.common`)."""
    return [c.site for c in copy_sums(graph) if c.common]


def coherent_at_init(graph: Graph, every: bool = False) -> dict[str, tuple[str, ...]]:
    """The sums read coherent at init by default and the names of the dims they are coherent along
    (`Assumptions.init_coherent` None; a given tuple replaces it, but must keep the bounded ones,
    `solve._check_copy_sums`): the growing contractions coherent at init (`init_coherence`), the expands' sums over
    identical copies and those bounded so (`CopySum.bound`; a parameter use's are read through its mean,
    `broadcast_parameter_means`), and the sums no decision covers along those dims (`undecided_sums`). ``every``: each
    such sum along every dim it sums over, coherent or not (the members `rules_data` ablates)."""
    out = {c.op: tuple(d.name for d in (c.over if every else c.coherent)) for c in init_coherence(graph)
           if every or c.coherent}
    for name, dims in undecided_sums(graph).items():
        out[name] = out.get(name, ()) + dims
    for c in copy_sums(graph):
        if (every or c.identical or c.bound) and sum_kind(graph, c) == "expand":
            out[c.site] = out.get(c.site, ()) + tuple(d.name for d in c.over)
    return out


def reads_copies_coherent(graph: Graph, c: CopySum, assumptions) -> bool:
    """Whether resolved ``assumptions`` read the sum over copies ``c`` coherent at init: an expand's
    `Assumptions.init_coherent` entry names every summed dim of it; a parameter use's broadcast mean is read at init; a
    use's members' sum, derived alone (``coherent_members``, `grouped.BROADCAST_BACKWARD`), where identical or bounded."""
    if c.members:
        return c.identical or c.bound is not None
    if sum_kind(graph, c) == "expand":
        dims = next((dims for t, dims in assumptions.init_coherent or () if t.name == c.site), ())
        return not Counter(d.name for d in c.over) - Counter(dims)
    mean = dict(assumptions.broadcast_means or ()).get(c.site)
    return mean is not None and mean.exponent is not None and not mean.training_only


def coherent_copy_sums(graph: Graph, assumptions) -> list[CopySum]:
    """The sums over copies resolved ``assumptions`` read coherent at init (`reads_copies_coherent`), identical ones
    included: the first step's backward reads them so (`step_constants`)."""
    return [c for c in copy_sums(graph) if reads_copies_coherent(graph, c, assumptions)]


def bounded_copy_sums(graph: Graph, assumptions) -> list[CopySum]:
    """Those of `coherent_copy_sums` read so as an upper bound: not identical, and an expand's or bounded
    (`CopySum.bound`; a parameter use's mean given exact is no bound), so the gradients reading them are not attained
    (`solve.unattained_gradients`)."""
    return [c for c in coherent_copy_sums(graph, assumptions)
            if not c.identical and (c.bound or sum_kind(graph, c) != "use")]


def copy_sum_sites(graph: Graph, assumptions, init: dict) -> tuple[frozenset[str], frozenset[str]]:
    """The sites of `coherent_copy_sums` and of `bounded_copy_sums`, at the zero set ``init``."""
    with scoped(init):
        return (frozenset(c.site for c in coherent_copy_sums(graph, assumptions)),
                frozenset(c.site for c in bounded_copy_sums(graph, assumptions)))


def sum_kind(graph: Graph, c: CopySum) -> str:
    """An ``expand``'s copies, a parameter ``use``'s own (read through its broadcast mean,
    `broadcast_parameter_means`) or a use's ``members``'."""
    return "members" if c.members else "expand" if graph.tensors[c.site].producer.param is None else "use"


def copy_sum_readers(graph: Graph, site: str, members: bool = False) -> set[str]:
    """The trained parameters whose gradient reads the sum over copies at ``site``: a broadcast use's own, or those an
    expand's input gradient (or a use's, summed over its ``members``) reaches along the inputs a gradient flows to
    (`primitives.base.backward_cuts`)."""
    op = graph.tensors[site].producer
    if op.param is not None and not members:
        return {op.param.name} if op.param.trainable else set()
    return gradient_sources(graph, op.inputs)


def _stream_writes(graph):
    from .roles import blocks
    return cached(("stream writes",), graph, lambda: {b.stream: b.output for b in blocks(graph).values()})


def gradient_sources(graph, tensors) -> set[str]:
    """Trainable parameters a gradient reaches without crossing a stop or a detached selection."""
    from .primitives.base import backward_cuts
    writes = _stream_writes(graph)
    found, seen, todo = set(), set(), list(tensors)
    while todo:
        t = todo.pop()
        if t.name in seen or t.producer is None:
            continue
        seen.add(t.name)
        if t in writes:
            todo.append(writes[t])
        cut, param_zero = backward_cuts(t.producer)
        if t.producer.param is not None and t.producer.param.trainable and not param_zero:
            found.add(t.producer.param.name)
        todo += [x for x, stopped in zip(t.producer.inputs, cut) if not stopped]
    return found


BOUND_ERRS = ("an over-estimated gradient makes a gradient-scaled lr (SGD's) smaller and an eps tracking it (Adam's) "
              "larger, so the update falls below maximal, and a decay matched to the predicted update dominates it")


def coherent_copies_stated(c: CopySum) -> Stated:
    """A coherent reading of a sum over copies not derived identical (an expand's, `Assumptions.init_coherent`; a use's
    members'): an upper bound on it, derived so (``bound``) or given."""
    why = c.bound or "given; derived a sum of mean-zero copies at init (each odd in its own draw)"
    return Stated("coherent copies", "The sum over the copies is read coherent at either gradient "
                  f"scale, an upper bound: where it is smaller, {BOUND_ERRS}.", at=(c.site,),
                  reasons=(f"{c.site}: {why}",))


def _reach(graph: Graph, t: Tensor) -> set[str]:
    """The tensors a forward path from ``t`` reaches that a gradient flows back along, itself included (a stream's last
    update reaching its next block's start; not through a cut input, a stop_gradient's: `Primitive.backward_zero`)."""
    from .primitives.base import backward_cuts
    from .roles import blocks
    streams = {b.output.name: b.stream.name for b in blocks(graph).values()}
    cut = cached(("backward cuts",), graph, lambda: {op: backward_cuts(op)[0] for op in graph.ops})
    reach = {t.name}
    while True:
        before = len(reach)
        reach |= {streams[name] for name in reach if name in streams}
        reach |= {op.output.name for op in graph.ops
                  if any(x.name in reach and not cut[op][i] for i, x in enumerate(op.inputs))}
        if len(reach) == before:
            return reach


def upstream_sources(graph: Graph, t: Tensor) -> set[Tensor | str]:
    """The input sources, producer outputs and parameter names upstream of a tensor, across gradient cuts."""
    writes = _stream_writes(graph)
    pending, sources = [t], set()
    while pending:
        x = pending.pop()
        if x in sources:
            continue
        sources.add(x)
        if x in writes:
            pending.append(writes[x])
        if (op := x.producer) is not None:
            pending.extend(op.inputs)
            if op.param is not None:
                sources.add(op.param.name)
    return sources


def _ancestors(graph: Graph, names) -> set[str]:
    """The tensors ``names`` are computed from, themselves included."""
    seen, todo = set(), list(names)
    while todo:
        name = todo.pop()
        if name not in seen:
            seen.add(name)
            producer = graph.tensors[name].producer
            todo += [t.name for t in producer.inputs] if producer is not None else []
    return seen


def _trained_after(graph: Graph, site) -> bool:
    """Whether a trainable weight not upstream of ``site`` is an ancestor-or-self of an op after it: its update, built
    from the copies' values, gives their gradients a common part (`CopySum.common`)."""
    upstream = _ancestors(graph, (t.name for t in site.inputs))
    feeds = _ancestors(graph, _reach(graph, site.output) - {site.output.name})
    return any(op.param is not None and op.param.trainable and op.output.name in feeds - upstream and op is not site
               for op in graph.ops)


def read_out(graph: Graph, t: Tensor, reach: set[str], separators: set[str]) -> bool:
    """Whether ``t`` reads the copies (the tensors ``reach``) only through readouts, and the copies' separating weights
    (``separators``) only through the copies: it is of fixed size, and the output of a weight matrix with an init part
    summing over a growing input dim (its input coherent with it or not, a separator too: their Stein term through it
    carries the weight's variance, a pretrained one's read as a random one's; a zero or constant init has none, a zero
    one being the updates built from the copies; the zero set is the enclosing scope's, `zero_at_init`), or of an op
    (a position-wise map, a norm over the fixed outputs) whose inputs the copies reach are all such and whose other
    inputs read no separator."""
    from .primitives import differs_at_init
    producer, out = t.producer, init_provenance(graph)
    if producer is None or any(d.size.powers for d in t.dims):
        return False                    # a growing dim (features, or batch / sequence) is no fixed output
    if producer.param is not None and producer.param.is_matrix:
        return (differs_at_init(producer) and not zero_at_init(producer.param)
                and any(d.size.powers for d in producer.inputs[0].dims if d not in t.dims))
    ins = [x for x in producer.inputs if x.name in reach]
    return bool(ins) and all(read_out(graph, x, reach, separators) for x in ins) and not any(
        separators & {k.removesuffix(OWN) for k in (*out.parity[x.name], *out.lineage[x.name])}
        for x in producer.inputs if x.name not in reach)


def read_apart(graph: Graph, t: Tensor, axis: int) -> frozenset[str]:
    """The random sources ``t``'s entries along feature ``axis`` read apart: those of `random_sources` not read only as
    copies along it (`lineage.copied_along`). A zero or constant init is no source: copies it reads alike stay alike;
    nor is any along an axis of exact copies (`copies.exact_axes`: at init; at every step too, the dynamics keeping
    copies of symmetric parameters symmetric, computed ones exactly so only under `assumptions.EXACT_COPIES`, which
    `copies.exact_copies` states)."""
    from .copies import exact_axes
    if axis in exact_axes(graph).get(t.name, ()):       # a graph input's slices: never exact copies
        return frozenset()
    read = init_provenance(graph).lineage[t.name]
    return frozenset((read.keys() & random_sources(graph)) - lineage.copied_along(read, axis))


def random_sources(graph: Graph) -> frozenset[str]:
    """The graph inputs and the parameters drawn per entry (`primitives.differs_at_init`): what reads apart."""
    from .primitives import differs_at_init
    return frozenset({x.name for x in graph.tensors.values() if x.producer is None} | {
        op.param.name for op in graph.ops if op.param is not None and differs_at_init(op)})


def zero_tensors(graph: Graph) -> dict[str, bool]:
    """Per tensor, whether it is exactly zero at init (`onset.zero_at_init` at the zero set `init_provenance` reads)."""
    from .onset import zero_at_init
    return _cached("zero tensors", graph, None, lambda init: zero_at_init(graph, zero_params(graph, init))[1])


def slice_facts(graph: Graph):
    """`measurable.analyse` (negating one slice of a draw: which entries flip alone) with each draw whose every read
    adds it per entry to a value nonzero at init, and whose entries no two reads see (`reread_params`), taken as zero:
    it flips along with its input's slice (x + b at -x, -b), as a zero one does (added to a zero value, it would be
    taken for an exact zero)."""
    from . import measurable
    from .primitives import of
    from .primitives.base import sign_symmetric_draw

    def compute(init):
        zeros, uses = zero_tensors(graph), {}
        for op in graph.ops:
            if op.param is not None:
                uses.setdefault(op.param.name, []).append(op)
        joint = {name for name, ops in uses.items() if not any(
            op.has_copies or zeros[op.inputs[0].name] or not sign_symmetric_draw(op)
            or not of(op).rescaling(op).param_summand for op in ops)} - reread_params(graph)
        return measurable.analyse(graph, init | dict.fromkeys(joint, "zero"))
    return _cached("slice facts", graph, None, compute)


class Apart(Enum):
    """A separating source that is no tensor (`separated`): typed, so it never meets a tensor's name."""
    TARGETS = "loss targets"        # the data a loss reads apart along each axis of its input
    DIFFERING = "unread operands"   # what separates copies an operand differs along, no random source read apart


def separated(graph: Graph, t: Tensor, axis: int, apart: frozenset = frozenset()) -> set[tuple[frozenset[str], bool]]:
    """Per live path from the copies along ``t``'s ``axis`` (already ``apart`` by those sources) to the loss or to an op
    summing them: the sources separating them (a parameter drawn per entry along them, a non-affine op's operand read
    apart, `own_odd`'s draws, `Apart`) and whether they are mean zero there (`own_odd` finds a draw). Inputs given no
    gradient (`Primitive.backward_zero`) are not followed; a stream carries the copies into its next block, whose own
    parameters (`local_sources`) are fresh draws there."""
    from .copies import exact_axes, shared
    from .onset import loss_upstream
    from .primitives import of
    from .primitives.base import PARAM, Sums, backward_cuts, linked_slots
    from .roles import blocks
    live, loss = loss_upstream(graph), {x.name for x in graph.loss_inputs}
    streams = {b.output.name: (b.stream, frozenset(local_sources(graph, b))) for b in blocks(graph).values()}
    facts, zeros, exact = slice_facts(graph), zero_tensors(graph), exact_axes(graph)
    lineages = init_provenance(graph).lineage
    site = t.producer
    constant = site.param is None or of(site).rescaling(site).param_summand     # a copy, an added parameter
    multiplied = not constant and PARAM in of(site).odd_slots(site)

    def sources(op, slot) -> frozenset[str]:
        if slot[0] == "param":
            return frozenset() if shared(op) else frozenset((op.param.name,))
        if slot[0] != "in" or of(op).affine(op):
            return frozenset()
        y, j = op.inputs[slot[1]], slot[2]
        apart = read_apart(graph, y, j)
        if apart or j in exact.get(y.name, ()):
            return apart
        # not exact copies (`copies.exact_axes`) though no source reads apart (a shared matrix's leaves): they differ
        return lineages[y.name].keys() & random_sources(graph) or frozenset((Apart.DIFFERING,))

    def flipped(y, j, w) -> frozenset | None:
        """The axes of ``w`` (`measurable.Facts.sliced`' pairs) negating one copy's slice along which negates ``y``'s
        entry of that copy along axis ``j`` alone; empty where ``y`` is independent of ``w`` (zero at init: reading no
        entry of it at all); None where neither."""
        if zeros[y.name]:       # its slice facts hold at the point only; the summand differentiates through it
            return None if w in lineages[y.name] else frozenset()
        pairs = frozenset(pair for axis, pair, _ in facts.sliced[y.name].get(w, ()) if axis == j)
        return pairs or (frozenset() if facts.independent(y, w) else None)

    def own_odd(op, ins, params, fresh) -> frozenset[str]:
        """The draws whose slice flip (a symmetry of their law) negates one copy's gradient summand at ``op`` alone: of
        its factors (the value at ``t``'s derivative, operands ``ins``, parameter slots ``params``, ``t``'s Jacobian)
        each flips alone or not, an odd number flipping. A draw outside ``t``'s lineage (or a later layer's, ``fresh``)
        moves neither the value nor the Jacobian; where ``t``'s parameter multiplies, their flips cancel."""
        out = set()
        for w in facts.flips:
            value = None if zeros[t.name] else flipped(t, axis, w)      # at a zero value, facts are the point's
            if w in fresh:
                value = frozenset()
            elif not constant:
                value = frozenset() if w not in lineages[t.name] or (multiplied and value is not None) else None
            own = [frozenset((s[1:],)) if not shared(op) else None for s in params if op.param.name == w]
            factors = [value, *(flipped(y, j, w) for y, j in ins), *own]
            flips = [f for f in factors if f]       # each: w's axes one copy's slice flip negates it along; must share one
            if None not in factors and len(flips) % 2 and frozenset.intersection(*flips):
                out.add(w)
        return frozenset(out)

    paths, seen, todo = set(), set(), [(t, axis, apart, frozenset())]
    while todo:
        x, k, carried, fresh = todo.pop()
        if (x.name, k, carried, fresh) in seen:
            continue
        seen.add((x.name, k, carried, fresh))
        if x.name in loss:
            paths.add((carried | {Apart.TARGETS}, False))
        if x.name in streams:
            stream, local = streams[x.name]
            todo.append((stream, k, carried, fresh | local))
        for op in (op for op in graph.ops if op.output.name in live and x in op.inputs):
            linked = linked_slots(op, of(op).axis_links(op))
            cut, _ = backward_cuts(op)
            for i in (i for i, y in enumerate(op.inputs) if y is x and not cut[i]):
                group = linked.get(("in", i, k), [("in", i, k)])
                read = carried.union(*(sources(op, slot) for slot in group))
                outs = [slot[1] for slot in group if slot[0] == "out"] or list(of(op).repeats(op, i, k))
                if not outs and of(op).sums is Sums.NONE:      # regrouped, not summed: kept apart along its output
                    outs = list(range(len(op.output.dims)))
                todo += [(op.output, m, read, fresh) for m in outs]
                if not outs:
                    ins = [(op.inputs[s[1]], s[2]) for s in group if s[0] == "in" and (s[1] == i or not of(op).affine(op))]
                    params = [s for s in group if s[0] == "param" and of(op).affine(op)]
                    if len(ins) + len(params) < 2 and not of(op).affine(op):
                        paths.add((read, False))            # a nonlinear sum of one operand: not read
                        continue
                    odd = own_odd(op, ins, params, fresh)
                    paths.add((read | odd, bool(odd)))
    return paths


def broadcast_parameter_means(graph: Graph):
    """Each parameter use's broadcast sum's (`copy_sums`; none: no sum) mean: a structural zero, identical copies'
    whole gradient, or a stated Theta(1) loss/data mean, training-built or, where the sum is a bound, at init too."""
    return cached(("broadcast means",), graph, lambda: _broadcast_parameter_means(graph))


def _broadcast_parameter_means(graph: Graph):
    from .onset import eps_dominated, invariances     # cycle: onset imports solve, which imports provenance

    # a normaliser its eps sets is no invariance
    dominated = _cached("eps dominated", graph, None, lambda init: eps_dominated(graph, zero_params(graph, init)))
    null = invariances(graph, dominated=dominated).null_uses
    sums = {c.site: c for c in copy_sums(graph) if not c.members}
    out = []
    for op in graph.ops:
        if op.param is None:
            continue
        c = sums.get(op.output.name)
        if op.output.name in null:
            mean = BroadcastMean(None)
        elif c is None:
            mean = BroadcastMean(Mono(), training_only=True)
        elif c.identical:
            mean = BroadcastMean(Mono())
        else:
            over = f"over {', '.join(sorted(d.name for d in c.over))} at {op.output.name}"
            if c.bound:
                mean = BroadcastMean(Mono(), f"mean loss-gradient contribution {over}, at init too ({c.bound})",
                                     bound=True)
            else:
                mean = BroadcastMean(Mono(), f"training-time mean loss-gradient contribution {over}",
                                     training_only=True, bound=True)
        out.append((op.output.name, mean))
    return tuple(out)
