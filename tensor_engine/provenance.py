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
  give E[q k] = E[a a'] != 0 (``contract(a, a)`` is read as coherent whatever this says). Operands that read one
  source only at distinct coordinates (the rows of a packed projection, `lineage`) are odd under flipping the
  entries one of them reads (`apart`).
* `correlated_operands`: the ops whose rules read two operands as independent that read one source entry at one
  coordinate (each tensor's `lineage`, tracked in the same sweep): their exponents rest on a stated non-cancellation
  (`solve.derive`), every constant read from their independence rejects (`Correlated.reject`), except the init moment
  of a scalar function of one Gaussian tensor (`scalar_maps`) and of a use reading its weight's own rows (`own_rows`).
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
from collections import Counter
from collections.abc import Iterable, Mapping
from fractions import Fraction
from functools import reduce
from itertools import product

from . import exponents, fixpoint, lineage, rule_memo
from .assumptions import BroadcastMean, Checked, GradientScale, Propagation, Stated, Structure, Verdict
from .claims.core import regimes_active
from .errors import DerivationError, ScaleTooComplex, SearchExhausted
from .exponents import ONE, Envelope, Mono, Scale, _groups, is_mono, message, mono_max, mono_min
from .bitmask import Registry
from .graph import AVERAGED, DENSE, Dim, Graph, Param, Tensor, along_scale, total_size
from .overlap import overlap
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


def feature_mean(t: Tensor, out) -> tuple[str, list[str]]:
    """ZERO (and the flips that make it so) where a flip makes ``t``'s entries odd along a feature sum: a random
    source's (`zero_mean`) or, reading only data, a data input's (`INDEPENDENT_DATA`); else UNDECIDED (coherent)."""
    read, data = out.lineage[t.name].keys(), _data((t,), out)
    if zero_mean(t.name, out) or odd_product(data, {}) and read <= out.inputs:
        return ZERO, [k for k in Parity.of(data).odd_keys() if not k.endswith(OWN)]
    return UNDECIDED, sorted(read)


def position_mean(ts: tuple[Tensor, ...], out) -> tuple[str, list[str]]:
    """How the product of ``ts``' entries at one position is shared across positions. A parameter is one draw every
    position shares, so only data flips decide. ZERO: odd under a sign-symmetric data input (`INDEPENDENT_DATA`) that
    every factor reading it reads position-wise (`InitProvenance.mixed`), so distinct positions are orthogonal. SHARED:
    every input read is such data (a draw's mean, or a mix's common part: an upper bound where independent draws leave
    a fraction, tanh(W x) tanh(V x)). UNDECIDED: an undeclared input (ids, position indices, fixed maps) or none."""
    data = _data(ts, out)
    odd = [k for k in Parity.of(data).odd_keys() if k in out.inputs]
    unmixed = [k for k in odd if not any(k in out.mixed[t.name] for t in ts)]
    if unmixed:
        return ZERO, unmixed
    # through a norm the lineage drops its input; the data parity keeps a symmetric one's key
    read = set().union(*(out.lineage[t.name].keys() for t in ts))
    inputs = sorted((read | {k.removesuffix(OWN) for k in data}) & out.inputs)
    declared = bool(inputs) and all(out.data_parity[k] for k in inputs)
    return SHARED if declared else UNDECIDED, inputs


def record_sum(op, out, over: tuple[Dim, ...], along: tuple[bool, ...], repeated: tuple, mean: tuple[str, list[str]]
               ) -> None:
    """Records ``op``'s sum of its first input's entries over growing dims ``over`` (a count's too,
    `Primitive.count_dims`; a dim may repeat) as a `Contraction`, coherent (an LLN sum) along the entries of ``over``
    ``along`` marks: ``repeated`` lists per entry the sources read at several coordinates along it, ``mean``
    (`feature_mean`, `position_mean`) how its entries share a mean."""
    reading, sources = mean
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
                                        operands=(0,)))


def correlated(t: Tensor, parity: Mapping, shared, out) -> bool:
    """Whether ``t``'s terms differing along a summed axis it reads the sources ``shared`` at several coordinates along
    (`repeated_axes`) may correlate (E[t_i t_j] != 0), so a sum over it is coherent: they share a source or their mean
    is not derived zero (`feature_mean`), unless ``parity`` (``t``'s, as `summed_parity` reads it) is odd under the own
    values of a source ``t`` reads at distinct coordinates along it, which flips t_i and not t_j."""
    read = out.lineage[t.name]
    own = {k.removesuffix(OWN) for k in Parity.of(parity).odd_keys() if k.endswith(OWN)}
    return (bool(shared) or feature_mean(t, out)[0] != ZERO) and not any(k in read and k not in shared for k in own)


def repeated_axes(read: dict, t: Tensor, axes) -> tuple[list[str], ...]:
    """Per summed feature axis of ``t`` (``axes``, `attr_axes`), the sources ``read`` (``t``'s lineage, or one laid out
    as ``t``) reads one entry of at two coordinates differing along it, whatever their other summed coordinates
    (`lineage.repeated_along`)."""
    return tuple(lineage.repeated_along(read, axis, t.dims[axis].extent, tuple(axes)) for axis in axes)


def product_coherence(operands, lineages, parities, axes, out) -> tuple[tuple[bool, ...], tuple[frozenset, ...],
                                                                       frozenset, tuple[bool, ...]]:
    """Per summed axis of a sum of the ``operands``' products (``axes``: (dim, axis) pairs in the one layout of their
    ``lineages``, `attr_axes`), whether it is read coherent: CLT only where the product (``parities``: the operands'
    `summed_parity`, the second's sources `apart` from the first renamed, `apart_read`) stays odd under a source no two
    terms differing along the axis read one entry of. Dropped along an axis: the sources read one entry of at two such
    terms (`lineage.repeated_along`), but not through reads diluted over at least all the terms (`lineage.diluted`: they
    add at most the CLT size; the oddness is then read with those diluted factors held fixed); those no lineage reads (a
    Gaussian product reads its input only through its Gram); every key of an operand whose lineage reads such a shared
    source its own parity omits (its oddness may rest on a joint flip with it, `Bias.init_parity`). Returns per axis
    whether it is coherent, the sources shared along it and whether it is read CLT only through a dilution
    (`DILUTED_READS`), and the unread sources."""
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
        shared = frozenset(lineage.repeated_along(terms, axis, d.extent, free))
        dropped = shared | unread
        kept = [par_generic(p) if quiet & shared else {k: v for k, v in p.items() if name(k) not in dropped}
                for p, quiet in zip(factors, silent)]
        return shared, not odd_product(*kept)
    extent = sum(d.size.get("width") for d, _ in axes)
    terms = lineage.undiluted(read, extent)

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


def grows(dims) -> bool:
    return any(d.size.get("width") > 0 for d in dims)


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
    zdot: list[str] = field(default_factory=list)                    # W x products with a W^T input (TP's Z-dot)
    pretrained: frozenset = frozenset()                              # pretrained parameters (rows not independent)
    reread: frozenset = frozenset()     # parameters whose entries more than one read sees (`reread_params`)
    inputs: frozenset = frozenset()                                  # graph inputs (sources of the data law)
    law: dict[str, str] = field(default_factory=dict)                # tensor -> its law at init, if known (`Primitive.law`)
    zero: frozenset = frozenset()                                    # parameters exactly zero at init (`zero_params`)
    fixed: frozenset = frozenset()                                   # parameters of no growing dim (fixed-size draws)
    mixed: dict[str, frozenset] = field(default_factory=dict)        # tensor -> inputs it reads across positions
    deterministic: frozenset = frozenset()  # tensors fixed at init: zero, or of such by an op adding no lineage
                                            # source and reading no random parameter (dropout masks are not read)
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
    return frozenset(name for name, p in graph.params.items() if _zero(p, init))


def _zero(p: Param, init: dict) -> bool:
    return (p.zero_init or init.get(p.name) == "zero") and not p.pretrained


_memo: ContextVar[dict | None] = ContextVar("provenance_memo", default=None)


def zero_at_init(p: Param) -> bool:
    """Whether ``p`` is exactly zero at init (`zero_params`, with the enclosing `memoized`'s ``init``)."""
    return _zero(p, (_memo.get() or {}).get("init", {}))


def memoized_state() -> dict | None:
    """The enclosing `memoized`'s state (its ``init``: a zero set the rules read without an argument), or None."""
    return _memo.get()


@contextmanager
def scoped(init: dict):
    """`memoized` at ``init`` unless a scope is already open (a derive's own zero set wins)."""
    if _memo.get() is not None:
        yield
        return
    with memoized(init):
        yield


def zero_set(d) -> dict:
    """The zero set derivation ``d`` was derived under (`derive`'s ``init``; none for an evaluation)."""
    return d.derived_with[1] if d.derived_with else {}


@contextmanager
def memoized(init: dict):
    """Within it (one derive, the graph unchanged), `init_provenance` and `correlated_operands` run once per graph, for
    the parameters ``init`` zeroes."""
    token = _memo.set({"init": init})
    try:
        yield
    finally:
        _memo.reset(token)


def _cached(kind: str, graph: Graph, init: dict | None, compute):
    memo = _memo.get()
    if init is None:
        init = {} if memo is None else memo["init"]
    if memo is None:
        return compute(init)
    key = (kind, id(graph), zero_params(graph, init))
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
    from .primitives import of              # cycle: the primitives import provenance
    from .roles import blocks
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
            out.writes = {name: _local_free(lineage.merged(out.lineage[t.name] for op in block.ops
                                                           if of(op).stream_role == "update" for t in op.inputs[1:]),
                                            local[name])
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


def _local_free(entries: dict, local: set[str]) -> dict:
    return {k: v for k, v in entries.items() if k.removesuffix(OWN) not in local}


def _layers(block, out: InitProvenance, local: set[str]) -> tuple[dict, dict, dict]:
    """The parity, lineage and data parity the block's stream carries from its other layers: its output's, without the
    block's own parameters."""
    name = block.output.name
    return tuple(_local_free(d[name], local) for d in (out.parity, out.lineage, out.data_parity))


def _position_mixed(graph: Graph, streams: dict) -> dict[str, frozenset]:
    """The graph inputs each tensor reads across positions: through an op not position-wise (`PositionMap.rows` None:
    it reads another position, or declares no map), a stream's start carrying its layers' (a fixed point)."""
    from .primitives import of
    carried: dict[str, tuple[frozenset, frozenset]] = {}
    while True:
        reads = {t.name: frozenset((t.name,)) for t in graph.tensors.values() if t.producer is None}
        mixed = dict.fromkeys(reads, frozenset())
        for op in graph.ops:
            read, mix = carried.get(op.output.name, (frozenset(), frozenset()))
            reads[op.output.name] = read.union(*(reads[t.name] for t in op.inputs))
            mixed[op.output.name] = (reads[op.output.name] if of(op).position_map(op).rows is None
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
                         mixed=mixed)
    deterministic = set(zeros)
    par, data, trans, lin = out.parity, out.data_parity, out.transposes, out.lineage
    sweep, shadow = Sweep(out), Sweep(replace(out, parity=data, contractions=[], zdot=[]), data=True)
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
    if of(op).sums is Sums.NONE:            # no sum (its axis links may not even be derivable: a reshape's layout)
        return ins
    links = [ends for ends in rules.summed_links(op) if grows((rules.slot_dim(op, ends[0]),))]
    if not links or grows(op.output.dims):
        return ins
    extent = sum(rules.slot_dim(op, ends[0]).size.get("width") for ends in links)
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
    flipped by no one coordinate's own values."""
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


def distinct_uses(p: lineage.Piece, q: lineage.Piece) -> bool:
    """Whether two pieces read independent uses of one matrix: in the width limit its Gaussian products W x and W y
    with E[x y] = 0 there (an odd product, `source`) are independent; over a fixed summed side or of a pretrained
    matrix (``via`` None) they stay dependent (E[(w.x)^2 (w.y)^2] carries (x.y)^2; its rows are not independent)."""
    return p.via is not None and q.via is not None and odd_product(dict(p.via), dict(q.via))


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

COHERENT_AVERAGE = Stated(
    "coherent averages",
    "averages over a growing count whose operands meet at init (`Assumptions.init_coherent`: their averaged count): "
    "their cross moment "
    "at one position (E[p_s v_s], a delta rule's E[(q . k_s) v_s]; across positions for `Dependence.across` pairs) "
    "does not vanish with the count, so the sum is read as coherent (LLN), its Cauchy-Schwarz bound "
    "(claims.ATTEND_COHERENT_BOUND, WEIGHTED_SUM_COHERENT, DELTA_RULE_READOUT_MOMENT (1)): a "
    "normalised average keeps the values' scale, an unnormalised sum gains the count. The bound holds on every draw; "
    "it bounds the expected square at the product of the operands' scales where the logits are within O(1) on every "
    "draw, so the weights O(1/T) (attention, pool, route; a causal row "
    "also needs T <= c (q + 1), which leaves out the first ~T/c rows; weights <= 1 alone give only T^2 ms(P) <= T), "
    "and for the delta rule's unbounded scores under a fourth-moment reading E[(a_s v_s)^2] <~ E[a_s^2] E[v_s^2]; so "
    "the derived multipliers and lrs are on the stable side."
    " It is attained while that cross moment is Theta(1) and the effective count is the declared one (a decayed memory"
    " averages O(1) positions: the read is smaller). The cross moment's size is a statistic of the data and init laws,"
    " not derived: the constants read from it refuse. Sums the backward takes through such an average are still read "
    "as CLT sums at the init gradient scale (executed flatter); the training scale reads them aligned",
    consequence=("weighted_sum_coherent",))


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

GRAM_ACROSS_POSITIONS = Stated(
    "a shared input's Gram across positions",
    "averages whose operands meet across positions through one graph input (`Dependence.across`) are read coherent, "
    "attained while that input's Gram across positions is Theta(1) in mean square: exact in rank through linear and "
    "per-position-scaled maps of a fixed-size input (one-hot ids: E[C_sr^2] = sum_v p_v^2, a constant; the delta "
    "rule's bound, claims.DELTA_RULE_SHARED_PROJECTION), and through a nonlinear map an assumption on the data and "
    "the kernel, E[K(x_s, x_r)^2] = Theta(1); a vanishing kernel leaves an upper bound. A score-value covariance "
    "read (`Assumptions.across_overlaps`; p36, claims.attention_score_scale_moment) needs one normed input of fresh "
    "i.i.d. Gaussian q, k, v maps, every op from it declared (`overlap`; P its Gram's inverse effective rank: through a "
    "lookup max(pi, 1 / width), pi the ids' collision chance, 1 / vocab under `UNIFORM_IDS`, a skewed law raises it), "
    "score variance lambda <= s_0, head_dim > 32 s_0 eventually (stated, not checked from exponents), and a stated "
    "value_independence beta; it holds along a ray, exponents only (at Theta(1) scores, zeta = 0, no unit-scaling "
    "constant comes from m + lambda P: it needs p36's integral (6)), the crossover (the values' common part against "
    "var(scores) P) at a constant the theory leaves undetermined. An average whose init moment carries the meeting "
    "(`Dependence.across_moment`: attend, pool) reads E|o|^2 = |v|^2 ((1 - rho) E sum_s p_s^2 + rho E M^2), rho the "
    "values' mean correlation across positions and M the row mass: exact for exchangeable positions and weights "
    "independent of the values' Gram (`softmax.SCORE_ROWS`); repeated ids repeat their scores, which that law drops, "
    "and it omits the score-value covariance")

UNCORRELATED_COORDINATES = Stated(
    "operand coordinates uncorrelated",
    "ops reading an operand's coordinates along a fixed dim as uncorrelated where its lineage reads one source entry "
    "at several of them (`Dependence.uncorrelated`): a rotation of each pair keeps them uncorrelated, a copy does not "
    "(k copies multiply a contraction's second moment by k); lineage cannot tell them apart, so it is not derived")


def noncancelling(found: list[Correlated]) -> Stated:
    """NONCANCELLING for the ops ``found`` whose exponents it covers."""
    ops = ", ".join(dict.fromkeys(c.op for c in found if not c.derived or c.growing))
    return replace(NONCANCELLING, statement=f"{ops}: {NONCANCELLING.statement}")


@dataclass(frozen=True)
class Correlated:
    """An op whose rules read a dependence of its operands as absent (``reason``) through ``sources``. ``derived``: its
    exponents account for it (a coherent contraction or average); ``growing``: the axes the count it averages them
    over grows along (a coherent average, `COHERENT_AVERAGE`); ``uncorrelated``: their cross moments vanish (a product
    odd under a source flip; an own-value flip is a symmetry of the width limit only), so a sum of their second moments
    (`Dependence.sum`) holds. ``issue``: what its reading leaves undetermined, reported with the derivation;
    ``repeated_ids``: through ids that may repeat, whose Gram stays Theta(1) where the values do not decorrelate
    (value_independence 0), which settles it; ``logits``: an across meeting's `Dependence.logits`, over ``count``;
    ``across``: a meeting only across positions (not at the same ones); ``overlap``: there, the exponent of P^1/2 of
    its shared input (`overlap.overlap`), None where not derived; ``along``: (operand, dim) of a reading of one
    operand's entries along a dim as uncorrelated."""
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
    overlap: Mono | None = None
    along: tuple[int, str] | None = None

    def __str__(self) -> str:
        return f"{self.op}: {self.kind} {self.reason}"

    def refusal(self, what: str) -> str:
        return f"{self}: its {what} has no rule for correlated operands"

    def reject(self, what: str):
        raise DerivationError(self.refusal(what))


def _dim_names(dims) -> str:
    return ", ".join(d.name for d in dims)


def _names(sources) -> str:
    return ", ".join(map(repr, sources))


def without_sources(parity: dict, names: frozenset) -> dict:
    """``parity`` with the keys of ``names`` dropped (a pretrained weight's sign flip is no symmetry of its law)."""
    return {k: v for k, v in parity.items() if k.removesuffix(OWN) not in names}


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
    from .primitives import of
    prov = init_provenance(graph, init)
    lineages, pretrained, inputs = prov.lineage, prov.pretrained, prov.inputs

    found, stated, given, rotated, gram = [], [], [], [], []
    for op in graph.canonical_ops():
        dependence = of(op).dependence(op)
        coherent = {i for c in prov.contractions if c.coherent and not c.clt and c.op == op.output.name
                    for i in c.operands}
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
                given.append(f"{op.output.name} ({_names(through_norm)})")
            coupled = sorted(name for name in la.keys() & lb.keys() if any(p.coupled for p in la[name] | lb[name]))
            unknown = sorted(prov.undetermined)
            if met or coupled or unknown:
                but = (f"both read {_names(met)} at the same coordinates" if met else
                       f"both read {_names(coupled)} within one group a fixed-size statistic couples" if coupled else
                       f"they read {_names(unknown)}, which do not settle within {SWEEP_BUDGET} sweeps")
                odd = not unknown and odd_product(without_sources(prov.parity[a.name], pretrained),
                                                  without_sources(apart(a, b, prov.parity[b.name], prov), pretrained))
                record(f"reads {a.name} and {b.name} as independent at init, but {but}",
                       sorted(set(met or coupled) | set(unknown)), uncorrelated=odd)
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
                         "(a rule reading the score-value covariance decides it where `overlap.overlap` derives P: "
                         "every op from one normed shared input declares its carry, `Primitive.overlap_carry`)")
            across = dict(issue=issue, repeated_ids=repeats, count=averaged,
                          logits=None if dependence.logits is None else dependence.logits.name)
            if (i, j) in met_pairs:     # met at the same positions too: one record, carrying the across read's checks
                found[met_pairs[i, j]] = replace(found[met_pairs[i, j]], **across)
            elif a is b:    # a tensor with itself: the op's rule reads its Gram aligned, a contraction, not an average
                if issue:
                    found.append(Correlated(op.output.name, op.kind, f"reads {a.name}'s Gram across positions aligned",
                                            tuple(shared), derived=True, issue=issue, repeated_ids=repeats))
                continue
            else:
                record(f"reads {a.name} and {b.name} as uncorrelated across positions at init, but both read "
                       f"{_names(shared)}: the products of their covariances across positions do not cancel", shared,
                       across=True, overlap=overlap(op), **across)
            gram.append(op.output.name)
        means = tuple(op.inputs[i] for i in dependence.means)
        read_coherent = any(c.op == op.output.name and c.growing for c in found)   # one coherent record per average
        if growing and means and not read_coherent and (mean := position_mean(means, prov))[0] == SHARED:
            record(f"reads its averaged terms ({', '.join(t.name for t in means)}) as uncorrelated across positions at "
                   f"init, but they share a mean or mix of the sign-symmetric data {_names(mean[1])}", mean[1])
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
            dim = t.dims[axis]
            repeated = lineage.repeated_along(lineages[t.name], axis, dim.extent)
            if repeated:
                rotated.append(f"{op.output.name} ({t.name} along {dim.name}: {_names(repeated)})")
        for i in dependence.layers:
            t = op.inputs[i]
            repeated = sorted(prov.writes.get(graph.stream_of(t).name, {}).keys() | prov.undetermined)
            if repeated:
                record(f"reads the entries of {t.name} over its stream's layers as independent at init, but every "
                       f"layer writes {_names(repeated)}", repeated)
    found += [Correlated(c.op, c.kind, ("reads its sum as a CLT sum, but it is coherent at init" if not c.clt else
                                        f"reads its sum as coherent at init along {_dim_names(c.coherent)} of CLT sums "
                                        f"along {_dim_names(c.clt)}") + f" ({c.reason})", derived=True)
              for c in prov.contractions if c.coherent]
    if any(not c.derived or c.growing for c in found):     # a coherent average reads its terms' products too
        from .scalar_maps import GAUSSIAN_SOURCE, scalar_maps     # cycle: scalar_maps reads provenance
        stated += [noncancelling(found)] + [GAUSSIAN_SOURCE] * bool(scalar_maps(graph, prov, {c.op for c in found}))
    from .own_rows import OWN_ROW, own_rows                         # cycle: own_rows reads provenance
    stated += [OWN_ROW] * any(row.missing is None for row in own_rows(graph, prov).values())
    stated += [stated_for(s, labels) for s, labels in ((GIVEN_INPUT, given), (UNCORRELATED_COORDINATES, rotated),
                                                       (GRAM_ACROSS_POSITIONS, gram)) if labels]
    return found, tuple(dict.fromkeys(stated))


def score_readers(graph: Graph) -> tuple[str, ...]:
    """The averages whose rules read their score-value covariance (`rulelang.RuleSet.reads_logits`)."""
    from .primitives import of
    return tuple(name for name in averages(graph)
                 if (rule_set := of(graph.tensors[name].producer).rule_set) is not None and rule_set.reads_logits)


def across_overlaps(graph: Graph) -> tuple[tuple[str, Mono], ...]:
    """`Assumptions.across_overlaps` derived from structure: the score readers meeting only across positions through an
    input whose overlap is derived."""
    readers = score_readers(graph)
    return tuple(sorted((c.op, c.overlap) for c in correlated_operands(graph)[0]
                        if c.overlap is not None and c.op in readers))


def averages(graph: Graph) -> tuple[str, ...]:
    """The output names of the ops that average over a count (`Dependence.averaged`)."""
    from .primitives import of
    return tuple(op.output.name for op in graph.ops if of(op).dependence(op).averaged is not None)


def coherent_averages(graph: Graph) -> tuple[str, ...]:
    """The output names of the averages over a growing count whose operands meet at init (`COHERENT_AVERAGE`)."""
    return tuple(dict.fromkeys(c.op for c in correlated_operands(graph)[0] if c.growing))


def coherent_reads(graph: Graph) -> tuple[tuple[Tensor, tuple[str, ...]], ...]:
    """`Assumptions.init_coherent` derived from structure: per op, the dims its sums are read coherent along at init
    (`coherent_at_init`) and its averaged count where its average is coherent (`coherent_averages`, `graph.AVERAGED`)."""
    named = coherent_at_init(graph)
    for name in coherent_averages(graph):
        named[name] = named.get(name, ()) + (AVERAGED,)
    return tuple((graph.tensors[name], dims) for name, dims in named.items())


def stated_for(stated: Stated, labels) -> Stated:
    """``stated`` for the ops (and what they read) ``labels`` name, each once."""
    return replace(stated, statement=f"{', '.join(dict.fromkeys(labels))}: {stated.statement}")


def coherence_disagreements(graph: Graph, init_coherent: tuple[tuple[Tensor, tuple[str, ...]], ...] | None = None
                             ) -> list[Contraction]:
    """Growing contractions whose derived init coherence differs from the engine's per-dim override."""
    from .assumptions import Assumptions
    from .rules import coherent_dims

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
    first = first or first_steps(graph)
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

def first_steps(graph: Graph, steps: int = 4, orders=None) -> dict[str, dict[str, int]]:
    """Return first nonzero steps and, when supplied, first steady-order steps up to ``steps``."""
    from .onset import onset
    on = onset(graph, strict=False)

    def within(d):
        return {k: v for k, v in d.items() if v is not None and v <= steps}
    out = {"delta": within(on.change), "grad": within(on.grad), "update": within(on.update)}
    if orders is not None:
        for key, quantity in (("delta", "delta"), ("grad", "tensor_grad"), ("update", "update")):
            out[key + "_order"] = within({name: orders.first(quantity, name) for name in orders.steady[quantity]})
    return out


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


def _gradient_flow(graph: Graph, assumptions, scales: dict):
    """The loss gradient's flow: (per op, (input, the backward regimes its gradient rests on, at training gradient
    scale their trained readings, `Stated.trained`, each with its `Stated.summed`: the gradients upstream sum its
    vectors; at a use `backward_scale` certifies, its coefficient alone) for each input the gradient reaches; per
    trained parameter op, the regimes its own gradient reading (`rules.param_activation`) rests on; per op, the inputs
    whose forward scale its backward and its own gradient reading read; the tensors the loss's gradient reaches; per
    tensor, the trained parameters upstream of it along the flow). stop_gradient and frozen parameters cut it; a
    repeated block is upstream of its own stream."""
    from . import backward_scale, rules
    from .claims.core import claims_used, regimes_read
    from .primitives import of
    from .roles import blocks
    training = assumptions.gradient_scale == GradientScale.TRAINING
    certified = backward_scale.budgets(graph, assumptions)

    def readings(regimes, use=None):
        """At training gradient scale their trained readings; a certified ``use``'s backward its coefficient alone."""
        read = [backward_scale.reading((r.trained or r) if training else r, use, certified) for r in regimes]
        return tuple(dict.fromkeys(read + [r.summed for r in read if r.summed is not None]))

    flows, own, reads = {}, {}, {}      # flows: op -> (input, the regimes its gradient rests on) per input reached
    for op in graph.ops:                # at unit tensor scales: the regimes read and the flow do not depend on them
        p = scales[op.param.name] if op.param is not None else None
        factor = ONE if op.has_factor else None
        unit = [ONE] * len(op.inputs)
        with claims_used(), regimes_read(len(op.inputs)) as regimes:   # out of any enclosing log
            grads = rules.backward(op, unit, ONE, p, factor, assumptions)
        use = op.output.name if op.param is not None and of(op).applies_matrix else None     # W0^T g reaches input 0
        flows[op] = [(t.name, readings((r for index, r in regimes if index == i), use if i == 0 else None))
                     for i, (t, grad) in enumerate(zip(op.inputs, grads)) if grad is not None]
        trained = op.param is not None and op.param.trainable
        if trained:
            activation, regimes = own_reading(op, assumptions)
            own[op] = readings(regimes)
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
    entering: dict[str, frozenset[str]] = {}
    while True:                         # a block's parameters enter at its stream, to a fixed point
        upstream = {t.name: entering.get(t.name, frozenset()) for t in graph.tensors.values() if t.producer is None}
        for op in graph.ops:
            mine = {op.param.name} if op.param is not None and op.param.trainable else set()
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
                        parameters: Iterable[str], owner: Mapping[str, str] | None = None) -> ReadRegimes:
    """The backward regimes at ``gradient_scale`` of the ``parameters`` a reader evaluates, each under its ``owner``
    (default itself; a slice's: its parameter)."""
    regimes = backward_regimes(graph, replace(assumptions, gradient_scale=gradient_scale), scales)
    by_param: dict[str, tuple[Stated, ...]] = {}
    for name in (name for name in parameters if name in regimes):
        key = name if owner is None else owner[name]
        by_param[key] = tuple(dict.fromkeys(by_param.get(key, ()) + regimes[name]))
    return ReadRegimes(by_param)


def backward_regimes(graph: Graph, assumptions, scales: dict) -> dict[str, tuple[Stated, ...]]:
    """The regimes each trained parameter's gradient rests on: an op's backward regimes (`claims.core.regimes_read`)
    whose input gradient the loss's gradient reaches, given to the trained parameters upstream of that input along the
    gradient's flow (`_gradient_flow`)."""
    flows, _, _, live, upstream = _gradient_flow(graph, assumptions, scales)
    out: dict[str, tuple[Stated, ...]] = {}
    for op in (op for op in graph.ops if op.output.name in live):
        for t, regimes in flows[op]:
            for name in sorted(upstream[t]) if regimes else ():
                out[name] = tuple(dict.fromkeys(out.get(name, ()) + regimes))
    return out


def gradient_premises(graph: Graph, assumptions, scales: dict) -> dict[str, tuple[Stated, ...]]:
    """Every premise each trained parameter's gradient readings rest on, wherever it is reported: the backward regimes
    of the ops on its backward path and of its own reading; where one of those readings reads an input's forward scale,
    the premises (`Primitive.stated`) of every op that input is computed from, and of a backward-path op its own (a
    LayerNorm's centring premise sets the divisor its backward reads); and a backward-path op's weight's own premises
    and its op's (the weight scale its backward reads, conservatively for every weighted op)."""
    from . import primitives
    from .primitives.base import SCALE
    from .roles import blocks
    flows, own, reads, live, upstream = _gradient_flow(graph, assumptions, scales)
    cones: dict[str, tuple[Stated, ...]] = {}
    repeated = blocks(graph).values()

    def cone(name: str) -> tuple[Stated, ...]:
        """The premises of every op ``name``'s scale is computed from (a repeated block's stream: its block's too); an
        input whose scale the op's output is invariant to (`Primitive.invariance`'s `SCALE`: a norm's) adds nothing."""
        if name not in cones:
            cones[name] = ()            # a repeated block reaches its own stream: the cycle adds nothing
            producer = graph.tensors[name].producer
            sources = []
            if producer is not None:
                kinds = primitives.of(producer).invariance(producer, frozenset(), [frozenset()] * len(producer.inputs))
                sources = [t.name for t, kind in zip(producer.inputs, kinds) if SCALE not in kind]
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
    """The part of one contraction's input change that was built through the weight's transpose, in absolute size
    (`Propagation.sizes`)."""
    use: str                 # the use (its output tensor's name)
    param: str
    input: str
    change: Mono | None      # the input's change per step (None: it does not change)
    built: Mono | None       # the exponent of its built part (None: no part is built through this weight)
    settled: bool = True     # the evaluations it was read off reached their fixed points
    capped: str | None = None   # why its own evaluation is past a tractability bound (`built` is then the change)
    bounded: tuple[str, ...] = ()   # the streams `built` was read off above their least fixed point
    truncated: tuple[str, ...] = ()     # the ratios (an update's built part of its gradient) read above their value
    nested: str | None = None   # why its built evaluation read every contraction whole (its sizes' ascent failed)
    # the uses whose update's built part was read over the W0-only whole below the trained gradient (above its value
    # where the dropped grown part is attained)
    grown_dropped: tuple[str, ...] = ()

    @property
    def whole(self) -> bool:
        """Whether the whole change is read built: capped, or the built part at least the change on every ray."""
        return self.capped is not None or self.change is not None and self.built is not None \
            and self.change.le(self.built)

    @property
    def exceeds(self) -> Scale | None:
        """The built part where it is not at most the change on every ray (`Propagation.share` reads it clipped)."""
        if self.capped is not None or self.change is None or self.built is None or self.built.le(self.change):
            return None
        return self.built

    def __str__(self) -> str:
        built = "whole" if self.whole else "none" if self.built is None else str(self.built)
        return f"{self.use:14s} {self.param:12s} input {self.input:12s} change {self.change}  built {built}"


def contractions(graph: Graph) -> list:
    """The linear uses whose weight has more fan-in than fan-out on some axis (readouts, tied heads, a shared K / V
    projection into fixed kv heads, LoRA's A, routers). Only they can act faster on a coherent (W^T-built) change than on
    an independent one: the coherent gain fan_in - fan_out/2 exceeds the CLT gain fan_in/2 exactly where fan_in >
    fan_out (`Linear.propagation_fans`: a broadcast stack's is the stacked matrix's)."""
    from .primitives import of
    out = []
    for op in graph.ops:
        if op.param is not None and op.param.is_matrix and of(op).applies_matrix:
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
                and of(c).applies_matrix]
    for use in contractions(graph):
        x = use.inputs[0]
        share = None if d.delta[x.name] is None else built_share(d.assumptions, use, d.delta[x.name])
        if share is None or d.scales[use.param.name].sigma is None:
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


BUILT_PASSES = 8            # ascents of the built sizes `built_parts` takes before reading every contraction whole

# the normal-form search steps (`exponents.search_budget`) one built sweep may take, past which it is refused as one
# past the scale cap is: a tractability bound, not derived, that like `exponents.MAX_MONOMIALS` decides which uses are
# derived and which read coarser or capped (so DeepSeek-V4.1's rules depend on it; sizes: findings 2026-11-16). A
# replayed or cached search charges its steps, so the outcome is the computation's alone.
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
    part of the gradient at V's output that came through u's backward relative to the whole (the Z-dot term of W x,
    claims.NETSOR_YANG_ZDOT): Adam, sign, Muon and SGD alike respond to a part of a gradient in proportion to its
    relative size. The part is read at its bound, the whole at most its W0-only backward (on the trained activations):
    the trained whole's grown part is only a bound, which would under-read the share. u's backward is W0^T g (a
    broadcast stack's stacked, `Linear.propagation_fans`). Every primitive propagates the part by its own delta rule (a
    route's selection held where its flips are dominated, `built_reading`, and its steps' updates are scaled alike).
    Same-orientation uses of W all build; an opposite-orientation use builds by its forward pass
    (`_built_through_opposite_uses`); a built gradient stops at a fixed-size tensor (`solve._backward`). A built part
    through a pooling or inner product into a growing tensor keeps its size, and a contraction V it passes reads its
    part built through V^T at most min(V's built size, the part's size) (`Propagation.share` of a size with no
    ``derived_at``), at the least fixed point of those sizes at ``d``'s scales (ascending from nothing built,
    `BUILT_PASSES`; not reached, read whole). Upper-bound reads: streams whose least fixed point jumps
    (`BuiltPart.bounded`, inside `fixpoint.bounded`), ratios past the scale cap (`_relative`, `BuiltPart.truncated`; a
    built sweep past it reads them coarser, `_coarsened`). A use is `capped` where no reading below the whole change
    fits the cap, or its gradient part or forward built part (which have none) outgrow it."""
    from . import rules, solve
    from .primitives import of
    graph, a, scales, factors = d.graph, d.assumptions, d.scales, d.evaluated_factors
    uses = contractions(graph)
    if not uses:
        return []
    ctx, fwd, change, streams = solve._sweep(graph, scales, a, factors)
    acts = solve._activations(a, fwd, change)
    grad, _ = solve._backward(graph, acts, scales, ctx)
    reading = built_reading(graph, a, fwd, change, uses)      # the selections held where the flips are dominated
    # a share's whole: at most the trained gradient, at most its W0-only backward where that reaches the tensor
    init = {name: replace(s, grown=None) for name, s in scales.items()}
    try:
        at_init, _ = solve._backward(graph, acts, init, ctx)
    except ScaleTooComplex as error:        # no use has a whole to read its share over: each read at the bound
        return [BuiltPart(use.output.name, use.param.name, use.inputs[0].name, w, w, ctx.settled, None if w is None
                          else f"the share's W0-only whole: {error}") for use in uses
                for w in (_size(change[use.inputs[0]]),)]
    reached = {t: g if g is None or at_init.get(t) is None else mono_min((g, at_init[t])) for t, g in grad.items()}
    settled = ctx.settled
    kept = _CEILINGS.get()
    # (the starts read at their change: only the solve's rows and statements read them, no sweep)
    unscaled = tuple((name, rule_memo.param_key(s)) for name, s in scales.items())
    ceilings = {} if kept is None else kept.setdefault((graph, replace(reading, propagation=None, grown_starts=None)),
                                                       {})
    throughs = {}

    def through_of(use):
        """(the gradient of ``use``'s seeds (W0^T g at its same-orientation uses) passed back through the graph, whether
        that backward sweep settled)."""
        if use.output.name not in throughs:
            seeds = {}
            for v in graph.ops:
                if v.param is use.param and of(v).param_transposed(v) == of(use).param_transposed(use) \
                        and grad[v.output] is not None:
                    factor = ctx.factor(v) if v.has_factor else None
                    (gx, *_) = rules.backward(v, [acts[t] for t in v.inputs], grad[v.output], init[v.param.name],
                                              factor, a)
                    if gx is not None:
                        seeds.setdefault(v.inputs[0], []).append(gx)
            ctx.unsettled = []
            throughs[use.output.name] = solve._backward(graph, acts, scales, ctx, seeds)[0], ctx.settled
        return throughs[use.output.name]

    def parts_at(nested) -> list[BuiltPart]:
        """Every use's built part, the built evaluations reading the other contractions' built sizes of ``nested``."""
        swept = {}      # scaled scales -> the sweep's settledness, changes and logs, or its refusal
        parts = []
        for use in uses:
            x = use.inputs[0]
            whole = _size(change[x])
            if whole is None:
                parts.append(BuiltPart(use.output.name, use.param.name, x.name, None, None))
                continue
            try:
                through, backward_settled = through_of(use)

                def scaled_updates(budget: int):
                    """(a key of the scales, (the scales, every trained update scaled by its built part of the
                    gradient, each ratio within ``budget`` monomials; the ratios' notes))."""
                    scaled, truncated, ratios = dict(scales), [], {}
                    for name, s in scales.items():
                        if s.mu is None:        # not trained: no update to scale
                            continue
                        built = mono_max(_relative(through[o.output], reached[o.output], truncated, budget)
                                         for o in graph.ops if o.param is graph.params[name]
                                         and through[o.output] is not None and reached[o.output] is not None)
                        scaled[name], ratios[name] = replace(s, mu=None if built is None else s.mu + built), built
                    held = nested.held_selection and selection_steps_alike(graph, scales, ratios)
                    return (tuple((name, rule_memo.param_key(s)) for name, s in scaled.items()),
                            (scaled, truncated, replace(nested, held_selection=held)))

                def built_sweep(key, scaled):
                    key = key, scaled[2].held_selection
                    if isinstance(swept.get(key), (ScaleTooComplex, SearchExhausted)):  # failed for an earlier use
                        raise swept[key].with_traceback(None)
                    if key in swept and not regimes_active():   # (a replay would skip `regimes_read`'s regimes)
                        swept[key][3].replay()
                    else:
                        try:
                            with fixpoint.bounded() as raised, exponents.search_budget(BUILT_SEARCH_STEPS):
                                (built_ctx, _, built_change, _), logs = rule_memo.recorded(
                                    lambda: solve._sweep(graph, scaled[0], scaled[2], factors, like=ctx,
                                                         ceiling=streams))
                        except (ScaleTooComplex, SearchExhausted) as error:
                            swept[key] = error
                            raise
                        swept[key] = built_ctx.settled, built_change, tuple(raised), logs
                    return swept[key][:3], scaled[1]

                start, refused = ceilings.get(use.output.name, (exponents.MAX_MONOMIALS, None))
                if start < 1:
                    raise refused.with_traceback(None)
                try:
                    ((built_settled, built_change, bounds), truncated), refused, budget = _coarsened(
                        scaled_updates, built_sweep, unscaled, start, refused)
                except (ScaleTooComplex, SearchExhausted) as error:
                    ceilings[use.output.name] = 0, error
                    raise
                if refused is not None:
                    ceilings[use.output.name] = budget, refused
                    truncated.append(_coarsened_note(refused, budget))
                built = _size(built_change[x])
                dropped = tuple(o.output.name for o in graph.ops
                                if o.param is not None and scales[o.param.name].mu is not None
                                and reached[o.output] != grad[o.output]
                                and None not in (through[o.output], reached[o.output])
                                and _relative(through[o.output], reached[o.output], [])
                                != _relative(through[o.output], grad[o.output], []))
                # (every update off there: the selections' steps have the injected part's one share)
                forward, forward_settled, forward_bounds = _built_through_opposite_uses(d, nested, use, ctx, fwd,
                                                                                        change)
            except (ScaleTooComplex, SearchExhausted) as error:     # this use alone is read at the bound
                parts.append(BuiltPart(use.output.name, use.param.name, x.name, whole, whole, settled, str(error)))
                continue
            parts.append(BuiltPart(use.output.name, use.param.name, x.name, whole,
                                   mono_max(v for v in (built, forward) if v is not None),
                                   settled and backward_settled and built_settled and forward_settled,
                                   bounded=bounds + forward_bounds, truncated=tuple(truncated),
                                   grown_dropped=dropped))
        return parts

    # the built evaluations' reading of the contractions: the least fixed point of their sizes at these scales,
    # ascending from nothing built (monotone: gpt-6-pro P65 sections 4.2, 5.1; an unsettled part read whole, as
    # `derive_propagation` reads it); every other reader of a share keeps its whole change built
    sizes = Propagation(tuple((use.output.name, None) for use in uses if _size(change[use.inputs[0]]) is not None))
    for _ in range(BUILT_PASSES):
        parts = parts_at(replace(reading, propagation=sizes))
        implied = Propagation(tuple((p.use, p.change if p.whole or not p.settled else p.built) for p in parts
                                    if p.change is not None))
        if implied == sizes:
            return parts
        if not _ascends(sizes, implied):
            why = "the sizes stepped down"
            break
        sizes = implied
    else:
        why = f"no fixed point within {BUILT_PASSES} passes"
    return [replace(p, nested=why) for p in parts_at(replace(reading, propagation=Propagation()))]


def selection_steps_alike(graph: Graph, scales: dict, ratios: dict) -> bool:
    """Whether every re-selecting op's steps have one built share in a part (`built_reading`'s premise): the trained
    updates upstream of its ranked input and ranking, across gradient cuts, scaled alike (``ratios``: parameter -> its
    built ratio, None where none of it is built). A part with another ratio, such as a common shift cut from the use's
    gradient, can decide the swaps while the whole step dominates them."""
    from . import rules
    sources = cached(("selection sources",), graph, lambda: [
        {s for t in (rules.ranked(op), rules.operands(op)[len(op.inputs)]) for s in upstream_sources(graph, t)
         if isinstance(s, str)} for op in graph.ops if rules.reselects(op)])
    return all(len({ratios.get(name) for name in names if scales[name].mu is not None}) <= 1 for names in sources)


def built_reading(graph: Graph, a, fwd: dict, change: dict, uses: list):
    """The assumptions a built evaluation reads at ``a``'s forward scales and changes: the selections held where every
    re-selecting op's flips are dominated (`Primitive.flips_dominated`), else ``a``. A flip has no linear response in
    RMS, but its mean along a built direction is linear in the step's built part; its random part is independent of the
    contractions ``uses`` where none reads its input coherently at init (`init_coherence`: else the swapped values may
    lie in its row space, and nothing is held)."""
    from . import rules
    from .primitives import of
    if a.held_selection:
        return a
    coherent = ({c.op for c in init_coherence(graph) if c.coherent} if a.init_coherent is None
                else {getattr(t, "name", t) for t, dims in a.init_coherent if dims})     # the reading the sweep reads
    if any(use.output.name in coherent for use in uses):
        return a
    try:
        if all(of(op).flips_dominated(op, a, fwd, change) for op in graph.ops if rules.reselects(op)):
            return replace(a, held_selection=True)
    except (ScaleTooComplex, SearchExhausted):      # the comparison past a tractability bound: the flips kept
        pass
    return a


def _ascends(before: Propagation, after: Propagation) -> bool:
    """Whether every listed size of ``after`` is at least ``before``'s, on every ray (none built is the least)."""
    old, new = dict(before.sizes), dict(after.sizes)
    return old.keys() <= new.keys() and all(old.get(use) is None or size is not None and old[use].le(size)
                                            for use, size in new.items())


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


def _built_through_opposite_uses(d, a, use, ctx, fwd, change) -> tuple[Mono | None, bool, tuple[str, ...]]:
    """The size of the change of ``use``'s input built by the forward pass through the weight's OTHER orientation,
    whether that evaluation settled, and where it is an upper bound (`BuiltPart.bounded`).

    A use v of the same weight in the opposite orientation (W^T z where ``use`` applies W) rotates every change of its
    input by the transposed matrix, and what it outputs then meets W in ``use``: W W^T z is the coherent sum, however the
    change z was made. So the random part of v acting on the whole change of its input is a built source (injected at v's
    output, with every update off), and the size it reaches ``use``'s input with is the forward built part. (The
    backward pass through such a v applies W, the same family as ``use``'s: it is no built source.)"""
    from . import solve
    from .primitives import of
    graph, scales, factors = d.graph, d.scales, d.evaluated_factors
    injected = {}
    for v in graph.ops:
        if v.param is not use.param or of(v).param_transposed(v) == of(use).param_transposed(use):
            continue
        if all(m is None for m in change[v.inputs[0]].values()):
            continue
        random = replace(scales[v.param.name], mu=None, grown=None)
        local = solve._EvalContext(graph, a, factors, like=ctx)
        terms = rule_memo.delta_terms(solve._delta_terms, v, [fwd[t] for t in v.inputs], change, random, random, local)
        size = _size({c: m for c, ms in terms.items() for m in [mono_max(ms) if ms else None]})
        if size is not None:
            injected[v.output] = size
    if not injected:
        return None, True, ()
    off = {name: replace(s, mu=None, grown=None) for name, s in scales.items()}
    with fixpoint.bounded() as raised:
        swept, _, via_forward, _ = solve._sweep(graph, off, a, factors, injected, like=ctx)
    return _size(via_forward[use.inputs[0]]), swept.settled, tuple(raised)


# how a built share read at an upper bound is noted (`Checked.BOUNDED`): its streams' pre-fixed point
# (`fixpoint.bounded`), a ratio past the scale cap (`_relative`) or over the whole's W0-only backward, a built part
# evaluated above the change (clipped at it), the shares' last iterate above the ones it implies
# (`solve._derived_propagation`), the whole change built where its evaluation does not settle or outgrows the scale
# cap, or every contraction whole where the sizes' ascent fails (`built_parts`)
BOUND_READ = "read at a pre-fixed point of its streams above their least fixed point (an upper bound)"
RATIO_READ = "read with the whole's parts lowered or dropped (an upper bound)"
GROWN_WHOLE_READ = "read over the whole's W0-only backward (an upper bound where the dropped grown part is attained)"
CLIP_READ = "read at the change (the built part is at most the change: the operator-norm bound)"
PRE_FIXED_READ = "read at built sizes at or above the ones they imply (an upper bound)"
WHOLE_CHANGE_READ = "read as the whole change built (the operator-norm bound)"
NESTED_READ = "read with every contraction in its built evaluation built whole (an upper bound)"
UPPER_BOUND_READS = (BOUND_READ, RATIO_READ, GROWN_WHOLE_READ, CLIP_READ, PRE_FIXED_READ, WHOLE_CHANGE_READ,
                     NESTED_READ)


def derive_propagation(d) -> Propagation:
    """The `Propagation` a derivation implies: the built size of every contraction's input change (`built_parts`), the
    whole change built for every use not listed (one whose built part is at least its change). A size read at an upper
    bound (one note per cause, the reads of `UPPER_BOUND_READS`) is sound but its maximality unchecked: a
    `Checked.BOUNDED` note in ``d.joint_optimality_unchecked``, owned by `share_owners`. A use whose own evaluation
    outgrows the scale cap is read as the whole change built and recorded in ``d.capped_shares`` (its note:
    `capped_share`, where it is pinned)."""
    parts = built_parts(d)
    sizes = {p.use: p.built for p in parts if p.change is not None and not p.whole}
    d.capped_shares = {p.use: p.capped for p in parts if p.capped is not None}
    d.built_changes = {p.use: p.change for p in parts}
    for p in parts:
        if p.change is None or p.capped is not None:
            continue
        if p.settled:
            causes = ([f"its evaluation's streams jump inside the cone ({'; '.join(p.bounded)}): {BOUND_READ}"]
                      * bool(p.bounded)
                      + [f"a ratio outgrows the scale cap ({'; '.join(p.truncated)}): {RATIO_READ}"]
                      * bool(p.truncated)
                      + [f"the trained gradient's grown part leads at {', '.join(p.grown_dropped)}: {GROWN_WHOLE_READ}"]
                      * bool(p.grown_dropped and p.built is not None and not p.whole)
                      + [f"its built part {p.exceeds} exceeds the change {p.change} on some ray: {CLIP_READ}"]
                      * (p.exceeds is not None)
                      + [f"its built sizes' ascent failed ({p.nested}): {NESTED_READ}"] * (p.nested is not None))
        else:
            sizes.pop(p.use, None)
            causes = [f"its evaluation does not settle: {WHOLE_CHANGE_READ}"]
        for why in causes:
            note = Verdict(Checked.BOUNDED, share_owners(d.graph, p.use), f"built share of {p.use}: {why}")
            if note not in d.joint_optimality_unchecked:
                d.joint_optimality_unchecked.append(note)
    return Propagation(tuple(sizes.items()), derived_at=tuple((use, d.built_changes[use]) for use in sizes))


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
    return Verdict(Checked.BOUNDED, share_owners(graph, use),
                   f"built share of {use}: its evaluation is past a tractability bound ({why}): {WHOLE_CHANGE_READ}")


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
    graph = solve.along_graph(d.graph, rates)
    scales = {name: ParamScales(*(None if m is None else along_scale(m, rates) for m in (s.sigma, s.mu, s.grown)))
              for name, s in d.scales.items()}
    return _Along(graph, solve._along_assumptions(d.assumptions, rates, d.graph, graph), scales,
                  {name: along_scale(m, rates) for name, m in d.evaluated_factors.items()})


def _shares_of(trail: list[Propagation], given: dict) -> tuple[list[dict], dict]:
    """Each iterate's share per use listed in any of them, at the change it was derived at (`Propagation.derived_at`;
    else at ``given``, the evaluation's; an unlisted use reads 0, the whole change, or None where nothing is built), and
    each use's latest change (none: its input does not change, no part to read)."""
    uses = {use for p in trail for use, _ in p.sizes}
    changes = {use: c for use, c in given.items() if c is not None} | {use: c for p in trail for use, c in p.derived_at}
    return [{use: p.share(use, changes.get(use)) for use in uses} for p in trail], changes


def _sizes(shares: dict, changes: dict, latest: Propagation) -> Propagation:
    """The Propagation reading ``shares`` at ``changes``, ``latest``'s reading of unlisted uses kept."""
    return Propagation(tuple((use, None if s is None or use not in changes else s + changes[use])
                             for use, s in shares.items()),
                       latest.whole, tuple((use, c) for use, c in changes.items() if use in shares))


def damp_propagation(old: Propagation, new: Propagation, weight, changes: dict) -> Propagation:
    """``old`` moved the fraction ``weight`` of the way to ``new``, per use in shares at each one's own change (averaged
    exactly; a use with no built part on either side takes ``new``'s reading), read at the latest changes (``changes``:
    the evaluation's, for a size given without one)."""
    (before, after), changes = _shares_of([old, new], changes)
    listed = dict(new.sizes)
    moved = {use: b if before[use] is None or b is None else before[use] + (b - before[use]) * weight
             for use, b in after.items()}
    return _sizes({use: s for use, s in moved.items() if use in listed or s != after[use]}, changes, new)


def extrapolate_propagation(trail: list[Propagation], changes: dict) -> Propagation | None:
    """Aitken's extrapolation of three successive damped iterates to their limit, per use and per axis, in shares at
    each iterate's change: exact when the shares move along one linear piece of the (piecewise linear) map, where the
    damped sequence is geometric. A use without a built part or an envelope in any of the three, or not moving, keeps
    its latest value (``changes``: as `damp_propagation`'s). None if nothing moves."""
    (a, b, c), changes = _shares_of(trail[-3:], changes)
    shares = {}
    for use, x2 in c.items():
        x0, x1 = a[use], b[use]
        if not all(is_mono(x) for x in (x0, x1, x2)):
            shares[use] = x2
            continue
        d1, d2 = x1 - x0, x2 - x1
        limit = {}
        for axis in x2.axes | d1.axes | d2.axes:
            e1, e2 = d1.get(axis), d2.get(axis)
            limit[axis] = x2.get(axis) if e1 == e2 else x2.get(axis) - e2 * e2 / (e2 - e1)
        shares[use] = Mono.from_dict(limit).min(ONE)
    out = _sizes(shares, changes, trail[-1])
    return None if out == _sizes(c, changes, trail[-1]) else out


# ----- sums over copies: identical, mean-zero or with a training-built common part ----------------------------------

@dataclass(frozen=True)
class CopySum:
    """A sum over copies in a trained gradient (`copy_sums`)."""
    site: str                   # the summing op's output (an expand, a broadcast parameter use)
    count: Mono                 # the summed count
    over: tuple[Dim, ...]       # the summed axes' dims (`Assumptions.init_coherent` names them)
    identical: bool             # nothing on the copies' paths separates them: their gradients are identical
    common: bool = False        # training builds a common part (`Assumptions.copy_common`)
    mean: bool = False          # a broadcast use's copies, apart in the forward, of no derived zero mean at init
    bound: str | None = None    # why it is read coherent as an upper bound: neither identical nor mean-zero derived


def copy_sums(graph: Graph) -> list[CopySum]:
    """The sums over copies a trained parameter's gradient reads (`onset.gradient_tracked`): an ``expand``'s backward
    over `Primitive.copy_axes`, a trained broadcast parameter's over its output's axes no parameter axis indexes
    (claims.BROADCAST_BACKWARD_SUM: K^2 m^2 + K s^2), along each summed axis that grows (each if none does).

    Copies nothing separates (`separated`, `read_apart`) have identical gradients: coherent at either scale. Copies
    random weights or data separate have gradients J_c^T l'(y) of mean zero where every loss input y they reach is read
    out (`read_out`): by Stein's lemma in the readouts' random weights their mean sums over their fixed outputs
    (data alone gives none: d f(x d) is even in d; cases executed in test_copy_sum). Over a growing count a sum that is
    neither is read coherent, an upper bound (``bound``, stated: `coherent_at_init`); a broadcast use's copies apart
    in the forward have their ``mean`` read instead (`broadcast_parameter_means`). ``common``: training
    builds a common part (`_trained_after`, `solve._copy_stated`)."""
    from .onset import gradient_tracked
    from .primitives import of

    def compute() -> list[CopySum]:
        tracked, out = gradient_tracked(graph), []
        inputs = {t.name for t in graph.tensors.values() if t.producer is None}
        for op in (op for op in graph.ops if tracked[op.output.name]):
            axes = of(op).copy_axes(op, repeated=True)
            apart = frozenset()         # what reads the copies apart in the forward (`read_apart`)
            if axes:
                count = op.output.size - op.inputs[0].size
            else:
                if op.param is None or not op.param.trainable or not op.has_copies:
                    continue
                axes = broadcast_axes(op)
                count = total_size(tuple(op.output.dims[k] for k in axes))
                if not axes or count != _summed_count(op):
                    continue            # its gradient sums over a count no output axis carries (keys, sources)
                apart = frozenset().union(*(read_apart(graph, op.output, k) for k in axes))
            over = tuple(op.output.dims[k] for k in axes)
            growing = [k for k in axes if op.output.dims[k].size.powers] or list(axes)
            paths = [separated(graph, op.output, k) for k in growing]
            verdicts = set().union(*(v for v, _ in paths))
            if not verdicts:
                continue                # no live path: an identically zero sum
            if verdicts == {False} and not apart:
                out.append(CopySum(op.output.name, count, over, True))
                continue
            common = op.param is None and _trained_after(graph, op)
            separators = apart.union(*(s for _, s in paths)) - inputs
            reach = _reach(graph, op.output)
            unread = [y for y in reach & {t.name for t in graph.loss_inputs}
                      if not read_out(graph, graph.tensors[y], reach, separators)]
            if apart:                   # its mean is read, an upper bound (`broadcast_parameter_means`)
                out.append(CopySum(op.output.name, count, over, False, mean=bool(count.powers and unread)))
                continue
            bound = None
            if count.powers and (False in verdicts or unread):
                bound = (f"{op.kind} {op.output.name}: its copies' gradients are neither identical nor of mean zero "
                         "(every path separated and every loss input they reach read out by a contraction into fixed "
                         f"outputs; not {', '.join(sorted(unread)) or 'a path reading no random source'}): their common "
                         "part's size is not derived")
            out.append(CopySum(op.output.name, count, over, False, common, bound=bound))
        return out
    return cached(("copy sums",), graph, compute)      # its verdicts read the zero set (`init_provenance`)


def broadcast_axes(op) -> tuple[int, ...]:
    """The output axes of a parameter use that no parameter axis indexes (`Primitive.axis_links`): its copies."""
    from .primitives import of
    from .primitives.base import linked_slots
    linked = linked_slots(op, of(op).axis_links(op))
    return tuple(k for k in range(len(op.output.dims)) if not any(s[0] == "param" for s in linked.get(("out", k), ())))


def copy_common(graph: Graph) -> list[str]:
    """The sums over copies training builds a common part of (`CopySum.common`)."""
    return [c.site for c in copy_sums(graph) if c.common]


def identical_copies(graph: Graph) -> list[str]:
    """The sums over copies whose gradients are identical (`copy_sums`)."""
    return [c.site for c in copy_sums(graph) if c.identical]


def coherent_at_init(graph: Graph, every: bool = False) -> dict[str, tuple[str, ...]]:
    """The sums read coherent at init by default and the names of the dims they are coherent along
    (`Assumptions.init_coherent` None, with `coherent_reads`' averaged counts; a given tuple replaces it, but must keep
    the bounded ones, `solve._check_copy_sums`): the growing contractions coherent at init (`init_coherence`), the sums over identical
    copies and those bounded so (`CopySum.bound`). ``every``: each such sum along every dim it sums over, coherent or
    not (the members `rules_data` ablates)."""
    out = {c.op: tuple(d.name for d in (c.over if every else c.coherent)) for c in init_coherence(graph)
           if every or c.coherent}
    for c in copy_sums(graph):
        if every or c.identical or c.bound:
            out[c.site] = out.get(c.site, ()) + tuple(d.name for d in c.over)
    return out


def reads_copies_coherent(c: CopySum, assumptions) -> bool:
    """Whether ``assumptions`` read the sum over copies ``c`` coherent: its `Assumptions.init_coherent` entry names
    every summed dim of it."""
    dims = next((dims for t, dims in assumptions.init_coherent or () if t.name == c.site), ())
    return not Counter(d.name for d in c.over) - Counter(dims)


def coherent_copy_sums(graph: Graph, assumptions) -> list[CopySum]:
    """The sums over copies not derived identical that ``assumptions`` read coherent (`Assumptions.init_coherent`):
    an upper bound on each, so the gradients reading them are not attained (`solve.unattained_gradients`)."""
    return [c for c in copy_sums(graph) if not c.identical and reads_copies_coherent(c, assumptions)]


def copy_sum_readers(graph: Graph, site: str) -> set[str]:
    """The trained parameters whose gradient reads the sum over copies at ``site``: a broadcast use's own, or those an
    expand's input gradient reaches along the inputs a gradient flows to (`primitives.base.backward_cuts`)."""
    from .primitives.base import backward_cuts
    op = graph.tensors[site].producer
    if op.param is not None:
        return {op.param.name} if op.param.trainable else set()
    found, seen, todo = set(), set(), list(op.inputs)
    while todo:
        t = todo.pop()
        if t.name in seen or t.producer is None:
            continue
        seen.add(t.name)
        cut, param_zero = backward_cuts(t.producer)
        if t.producer.param is not None and t.producer.param.trainable and not param_zero:
            found.add(t.producer.param.name)
        todo += [x for x, stopped in zip(t.producer.inputs, cut) if not stopped]
    return found


BOUND_ERRS = ("an over-estimated gradient makes a gradient-scaled lr (SGD's) smaller and an eps tracking it (Adam's) "
              "larger, so the update falls below maximal, and a decay matched to the predicted update dominates it")


def coherent_copies_stated(c: CopySum) -> Stated:
    """A coherent reading (`Assumptions.init_coherent`) of a sum over copies not derived identical: an upper bound on
    it, derived so (``bound``) or given."""
    why = c.bound or ("given; derived apart in the forward, its mean read at init" if c.mean else
                      "given; derived a sum of mean-zero copies at init (a readout reads them)")
    return Stated(f"coherent copies at {c.site}", f"the sum over the copies at {c.site} is read coherent at either "
                  f"gradient scale, an upper bound ({why}): where it is smaller, {BOUND_ERRS}")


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
    from .roles import blocks

    writes = cached(("stream writes",), graph, lambda: {b.stream: b.output for b in blocks(graph).values()})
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
    (``separators``) only through the copies: it is of fixed size, and the output of a weight matrix summing over a
    growing input dim (any weight, its input coherent with it or not, a separator too: their Stein term through it
    carries the weight's variance), or of an op (a position-wise map, a norm over the
    fixed outputs) whose inputs the copies reach are all such and whose other inputs read no separator."""
    producer, out = t.producer, init_provenance(graph)
    if producer is None or any(d.size.powers for d in t.dims):
        return False                    # a growing dim (features, or batch / sequence) is no fixed output
    if producer.param is not None and producer.param.is_matrix:
        return any(d.size.powers for d in producer.inputs[0].dims if d not in t.dims)
    ins = [x for x in producer.inputs if x.name in reach]
    return bool(ins) and all(read_out(graph, x, reach, separators) for x in ins) and not any(
        separators & {k.removesuffix(OWN) for k in (*out.parity[x.name], *out.lineage[x.name])}
        for x in producer.inputs if x.name not in reach)


def _summed_count(op) -> Mono:
    """The count a parameter's own gradient reading sums its copies over: its rule's `rulelang.Under` ``over`` (ONE if
    none)."""
    from .primitives import of
    from .rulelang import Under, semantics, walk
    counts = [semantics.quantity(n.over, op) for n in walk(of(op).rule_set.param_activation)
              if isinstance(n, Under) and n.over is not None]
    return mono_max(counts) if counts else ONE


def read_apart(graph: Graph, t: Tensor, axis: int) -> frozenset[str]:
    """The random sources ``t``'s entries along feature ``axis`` read apart: graph inputs and parameters drawn per entry
    (`primitives.differs_at_init`) not read only as copies along it (`lineage.copied_along`). A zero or constant init
    is no source: copies it reads alike stay alike; nor is any along an axis of exact copies (`copies.exact_axes`: at
    init; at every step too, the dynamics keeping copies of symmetric parameters symmetric, computed ones exactly so
    only under `assumptions.EXACT_COPIES`, which `copies.exact_copies` states)."""
    from .copies import exact_axes
    from .primitives import differs_at_init
    if axis in exact_axes(graph).get(t.name, ()):       # a graph input's slices: never exact copies
        return frozenset()
    random = {x.name for x in graph.tensors.values() if x.producer is None} | {
        op.param.name for op in graph.ops if op.param is not None and differs_at_init(op)}
    read = init_provenance(graph).lineage[t.name]
    return frozenset((read.keys() & random) - lineage.copied_along(read, axis))


def separated(graph: Graph, t: Tensor, axis: int) -> tuple[set[bool], set[str]]:
    """Per live path from the copies along ``t``'s feature ``axis`` to the loss, whether an op on it reads a random
    source along them, and those sources: a parameter drawn per entry (`copies.shared`)
    or an operand with sources apart along its linked axis (`read_apart`: a graph input's data, a per-copy
    projection's output). A path ends unseparated where the copies reach the loss or an op reads them along no
    output axis (alike: summed, normalised over), and separated at a random source; a stream's last update carries
    them into its next block."""
    from .copies import shared
    from .onset import loss_upstream
    from .primitives import of
    from .primitives.base import backward_cuts, linked_slots
    from .roles import blocks
    live, loss = loss_upstream(graph), {x.name for x in graph.loss_inputs}
    streams = {b.output.name: b.stream for b in blocks(graph).values()}

    def sources(op, slot, x, k) -> frozenset[str]:
        if slot[0] == "param":
            return frozenset() if shared(op) else frozenset((op.param.name,))
        y = op.inputs[slot[1]] if slot[0] == "in" else None
        return frozenset() if y is None or (y is x and slot[2] == k) else read_apart(graph, y, slot[2])

    verdicts, separators, seen, todo = set(), set(), set(), [(t, axis)]
    while todo:
        x, k = todo.pop()
        if (x.name, k) in seen:
            continue
        seen.add((x.name, k))
        if x.name in loss:
            verdicts.add(False)
        if x.name in streams:
            todo.append((streams[x.name], k))
        for op in (op for op in graph.ops if op.output.name in live and x in op.inputs):
            cut, _ = backward_cuts(op)
            linked = linked_slots(op, of(op).axis_links(op))
            for i in (i for i, y in enumerate(op.inputs) if y is x and not cut[i]):
                group = linked.get(("in", i, k), [("in", i, k)])
                if read := frozenset().union(*(sources(op, slot, x, k) for slot in group)):
                    verdicts.add(True)
                    separators |= read
                    continue
                outs = [slot[1] for slot in group if slot[0] == "out"]
                todo += [(op.output, m) for m in outs]
                if not outs:
                    verdicts.add(False)
    return verdicts, separators


def broadcast_parameter_means(graph: Graph):
    """Return each broadcast-parameter use's structural zero, derived whole-gradient mean (identical copies,
    `identical_copies`) or stated Theta(1) loss/data mean: training-built, or at init too where its copies, apart in
    the forward, reach the loss through no readout (`CopySum.mean`)."""
    from .onset import invariances            # cycle: onset imports solve, which imports provenance

    null, identical = invariances(graph).null_uses, set(identical_copies(graph))
    unread = {c.site for c in copy_sums(graph) if c.mean}
    out = []
    for op in graph.ops:
        p = op.param
        if p is None or p.is_matrix:
            continue
        if op.output.name in null:
            mean = BroadcastMean(None)
        elif op.output.name in identical:
            mean = BroadcastMean(Mono())
        elif not op.has_copies:
            mean = BroadcastMean(Mono(), training_only=True)
        else:
            axes = sorted(d.name for d in op.output.dims if d not in p.out_dims + p.in_dims)
            over = f"over {', '.join(axes) or 'broadcast copies'} at {op.output.name}"
            if op.output.name in unread:
                statistic = (f"mean loss-gradient contribution {over}, at init too (copies apart in the forward that "
                             "reach the loss through no readout: their mean is not derived zero)")
            else:
                statistic = f"training-time mean loss-gradient contribution {over}"
            mean = BroadcastMean(Mono(), statistic, training_only=op.output.name not in unread, bound=True)
        out.append((op.output.name, mean))
    return out
