"""The primitive contract: everything the engine knows about one op kind, in one class.

A primitive is one small class (`Primitive` subclass, one module per op kind) registered in
`tensor_engine.primitives.PRIMITIVES`. Its builders (``builders``: static methods taking the graph first, e.g.
`Linear.linear`) are the `Graph` methods that add its ops; graph.py installs them and keeps only the IR's
infrastructure. Every part of the engine that needs to know what an op does asks its
primitive (`primitives.of(op)`), never the op's kind:

* theory (`rules.forward` / `delta` / `backward` / `param_activation` dispatch here): scale exponents of the
  output at init, of its change per step, of the gradients, and of a parameter's gradient activation, each
  computed from the claims the primitive declares in ``claims`` (claim names in `tensor_engine.claims`), written
  either as methods or once as a ``rule_set`` in the rule language (`rulelang`, also generated into Lean), under
  the fixed assumptions it states in ``assumes`` (reported with every derivation of a graph using it,
  `solve.Derivation.stated`);
* structure: its place in a residual stream (``stream_role``), which inputs' coordinates its output carries
  (`carried`), whether its parameter is a multiplier, how an init-coherent own component passes through it
  (`own_gains`; `solve`, `own_rows`), which inputs its own parameter scales (``parameter_scaled_inputs``) or multiplies
  (``parameter_multiplied_inputs``), and the scale of
  what a fixed epsilon is added to (`eps_moment`, `solve`), the derived scale of an executed numeric attribute
  (`numeric_scales`) and how a stream mixing acts on copies (`mixing_bound`, `copy_backward`; `copies`);
  gradient-support eligibility for range and batch laws (`gradient_support`, refused unless declared);
* analysis: structural zeros (`forward_zero`, `backward_zero`, `changes`, `eps_dominated`; `onset`), parities at
  init and training-time coherence (`init_parity`, `change_coherence`; `provenance`), how the output rescales with
  its operands (`rescaling`; `rescaling.gauges`);
* execution (`torch_model.GraphModel`): `run`, the init-RMS prediction `predict`, its parameter's `init`, its base
  constants (`base_gain`, `base_factor`) and whether unit scaling divides its output by a constant
  (``unit_constant``). torch is imported inside these methods only, so a derivation never imports torch;
* the infinite-width limit (`tp.program.LimitModel`): which series operation it is (`limit`) and whether it
  carries an init fluctuation (`limit_fluctuation`).

Methods without a default must be defined by every primitive (the theory methods by a method or the rule set); the
defaults are the ones that hold for any op (e.g. an op without parameters has no parameter gradient). Rule methods must
read claims and the shared helpers through module globals (``from ..claims import X``; ``rules.helper(...)``), rule
sets name claims and read them from the claims package at call time, so tests can patch them in every module.
"""
from __future__ import annotations

import contextvars


def mapped_parameter(map_, value: float | None, exact: bool = False) -> tuple[float, float]:
    """A retained parameter map's value and derivative at the effective engine initialization; ``exact``: every entry
    equal to the first, not only close."""
    import torch
    with torch.inference_mode(False), torch.enable_grad():
        source = torch.full(map_.source_shape, 0.0 if value is None else float(value),
                            dtype=torch.float64, requires_grad=True)
        mapped = map_.apply(source)
        representative = mapped.reshape(-1)[0]
        derivative, = torch.autograd.grad(representative, source)
        derivative = derivative.sum()
        _, slopes = torch.autograd.functional.jvp(map_.apply, source, torch.ones_like(source))
        same = torch.equal if exact else torch.allclose
        if not (torch.isfinite(mapped).all() and torch.isfinite(slopes).all()
                and same(mapped, representative.expand_as(mapped))
                and same(slopes, derivative.expand_as(slopes))):
            raise DerivationError("parameter map must have uniform finite values and derivatives at initialization")
        return float(representative.detach()), float(derivative.detach())

import math
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Callable, Mapping, NamedTuple

from .. import core, executors, measurable, provenance, rules
from ..errors import DerivationError, FirstStepRefused, LimitRefusal
from ..param_geometry import sequence_uses
from ..rulelang import Flag, semantics
from ..assumptions import (BATCH_COUPLED_STATISTICS, INJECTIVE_SELECTION, KEY_COUNT_SCORE_RATE,
                           LOADED_TABLE_ENTRIES, REPRESENTATIVE_SELECTION, SHIFTED_ZEROS, TRAINED_GAIN_READING,
                           Assumptions, Coherence, Decided, Decision, GradientScale, Stated, beside, floor_attained,
                           floor_branch)
from ..capture import Law
from ..claims.core import PROBABILITY_WEIGHTS, Claim
from ..exponents import ONE, Mono, Scale, is_mono, mono_max, mono_min
from ..overlap import Carry
from ..graph import AVERAGED, DENSE, SUMMED, Dim, physical_count
from ..defn import alternating, bounds, contractions, copy, fold, memo, pointwise, slots as slot_algebra, term
from ..defn.memo import term_for
from ..defn.entrywise import read as scalar_program
from ..defn.surface import Surface, trace as traced_call
from ..index_maps import POSITION_WISE, IndexMap, position_map, unknown
from ..defn.keys import keys as derived_keys, propagate as propagate_keys, union_empty
from ..defn.scalar import affine as affine_term, divisor, jet, lower, scalar, uniform, validated
from ..defn.reads import axis_links as derived_axis_links, reads as derived_reads
from ..uniform_value import ZERO_VALUE
from ..param_geometry import is_lookup_input

if TYPE_CHECKING:
    from ..assumptions import NotDerived
    from ..defn.term import Defn
    from ..effective_positions import EffectivePositions
    from ..graph import CountExpr, Graph, Op, Tensor
    from ..provenance import Parity
    from ..solve import Derivation

Moments = tuple[float, float]       # (RMS, cross-position correlation rho) of a tensor at init (`constants.py`)


MASKED, ZERO = "-inf", "zero"      # how a key restriction holds its hidden keys: masked logits, zero weights
HELD = {MASKED: "masked logits at -inf", ZERO: "zero weights at 0"}
HOLDS = {MASKED: -math.inf, ZERO: 0.0}       # the value each holds its hidden keys at
KEPT, NARROWED, RELEASED = "kept", "narrowed", "released"     # what an op does to a key restriction (`hidden_after`)
BOUNDED, SUBGAUSSIAN = "bounded", "subgaussian"     # entry laws at init (`Tail`), lighter first
NORMALISED = "normalised"       # a mean-square bound only (`Tail`): lighter than none, incomparable with SUBGAUSSIAN
POSITIVE, NONNEGATIVE = "positive", "nonnegative"    # entry floors, stronger first (`entry_floor`)
NONPOSITIVE = "nonpositive"                            # an entry ceiling (`entry_ceiling`)


class Tail(NamedTuple):
    """An entry tail at init (`Primitive.entry_tail`), scale-free. ``law``: BOUNDED (within a fixed multiple of the
    entries' scale almost surely) or SUBGAUSSIAN (||x / s||_psi2 <= K at every size with one K, s the entries' scale:
    so E e^(lambda x / s) <= e^(lambda^2 v / 2) at each fixed |lambda| >= 2 with one v, mean included). ``along``:
    feature dims whose coordinates index slices of the tensor (over every position) independent given the inputs of
    the ops producing them, each entry's bound holding given them; a parameter shared across a dim's coordinates
    (broadcast over it) leaves that dim out, as does a join of operands sharing a random source (`heavier`). Lighter:
    a lighter law and a superset ``along``. NORMALISED (a normalisation's output, `Norm.entry_tail`) bounds no entry,
    only the mean square of each slice made of whole groups of the dims ``over`` (at most a fixed multiple of the
    entries' squared scale, almost surely): what a random linear map summing over those dims reads
    (`Linear.entry_tail`). One-input ops keeping entries in place or mapping each by |phi(x)| <= a + b |x| keep it;
    every join drops it (`heavier`)."""
    law: str
    along: frozenset = frozenset()
    over: frozenset = frozenset()


class PairCounts(NamedTuple):
    """How the keys each query sees (``keys``) and the queries that see each key (``queries``) grow; ``given``: each
    stated by the caller (a traced mask's), not derived. None for an unresolved query scale."""
    keys: Mono
    queries: Mono | None
    given: tuple[bool, bool] = (False, False)


@dataclass(frozen=True)
class KeyRestriction:
    """The (query, key) pairs a pairwise tensor shows, out of its positions: how their counts grow (``pairs``; None:
    not derived, ``why`` says) and how the others are held (``hidden``: `MASKED` logits a softmax drops, or `ZERO`
    weights an attend skips); ``empty``: a row may show no key (a blocks or top-k mask's)."""
    pairs: PairCounts | None
    hidden: str
    why: str = ""
    empty: bool = False
    diagonal: bool = False      # each query sees its own key on matching axes

    def __post_init__(self):
        if self.pairs is None and not self.why:
            raise ValueError("a key restriction without derived pairs states why")

    @property
    def keys(self) -> Mono | None:
        return None if self.pairs is None else self.pairs.keys

    @property
    def queries(self) -> Mono | None:
        return None if self.pairs is None else self.pairs.queries


class ConvexRead(NamedTuple):
    """A re-selection path step through scores, weights, or a weighted sum of ``values``."""
    weights: bool
    key_counts: tuple[Mono | None, ...] = ()
    values: Tensor | None = None


@dataclass(frozen=True)
class RegimeRead:
    """A primitive operand read against an O(1) reference scale: an input, or (``input_index`` None) the op's own
    parameter, read at its init scale (its grown size if zero-init). Read by a rule set's `Regime` or, for a variant's declared
    reads, as a diagnostic only (``ratio_of``: that tensor's init scale relative to its trained scale, reported apart
    from derivation failures if ``diagnostic``). ``divisor`` marks a reciprocal read even when that rule's change term
    is inactive on the current graph. ``desideratum`` makes a non-saturating read a nondegeneracy desideratum (its
    upper bound, if any, is a requirement of the rule's own)."""
    input_index: int | None
    what: str
    saturates: bool = True
    gain: Mono = ONE
    assumes: tuple[Stated, ...] = ()
    ratio_of: Tensor | None = None
    diagnostic: bool = False
    divisor: bool = False
    desideratum: bool = False


def margin_reads(op: Op) -> tuple[RegimeRead, ...]:
    """A re-selecting op's (`rules.reselects`) selection margin, read at init against its trained scale as a diagnostic:
    where it vanishes on a ray the step re-ranks from a margin that is 0 in the limit, singular at lr -> 0 (p22
    Counterexample B, `assumptions.BOUNDARY_AVOIDANCE`)."""
    if not rules.reselects(op):
        return ()
    return (RegimeRead(None, "selection margin", False, ratio_of=rules.operands(op)[-1], diagnostic=True),)


def weights_logits(t: Tensor) -> Tensor | None:
    """`Primitive.logits` of ``t``'s producer (None for a graph input)."""
    from . import of
    from ..defn import rows
    if (op := t.producer) is None:
        return None
    rule = of(op)
    logits = rule.logits(op)
    if logits is None and (d := term_for(rule, op)):
        if rows.candidate(d.out) and rows.row(op, d) is None:
            why = core.UNAVAILABLE.name if not core.available() else f"unknown exponential row at {t.name}"
            raise DerivationError(f"{why}: the score-value overlap needs the verified source of the weights' logits")
    return logits


def _stored_transposed(op: Op) -> bool:
    """Whether ``op`` reads its parameter from raw storage holding the matrix as (in, out) (a parameter map transposing
    it: `nn.Embedding`'s table); any other raw layout of a matrix has no orthogonal draw."""
    parameter_map = op.attrs.get("parameter_map")
    if not op.attrs.get("raw_parameter_view") or parameter_map is None or not op.param.is_matrix:
        return False
    if tuple(parameter_map.axes) not in ((0, 1), (1, 0)) or op.param.group_dims:
        raise DerivationError(f"{op.param.name}: orthogonal init of a matrix stored in the raw layout "
                              f"{parameter_map.storage_shape}")
    return tuple(parameter_map.axes) == (1, 0)


class UndeclaredSums(DerivationError):
    """A primitive's accumulations that are not declared yet (`Primitive.sums` names them)."""


@dataclass(frozen=True)
class Dependence:
    """What a primitive's init rules read as independent: input ``pairs``; the entries of an input along a feature axis
    (``along``: (input, axis), `attr_axes`) or over its stream's layers (``layers``: input indices); ``averaged``: how
    the count they are averaged over grows (None: a sum or a product), an average of dependent terms keeping its
    exponent only over a fixed count (over a growing one it is read coherent, which the op's forward reads:
    `rules.average_coherence`); ``weights``: the parameter whose zero init makes it that average (random: a convex
    bound); ``sum``: its init moment adds its pairs' second moments, which needs only their cross moments to vanish;
    ``given_input``: its rules read the pairs given the input they share, so a dependence only through that input's norm
    (`lineage.normed`) is theirs (stated, `provenance.GIVEN_INPUT`; an average over positions holds it only over a fixed
    count: over a growing one their cross moment at each position does not average down); ``uncorrelated``: the entries
    of an input along a fixed-size axis ((input, axis)) it reads as uncorrelated where lineage cannot tell (a rotation
    and a copy read alike): stated where they repeat a source or may share a mean; ``across``: input pairs whose
    covariances across the averaged positions multiply in its second moment (sum_{s, s'} E[a_s a_s'] E[b_s b_s'], an
    unnormalised sum of products): both reading one graph input, they meet across positions through its Gram even where
    lineage has them apart (`provenance.correlated_operands`; a pair of one tensor with itself: its Gram read aligned by
    the op's rule); ``logits``: the tensor whose scale sets the averaged weights' departure from uniform
    (`Primitive.logits`): an ``across`` read is attained where it is Theta(1), an upper bound on a ray where it shrinks
    as the count grows;
    ``across_moment``: its init moment (`predict`) carries the ``across`` meeting, and a mean its terms share, through
    the values' position correlation rho (`provenance.GRAM_ACROSS_POSITIONS`), so either leaves it a rule;
    ``means``: the inputs whose product at one position is the averaged term: a mean of it shared across positions
    makes the average coherent (`provenance.position_mean`)."""
    pairs: tuple[tuple[int, int], ...] = ()
    along: tuple[tuple[int, int], ...] = ()
    layers: tuple[int, ...] = ()
    averaged: Mono | None = None
    weights: str | None = None
    sum: bool = False
    given_input: bool = False
    uncorrelated: tuple[tuple[int, int], ...] = ()
    across: tuple[tuple[int, int], ...] = ()
    logits: Tensor | None = None
    across_moment: bool = False
    means: tuple[int, ...] = ()


CARRIES, MAPS = "carries", "maps"           # `Primitive.first_step_profile`


class UnsupportedFirstStepError(FirstStepRefused):
    """A builder-reachable op variant whose first-step law is explicitly not implemented."""

    def __init__(self, kind: str, op, reason: str | None):
        attrs = "" if op is None else f" with attributes {op.attrs!r}"
        super().__init__(f"first-step coefficients of op kind {kind!r}{attrs}: {reason}")


# Transformations of a tensor the loss can be invariant to (`Primitive.invariance`, `onset.invariant_params`)
ANY = "any"                # every change: the loss ignores the tensor (a one-entry gain: every rescaling; contains all)
LOCAL = "local"            # beside ANY: only every small one (gradient identically zero; a finite change may matter)
SCALE = "scale"            # a rescaling of all features by one positive factor per position: a normalisation's input
POSITION = "position"      # adding a vector the same at every position (a bias)
KEYS = "keys"              # adding a value constant along the key axis of a (query, key) tensor: softmax's invariance
FEATURES = "features"      # adding one value per position, the same at every feature: a LayerNorm's centring
ALL = frozenset({ANY, SCALE, POSITION, KEYS, FEATURES})
SHIFTS = frozenset({POSITION, KEYS})


def signed(kinds: list[frozenset]) -> list[frozenset]:
    """Operand invariances less `SCALE`, a positive rescaling only (a sign flip is a finite change it misses): those to
    every change."""
    return [k if ANY in k else k - {SCALE} for k in kinds]


def passes(out: frozenset, kinds=()) -> frozenset:
    """The invariances an operand inherits from its output's ``out``: every one if the loss ignores the output, else those
    of ``kinds`` (transformations of the operand that are the same transformation of the output) that the output has."""
    return ALL if ANY in out else out & frozenset(kinds)


PARAM = "param"            # the op's parameter as a `Rescaling` slot (the inputs are their indices)


@dataclass(frozen=True)
class Rescaling:
    """f(c . x) = prod_s c_s^degrees[s] f(x) for positive factors c_s on the op's slots whose logs make every tie (a
    linear form over the slots) vanish. A slot in no tie is free; a missing degree is 0. ``stated``: per slot, what the
    identity rests on where that slot is rescaled (none: exact)."""
    degrees: Mapping[int | str, Fraction]
    ties: tuple[Mapping[int | str, Fraction], ...]
    stated: Mapping[int | str, tuple[Stated, ...]] = field(default_factory=dict)
    missing_law: str | None = None  # a pin is insufficient when the loss actually ignores scale

    @property
    def homogeneous(self) -> tuple:
        """The slots the output is positively homogeneous of degree one in, the others fixed: f(..., c x_s, ...) =
        c f(...) for every c > 0."""
        return tuple(s for s, a in self.degrees.items() if a == 1 and not any(t.get(s) for t in self.ties))

    @property
    def param_summand(self) -> bool:
        """Whether the parameter is tied to an input, rescaled only along with it (b in x + b): it enters additively
        and scales nothing on its own."""
        return any(t.get(PARAM) and any(s != PARAM and x for s, x in t.items()) for t in self.ties)


def slots(op: Op) -> tuple:
    """The op's `Rescaling` slots: its input indices, then `PARAM` if it has a parameter."""
    return tuple(range(len(op.inputs))) + ((PARAM,) if op.param is not None else ())


def equal(*group) -> tuple[dict, ...]:
    """Ties scaling these slots alike."""
    return tuple({group[0]: Fraction(1), s: Fraction(-1)} for s in group[1:])


def rescaled(op: Op, degrees: Mapping, ties: tuple = (), stated: Mapping | None = None) -> Rescaling:
    """The op's `Rescaling` with these ``degrees`` (a sum's tied summands: one carries the degree, the others 0),
    ``ties`` and ``stated``; every slot without a degree is pinned."""
    present = slots(op)
    pins = tuple({s: Fraction(1)} for s in present if s not in degrees)
    return Rescaling({s: Fraction(a) for s, a in degrees.items() if s in present}, pins + tuple(ties),
                     {s: beside(found) for s, found in (stated or {}).items()})


@dataclass(frozen=True)
class Averaging:
    """One input x of an op read as x_bar = sum_j p_j x_j over ``keys`` positions, p_j >= 0 summing to 1, one shared
    vector per entry of ``rows`` (dims; empty: one row). ``energy_claim`` bounds ms(x_bar) (under ``correlation``),
    ``gradient_claim`` gives the gradient at x_j as p_j times the output's; both carry `PROBABILITY_WEIGHTS`, which an
    op whose weights need not sum to 1 (a sink, a sigmoid, a per-coordinate weight) cannot claim. ``law`` is the
    centred Gaussian law of x_bar; ``weights`` and ``positions`` name p and j in reports."""
    producer: str
    keys: Mono
    rows: tuple
    gradient_claim: Claim
    energy_claim: Claim
    correlation: str
    law: str
    weights: str
    positions: str

    def __post_init__(self):
        for claim in (self.gradient_claim, self.energy_claim):
            if PROBABILITY_WEIGHTS not in claim.facts:
                raise ValueError(f"averaging of {self.producer}: claim {claim.name} is not stated for weights that sum "
                                 f"to 1 (fact {PROBABILITY_WEIGHTS!r})")


@dataclass(frozen=True)
class Accumulation:
    """A sum an op computes over ``length`` terms (K), whose result is ``gain`` larger than one term's RMS (exponents:
    K/2 for independent terms, K for aligned ones; `rules.sum_gains`). `precision.accumulation` reads its rounding
    error."""
    what: str
    length: Mono
    gain: Scale
    assumes: tuple[Stated, ...] = ()        # e.g. `TRAINED_GAIN_READING`
    forward: bool = field(kw_only=True)     # a forward sum (its length declared: `Primitive.forward_sums`)


@dataclass(frozen=True)
class PhysicalSumAxis:
    """A reduced physical axis with a known dim but no uniquely identified logical slot."""
    input: int
    axis: int
    dim: Dim


@dataclass(frozen=True)
class ForwardSum:
    """A sum over ``length`` terms that an op's forward adds per output entry (a stream update's: its writes over the
    blocks). ``bounded``: a normaliser whose outputs are convex weights (each in [0, 1]): its count sets their 1/N,
    never an entry's range (`feature_softmax.joint_growth` exempts it). ``axes`` anchors its feature coordinates by
    slots of `Primitive.axis_links` or `PhysicalSumAxis` when only the physical axis is known; None means count-only.
    Executed count reductions use `Primitive.count_dims`; length-only change accumulations (Stream / StreamMap)
    declare no init reduction.
    ``count_alias`` names the count when it is also the single anchored coordinate."""
    what: str
    length: Mono
    bounded: bool
    axes: tuple[tuple | PhysicalSumAxis, ...] | None
    count_alias: str | None = None
    fixed_sums_of: Tensor | None = None  # count N: this operand's unbounded sums must not grow on N's rays


class StreamHorizon(NamedTuple):
    """Repetitions whose changes can accumulate without a sum in this forward operation."""
    length: Mono
    what: str = "depth"


def growth_sources(x: Tensor):
    """Upstream sums and stream horizons, with None for an op that has not declared its sums."""
    from ..graph import Graph
    from . import of
    for op in Graph.upstream_ops((x,)):
        try:
            primitive = of(op)
            sums = primitive.forward_sums(op)
        except UndeclaredSums:
            yield op, None
        else:
            defn = term_for(primitive, op)
            out = None if defn is None else defn.out
            if isinstance(out, term.Fold) and contractions.stream_horizon(out):
                yield op, StreamHorizon(out.count)
            for s in sums:
                if not s.bounded:
                    yield op, s


def sum_growth_limits(x: Tensor, count: Mono):
    """The count's growing directions shared with each upstream sum (including undeclared sums)."""
    if not count.le(ONE):
        for op, source in growth_sources(x):
            yield op, source, count if source is None else mono_min((count, source.length))


class Sums(Enum):
    """What a primitive's `accumulations` covers (a str in its place names the sums not declared yet)."""
    NONE = "none"           # no sum along a scaling axis
    DECLARED = "declared"   # its `sum_rule`


@dataclass(frozen=True)
class MixingBound:
    """An executed stream mixing's transport and column defect. ``stated``: the assumptions its bounds rest on (the
    executed matrix's entry and defect bounds, its init reading, and for a positive column defect its leakage over
    depth). ``doubly_stochastic``: every executed row and column sum is exactly one (a stream's mean is kept,
    `defn.retention.update`). ``retention``: h -> a lower bound on one block's factor on a spread-bounded
    stream's mean square when every logit is within +-h, None where none holds (`defn.retention.start`)."""
    stated: tuple[Stated, ...]
    defect: Mono | None
    doubly_stochastic: bool = False     # Top: no producer's defects are bounded to zero
    retention: Callable[[float], float | None] | None = None        # Top: no premised factor


@dataclass(frozen=True)
class DepthShare:
    """What a stream update's L blocks write into the stream (`Primitive.depth_share`): one block's write, built from
    ``writes``, is ``each`` at init and changes by ``each_change`` per step; ``init`` and ``change`` are the L writes
    summed. A change None: no change; ``init`` None: not derived, ``init_reading`` says what is missing."""
    stream: Tensor                  # the stream the op updates
    writes: tuple[Tensor, ...]      # what one block's write is built from (besides the stream)
    each: Mono
    each_change: Mono | None
    init: Mono | None
    change: Mono | None
    init_reading: str               # the hypothesis the init sum rests on
    change_reading: str             # the bound the change sum is


@dataclass(frozen=True)
class DepthScales:
    """The scales `Primitive.depth_share` reads, where no derivation holds them yet (`solve.read_states`); a
    `Derivation` carries the same fields."""
    assumptions: object
    forward: dict
    delta: dict
    params: dict
    factors: dict
    write_means: dict
    buffered_means: dict


class _DepthReading:
    """A partial rule context for `Primitive.depth_rules`: the shared channel, assumptions and factor (the rest raises)."""

    def __init__(self, op, derivation):
        from ..rules import Channel
        self.assumptions, self.channel, self.deviation_axis = derivation.assumptions, Channel.SHARED, None
        self.tied = False
        self.fixed = None if not op.has_factor else (
            op.factor if op.factor is not None else derivation.factors[op.output.name])
        self.required: list = []

    def factor(self, op):
        return self.fixed

    def require_le(self, expr, bound, why):
        self.required.append(expr)


def kept_inputs(op: Op) -> tuple[int, ...]:
    """The inputs whose values ``op`` holds at every layer: none for a stream op, which holds its input only at the
    first (each block replaces the stream with its output, `GraphModel._walk`)."""
    from . import of
    primitive = of(op)
    return () if op.stream_role is not None else primitive.value_preserving_inputs(op)


_FACT_READS: contextvars.ContextVar = contextvars.ContextVar("fact_reads", default=None)


def read_through(ops) -> None:
    """Record the producers a rule read a value fact through (`Primitive.fact_producers`)."""
    reads = _FACT_READS.get()
    if reads is not None:
        reads.update(ops)


def upstream_fact(tensor, fact):
    """Follow held values (`kept_inputs`) to the first producer whose ``fact(primitive, op)`` is not None, recording
    the producers up to it (`read_through`)."""
    from . import of
    producer = tensor.producer
    if producer is None:
        return None
    found = fact(of(producer), producer)
    if found is None:
        found = next((found for index in kept_inputs(producer)
                      if (found := upstream_fact(producer.inputs[index], fact)) is not None), None)
    if found is not None:
        read_through((producer,))
    return found


def first_order(self, op: Op, i: int | None) -> int:
    """`Primitive.gradient_order` of an op whose output depends on every input and its parameter to first order."""
    return 1


SELECTS_ENTRIES = Flag("selects_entries")     # the rule language's selection of entries (`rulelang.vocabulary`)

def _out(primitive, op):
    definition = term_for(primitive, op)
    return None if definition is None else definition.out


def _interpreter_contract(primitive, definition):
    """The execution path and obligations that an interpreted instruction actually uses."""
    from inspect import getattr_static
    from types import MethodType
    from ..defn.program import require
    require(getattr_static(type(primitive), "__getattribute__") is getattr_static(object, "__getattribute__"),
            definition.out, "standard lookup of the interpreted kernel and its readers")
    declared = primitive.rule_set
    instruction = declared.source if declared is not None else None
    require(instruction is not None and instruction.onset is not None, definition.out,
            "an instruction transfer with an onset law for an interpreted kernel")
    # These are the execution, proof and replay dependencies of the scalar hooks.
    # Do not constrain unrelated extensions such as validation and conformance.
    for name, method in _INTERPRETED_READERS:
        bound = getattr(primitive, name, None)
        require(type(bound) is MethodType and bound.__self__ is primitive and bound.__func__ is method,
                definition.out, f"correspondence for the interpreted kernel's replacement of {name}")
    return instruction


def _interpreted(definition):
    """The term interpreter the definition's kernel runs (inside its executor snapshot), or None."""
    from ..defn.run import Interpreted
    run = getattr(definition.executes_as, "run", None)
    return run if type(run) is Interpreted else None


def _transfer(primitive, op):
    """Hand expressions alone cannot authorize an interpreted instruction."""
    definition = term_for(primitive, op)
    if definition is not None and _interpreted(definition) is not None:
        return _interpreter_contract(primitive, definition)
    declared = primitive.rule_set
    return None if declared is None else declared.source


def _unary(primitive, op, *, required=False):
    """The executed unary map, with a native witness for its ordered input coordinates."""
    from ..defn.program import require
    from ..defn.scalar import uniform_map
    if len(op.inputs) != 1 or op.param is not None:
        if required:
            raise DerivationError("need a uniform unary coordinate law without a parameter")
        return None
    definition = term_for(primitive, op)
    if definition is not None:
        x, = op.inputs
        kernel = _interpreted(definition)
        if (kernel is not None and kernel.op is op and kernel.out is definition.out
                and x.dims == op.output.dims and uniform_map(op, definition)):
            _interpreter_contract(primitive, definition)
            return definition.out
    if required:
        if definition is None:
            raise NotImplementedError("no term for a coordinate law")
        reason = "" if core.available() else core.UNAVAILABLE.name + ": "
        require(False, definition.out, reason + "a uniform unary coordinate law")
    return None


class Primitive:
    kind: str                               # the `Op.kind` it handles (every primitive declares these four)
    # names of the claims its module holds or its rules name (`CLAIMS_USED`)
    claims: tuple[str, ...] = ()    # Top: a kind naming none is credited with none (`verification`: never proved)
    assumes: tuple[Stated, ...]             # what its rules assume that is not a modelling choice
    builders: tuple[str, ...]               # its static methods installed as `Graph` methods (`install`)
    rule_set: Any                           # its theory rules written in the rule language (`rulelang.RuleSet`), if any
    # output has exactly the physical axes shared by every activation input
    layout_preserving: bool = False     # Top: `output_layout` establishes none
    sums: Sums | str | None               # stated by every primitive; a str names undeclared sums (they raise)

    def adds_param(self, op: Op) -> bool:
        """Input plus a linear parameter image: a zero-initialised parameter passes the input at init."""
        return slot_algebra.facts(self, op).adds

    def normalisation(self, op):
        """Count and score slots of an exponential normalisation at this site."""
        from ..defn.rows import row
        if found := alternating.scores(self, op):
            return found
        if (d := term_for(self, op)) and (r := row(op, d)):
            return r.axis.terms, r.inputs

    def gradient_order(self, op: Op, i: int | None) -> float | None:
        """The order of the output value's dependence on a change of input ``i`` (None: the op's own parameter, asked
        only of an op with one) at the generic operating point, as `step_damping` reads it: 1 where its first-order
        change is not zero (`defn.diff.tangent` of the value: a stop-gradient passes it), inf where the value does not
        read the input (`reads_value`), else (only a selection or a branch's condition reads it) undetermined.
        Top: undetermined, `step_damping` reports the step undetermined."""
        from ..defn.diff import reads_value, tangent
        defn = term_for(self, op)
        if defn is None:        # transitional: a kind with no Defn keeps master's rule, until the last group
            return None
        if tangent(defn, i, values=True) is not None:
            return 1
        return None if reads_value(defn, i) else math.inf

    def output_layout(self, op):
        """Verified physical output axes, or None when this primitive has not established them."""
        from ..defn.layout import output_layout
        defn = term_for(self, op)
        if defn is None:
            if self.layout_preserving:
                layouts = [tensor.physical_layout for tensor in op.inputs]
                if layouts and layouts[0] is not None and all(layout == layouts[0] for layout in layouts[1:]):
                    return layouts[0]
            return None
        return output_layout(op, defn)

    def layout_map(self, op: Op, layout: tuple) -> tuple | None:
        """The output's physical layout from its first input's, ``layout`` (the default: the same where every input
        has it and the op keeps their positions or gathers them, `index_maps.position_map`); None where the op does not
        determine it.
        `lipschitz.layout_of` applies it down a chain of unrecorded layouts."""
        from ..defn.layout import layout_map
        return layout_map(op, term_for(self, op), layout)

    def defn(self, op: Op) -> "Defn | None":
        """The op as one term (`defn.term`), from which its execution and reads derive (`run`, `index_map`,
        `local_along`, `key_consumed`, `axis_links`, `forward_sums`).
        Top: none, each of those at its own top."""
        return None

    def index_map(self, op: Op) -> IndexMap:
        """How each output entry reads each input's positions and features (`index_maps.IndexMap`), whence each tensor's
        positions (`index_maps.extents`), what the loss reads of it (`index_maps.reads`) and the op's position structure
        (`index_maps.position_map`): its term's (`defn.reads`). Top: nothing known."""
        defn = term_for(self, op)
        return unknown(op) if defn is None else _reads(op, defn).index_map

    def local_along(self, op: Op, dim: Dim, index: int) -> bool | str | None:
        """Whether input ``index``'s entry at a coordinate of ``dim`` reaches only output entries at the same coordinate
        and at one position (or a fixed window of positions, which widens a routed count by O(1)), so a gradient
        supported on some (position, coordinate) pairs keeps that support (`route.carried_selections`); None: not
        determined. An invariance kind (`invariance`'s): it reaches the other coordinates only through that one kind of
        output change (a softmax over ``dim``: its normaliser, `SCALE`), so it is local exactly where the loss is
        invariant to that change (its gradient there is the loss's derivative along it). See `defn.reads`."""
        defn = term_for(self, op)
        if defn is None:
            return True if self.elementwise(op) else None
        return _reads(op, defn).local_along(op, dim, index)

    def elementwise(self, op: Op) -> bool:
        """Every output entry reads only input entries at its own coordinates.
        Top: no entrywise read is derived (`parts`, `pair_inputs`)."""
        defn = term_for(self, op)
        return defn is not None and pointwise.same_coordinates(defn.out)

    def affine(self, op: Op) -> bool:
        """Its output is affine in its inputs at a fixed parameter: its input Jacobian does not move with them, though
        it may read fixed tables (`parameter_jacobian`). Top: read non-affine, a bound (`seeded`, `entrywise_cones`).
        Its term's: the verified core's (`defn.scalar.affine`)."""
        defn = term_for(self, op)
        return defn is not None and affine_term(op, defn)[0]

    def parameter_jacobian(self, op: Op) -> bool:
        """`affine`, with an input Jacobian reading the parameter only, no labelled constant (a table, buffer or index
        predicate): what varies it along a copy axis is the parameter's (`copies.centered`). Its term's: the verified
        core's; a kind without a term declares `affine` in this sense."""
        defn = term_for(self, op)
        return self.affine(op) if defn is None else affine_term(op, defn)[1]

    def sign_equivariant(self, op: Op) -> frozenset:
        """The dims of input 0 along which negating any set of its entries (the other coordinates fixed) negates
        exactly the output entries there and, a parameter being absent or one known value, a permutation of them
        permutes the output alike (`measurable`: a slice flip passes it, i.i.d. entries leave it exchangeable), where
        `local_along` does not say so (one entry moves the others through an even statistic).
        Top: no dim, the hook certifies nothing."""
        return slot_algebra.equivariant(self, op)

    def declared_regime_reads(self, op) -> tuple[RegimeRead, ...]:
        """Diagnostic reads (`ratio_of`) of this variant, reported and never applied. The operand reads a forward
        applies are `Regime` effects of its rule set.
        Top: no diagnostic read."""
        from ..defn.key_sum import diagnostics
        slots = contractions.pairs(term_for(self, op)).weights
        return diagnostics(op, slots[0]) if slots else ()

    def issues(self, op: Op, assumptions: Assumptions) -> tuple[str, ...]:
        """Diagnostics of this op that depend on its graph and the resolved ``assumptions`` alone, reported once per
        derivation (`solve`): a warning that reads no scale or context (anything that does is a rule's, in its rule
        set). Entries may be typed `ParamIssue`s (`NotDerived`, `NotMaximal`).
        Top: no diagnostic."""
        from ..defn import premises
        return premises.issues(term_for(self, op), op, assumptions)

    def regime_reads(self, op) -> tuple[RegimeRead, ...]:
        """Every operand read of this variant, declared or the rule set's (for introspection), with a re-selecting
        ranking's margin (`margin_reads`)."""
        return self.declared_regime_reads(op) + margin_reads(op) + (
            () if self.rule_set is None else semantics.regime_reads(self._rules(op), op))

    def unattained_inputs(self, op, claim, graph) -> frozenset[int]:
        """The inputs whose results (their gradient, and the op's output) rest on ``claim`` (`Claim.unattained`) as an
        upper bound only, where the op uses it in ``graph``. Default: all of them; a primitive whose backward results
        differ in attainment returns fewer."""
        from ..defn import contract_premises
        return contract_premises.unattained_inputs(self, _out(self, op), op, claim, graph)

    def derived_extents(self, op, size) -> dict[str, int]:
        """The extents of the output's dims that the op's execution contract fixes from its inputs' (``size``: a dim's
        extent), by dim name: what `validate_shape` demands where none is declared. Default: none."""
        from ..defn.extents import sums
        return {d.name: n for d, n in sums(term_for(self, op), size)}

    def validate_shape(self, op, ctx) -> None:
        """Reject an op whose concrete feature dimensions violate its execution contract."""
        from ..defn.extents import validate
        validate(op, term_for(self, op), ctx.size)

    def stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        """The assumptions this op's rules make (reported by `Derivation.stated`): `own_stated`, each with its
        remainder beside it (`assumptions.beside`)."""
        from ..defn.scalar import uniform_premises
        items = self.own_stated(op, assumptions)
        defn = term_for(self, op)
        items += uniform_premises(op, defn)
        if defn is not None and isinstance(defn.out, term.Co) and defn.out.fn == "add":
            if any(isinstance(t, term.Buf) for t in term.walk(defn.out)):
                items += loaded_table_stated(self, op)
            if (self.hidden_after(op, ZERO) == RELEASED and (op.param is not None or len(op.inputs) > 1)
                    and any((r := visible_keys(t)) is not None and r.hidden == ZERO for t in op.inputs)
                    and visible_keys(op.output) is None):
                items += (SHIFTED_ZEROS,)
        return beside(items)

    def own_stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
        """The declared instruction supplies its obligations even before their domains are checked.
        `rules.instantiate` must recover this same transfer to use its coefficient rules."""
        instruction = _transfer(self, op)
        if instruction is not None:
            if not all(s in self.assumes for s in instruction.assumes):
                from ..defn.program import require
                require(False, _out(self, op), "the mandatory assumptions of the declared transfer")
            if instruction.stated is not None:
                return instruction.stated(self, op, assumptions)
        return self._standard_stated(op, assumptions)

    def _standard_stated(self, op, assumptions=None):
        """``assumes`` and `coupled_examples`, or fewer or more when they depend on the op's attributes (a variant of
        the kind), and `count_rate_stated`; where a claim of the kind rests on the scatter's injectivity, that
        statement: discharged by `certificates` where its term selects, left uncertified where it does not, and read
        under `repeated selection` (`claims.positivity.SCATTER_KEY`) instead where a table names a position twice; and
        where one rests on a representative selection, that reading on an op its rules read as selecting entries
        (`SELECTS_ENTRIES`, the flag its rule set branches on)."""
        from ..defn.structure import op_repeats_positions
        injective = self._rests_on(INJECTIVE_SELECTION) and not (self._selects(op) and op_repeats_positions(op))
        representative = self._rests_on(REPRESENTATIVE_SELECTION) and semantics.condition(SELECTS_ENTRIES, op)
        return (self.assumes + coupled_examples(op) + count_rate_stated(op) + (INJECTIVE_SELECTION,) * injective
                + (REPRESENTATIVE_SELECTION,) * representative)

    def _rests_on(self, statement: Stated) -> bool:
        """Whether a claim of the kind rests on ``statement`` (`Claim.rests`)."""
        from .. import claims
        return any(statement in getattr(claims, attr).rests for attr in self.claims)

    def _selects(self, op: Op) -> bool:
        from ..defn.structure import selects
        defn = term_for(self, op)
        return defn is not None and selects(defn.out)

    def decided(self, op: Op, assumptions=None) -> tuple[Decided, ...]:
        """The obligations this op's rules decide in place of stating them (`Derivation.decided`): where its rules are an
        instruction transfer, the instruction's (`defn.rules.Transfer.decided`)."""
        if (defn := term_for(self, op)) is not None and isinstance(defn.out, term.Rec) and not core.available():
            return ()  # Rec transfer selection requires the verified transition; its premise stays stated.
        instruction = _transfer(self, op)
        if instruction is None or instruction.decided is None:
            return ()
        return instruction.decided(op, assumptions)

    def certificates(self, op: Op) -> dict:
        """The readings of `stated` a fact of `measurable` discharges at this use: reading -> query(facts, op).
        Top: none: nothing is discharged; a kind whose claims rest on the scatter's injectivity and whose term selects
        discharges it (`measurable.selects_once`)."""
        from ..defn import contract_premises
        found = contract_premises.certificates(_out(self, op), self)
        if self._rests_on(INJECTIVE_SELECTION) and self._selects(op):
            found[INJECTIVE_SELECTION] = measurable.selects_once
        return found

    def state_projection(self, op: Op, i: int) -> tuple[tuple[int, ...], Stated] | None:
        """Where its output is the direction of the state of the history stream at input ``i`` (a re-weighting of its
        entries) and the loss ignores that output's scale, its own parameter's gradient is orthogonal to the state: the
        inputs whose sources that projection removes, read at the stream's writes' depth sum (`solve.state_reads`),
        and what this rests on. None: its output is not the state's direction.
        Top: no projection removes no source from `solve.state_reads`."""
        premise = self.rule_set.state_direction
        return None if premise is None else fold.state_projection(op, term_for(self, op), i, premise)

    def base_counts(self, op: Op, graph) -> tuple:
        """The counts its rules pass to claims (`crossover.BaseCount`), with their values at the trace's base build
        where it knows them: what locates a crossover the derivation's exponents drop (`crossover.crossovers`). A claim
        count none of them is has an unknown base value.
        Top: no base count leaves a crossover's base value unknown (unlocated)."""
        from ..defn.bases import base_counts
        defn = term_for(self, op)
        return () if defn is None else tuple(base_counts(op, graph, defn))

    def positions_law(self, op: Op, graph, ratios: Mapping[str, float]) -> "EffectivePositions | None":
        """Its parameter's sign read's P_eff law at the build ``ratios`` (to the base's; `finite_width.counted`).
        Top: None reads the use count."""
        from ..defn.bases import positions_law
        return positions_law(op, graph, ratios) if op.param is not None else None

    def eps_moment(self, op: Op, ins: list[Mono],
                   bases: list[Base | None]) -> tuple[Mono, float, str] | None:
        """(the scale of the quantity this op adds a fixed epsilon to, from its inputs' scales ``ins``; that epsilon
        over a base value of the quantity from ``bases`` (`declared_base`); how that value bounds the quantity's:
        `EXACT`, `AT_MOST`, `AT_LEAST`, or `UNIT` where it is not derived), None: no epsilon."""
        from ..defn import laws, queries
        from ..defn.normalise import divisor_term
        defn = divisor_term(self, op)
        if defn is None:
            return None
        if r := laws.radial(defn.out):
            return queries.eps_moment(r, op, ins, bases) if self.floored(op) else None
        return queries.composed_moment(defn.out, op, ins)

    def exactly_scale_free(self, op):
        return self.floored(op) is False

    def floor_rows(self, op):
        """Rows whose moment is the output projection's statistic."""
        from ..defn.normalise import projected, trailing
        if (d := term_for(self, op)) and (r := projected(d.out)):
            return trailing(r)

    def row_multiple(self, op, over):
        """Each row over the trailing dims is its input row times one nonzero scalar."""
        from ..defn.normalise import multiple
        d = term_for(self, op)
        return d is not None and multiple(op, d.out, over)

    def floored(self, op: Op, precision: str = "exact") -> bool | None:
        """A positive norm floor (None: no norm). Where the core decides nothing a norm is floored unless proven not,
        so only a proven False reads as scale-free. Scale equations use exact constants, kernels their dtype."""
        from ..defn.normalise import divisor_term
        defn = divisor_term(self, op)
        if defn is None:
            return None
        floor = scalar(op, defn, None, None, (), precision).floor
        if floor is core.UNKNOWN:
            from ..defn.normalise import projected
            return None if projected(defn.out) is None else True
        return floor

    def renormalises_output(self, op: Op) -> bool:
        """Whether its output at init is c x / sqrt(m + eps) for a fixed c != 0, m the mean square of the x it divides
        by (so mean square c^2 m / (m + eps)): at least c^2 / 2 only where m >= eps (`rms_norm_output_lower`). Every
        primitive with this property answers (the RMS norm, a residual that renormalises its sum);
        `attainment.InitStructure` also requires m not identically zero; that m >= eps holds on the eps-free
        branch is `assumptions.floor_attained`."""
        from ..defn.normalise import interpolation
        defn = term_for(self, op)
        if defn is None or not core.available():
            return False
        if r := interpolation(defn.out):
            return not r.clamp and not r.summed and not r.gains
        return scalar(op, defn).rms

    def overlap_carry(self, op: Op, i: int) -> Carry | None:
        """How the output carries input i's values and positions exactly, for P36's overlap read (`overlap.Role`),
        derived from the Defn term (`defn.queries.carries`). Top (None): no overlap is read through the op."""
        from ..defn.queries import carries
        defn = term_for(self, op)
        result = None if defn is None else carries(op, defn.out)
        return None if result is None else result[i]

    def averaging(self, op: Op, i: int) -> Averaging | None:
        """How input i enters the output when the op weights and sums it over positions (None: it does not).
        Top: the coefficient certificate's backward is then unavailable."""
        from ..defn.key_sum import averaging
        defn = term_for(self, op)
        view = contractions.pairs(defn)
        return averaging(op, defn.out) if view.weights and i == view.weights[1] else None

    def numeric_scales(self, op: Op, graph) -> dict[str, tuple[Mono, str]]:
        """Derived scales of numeric attributes, keyed by attribute name.

        This is the primitive-level hook for constants that are part of an executed op rather than parameters or
        forward multipliers.  The executor applies the returned scale to the attribute's base numeric value.
        """
        projection = alternating.read(self, op)
        return alternating.numeric_scales(op, graph, projection) if projection else {}

    def input_composition_depth(self, op: Op, input_index: int) -> Mono | None:
        """The repetition depth over which an input's executed effect composes, when declared by this primitive."""
        write = fold.update(self, op)
        return write.depth if write and input_index in write.deferred else None

    def param_stated(self, op: Op) -> tuple[Stated, ...]:
        """Assumptions used by parameters in the repeated block containing this op."""
        from ..assumptions import NORMALIZED_STREAM_TRANSPORT
        return (NORMALIZED_STREAM_TRANSPORT,) if self.param_is_multiplier(op) else ()

    def upstream_stated(self, op: Op, d, optimizer) -> tuple[Stated | Decided | NotDerived, ...]:
        """Premises this op's rules rest on in the derivation ``d`` under ``optimizer``, carried by the trainable
        parameters upstream of it (`param_stated`), obligations it decided there (`Derivation.decided`) and the
        coefficients its solved scales refuse (`Derivation.issues`)."""
        from ..defn import premises
        return premises.upstream_stated(_out(self, op), self, op, d, optimizer)

    def premise_reach(self, op: Op, graph) -> tuple[Tensor, ...]:
        """The tensors whose upstream trainable parameters carry `upstream_stated`'s premises: the op's inputs, unless
        a change also reaches it another way (a repeated block's feedback)."""
        from ..roles import blocks
        write = fold.update(self, op)
        if write and write.mode == "replace":
            return (blocks(graph)[graph.stream_of(op.output).name].output,)
        return op.inputs

    def post_solve_premises(self, op: Op, d: Derivation,
                            readers: Mapping[Tensor, list[Op]]) -> tuple[Stated | Decided | NotDerived, ...]:
        """Premises and decisions at the solved scales; a failure paired with a refusal replaces that use's premise."""
        from ..defn import premises
        return premises.post_solve_premises(_out(self, op), self, op, d, readers)

    def contraction_certificate(self, op: Op):
        """A certificate bounding this op's output in a named execution dtype.
        Top: the decay is reported uncertified."""
        defn = term_for(self, op)
        a = None if defn is None else bounds.image(defn.out)
        return None if a is None else a.float32_contraction

    def value_bounds(self, op: Op) -> tuple[float, float] | None:
        """(low, high) containing every executed output entry, or None.
        Top: unbounded; a replaced executor bounds nothing."""
        defn = term_for(self, op)
        return None if defn is None or not validated(defn.out) else scalar(op, defn).bounds

    def capture_write_scale(self, op: Op, scales: dict[str, Mono]) -> Mono:
        """Scale of this stream op's contribution to its stream fixed point."""
        write = fold.update(self, op)
        return write.scale(op, scales) if write else scales[op.output.name]

    def capture_write_law(self, op: Op, laws: list, scales: dict) -> Law:
        """Law of the quantity this stream op writes, before it is combined with the carried stream."""
        from ..capture import join
        write = fold.update(self, op)
        if not write:
            return self.capture_law(op, laws, scales)
        return join(*(laws[i] for i in write.subjects))

    def capture_inputs(self, op: Op, laws: list, scales: dict) -> tuple[int, ...]:
        """Operands whose established laws are used to establish this op's capture law."""
        return tuple(range(len(laws)))

    def capture_write_inputs(self, op: Op, laws: list, scales: dict) -> tuple[int, ...]:
        """Operands whose established laws are used to establish this stream write's law."""
        write = fold.update(self, op)
        return write.subjects if write else self.capture_inputs(op, laws, scales)

    def capture_stated(self, op: Op, laws: list, scales: dict) -> tuple[Stated, ...]:
        """Premises used by this op's capture-law result, apart from those carried by its inputs."""
        from ..defn import premises
        found = alternating.premises(self, op) + premises.capture_stated(_out(self, op), self, op, laws, scales)
        return tuple(dict.fromkeys(found))

    def unit_l2_over(self, op: Op) -> tuple[tuple, tuple[Stated, ...]] | None:
        """The extents over which the output has unit L2 norm on every input and what that rests on (none: exactly),
        or None."""
        from ..defn import laws, normalise, term
        if core.available() and (d := term_for(self, op)) and (r := laws.radial(d.out)) and r.summed:
            unit = all(isinstance(g, term.Const) and g.value == 1 for g in r.gains)
            if unit and (over := normalise.trailing(r)) and not floor_bound(op):
                return over, self.rescaling(op).stated.get(r.source.index, ())

    def value_preserving_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs whose values this op returns unchanged, for following structural facts upstream.
        Top: no input's values are read through the op."""
        from ..defn.transport import values
        return values(term_for(self, op))

    def fact_producers(self, op: Op, assumptions: Assumptions) -> frozenset[Op]:
        """The producers whose executed values the op's forward sums and issues read through value facts, as those
        rules record them (`read_through`): unit scaling leaves them unscaled. Probed:
        `soundness.check_fact_producers` refutes a fact read the rules do not record."""
        token = _FACT_READS.set(set())
        try:
            self.forward_sums(op)
            self.issues(op, assumptions)
            return frozenset(_FACT_READS.get())
        finally:
            _FACT_READS.reset(token)

    def channel_law(self, op: Op, inner):
        """The output's `channel_law.ChannelLaw` from input 0's (``inner()``); None (the default): not derived. A rule
        passing ``inner()`` claims the output is that input's entries at every instance of the op (a stream start is
        its input only at its first layer).
        Top: no law derived."""
        from ..defn import queries
        definition = term_for(self, op)
        return None if definition is None else queries.channel(definition.out, op, inner)

    def held_coordinates(self, op: Op, held: tuple) -> tuple | None:
        """The output's feature coordinates (`coordinates`) given those of its value-preserving input, ``held``, at
        the same positions; None: no exact map (the default). Its backward is the map's transpose unless `backward_zero`
        cuts the input's gradient.
        Top: no exact coordinate map; its readers derive none."""
        from ..defn.transport import held_coordinates
        return held_coordinates(op, term_for(self, op), held)

    def logits(self, op: Op) -> Tensor | None:
        """The tensor whose scale sets the output's departure from uniform where an average reads it as weights (a
        softmax's logits); None: not derived. Default: a value-preserving input's."""
        from ..defn import term
        from ..defn.rows import row
        if d := term_for(self, op):
            if (r := row(op, d)) and (i := r.direct) is not None:
                return op.inputs[i]
            match d.out:
                case term.Co(fn="mul", args=(term.Input(index=i), term.Draw())):
                    return weights_logits(op.inputs[i])
        kept = self.value_preserving_inputs(op)
        return weights_logits(op.inputs[kept[0]]) if kept else None

    def order_preserving(self, op: Op, dim: Dim) -> bool:
        """Whether, per position, each output entry along ``dim`` is one strictly monotone function of input 0's entry
        there (the same for every entry), so the order along ``dim`` is input 0's (a decreasing map reverses it: the
        top-k cutoff becomes the bottom-k one, at the same margin scale): what a top-k reads
        (`rules.ranking_tensor`).
        Top: the ranking walk stops at the op and ranks its output itself."""
        from ..defn import bounds
        from ..defn.rows import row
        if d := term_for(self, op):
            if image := bounds.image(d.out):
                return image.strictly_monotone
            if r := row(op, d):
                return r.ordered and r.axis.dim == dim
        return False

    def ordered_below(self, op: Op) -> float:
        """The input up to which an `order_preserving` op's executed map keeps that order; inf: everywhere."""
        from ..defn import bounds
        d = term_for(self, op)
        image = bounds.image(d.out) if d else None
        return image.ordered_below if image else math.inf

    # ----- theory (`rules`): exponents are `Mono`, or `Affine` while the solver builds its linear program ----------
    def forward(self, op: Op, xs: list, p, ctx) -> list:
        """Terms (their max) of the output's scale at init, from the inputs' scales ``xs`` and the parameter's
        `rules.ParamScales` ``p`` (None without one); constraints and assumptions go through ``ctx``."""
        from ..defn.rules import forward
        return forward(self._rules(op), op, xs, p, ctx)

    def delta(self, op: Op, xs: list, dxs: list, p, ctx) -> list:
        """Terms of the output's change per step in the channel ``ctx.channel`` (`rules.delta`), from the inputs'
        scales and changes (``dxs[i]`` None: no change in this channel)."""
        return semantics.delta(self._rules(op), op, xs, dxs, p, ctx)

    def backward(self, op: Op, xs: list, g, p, factor, a) -> list:
        """The gradient scale of each input, given the output's ``g``, the op's fused multiplier ``factor`` (None
        without one) and the `Assumptions` ``a``."""
        grads = semantics.backward(self._rules(op), op, xs, g, p, factor, a)
        if len(op.inputs) > 1 and (defn := term_for(self, op)) is not None:
            return pointwise.pullback(op, defn, grads, a)
        return grads

    def param_activation(self, op: Op, xs: list, a, factor=ONE):
        """The parameter's gradient entries are the output gradient's times this (`rules.param_activation`); only
        ops with a parameter define it."""
        return semantics.param_activation(self._rules(op), op, xs, a, factor)

    def _rules(self, op):
        declared = self.rule_set
        if declared is None:
            raise NotImplementedError(self.kind)
        if _transfer(self, op) is None:
            return declared
        from ..defn.rules import instantiate
        memo = scoped_memo("term exponent rules", declared)
        if op not in memo:
            memo[op] = instantiate(op, None, declared)
        return memo[op]

    def runs_rule_set(self, direction: str) -> bool:
        """Whether its rule for ``direction`` (one of `rulelang.DIRECTIONS`) is its rule set's (not a method of its own)."""
        return (getattr(type(self), direction) is getattr(Primitive, direction) and self.rule_set is not None
                and (direction != "param_activation" or self.rule_set.param_activation is not None))

    def defines(self, direction: str) -> bool:
        """Whether it has a rule for ``direction``: a method of its own or its rule set's."""
        return getattr(type(self), direction) is not getattr(Primitive, direction) or self.runs_rule_set(direction)

    # ----- structure ---------------------------------------------------------------------------------------------
    # "start": begins a residual stream; its output stands for the stream at a typical layer (`Graph.stream`).
    # "update": adds a block's branch into the stream that is its input 0, once per block (`Graph.residual`).
    # The solver gives every stream op's output the stream's single accumulated change.
    stream_hint: str

    @property
    def stream_role(self) -> str | None:
        """For tracing and claim enumeration before binding. Graph._op checks this against the Fold.
        Top: absent only on a non-stream term; no shared change."""
        return self.stream_hint if hasattr(self, "stream_hint") else None

    # for a stream start: its stream keeps every block's write as an entry that every later block reads (a depth
    # stack), not one tensor each block adds into: a read of it at block l sees l entries (`solve.earliest_layer`).
    # Every stream start declares it
    keeps_writes: bool
    # why the primitive has no `first_step` rule
    first_step_excluded: str | None = None      # Top: none, so a kind without a derived rule refuses

    def joins_operands(self, op):
        """One disjoint output part per operand: simultaneous reads cannot cancel."""
        from ..defn.transport import joins
        return joins(op, term_for(self, op))

    sums_operands: bool                     # adds its operands (possibly weighted): x + f(x) through it is a skip
    unit_constant: bool                     # unit scaling divides its output by its predicted init RMS
    initial: term.Start                     # pre-binding declaration for AbsInt's default draw table

    def bilinear_score(self, op: Op) -> bool:
        """A bilinear score over distinct query and key positions, as bounded by score_clip.ScoreClip."""
        score = slot_algebra.facts(self, op).score
        if score is None:
            raise core.CoreError(f"{op.output.name}: score classification requires the verified core and a term")
        return score

    def rescaling(self, op: Op) -> Rescaling:
        """How the output rescales with positive factors on the op's slots (`Rescaling`), read by the gauge analysis
        (`rescaling.gauges`) and, through `Rescaling.homogeneous`, the score clip (`score_clip.scaling_param`).
        Uniform scalar terms use exact dilation or slot linearity. Otherwise the slots stay pinned."""
        from ..defn import regions
        out = _unary(self, op)
        rule = rescaled(op, {})
        if out is not None and regions.unit_only(out):
            # Real and cast intercepts can differ even when the real map is linear.
            return replace(rule, missing_law="an exact dilation law at every execution precision")
        if out is not None:
            _, degree = regions.action(out)
            if degree is not None:
                return rescaled(op, dict.fromkeys(range(len(op.inputs)), degree))
            rule = rescaled(op, dict.fromkeys(self.linear_inputs(op), 1))
            if rule.degrees:
                return rule
        instruction = _transfer(self, op)
        return rule if instruction is None else replace(rule, missing_law=instruction.dilation_law)

    def linear_inputs(self, op: Op) -> tuple:
        """Where the output is linear (additive and homogeneous), the rest fixed: `Rescaling` slots (input indices,
        `PARAM`); no second derivative there. Read by `seeded` (a pair's factors and path curvature).
        Top: every slot is read as curved."""
        return slot_algebra.facts(self, op).linear

    def coordinate_scale_input(self, op: Op, dims: set) -> int | None:
        """Input whose independent ``dims`` scales remain independent at the output; default: none.
        Top: no input's scales are retained (`score_clip` keeps no rows)."""
        from ..defn.images import scale_input
        slot = scale_input(op, term_for(self, op), dims)
        return slot if slot is not None and slot in self.rescaling(op).homogeneous else None

    def reads_rows(self, op: Op) -> bool:
        """Whether the op reads its lone input, built from token ids, by row lookup: the TP limit then holds that input
        as its ids and the op gathers rows (`tp.program.LookupInput`); default: no.
        Top: the input is held dense, not as ids; only the gather shortcut is lost."""
        from ..defn.structure import use
        if op.param is None or op.param.group_dims or len(op.inputs) != 1 or "embedding" in op.attrs:
            return False
        p = use(op)
        return p.matrix and p.lookup and len(p.labels("in")) == len(op.inputs[0].dims) == 1

    draw_law: type    # the law of its fresh draws, for kind-level claim enumeration

    def noise_channel(self, op: Op):
        """The noise channel (`rules.NOISE_CHANNELS`) the op injects a fresh-per-step perturbation into (e.g. a dropout
        mask), or None. Its delta rule gives the injected noise when called in that channel; `solve` sweeps the noise
        channels only for graphs with such a source, so other graphs are untouched."""
        from ..defn.mask import channel
        defn = term_for(self, op)
        return channel(defn.out if defn else None, getattr(type(self), "draw_law", None))

    def param_roles(self, op: Op) -> tuple[str, ...]:
        """How the op applies each stored axis of its parameter (`Param.shape` order), from which the parameter's norm
        is read (`param_geometry.ParamNorm`): "in" (summed against the op's input), "out" (indexes only what it writes:
        the output, or an internal quantity such as logits) or "diag" (indexes input and output alike: one independent
        map per index). Only ops with a parameter define it."""
        from ..defn.structure import parameter
        defn = term_for(self, op)
        if defn is None or op.param is None:
            raise NotImplementedError(f"{self.kind} has no parameter")
        p = parameter(defn.out)
        slots = dict(zip(p.weight.slots, p.roles, strict=True))
        stored = [(side, i) for side in ("out_dims", "in_dims") for i in range(len(getattr(op.param, side)))]
        if not set(stored) <= slots.keys():
            raise NotImplementedError(f"{self.kind}'s term does not label every stored axis of its parameter")
        # Stored group axes always name independent blocks, including a broadcast over the group.
        return ("diag",) * len(op.param.group_dims) + tuple(slots[s] for s in stored)

    def refreshed_positions(self, op: Op, coherent: tuple[Dim, ...]) -> dict:
        """The P_eff attrs its use reads given the dims its copy sum is read coherent over (`refresh_use_attrs`).
        Top: the builder's P_eff, no common part removed and no rank cap."""
        from ..defn.structure import use
        from ..defn.bases import refreshed_positions
        if op.param is None or op.param.group_dims or "positions" not in op.attrs or not use(op).matrix:
            return {}
        return refreshed_positions(op, coherent)

    def propagation_fans(self, op: Op) -> tuple:
        """The rows of a broadcast stack are those of its active members together."""
        from ..defn.structure import use
        return use(op).propagation_fans

    def applies_matrix(self, op: Op) -> bool:
        """Whether its parameter is a weight matrix applied to its input (W x): summed against it and indexing what it
        writes (`param_roles` "in" and "out"). Such a parameter is a random source at init unless zero-initialised, its
        init-coherent reuse reads its own rows (claims.LINEAR_INIT_COHERENT), and it is a Gaussian matrix in the
        infinite-width limit when both its sides grow."""
        return op.param is not None and {"in", "out"} <= set(self.param_roles(op))

    def param_transposed(self, op: Op) -> bool:
        """Whether the op uses its matrix parameter transposed (its input side is the parameter's out dims, e.g. a
        tied head): the fans a linear use reads (`defn.matrix.FAN_IN`), the stream sides of weights (`roles`).
        Default: read off the term; an op with none or applying no matrix has no orientation (False)."""
        from ..defn.structure import use
        return op.param is not None and use(op).transposed

    def gradient_support(self, op: Op) -> str | None:
        """Structural support of this parameter-gradient application: full, columns, or undeclared.
        Full permits the stated dense entry law; it does not prove that probability law.
        Top: an undeclared support is refused."""
        from ..defn.structure import support
        defn = term_for(self, op)
        return None if defn is None else support(op, defn)

    def gradient_outer_product(self, op: Op) -> bool:
        """Whether one executed use contributes one outer product to its matrix gradient; undeclared by default.
        Top: its readers refuse (`bounds`)."""
        # A matrix support reply proves the two complete adjoint sides (Core.ParamUse.outer).
        return self.applies_matrix(op) and self.gradient_support(op) is not None

    def deferred_inputs(self, op: Op) -> tuple[int, ...]:
        """For a stream-updating op: the inputs whose (block-local) parameters act only on what earlier blocks wrote
        into the stream, so the solver maximises them after this op's write (`solve._objective_order`), as the
        unrolled network orders them. E.g. a multi-stream residual's mixing and write vector."""
        write = fold.update(self, op)
        return write.deferred if write else ()

    def parameter_scaled_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs whose contribution is multiplied by this op's parameter in the solver's imposed-scale sense
        (`solve`); default: none."""
        write = fold.update(self, op)
        return write.scaled if write else ()

    def parameter_multiplied_inputs(self, op: Op) -> tuple[int, ...]:
        """Inputs multiplied elementwise by this op's own trainable parameter (a gate of the groups feeding them,
        `roles`); separate from `parameter_scaled_inputs`, which is the solver's imposed-scale meaning."""
        return slot_algebra.facts(self, op).gates

    def vanishing_order(self, op: Op, orders, n: float) -> float | None:
        """A lower bound on k with P(|y_S| <= rho) ~ rho^k near 0 for the output y over any statistic S of ``n`` of its
        feature entries (`norm._tail_guard`; math.inf: a growing one), given ``orders`` (`norm.Orders`: an input's
        order, entry counts); None: not derived (the normaliser's backward is refused).
        Top: the normaliser's backward is refused."""
        from ..defn import queries
        definition = term_for(self, op)
        return None if definition is None else queries.order(definition.out, op, orders, n)

    def radial_inputs(self, op: Op, orders, threshold: float) -> tuple[int, ...]:
        """Input slots along which a change moves the output by O(|output|) on every position where the output's
        vanishing order (`vanishing_order`) may be at most ``threshold``: a normaliser reading the output stays analytic
        and eps-free along them there (`norm._tail_guard`). Default none.
        Top: no direction is admitted as radial."""
        return ()

    def exchangeable_inputs(self, op: Op) -> tuple[int, ...]:
        """Operand slots any permutation of which leaves the op, as its rules read it, unchanged
        (`Graph.automorphism`).
        Top: no automorphism is claimed."""
        return tuple(range(len(op.inputs))) if slot_algebra.facts(self, op).swap else ()

    def multiplicative_inputs(self, op: Op) -> tuple[tuple[int, int | str], ...]:
        """Operand-index pairs ``(value, trainable_factor)``: operand ``value`` is multiplied by operand ``factor``, or
        by a factor the op's own parameter sets (``factor`` `PARAM`: a pool's logit bias, a pure factor)."""
        return slot_algebra.facts(self, op).pairs

    def role_path(self, op: Op, input_index: int) -> str | None:
        """This operand's structural path contribution, or ``None`` when transparent."""
        variant = self.variant(op)
        # A variant-free unary op (linear, reshape, norm, gain), a sum or a concatenation adds no structure to the path
        # (a parameter's multiplication of the path is a gate, `parameter_multiplied_inputs`, not a path label).
        if (len(op.inputs) == 1 and variant is None) or self.sums_operands or self.joins_operands(op):
            return None
        label = f"{self.kind}[{input_index}]"
        return label + (f"={variant}" if variant else "")

    def stream_depth(self, op: Op):
        """For a stream-starting op (``stream_role`` "start"): how its number of blocks grows (a `Mono`)."""
        if op.stream_role == "start":
            return term_for(self, op).out.count
        raise NotImplementedError(f"{self.kind} does not start a stream")

    def depth_share(self, op: Op, derivation) -> DepthShare:
        """For a stream update (``stream_role`` "update"): its L blocks' writes summed over depth as its rules sum them,
        from ``derivation``'s scales."""
        if write := fold.update(self, op):
            return fold.depth_share(self, op, derivation, write)
        raise NotImplementedError(f"{self.kind} defines no depth sum of its blocks' writes")

    def depth_rules(self, op: Op, derivation, dxs: list, one_block: bool = False) -> tuple[list, list]:
        """The terms the forward rule requires within the stream's scale and the delta rule's terms in the shared channel
        for input changes ``dxs`` (None: none), for the L blocks or (``one_block``) one: what `depth_share` reads."""
        if one_block:
            op = replace(op, attrs={**op.attrs, "depth": Mono()})
        reading = _DepthReading(op, derivation)
        p = None if op.param is None else derivation.params[op.param.name]
        xs = [derivation.forward[t.name] for t in rules.operands(op)]
        self.forward(op, xs, p, reading)
        return reading.required, self.delta(op, xs, dxs, p, reading)

    def axis_links(self, op: Op) -> tuple[tuple, ...]:
        """Which axes of the op index one coordinate space, as groups of slots: ``("in", i, k)`` input i's feature axis
        k, ``("out", k)`` the output's, ``("param", side, k)`` axis k of a side of its parameter, ``("attr", key, k)``
        entry k of an attribute's dims. Stated positionally, from the op's own definition; a dim name is only a label
        (`tp.spaces`). Every primitive declares its own: its term's labels (`defn.reads.axis_links`), or by hand."""
        defn = term_for(self, op)
        if defn is None:
            raise NotImplementedError(f"{self.kind}: axis links not declared")
        return derived_axis_links(op, defn)

    def reduction_links(self, op: Op) -> tuple[tuple, ...]:
        """Coordinate links for `ForwardSum.axes`, even where no complete retained-axis map is known."""
        from ..defn.reads import reduction_links
        links = reduction_links(op, term_for(self, op))
        return self.axis_links(op) if links is None else links

    def keeps_entries(self, op: Op) -> bool | None:
        """Whether each output entry is the input entry at the same place, up to constants (the frontend's walk to
        a fixed table added upstream); None: not declared.
        Top: undeclared, no entry tail is derived, `parts` stops and the frontend's table walk refuses."""
        defn = term_for(self, op)
        return None if defn is None else scalar(op, defn).keeps

    def entry_tail(self, op: Op, tails: list[Tail | None]) -> Tail | None:
        """The tail of every output entry at init at every size given its inputs' (`Tail`; None: none derived). Its
        ``along`` is what a sum over a growing count reads (`assumptions.subgaussian_input`'s induction); bounded data
        has none. Default: an op keeping its inputs' entries in place (same dims) up to fixed O(1) offsets and a
        multiplier (`keeps_entries`) keeps their join as the multiplier allows (`scaled_tail`); any other derives
        none."""
        return scaled_tail(op, heavier(op, *tails)) if self.keeps_entries(op) else None

    def entry_floor(self, op: Op, floors: list[str | None]) -> str | None:
        """The floor of every output entry at every size and step given its inputs' (`entry_floor`): POSITIVE (at
        least a positive constant the graph fixes, almost surely), NONNEGATIVE, or None (none derived, the default).
        Top: no floor derived."""
        defn = term_for(self, op)
        return None if defn is None else lower(op, defn, floors)

    def entry_ceiling(self, op: Op, floors: list[str | None], ceilings: list[str | None]) -> str | None:
        """NONPOSITIVE when every output entry is at most 0 at every size and step given its inputs' floors and
        ceilings (`entry_floor`, `entry_ceiling`), else None."""
        defn = term_for(self, op)
        if defn is None:
            return ceilings[0] if "forward" in self.exact_quantities(op) else None
        scaled = bounds.scaled(op, defn.out, tuple(floors), tuple(ceilings))
        return scaled.upper if scaled else scalar(op, defn, floors, ceilings).upper

    def exact_quantities(self, op: Op) -> tuple[str, ...]:
        """Which of forward / grad / delta of the output equal those of the node holding the input, entry for entry
        (a layout step the frontend measures through that node); default: none.
        Top: the frontend measures nothing through the input node."""
        from ..defn.transport import image
        from ..defn.term import Fold
        defn = term_for(self, op)
        # A step's value does not identify a whole stream's changes or transpose.
        if len(op.inputs) != 1 or defn is None or isinstance(defn.out, Fold):
            return ()
        view = image(defn)
        return () if view is None else view.exact()

    def repeats(self, op: Op, i: int, k: int) -> tuple[int, ...]:
        """The output axes repeating axis ``k`` of input ``i`` into a larger dim, which `axis_links` does not link: each
        of their entries holds one of its entries, so `provenance.separated` follows the copies there.
        Top: none, the op read as summing them (their mean then derived at it, else a bound)."""
        return tuple(j for j, src in copy.broadcasts(op, term_for(self, op)) if src == (i, k))

    def copy_axes(self, op: Op, repeated: bool = False) -> tuple[int, ...]:
        """Positions of the output's dims along which it is an exact copy of one vector (a broadcast into new axes),
        e.g. a residual stream copied into n streams, which then deviate from their mean only through what the
        blocks write (`primitives.hyper_residual`); with ``repeated``, also the input dims it repeats into larger ones
        (groups of equal slices, e.g. kv heads -> query heads). The op's backward sums the gradients of those copies:
        a common part adds coherently, an independent one as a CLT sum (claims.BROADCAST_BACKWARD_SUM;
        `provenance.copy_common` derives whether the common part exists).
        Only pure broadcasts and packed repetitions of a term input."""
        return tuple(j for j, src in copy.broadcasts(op, term_for(self, op)) if repeated or src is None)

    def added_table(self, op: Op) -> str | None:
        """The fixed table (a buffer's name) the op adds to its input, if any (`frontend`)."""
        from ..defn.structure import added
        defn = term_for(self, op)
        leaf = added(defn.out) if defn else None
        return leaf.table.name if leaf and leaf.table else None

    def output_factor(self, op: Op) -> bool:
        """Whether the op's factor multiplies its entire output exactly once."""
        return scalar_program(self, op).output_factor

    def scalar_multiplier(self, op: Op):
        """The input slot, exact finite scalar coefficient and fixed power of a scalar multiple.
        Top: no exact scalar multiple is known."""
        return scalar_program(self, op).multiplier

    def premise_scale_inputs(self, op: Op, zero) -> tuple[Tensor, ...]:
        """Additional inputs whose attained scales a post-solve premise check may read.
        Top: no extra attainment is requested."""
        return fold.premise_scale_inputs(op, fold.update(self, op), zero)

    def jet(self, op: Op, xs: list):
        """For a `scalar_function` op, its output's `jets.Jet` from its inputs' (exact series in one tensor at 0, the
        executed pullback included); None where no exact expansion is stated.
        Top: no exact expansion; its readers refuse."""
        return scalar_program(self, op).jet(xs)

    def scalar_function(self, op: Op) -> tuple[float, ...] | None:
        """If the output is one fixed scalar function of the inputs' entries at the same place, the same at every place
        (no parameter, table or randomness), which `run` evaluates on tensors of any shape (`scalar_maps`): the values
        of its one input where it is not smooth, else (); None otherwise.
        Top: not read as a scalar map."""
        return scalar_program(self, op).breakpoints

    def kinked(self, op: Op) -> bool:
        """Whether a derivative read through the op jumps (not pseudo-Lipschitz: `kernel_regularity`). Includes
        scalar breakpoints, selection boundaries and competitive maxima.
        `soundness.check_kinked` probes the declared kinks of a `scalar_function`, not this verdict."""
        defn = term_for(self, op)
        return bool(self.scalar_function(op)) if defn is None else bounds.hazards(defn.out)[1]

    def dead_entries(self, op: Op) -> bool:
        """Whether its derivative is exactly 0 on an open set of input values (relu's off piece), so an entry there
        passes no gradient (`kernel_regularity`).
        Boundary probe: `soundness.check_dead_entries`."""
        defn = term_for(self, op)
        return defn is None or bounds.hazards(defn.out)[0]

    def projects_backward(self, op: Op) -> bool:
        """Whether its backward subtracts its output's share of the output gradient over a group (a normalisation's
        y <y, dy> / n), so an entry whose output gradient is exactly 0 gets one (CLT-scale over a growing group)
        (`kernel_regularity`)."""
        from ..defn.normalise import projected
        defn = term_for(self, op)
        return defn is not None and projected(defn.out) is not None

    def variant(self, op: Op) -> str | None:
        """Which of the primitive's variants the op is, where its claims differ by variant (an activation's
        ``fn``); `nondegeneracy` matches it against `claims.positivity.ATTAINS`."""
        defn = term_for(self, op)
        return None if defn is None else bounds.variant(op, defn.out)

    def carried(self, op: Op) -> tuple:
        """The inputs whose feature coordinates the output carries (elementwise, per-coordinate and regrouping ops,
        sums, attention's mixing of values; a linear map or a contraction starts a new space). Read by `roles`."""
        _unary(self, op, required=True)
        return op.inputs

    def dependence(self, op: Op) -> Dependence:
        """What its init rules (moments, first-step statistics) read as independent (`Dependence`), unless a stated
        approximation covers the dependence: where the operands share a source there (`provenance.correlated_operands`)
        those constants reject. Every primitive declares it (`Dependence()`: they read nothing as independent)."""
        _unary(self, op, required=True)
        return Dependence()

    def count_dims(self, op: Op) -> tuple[Dim, ...]:
        """Counts of the op's reductions, as dims of `graph.COUNT` names. By default its averaged count
        (`Dependence.averaged`); a `graph.SUMMED` count is included in `rules.summed_dims`."""
        defn = term_for(self, op)
        if defn is None:
            averaged = self.dependence(op).averaged
            return () if averaged is None else (Dim(AVERAGED, averaged),)
        if isinstance(defn.out, term.Fold):
            fold = defn.out
            if contractions.fold_sum(fold):
                return (Dim(SUMMED, fold.count),)
        if (axis := contractions.mixture_axis(defn.out)) is not None:
            return (Dim(AVERAGED, axis.terms),)
        if isinstance(defn.out, term.Rec):
            span = next(l.terms for l in defn.out.labels if l.sort == term.POSITION)
            return (Dim(SUMMED, span),)
        averaged = self.dependence(op).averaged
        if averaged is not None:
            return (Dim(AVERAGED, averaged),)
        # A reduction's explicit features already have dims. Name its implicit axes once.
        from ..defn.counts import additive_axes
        nodes = term.walk(defn.out)
        axes = {lab for t in nodes for lab in additive_axes(op, nodes, t)
                if lab.sort in (term.BATCH, term.POSITION, term.KEY) and lab.count is not None}
        return (Dim(SUMMED, sum((lab.count for lab in axes), ONE)),) if axes else ()

    def coherence_count_dims(self, op: Op) -> tuple[Dim, ...]:
        """Counts named in `Assumptions.init_coherent`; an effective horizon need not equal the structural count."""
        defn = term_for(self, op)
        if defn is not None and defn.coherence is not None:
            return (Dim(AVERAGED, defn.coherence),)
        return self.count_dims(op)

    def forward_sums(self, op: Op) -> tuple[ForwardSum, ...]:
        """The sums its forward adds per output entry, derivation-free: the one source of its forward accumulations'
        lengths (`forward_accumulation`) and its count's ray domain (`solve._growth_limits`). Under ``Sums.NONE``, none
        except a fixed sum with no scaling axis. Undeclared sums raise; a declaring primitive states its own or has
        them from its term (`defn.counts`)."""
        from ..defn.counts import forward_sums
        defn = term_for(self, op)
        if defn is not None:
            return forward_sums(op, defn, self.count_dims(op))
        if isinstance(self.sums, str):
            undeclared(self.kind, self.sums)
        if self.sums is Sums.NONE:
            return ()
        undeclared(self.kind, "its forward sums (`forward_sums`)")

    def law(self, op: Op, ins: list[str | None], sweep) -> str | None:
        """The output's law at init in the width limit given its inputs' (``sweep``: as for `lineage`): "gaussian" (a
        zero-mean Gaussian of one variance at every position), "steady" (its mean square over its features one constant
        at every position) or None (not known: a position mixture, a fixed-size input's norm). Default: a scalar
        function at every place (`scalar_function`) of Gaussian inputs is steady (of steady ones its mean square depends
        on their law at each position); a gather (`dependence.Gather`: its entries copied, at most rearranged) has the
        law its inputs share, if they are parts of one tensor (read the same sources). A projection, shift or radial
        term reads its Defn (`defn.laws.matrix`, `defn.queries.shift_limit`, `defn.queries.limit`). Read by
        `scalar_maps`."""
        from .dependence import Gather              # cycle: dependence's rules read base's
        from ..defn import laws, queries
        if (defn := term_for(self, op)) is not None:
            y = defn.out
            if projection := laws.matrix(op, y):
                return projection.limit(op, ins[0], sweep.out)
            if (shift := queries.shift(y)) is not None:
                return queries.shift_limit(shift, op, ins[0], sweep.out)
            if r := laws.radial(y):
                return queries.limit(r, op, ins)
            if queries.padded(y):
                return None
        if self.scalar_function(op) is not None:
            return "steady" if all(law == "gaussian" for law in ins) else None
        parts = {frozenset(sweep.out.lineage[t.name]) for t in op.inputs}
        return ins[0] if isinstance(self, Gather) and len(set(ins)) == 1 and len(parts) == 1 else None

    def lineage(self, op: Op, ins: list[dict], sweep) -> dict:
        """The output's source lineage (`lineage`) from the inputs' (as `provenance.summed_reads` hands them; ``sweep``:
        `provenance.init_provenance`'s state): a carried input of the output's dims hands its pieces on, any other input
        is spread over the output."""
        from ..defn import stochastic
        definition = term_for(self, op)
        return stochastic.reads(self, op, definition, ins, sweep)

    def base_value(self, op: Op, bases: list[Base | None], graph) -> Base | None:
        """Bound on the output RMS before its fused base multiplier (None: not derived)."""
        from ..defn import init
        definition = term_for(self, op)
        return None if definition is None else init.base_value(self, op, definition.out, bases, graph)

    def init_rows(self, op: Op, over: tuple, rows) -> str | None:
        """Floor of the row moment relative to its expectation at init (measurable.Rows)."""
        from ..defn import init
        definition = term_for(self, op)
        return None if definition is None else init.init_rows(self, op, definition.out, over, rows)

    def param_is_multiplier(self, op: Op) -> bool:
        """Whether the op's parameter acts as a multiplier rather than an init scale (`derive`'s
        ``init_independent_of`` then leaves it free).
        Top: an init scale is pinned where the user asks, which can only over-constrain the solve."""
        return bool(self.parameter_scaled_inputs(op))

    def contracts_pairs(self, op: Op) -> bool:
        """A contraction forming all pairs of positions (its backward sums over the pairs read)."""
        return contractions.pairs(term_for(self, op)).scores

    def pair_inputs(self, op: Op) -> tuple[int, ...]:
        """The inputs whose (query, key) pairs the output carries, including pairs it broadcasts."""
        defn = term_for(self, op)
        if defn is not None:
            if joined := _join_axis(defn.out):
                return tuple(range(len(op.inputs))) if joined.sort != term.FEATURE else ()
            if inputs := contractions.pairs(defn).carried or derived_keys(op, defn).inputs:
                return inputs
        passes = self.elementwise(op) or self.hidden_after(op, ZERO) in (KEPT, NARROWED)
        return tuple(range(len(op.inputs))) if passes else ()

    def pair_pullback_inputs(self, op: Op) -> tuple[int, ...]:
        """The pair inputs to which the output's restriction can be pulled back unchanged."""
        defn = term_for(self, op)
        if carried := contractions.pairs(defn).carried:
            maps = self.index_map(op)
            # Broadcast extents are graph facts; a physical permutation can move the two axes independently.
            return tuple(i for i in carried if maps.pairs and maps.inputs[i].kind == maps.inputs[i].keys == "identity"
                         and _same_pairs(defn.out, i))
        return self.pair_inputs(op)

    def key_inputs(self, op: Op) -> tuple[int, ...]:
        """The inputs whose key axis the output's layout keeps (`key_axis`): those retaining the input key label,
        those passing pairs (`pair_inputs`) and those read at their own position and key (`index_map`)."""
        defn = term_for(self, op)
        keys = set() if defn is None else set(derived_keys(op, defn).retained)
        if keys:
            return tuple(sorted(t.index for t in term.walk(defn.out) if isinstance(t, term.Input)
                                and any(lab.sort == term.POSITION for lab in t.labels)
                                and keys.intersection(t.labels)))
        same = (i for i, m in enumerate(self.index_map(op).inputs) if m.kind == "identity" and m.keys == "identity")
        return tuple(sorted({*self.pair_inputs(op), *same}))

    def key_consumed(self, op: Op) -> tuple[int, ...]:
        """The inputs whose key axis the op contracts away (`key_axis`): its term's (`defn.reads`).
        Top: none (a key axis the op may drop reads as not determined, never refused at build)."""
        defn = term_for(self, op)
        return () if defn is None else _reads(op, defn).key_consumed

    def pair_restriction(self, op: Op) -> KeyRestriction | None:
        """The pairs the op itself restricts a read of its output to (a key mask's), None: it restricts none."""
        defn = term_for(self, op)
        if defn is None:
            return None
        view = derived_keys(op, defn)
        if view.kind == "mask":
            x = op.inputs[view.inputs[0]]
            axes = op.attrs.get("score_axes")
            matched = axes is not None and axes[0] == axes[1] and own_pairs(x)
            read = derived_keys(op, defn, matched, visible_keys(x))
            pairs = PairCounts(read.count, read.queries, op.attrs.get("given", (False, False)))
            return KeyRestriction(pairs, MASKED, empty=read.empty, diagonal=not read.empty and read.diagonal is True)
        if view.kind == "unknown" and any(l.sort == term.KEY for l in defn.out.labels):
            why = "key projection unavailable" if core.available() else core.UNAVAILABLE.name
            return KeyRestriction(None, MASKED, why, empty=True)
        return None

    def visible_key_extent(self, op: Op) -> CountExpr:
        """A finite cap on visible keys, when the rule has one."""
        if self.contracts_pairs(op):
            return key_position_count(op)
        defn = term_for(self, op)
        if defn is None:
            return None
        view = derived_keys(op, defn)
        support = self.index_map(op).mask if view.kind == "mask" else None
        return 1 if support is not None and support.singleton else view.cap

    def convex_read(self, op: Op, t: Tensor, weights: bool) -> ConvexRead | None:
        """Carry re-selection through scores, a normalizer with a finite slot, or a weighted sum.
        Top: its readers (`keymask`) refuse."""
        defn = term_for(self, op)
        if defn is None:
            return None
        view = derived_keys(op, defn)
        if not weights and (axis := _join_axis(defn.out)) and axis.sort == term.KEY:
            return ConvexRead(False)
        if not view.read or t is not op.inputs[view.read[0]]:
            return None
        if not weights and len(view.read) == 1:
            shown = visible_keys(t)
            count = shown.keys if shown is not None and shown.hidden == MASKED else None
            return ConvexRead(True, (count, view.count))
        if weights and len(view.read) == 2 and t is not op.inputs[view.read[1]]:
            return ConvexRead(True, (view.count,), op.inputs[view.read[1]])
        return None

    def hidden_after(self, op: Op, hidden: str) -> str | None:
        """What the op does to a restricted input's entries held at ``hidden``: `KEPT` (they stay so held and the
        others stay off it, so the `KeyRestriction` passes through), `NARROWED` (they stay held and others may join
        them, e.g. times a multiplier that may be 0: the count an upper bound, a row maybe empty), `RELEASED` (the
        output no longer holds them: they moved to visible
        values, or the keys were summed over) or None (not known: the restriction is underived where read). The rules
        assume finite activations and parameters.
        Top: the key restriction after the op is underived."""
        defn = term_for(self, op)
        if defn is None:
            return None
        view = derived_keys(op, defn)
        return view.masked if hidden == MASKED else view.zero

    def visible_keys(self, op: Op) -> KeyRestriction | None:
        """The `KeyRestriction` of a pairwise output (read by `Graph.softmax` and `Graph.attend`), None: none. Default:
        the one restricted input's through an op that keeps its hidden entries (one that narrows them: its rows may be
        empty), dropped when the op releases them; an op that does none of these (`hidden_after`), or several kept
        restrictions: underived."""
        defn = term_for(self, op)
        if defn is not None and any(l.sort == term.KEY for l in defn.out.labels):
            view = derived_keys(op, defn, restriction=visible_keys(op.inputs[0]))
            if view.kind in ("mask", "unknown"):
                return self.pair_restriction(op)
            if view.kind == "weights":
                return KeyRestriction(PairCounts(view.count, view.queries), ZERO, empty=view.empty)
        parts = [visible_keys(t) for t in op.inputs]
        if not any(parts):
            return None
        if defn is not None:
            if axis := _join_axis(defn.out):
                return _joined_keys(op, parts, axis)
            if derived_keys(op, defn).addition and all(r and r.hidden == ZERO for r in parts):
                signs = [(entry_floor(t) is not None, entry_ceiling(t) is not None) for t in op.inputs]
                return union_restrictions(parts, ZERO, True, signs)
        found = [(r, self.hidden_after(op, r.hidden)) for r in parts if r is not None]
        if defn is not None and core.available():
            return propagate_keys(op, found)
        lost = [r for r, state in found if state is None]
        if lost:      # e.g. masked logits that become finite, NaN or +inf (or stay -inf through an unknown sign)
            r = min(lost, key=lambda r: r.hidden != MASKED)
            return KeyRestriction(None, r.hidden, f"{op.kind} {op.output.name} does not keep {HELD[r.hidden]}")
        kept = [replace(r, empty=True) if state == NARROWED else r for r, state in found if state != RELEASED]
        if len(kept) > 1:
            return KeyRestriction(None, kept[0].hidden, f"{op.kind} {op.output.name} combines {len(kept)} key "
                                                        "restrictions: the keys it leaves visible are not derived")
        return kept[0] if kept else None

    def own_gains(self, op: Op) -> OwnGains | None:
        """How an own (source-row) component passes the op at init (`OwnGains`). None: no rule; where `provenance` says
        the output carries the component, the exponent reading (`solve._own_scales`) and the numeric coefficient
        (`own_rows`) are underived there.
        Top: underived where read."""
        from ..defn.structure import own_gains
        defn = term_for(self, op)
        return None if defn is None else own_gains(op, defn.out)

    def first_step_profile(self, op: Op) -> str | None:
        """How its first-step backward treats a gradient's per-coordinate scale (`step_constants.Stat.profile`):
        CARRIES (each input of the output's dims gets it: a coordinatewise term, any table only added), MAPS (its rule
        sets each input's). Top: None, a profiled gradient is refused."""
        from ..defn.pointwise import carries
        defn = term_for(self, op)
        return CARRIES if defn is not None and carries(defn.out) else None

    # ----- structural zeros (`onset`) ----------------------------------------------------------------------------
    def forward_zero(self, op: Op, z: list[bool], pz: bool | None) -> bool:
        """Is the output identically zero? ``z``: the inputs' zero flags; ``pz``: the parameter's (None: none)."""
        defn = term_for(self, op)
        if defn is None:
            raise NotImplementedError(f"onset: no forward-zero rule for op kind {self.kind!r}")
        return self.divisor_nonzero(op, z) and jet(op, defn, z, pz).zero

    def forward_value(self, op: Op, values: list, pz: bool | None):
        """The output's one value at every entry (`uniform_value.Uniform`; None: not known one) from the inputs' (None:
        not known one). Default: zero where `forward_zero` holds."""
        instruction = _transfer(self, op)
        if instruction is not None and instruction.onset is not None:
            return instruction.onset(self, op, values, pz)
        return self._standard_forward_value(op, values, pz)

    def _standard_forward_value(self, op, values, pz):
        from ..defn.scalar import zero_chain
        zero = self.forward_zero(op, [v is not None and v.zero for v in values], pz)
        defn = term_for(self, op)
        zero_chain(op, defn, values, zero)
        if zero:
            return ZERO_VALUE
        return None if defn is None else uniform(op, defn, values, pz)

    def flat_at(self, op: Op, values: list, graph: Graph) -> tuple[list[bool], bool]:
        """(per input, the parameter's) whether the output's Jacobian in it is exactly zero in ``graph`` at the inputs'
        one values (`forward_value`'s; None: not known one), beyond `backward_zero`."""
        from ..defn import rows
        if d := term_for(self, op):
            return rows.flat_at(op, d, values, graph)
        return [False] * len(op.inputs), False

    # ----- index-level liveness (`liveness`, helpers in `dependence`) ------------------------------------------------
    def constants(self, op: Op, step):
        """The output's structural constants (`dependence.Known`: an entry's constant value, NaN where it varies, and
        the varying entries' kinds), float64 of its executed shape, given the inputs' (`dependence.Step`), derived from
        the op's term (`defn.constants`); None: every entry varies and may be anything (conservative).
        Top: no entry certified."""
        from ..defn.constants import constants
        defn = term_for(self, op)
        return None if defn is None else constants(defn, op, step)

    # ----- symmetries: identical copies and the loss's invariances (`onset.invariant_params`) ------------------------
    # Whether the deviation rules apply on structurally alike axes (not required for init copies).
    equivariant: bool = False       # Top: do not derive deviations from this op

    def fixed_sums(self, op: Op) -> frozenset[int]:
        """Axes whose executed sum is one constant across all remaining coordinates and inputs (at fixed shape).
        A slice-dependent sum does not transport copies, even if it is independent of the input.
        Top: no uniform sum known."""
        from ..defn.laws import radial
        from ..defn.reads import feature_labels
        projection = alternating.read(self, op)
        if projection and projection.fixed:
            return frozenset({projection.row})
        # Centring sums to zero within each group; the common divisor and scalar gains preserve it.
        if (d := term_for(self, op)) and (r := radial(d.out)) and r.centred and len(r.square.over) == 1:
            axis, = r.square.over
            if axis.sort == term.FEATURE and not axis.packed and not any(g.labels for g in r.gains):
                return frozenset({feature_labels(op.output, d.out.labels).index(axis)})
        return frozenset()

    def mixing_bound(self, op: Op, source: str, composition_depth: Mono | None = None) -> MixingBound | None:
        """When ``source`` is the summed axis of a stream mixing: how the executed matrix acts (`MixingBound`); None:
        not a stream mixing.
        Top: its readers (mix, hyper-residual) refuse."""
        projection = alternating.read(self, op)
        return alternating.mixing_bound(projection, source, composition_depth) if projection else None

    def noncancelling(self, op: Op) -> bool:
        """Whether an axis-sum of the output has the entries' two-sided scale: entries one-signed and nonvanishing (a
        positive activation, a Sinkhorn matrix).
        Top: not taken."""
        if alternating.read(self, op):
            return True
        defn = term_for(self, op)
        return defn is not None and bounds.noncancelling(op, defn.out)

    def coherence_sign(self, op: Op, own: bool) -> str | None:
        """None licenses only the local readout terms in assumption readout_coherence: a same-vector
        Gram action, an additive increment, or paired scalar slopes; own additionally requires that
        arbitrary pairs of output values have nonnegative product. Not a proof of attainment."""
        return slot_algebra.coherence(self, op, own)

    def equivariant_at(self, op: Op, axis: str) -> bool:
        """`equivariant` along the dims named ``axis`` (a variant of the kind, or a fixed table, may not be)."""
        return alternating.read(self, op) is not None or self.equivariant and copy.alike(op, term_for(self, op), axis)

    def permutes(self, op: Op, axis: str) -> bool:
        """Whether the op commutes with one permutation of the slices of every dim named ``axis``, its inputs', output's
        and parameter's alike, also where it mixes or reduces that axis (`copies.ties`: `Core/Ties.lean`'s trusted
        `equivariant`). A slice can stay constant even where a permutation does not commute."""
        return self.equivariant_at(op, axis) and copy.permutes(op, term_for(self, op), axis)

    def copy_flow(self, op: Op, copies: list[frozenset[int]], shared: bool) -> frozenset[int]:
        """The output axes (positions) along which its slices are identical, given ``copies`` per input (its axes along
        which its slices are) and whether the parameter is ``shared`` (identical along every axis at init: zero or
        constant, `copies.shared`)."""
        # Independent row and column swaps preserve each copied slice; uniformity also forgets leading indices.
        if len(copies) == 1 and copies[0] and (projection := alternating.read(self, op, copies[0])):
            return frozenset(range(len(op.output.dims))) if projection.uniform else frozenset(copies[0])
        return copy.flow(op, term_for(self, op), copies, shared)

    def invariance(self, op: Op, out: frozenset, copies: list[frozenset[int]]) -> list[frozenset]:
        """The transformations of each operand (the inputs, then the parameter if any) the loss is invariant to, given
        those of the output (``out``, a subset of `ALL`; `FEATURES`: one value per position added at every feature) and
        the axes (positions) along which each input's slices are identical (``copies``): an operand whose every change is one of the output's invariances
        (or none at all, for the values the op is at) gets `ALL`, i.e. an identically zero gradient. Default: an ignored
        output's operands are ignored (`passes`), nothing else. Contract (`liveness` relies on it): a kind listed for an
        operand at out={o} means every change of that kind to it changes the output by an o-change (at out=∅: not at
        all; exactly, or for a rescaling kind under the slot's `Rescaling.stated`, which the readers carry), and the
        rule at ``out`` is the union of the rules at each single kind of it. `ALL` with `LOCAL`: this
        holds of small changes only (locally constant), which `liveness` and the gradient readers take and finite ones
        (`rescaling`) do not. A rule adds `LOCAL` only where its own invariance is local; `operand_invariances` adds
        what ``out`` carries."""
        if _unary(self, op) is not None:
            if self.value_preserving_inputs(op):
                return [passes(out, ALL)]
            if self.affine(op):
                return [passes(out, SHIFTS | {FEATURES})]
        return [passes(out)] * (len(op.inputs) + (op.param is not None))

    def derived_invariance(self, op: Op, out: frozenset, copies: list[frozenset[int]]) -> list[frozenset]:
        """`invariance` plus what `rescaling` implies: where the loss ignores the output's `SCALE`, a homogeneous input
        passes it, and a homogeneous one-entry parameter (nonzero degree) is `ALL` (zero gradient wherever nonzero)."""
        kinds = self.invariance(op, out, copies)
        if SCALE not in out:
            return kinds
        r = self.rescaling(op)
        free = {s for s, a in r.degrees.items() if a and s not in r.stated and not any(t.get(s) for t in r.ties)}
        wise = position_map(op) == POSITION_WISE
        derived = [k | {SCALE} if i in free and wise else k for i, k in enumerate(kinds[:len(op.inputs)])]
        if op.param is not None:
            derived.append(ALL if PARAM in free and not op.param.shape else kinds[-1])
        return derived

    def operand_invariances(self, op: Op, out: frozenset, copies: list[frozenset[int]]) -> list[frozenset]:
        """`derived_invariance`, with the output's `LOCAL` on each operand ignored only through the output's invariances
        (not ignored at out=∅): those hold of small changes only."""
        # Probe calls to derived_invariance (e.g. absorption) do not assert downstream scale invariance.
        if SCALE in out and ANY not in out:
            from ..defn.program import require
            missing = self.rescaling(op).missing_law
            if missing is not None:
                require(False, term_for(self, op).out, missing)
        own = self.derived_invariance(op, frozenset(), copies)
        return [kinds | (out & {LOCAL}) if ANY in kinds and ANY not in exact else kinds
                for kinds, exact in zip(self.derived_invariance(op, out, copies), own)]

    def unpremised(self, op: Op, out: frozenset, kinds: list[frozenset]) -> list[frozenset]:
        """Operand invariances ``kinds`` (at ``out``) less the own `SCALE` of a slot whose `rescaling` rests on a premise
        (`Rescaling.stated`: a norm's with eps holds only while its moment dominates eps), kept where the output's
        `SCALE` is invariant too (a rescaled input then rescales the output positively): those exact at its eps."""
        stated = self.rescaling(op).stated
        return [k - ({SCALE} - passes(out, {SCALE})) if s in stated and ANY not in k else k
                for s, k in zip(slots(op), kinds)]

    def copy_backward(self, op: Op, xs: list, g, p, factor, a, numeric_scales, sym) -> tuple[list, list]:
        """The gradients of the inputs (`backward`) and their centered parts along the inputs' copy axes, given the
        copies' state ``sym`` (`copies.OpSymmetry`; a centered part None: copy-constant). An op whose backward
        annihilates the copy-constant part of an input's gradient returns that centered part as the gradient. Other
        adjoints without a first-order scale rule keep the whole gradient (`copies.COPY_DEVIATION`)."""
        from .. import rules
        from ..defn.structure import centered
        grads = rules.backward(op, xs, g, p, factor, a)
        if projection := alternating.read(self, op):
            return alternating.copy_backward(projection, op, xs, grads, g, p, factor, a, numeric_scales, sym)
        return grads, centered(op, term_for(self, op), xs, grads, g, p, factor, a, sym)

    def centred_mean(self, op: Op) -> str | None:
        """The claim by which, at init, the output of inputs mean zero given the earlier blocks has a mean that is a
        Theta(1) share of its energy at every input scale, the same in every coordinate (`roles._op_mean`, read
        coherently over depth); None: not derived.
        Top: None claims no mean, so the write stays unproved and stated."""
        defn = term_for(self, op)
        return None if defn is None else bounds.centred_mean(defn.out)

    def conditional_mean(self, op: Op, given: tuple[Tensor, ...]) -> Fraction | None:
        """The constant E[y_i | given] at init, or None when not derived."""
        defn = term_for(self, op)
        return None if defn is None else bounds.conditional_mean(op, defn.out, given)

    def capture_law(self, op: Op, laws: list, scales: dict) -> Law:
        """The output's population `capture.Law` from the inputs' (``scales``: trained scales by tensor name), for the
        input capture of the updates that read it (`capture.input_laws`). Default: not determined."""
        return Law.UNKNOWN

    def backward_zero(self, op: Op, z: list[bool], pz: bool | None) -> tuple[list[bool], bool | None]:
        """For a nonzero output gradient: (is each input's gradient identically zero, is the parameter's; None
        without a parameter), from the inputs' zero flags ``z``; a rule reading an input's known value is `flat_at`."""
        defn = term_for(self, op)
        if defn is None:
            raise NotImplementedError(f"onset: no backward-zero rule for op kind {self.kind!r}")
        if not self.divisor_nonzero(op, z):
            return [False] * len(z), False if op.param else None
        dead = jet(op, defn, z, pz).dead
        return list(dead[:len(z)]), dead[-1] if op.param else None

    def changes(self, op: Op, d: list[bool], z0: list[bool], z1: list[bool], dp: bool, pz0: bool | None) -> bool:
        """Does the output change over a step? ``d``: input changes; ``z0`` / ``z1``: input zero flags before /
        after; ``dp``: the parameter changes; ``pz0``: it is zero before. From the op's exact finite difference at a
        fixed batch and draw (a buffer updated between steps, `term.Buf.moving`, may change)."""
        defn = term_for(self, op)
        if defn is None:
            raise NotImplementedError(f"onset: no change rule for op kind {self.kind!r}")
        if not core.available():
            return True     # no verified step: it may change
        step = jet(op, defn, z0, pz0, d, z1, dp)
        if step.still:
            return False
        if not (self.divisor_nonzero(op, z0) and self.divisor_nonzero(op, z1)):
            return True
        return step.changes

    def divisor_nonzero(self, op: Op, z: list[bool]) -> bool:
        """Whether each divisor is nonzero in exact graph arithmetic under `ZERO_PRODUCTS`. Every zero and change
        rule of a dividing op reads it (`tests/test_soundness.py` finds the dividing ops).
        Top: not proven, so no zero or change rule reading it claims anything."""
        defn = term_for(self, op)
        return False if defn is None else divisor(op, defn, z)

    def eps_dominated(self, op: Op, z: list[bool]) -> bool:
        """Whether a zero input may leave a normaliser set by its epsilon (`onset.Onset.eps_dominated`)."""
        defn = term_for(self, op)
        if defn is None:
            return any(z) and self.eps_moment(op, [ONE] * len(op.inputs), [None] * len(op.inputs)) is not None
        if not core.available():
            return any(z)       # a zero input may leave an epsilon-set normaliser, unless the core proves none
        from ..defn import normalise, term
        if r := normalise.interpolation(defn.out):
            # A learned step may vanish. At that endpoint test the actual numerator, not the branch.
            return self.floored(op) is not False and jet(op, term.Defn(r.source), z, True).zero
        return scalar(op, defn, None, None, z, "exact").dominated

    # ----- sign-flip parity at every width (`measurable`) ---------------------------------------------------------
    def odd_slots(self, op: Op) -> tuple:
        """The slots (input indices, `PARAM`) in each of which alone the output is odd at every width, the rest fixed:
        f(.., -s, ..) = -f(.., s, ..)."""
        return slot_algebra.facts(self, op).odd

    def flip_parity(self, op: Op, xs: list, w) -> Mapping:
        """The output's parity under each certified flip (`measurable`) from its slots' (None: an exactly zero slot;
        ``w``: the parameter's, None without one or at zero): their common parity through a joint linear map, else compose
        their individual parities."""
        from ..measurable import odd_in, summed
        result = slot_algebra.facts(self, op)
        return summed(xs, w) if result.joint else odd_in(xs, w, result.odd, result.even)

    # ----- parities and coherence (`provenance`) -----------------------------------------------------------------
    def init_parity(self, op: Op, xs: list[Parity], sweep) -> Mapping:
        """Parity of the output at init from the inputs' (`provenance.init_provenance`); ``sweep`` holds the
        analysis state (its result, the vectors fed to each weight, the op's transpose history)."""
        _unary(self, op, required=True)
        x, = xs
        return x if self.odd_slots(op) else provenance.par_generic(x)

    def accumulations(self, op: Op, d: Derivation) -> tuple[Accumulation, ...]:
        """The sums the op computes (forward, backward, weight gradient), their gains read off the derivation ``d``
        (`precision.accumulation`)."""
        if isinstance(self.sums, str):
            undeclared(self.kind, self.sums)
        if self.sums not in (Sums.NONE, Sums.DECLARED):
            raise TypeError(f"accumulation: op kind {self.kind!r} states no `Sums` (an engine bug)")
        sums = self.sum_rule(op, d) if self.sums is Sums.DECLARED else ()
        if op is not None and len(op.inputs) > 1 and (defn := term_for(self, op)) is not None:
            from ..defn import pointwise
            for i, axes in pointwise.summed(defn).items():
                if gradient_formed(op, d, i):
                    length = pointwise.copies(op, axes)
                    if length is None:
                        undeclared(self.kind, f"broadcast gradient of input {i} without a bound extent")
                    sums += (backward_sum(f"broadcast gradient of input {i}", length, d),)
        return sums

    def gradient_positions(self, op: Op, graph: Graph) -> Mono | None:
        """The P_eff of the op's weight gradient (`weight_gradient` reads it through `use_positions`); None: not
        derived. Default: `effective_positions`."""
        if op.param is not None:
            from ..defn.structure import use
            p = use(op)
            if p.mixture is not None:
                return op.attrs["positions"]
            if p.matrix:
                from ..defn.matrix import POSITIONS
                return semantics.quantity(POSITIONS, op)
        return effective_positions(op, graph)

    def sum_rule(self, op: Op, d: Derivation) -> tuple[Accumulation, ...]:
        """The declared sums (`Sums.DECLARED`)."""
        from ..defn import accumulate
        defn = term_for(self, op)
        if defn is None:
            raise TypeError(f"accumulation: {self.kind} declares sums but has no sum rule (an engine bug)")
        forward, backward = accumulate.sites(self, op, d, defn, gradient_formed)
        stated = d.stated_at(op, measurable.analyse(d.graph))
        sums = []
        for t, site in forward:
            law = accumulate.coherence(t)
            if law is not None:
                sums.append(Accumulation(site.what, site.length, rules.aligned_gain(site.length, law), (),
                                         forward=True))
            elif (gain := accumulate.product_gain(defn.out, t, d.trained(op.output.name),
                                                  (read := _Reads(op, d)).leaf)) is not None:
                # read off the derived scales: the op's premises, and once a scale read changes, a trained reading
                sums.append(Accumulation(site.what, site.length, gain, read.premises(stated, op.output),
                                         forward=True))
            else:
                undeclared(self.kind, site.what)
        pulled = None
        for site in backward:
            if site.port is None:      # a parameter's gradient: over its hard per-step uses
                if (why := accumulate.unmodeled(site.target)) is not None:
                    undeclared(self.kind, f"parameter gradient read through {why}")
                spans = tuple(accumulate.slot_count(t) for t, _ in forward if isinstance(t, term.Red))
                sums.append(weight_gradient(op, d, use_positions(op, d.graph), spans=spans))
                continue
            if site.length is None:
                undeclared(self.kind, f"{site.what} over no count")
            gain = None
            if site.sum is not None:
                pulled = _pulled(op, d) if pulled is None else pulled
                if pulled[site.port] is None:
                    undeclared(self.kind, f"{site.what}: this use's gradient of input {site.port} is not derived")
                # this use's gradient over one product of the cotangent and the other leaves
                gain = accumulate.product_gain(site.root, site.sum, pulled[site.port], (read := _Reads(op, d)).leaf)
            if gain is None and isinstance(site.target, term.Move):
                undeclared(self.kind, f"{site.what}: copies whose gradients may be identical, of an unread gain")
            sums.append(backward_sum(site.what, site.length, d) if gain is None else
                        Accumulation(site.what, site.length, gain, read.premises(stated), forward=False))
        return tuple(sums)

    def change_coherence(self, op: Op, trained: dict[str, bool], assumptions, zero: frozenset):
        """How a contraction over a growing dim acts on changes in training (`provenance.change_coherence`), or None
        for an op that sums over no growing dim.
        Top: the op is left off a report; nothing is derived from it."""
        from ..defn import contract_premises
        return contract_premises.change_coherence(_out(self, op), op, trained, assumptions, zero)

    # ----- execution (`torch_model.GraphModel`) ------------------------------------------------------------------
    def eps_statistic(self, op: Op, xs: list, w, ctx) -> tuple | None:
        """`eps_moment` executed (`validate.norm_eps_dominance`): (per entry of each statistic, the quantity the op adds
        its fixed epsilon to, in float64 from its executed inputs ``xs`` as recorded and used parameter ``w``; that
        epsilon as traced (`default_eps`); the rounding floor at or below which a statistic is a zero one, per entry or
        0.0), None where `eps_moment` is. On a user's module ``w`` and ``ctx`` are None; a statistic that needs ``w``
        then raises `errors.UnsupportedMeasurementError`.
        Top: `validate` raises where `eps_moment` declares an epsilon and this answers None."""
        from ..defn.normalise import measure, row_statistic
        if (d := term_for(self, op)) and (r := row_statistic(d.out)):
            return measure(r, op, xs, w, ctx)

    def tangential_fraction(self, op: Op, use) -> tuple | None:
        """At one `validate.Use` of an op stating `assumptions.BOUNDED_RADIAL_SHARE`: (per input entry, its statistic's
        |u orthogonal to the input| / |u|, u the gain times the output gradient, in float64: 1 for a zero input, NaN
        for a zero u; the entries per statistic); None for an op stating none.
        Top: `validate` raises where a stating op answers None."""
        from ..defn import laws, normalise
        if d := term_for(self, op):
            return normalise.tangential(laws.radial(d.out), use)

    def run(self, op: Op, xs: list, w, ctx):
        """The output from the input values and the parameter as used (multiplier x stored; None without one): its
        term's kernel (`Defn.executes_as`), bound and run from the context's executors."""
        with executors.bound(getattr(ctx, "executors", None)):
            defn = term_for(self, op)
            if defn is None:
                raise NotImplementedError(self.kind)
            return defn.executes_as(xs, w, ctx)

    def predict(self, op: Op, xs: list[Moments], ctx) -> Moments:
        """The output's `Moments` at init. Set ``ctx.declared_moments=True`` only for exact standalone port RMSs,
        never estimates or gauge constants. An op may leave extra information for consumers in ``ctx.notes``
        (keyed by its output tensor; one prediction pass), e.g. softmax
        records its scores' RMS and mask for the attend that averages with its probabilities."""
        from ..defn import laws
        defn = term_for(self, op)
        if defn is None:
            raise NotImplementedError(self.kind)
        return laws.predict(defn.out, op, xs, ctx)

    def constant_param(self, op: Op) -> bool:
        """Whether the stored entries start equal, including an explicit traced constant."""
        return parameter_law(op) in ("zero", "const")

    def init(self, op: Op, shape: list[int], scale: float, ctx):
        """Draw at the declared use, unless zero or constant. A traced law replaces the base-depth convention."""
        import torch
        law = parameter_law(op, synthetic=True)
        if law == "zero":
            return torch.zeros(shape)
        first = op.param.init_use or op
        start = default_start(first)
        if start is term.Start.INVERSE_DEPTH and op.param.init_law is None:
            scale *= 1 / ctx.base_residuals(first)
        if law == "const":
            return torch.ones(shape) * (scale * start_value(first, ctx))
        std = base_std(first, ctx) if start is term.Start.DRAW else start_value(first, ctx)
        return draw(first, shape, std * scale, ctx)

    def base_gain(self, op: Op, ctx) -> float:
        """The base constant that makes the output O(1) for O(1) weights (e.g. a CLT 1/sqrt(base fan-in)): the base
        std of a random init, and unit scaling's forward multiplier."""
        from ..defn.bases import normalised
        from ..defn.structure import use
        if op.param is None:
            return 1.0
        p = use(op)
        return 1.0 if p.lookup else normalised(1.0, p.labels("in"), ctx)

    def base_factor(self, op: Op, value: float, ctx) -> float:
        """A derived factor's value from its value relative to the base shape."""
        from ..defn.bases import normalised
        defn = term_for(self, op)
        return value if defn is None else normalised(value, defn.normalise, ctx)

    def limit(self, op: Op, model, xs: list, layer: int, name: str):
        """The output's tape node from the inputs' (which series operation the op is)."""
        raise LimitRefusal(f"limit of op kind {self.kind!r}")

    # its `limit` implements extended-real scores via `tp.tape.Node.mask`
    limit_masked: bool = False      # Top: `tp.program` refuses a key-masked input

    def limit_fluctuation(self, op: Op, model, layer: int, exponent, coef) -> tuple | None:
        """(exponent, coefficient) of an init fluctuation carried from input 0 to a zero-limit output (an op linear in
        that input with a deterministic coefficient carries it); None: no rule, and the limit refuses that output (a
        zero limit read off a fluctuating input is not an exact zero).
        Top: the limit refuses an undeclared fluctuation."""
        return None

    # ----- first-step coefficients (`step_constants`) ------------------------------------------------------------
    def first_step(self, op: Op, xs: list, y: Moments, sc):
        """The op's `step_constants.StepRule` for the first optimizer step: its output's mean absolute value where it is not
        a Gaussian's, how a gradient's mean square passes back to each input, and the law of its parameter's summed
        gradient. ``xs``: the inputs' `step_constants.Stat`, ``y``: its output's `Moments` (from `predict`), ``sc``: the
        `step_constants.StepContext` (its ``ctx`` is the model's execution context at the shape). Each primitive states the
        exact identities it applies (claims `linear_backward_random`, `rms_norm_backward`, ...). A primitive without one
        states why in ``first_step_excluded`` (a refusal). Top: derived from its term where that is deterministic
        linear (`defn.linear_step`), else a refusal."""
        if self.first_step_excluded is not None:
            raise UnsupportedFirstStepError(self.kind, op, self.first_step_excluded)
        from ..defn.linear_step import step_rule
        if (rule := step_rule(self.defn(op), op, xs, sc)) is None:
            raise UnsupportedFirstStepError(self.kind, op, "no derived rule applies: up to constant factors its term is "
                                            "not a sum of linear forms of inputs with a constant or one drawn "
                                            "parameter, a product of two forms of distinct inputs, a mask draw times a "
                                            "form, or a registered scalar function of one form (`defn.linear_step`)")
        return rule

    def first_step_reads_along(self, op: Op, xs: list, rule) -> frozenset:
        """The (input, dim name) pairs along which its `first_step` on inputs ``xs`` reads the input's entries'
        correlation (`step_constants.Stat.along`): a provenance record of correlated entries there does not refuse.
        Top: a correlated-entries record refuses."""
        from ..defn import contract_premises
        return contract_premises.first_step_reads_along(_out(self, op), xs, rule)

    # ----- Lipschitz certificates (`lipschitz.certify`) -----------------------------------------------------------
    def lipschitz(self, op: Op, xs: list, weight, ctx):
        """The op's `lipschitz.OpBound` on the balls of its inputs' magnitude bounds, from the inputs'
        `lipschitz.Measured` ``xs`` and its parameter's norm symbol ``weight`` (a `lipschitz.Bound`, None without one;
        the norm `weight_norm` measures). ``ctx``: the execution context at the shape (with ``seq_len``). A variant
        without a finite bound returns `lipschitz.no_rule` with its reason. Derived from its term (`defn.lipschitz`)."""
        from ..defn.lipschitz import bound
        return bound(self, op, xs, weight, ctx)

    def weight_norm(self, op: Op, w, ctx) -> float:
        """The norm, in which `lipschitz` bounds the op, of its parameter ``w`` as used (torch, float64): the use's
        `param_geometry.ParamNorm`, the norm `calculus.Dual` steps in."""
        from ..defn.run import interpret
        from ..defn.structure import use
        from ..param_geometry import norm_value, use_norm
        if crop := use(op).crop:
            self.validate_shape(op, ctx)
            w = interpret(term.Defn(crop), op, [], w, ctx)
        return norm_value(use_norm(op), len(op.param.group_dims), w)

    def spread_heads(self, op: Op) -> dict:
        """Operand index -> the dims indexing the heads it is read per (its `lipschitz.spread` premise); {}: none.
        Top: only the op's own Lipschitz rule reads it."""
        return dict(contractions.pairs(term_for(self, op)).heads)

    def lipschitz_layouts(self, op: Op) -> bool:
        """Whether `lipschitz` holds whatever executed axes its tensors' features sit on (an entrywise op), or checks
        them itself (`lipschitz.feature_axes`); otherwise `lipschitz.certify` gives a non-trailing layout no bound.
        The term's rule checks its labels against those axes itself."""
        return type(self).lipschitz is Primitive.lipschitz

    # ----- the NETSOR view (`netsor`, `min_width`) ----------------------------------------------------------------
    def netsor(self, op: Op, ctx):
        """The term's width-theorem instruction, or an explicit refusal."""
        from ..defn.queries import instruction
        return instruction(term_for(self, op), op, ctx)

    # ----- the torch frontend (`frontend.trace`) -----------------------------------------------------------------
    # the torch function a model calls for it, bound to its builder (`defn.surface`)
    surface: Surface | None = None      # Top: it traces no torch function

    def traced(self) -> tuple:
        """The torch-level functions that trace to this primitive: plain functions a model calls (defined with the
        primitive, torch imported inside them), which the frontend's tracer keeps as single graph nodes (fx
        autowrap) and hands to `trace`. Empty for the primitives the frontend reaches through torch's own ops."""
        return () if self.surface is None else (self.surface.resolve(),)

    def trace(self, builder, node, args: list):
        """The frontend's `Value` for a traced call of one of ``traced()`` (``builder``: the frontend's graph
        builder, ``node``: the fx node in the base build, ``args``: its positional arguments' values; keyword
        arguments are read from ``node.kwargs``): its `surface` bound to its builder (`defn.surface.trace`)."""
        if self.surface is None:
            raise NotImplementedError(f"{self.kind} traces no torch function")
        return traced_call(self, builder, node)

    # ----- validation (`tests/test_conformance.py`) --------------------------------------------------------------
    def conformance_case(self):
        """A small graph using this primitive and how to measure it (`validate.ConformanceCase`), or None. The
        conformance test runs every primitive's case (a new primitive is measured automatically) and the
        positivity bookkeeping instruments its graph."""
        return None


def _interpreted_readers():
    """Seal the computations, not the term declaration or independent validation infrastructure."""
    from inspect import getmembers_static, isfunction
    declarations = (Primitive.defn, Primitive.conformance_case, Primitive.validate_shape)
    return tuple((name, method) for name, method in getmembers_static(Primitive, isfunction)
                 if method not in declarations)


_INTERPRETED_READERS = _interpreted_readers()


def use_positions(op: Op, graph: Graph) -> Mono:
    """`Primitive.gradient_positions`, else the output's P_eff not derived (`counts.positions_at`'s premise,
    `assumptions.USE_EFFECTIVE_POSITIONS`, which `solve` states there)."""
    from . import of
    from ..counts import positions_at
    found = of(op).gradient_positions(op, graph)
    return positions_at(graph, op.output)[0] if found is None else found


def positions_stated(op: Op, graph: Graph) -> bool:
    """Whether ``op``'s P_eff rests on `assumptions.USE_EFFECTIVE_POSITIONS`: not derived, or derived from a use's
    positions a builder could not derive (`declared_positions`)."""
    from . import of
    return of(op).gradient_positions(op, graph) is None or bool(op.attrs.get("positions_stated"))


def effective_positions(op: Op, graph: Graph) -> Mono | None:
    """The P_eff of ``op``'s output where `counts.positions_at` derives it; None otherwise."""
    from ..counts import positions_at
    found, derived = positions_at(graph, op.output)
    return found if derived else None


def declared_positions(graph: Graph, x: Tensor, positions: Mono | None, prefix=()) -> dict:
    """A parameter use's P_eff attributes for input ``x``: ``positions`` declared, else omitted: ``x``'s
    (`counts.positions_at` on the graph built so far), flagged ``positions_stated`` where not derived and re-derived
    after a projection (`rederive_positions`); times the ``prefix`` dims it is applied along."""
    extra = ONE
    for dim in prefix:
        extra += dim.size
    if positions is not None:
        return {"positions": positions + extra}
    return _omitted_positions(graph, x, extra)


def _omitted_positions(graph: Graph, x: Tensor, extra: Mono) -> dict:
    from ..counts import positions_at
    found, derived = positions_at(graph, x, building=True)
    return {"positions": found + extra, "positions_prefix": extra} | ({} if derived else {"positions_stated": True})


REFRESHED = ("coherent_members", "common_part", "span_rank", "incomparable")     # `refresh_use_attrs`' flags


def refresh_use_attrs(graph: Graph) -> None:
    """``coherent_members`` and each use's `Primitive.refreshed_positions` (its builder's P_eff kept in
    ``builder_positions``) from the copy sums read coherent. No `provenance.refreshing` scope: the memos before it
    (copy sums, absorption, `_bases`) read none of these attrs
    (`test_the_copy_sums_do_not_read_what_their_refresh_writes`)."""
    from . import of            # cycle: the registry imports this module
    sums = [c for c in provenance.copy_sums(graph) if c.identical or c.bound]
    coherent = {c.site: c.over for c in sums if not c.members}
    members = {c.site for c in sums if c.members}
    for op in graph.ops:
        for key in REFRESHED:
            op.attrs.pop(key, None)
        if "builder_positions" in op.attrs:
            op.attrs["positions"] = op.attrs.pop("builder_positions")
        if op.output.name in members:
            op.attrs["coherent_members"] = True
        if attrs := of(op).refreshed_positions(op, coherent.get(op.output.name, ())):
            op.attrs.update(attrs, builder_positions=op.attrs["positions"])


def rederive_positions(graph: Graph) -> None:
    """Every omitted P_eff (`declared_positions`) re-derived on ``graph``'s own scales (after `Graph.along`: counts
    incomparable before may compare after); declared ones are kept. Where `refresh_use_attrs` divided or capped one
    (declared or omitted), its builder's is the one re-derived, the refresh reapplied by the next derive or evaluate."""
    for op in graph.ops:
        if "positions_prefix" in op.attrs:
            op.attrs.pop("positions_stated", None)
            derived = _omitted_positions(graph, op.inputs[0], op.attrs["positions_prefix"])
            if "builder_positions" in op.attrs:     # `refresh_use_attrs`' reading of it is kept, mapped
                derived["builder_positions"] = derived.pop("positions")
            op.attrs.update(derived)


def coupled_examples(op: Op) -> tuple[Stated, ...]:
    """`BATCH_COUPLED_STATISTICS` where an attribute of ``op`` reduces over the batch (`Reduction.couples_examples`):
    the only way an op reads other examples (the graph has no batch dim to contract)."""
    from ..graph import Reduction           # graph imports the primitives
    coupled = any(isinstance(v, Reduction) and v.couples_examples for v in op.attrs.values())
    return (BATCH_COUPLED_STATISTICS,) if coupled else ()


def couples_slots(op: Op) -> bool:
    """Whether an attribute of ``op`` reduces over batch or position entries (BatchNorm's, GroupNorm's statistic), so
    slots read each other."""
    from ..graph import Count, Reduction    # graph imports the primitives
    return any(isinstance(v, Reduction) and any(isinstance(extent, Count) for extent in v.extents)
               for v in op.attrs.values())


def gets_gradient(op: Op, param_zero: bool | None) -> bool:
    """Whether ``op``'s parameter gets a gradient (``param_zero``: `Primitive.backward_zero`'s flag; a detached use
    passes none)."""
    return op.param is not None and param_zero is False and not op.attrs.get("parameter_detached")


def trains(op: Op, inputs) -> bool:
    """Whether training changes ``op``'s parameter or its ``inputs``: a stepped parameter is forward-upstream of them
    along any path, stop_gradient and detached uses included (they cut the gradient, not the value). Stepped is
    trainable on a derivation's graph: `solve.unstepped_graph` froze the trainable ones whose gradient is identically
    zero (`onset.untrained`)."""
    if op.param is not None and op.param.trainable:
        return True
    todo, seen = [op.inputs[i] for i in inputs], set()
    while todo:
        producer = todo.pop().producer
        if producer is None or id(producer) in seen:
            continue
        if producer.param is not None and producer.param.trainable:
            return True
        seen.add(id(producer))
        todo.extend(producer.inputs)
    return False


def count_rate_stated(op: Op) -> tuple[Stated, ...]:
    """`KEY_COUNT_SCORE_RATE` where ``op`` normalises exp-logits (`Primitive.normalisation`) over a count growing along a
    scaling axis and its logits change in training (`trains`)."""
    from . import of
    normalises = of(op).normalisation(op)
    if normalises is None:
        from ..defn.rows import candidate
        d = term_for(of(op), op)
        return (KEY_COUNT_SCORE_RATE,) if d and candidate(d.out) else ()
    count, logits = normalises
    read = range(len(op.inputs)) if logits is None else logits
    return (KEY_COUNT_SCORE_RATE,) if count.powers and trains(op, read) else ()


def undeclared(kind: str, sums: str):
    """A primitive's accumulations that are not declared yet: refuse rather than report none."""
    raise UndeclaredSums(f"{kind}: accumulation of {sums} is not declared")


def coherent_sum(op: Op, assumptions) -> bool:
    """Whether the sole forward sum is wholly coherent (otherwise retain its CLT premise)."""
    from collections import Counter
    if assumptions is None or not rules.init_coherent(op, assumptions):
        return False
    # Size equality alone misses fixed factors. Require one witness for every occurrence.
    required = tuple(d.name for d in rules.summed_dims(op))
    return bool(required) and Counter(required) == Counter(rules.coherent_dims(op, assumptions))


def forward_accumulation(op: Op, what: str, gain: Scale, assumes: tuple[Stated, ...] = ()) -> Accumulation:
    """The forward sum ``what`` the op declares (`Primitive.forward_sums`), at its declared length."""
    from . import of
    declared = [s for s in of(op).forward_sums(op) if s.what == what]
    if len(declared) != 1:
        raise UndeclaredSums(f"{op.kind} {op.output.name}: {len(declared)} forward sums named {what!r} declared")
    return Accumulation(what, declared[0].length, gain, assumes, forward=True)


def weight_gradient(op: Op, d: Derivation, effective: Mono, share: Mono = ONE,
                    spans: tuple[Mono, ...] = ()) -> Accumulation:
    """A weight gradient's sum over its hard per-step count, the batch times `sequence_uses`, times ``share`` (<= 1:
    the fraction of those terms one entry's gradient reads nonzero; the others add exact zeros) and a routed use's own
    k / N (``support_over``). P_eff (``effective`` <= uses) sets only its coherence: independent over batch x P_eff in
    training (over all the terms when there are fewer), over every term at init (claims.EQUICORRELATED_SUM). ``spans``,
    per statistic: the hard uses the parameter multiplies at once (a gain's statistic slots), which the hard count, not
    the nonzero share, must cover."""
    uses = op.attrs.get("uses", ONE)
    if not effective.le(uses):
        raise ValueError(f"{op.output.name}: P_eff {effective} exceeds the hard use count {uses}; declare the graph's "
                         "uses (the per-step positions) as well as its positions")
    over = op.attrs.get("support_over")
    if over is not None:
        share = share + op.attrs["support"] - over.size
    if not share.le(ONE):
        raise ValueError(f"{op.output.name}: a share {share} of the uses that grows")
    batch = d.graph.batch
    for span in spans:
        if not span.le(batch + sequence_uses(op)):
            raise ValueError(f"{op.output.name}: the weight gradient sums {batch + sequence_uses(op)} hard terms, "
                             f"fewer than the {span} batch / position slots its statistic spans; declare the uses")
    count, pooled = batch + sequence_uses(op) + share, batch + effective
    # the fewer of the two on each ray: piecewise where they are incomparable (e.g. a lookup's growing copies and vocab)
    independent = count if d.assumptions.gradient_scale == GradientScale.INIT else mono_min([count, pooled])
    trained = independent != count
    from .route import support_stated        # cycle: route imports base
    return Accumulation("weight gradient", count, mono_max(rules.effective_sum_gains(count, independent)),
                        ((TRAINED_GAIN_READING,) if trained else ()) + support_stated(op), forward=False)


class _Reads:
    """The leaves a gain read off ``op``'s derived scales reads: inputs and the parameter at their trained scales, the
    factor, the cotangent (`term.Slot`) at the gradient's."""

    def __init__(self, op: Op, d: Derivation):
        self.op, self.d, self.changes = op, d, []

    def leaf(self, t) -> Mono | None:
        op, d = self.op, self.d
        if isinstance(t, term.Slot):
            self.changes.append(backward_coherence(d)[1] or None)
            return d.grad[op.output.name]
        if isinstance(t, term.Input):
            self.changes.append(d.delta.get(op.inputs[t.index].name))
            return d.trained(op.inputs[t.index].name)
        if isinstance(t, term.Param):
            self.changes.append(d.params[op.param.name].mu)
            return d.scales[op.param.name].trained
        return derived_factor(op, d) if isinstance(t, term.Fac) else None

    def premises(self, stated: tuple[Stated, ...], out: Tensor | None = None) -> tuple[Stated, ...]:
        """The premises ``stated`` at the op and, once a scale read (``out``'s too) changes in training or gradients
        are read at their training scale, `TRAINED_GAIN_READING`."""
        changes = self.changes + ([] if out is None else [self.d.delta.get(out.name)])
        trained = any(c is not None for c in changes)
        return tuple(dict.fromkeys(stated + (TRAINED_GAIN_READING,) * trained))


def _pulled(op: Op, d: Derivation) -> list:
    """This use's gradient of each input at the trained scales (`Primitive.backward`)."""
    from . import of
    p = d.scales[op.param.name] if op.param is not None else None
    factor = derived_factor(op, d) if op.has_factor else None
    return of(op).backward(op, [d.trained(t.name) for t in op.inputs], d.grad[op.output.name], p, factor,
                           d.assumptions)


def backward_coherence(d: Derivation) -> tuple[Coherence, tuple[Stated, ...]]:
    """How a backward sum's terms add: coherently at the training gradient scale (training correlates them, an upper
    bound stated as `TRAINED_GAIN_READING`), independently at init (`GradientScale`)."""
    if d.assumptions.gradient_scale == GradientScale.TRAINING:
        return Coherence.ALIGNED, (TRAINED_GAIN_READING,)
    return Coherence.INDEPENDENT, ()


def backward_sum(what: str, length: Mono, d: Derivation) -> Accumulation:
    """A backward sum over ``length`` terms at `backward_coherence`."""
    how, stated = backward_coherence(d)
    return Accumulation(what, length, rules.aligned_gain(length, how), stated, forward=False)


def product_sum(what: str, term: Scale, op: Op, d: Derivation, assumes: tuple[Stated, ...] = ()) -> Accumulation:
    """The declared forward sum ``what`` of products of trained scale ``term`` (factor included): its gain is the
    output's trained scale over a term's (as `Linear.sum_rule`), resting on the op's own readings ``assumes`` and, once
    the output changes in training, on `TRAINED_GAIN_READING`."""
    trained = (TRAINED_GAIN_READING,) if d.delta.get(op.output.name) is not None else ()
    return forward_accumulation(op, what, d.trained(op.output.name) - term, assumes + trained)


# how an `eps_moment`'s base value bounds the quantity's: it is the value, the quantity is at most it, at least it;
# `UNIT`: not derived, read at 1 (a crossover's magnitude, `crossover.Crossover.unit_constant`: it proves no side)
EXACT, AT_MOST, AT_LEAST, UNIT = "exact", "at most", "at least", "unit"
PREMISED = "premised"       # a lower bound under its premises only (`Base.lower`): no unconditional side


# ----- optional rules: a primitive with the rule inherits its class; on any other op the fact is not derived -----------
class Premise(NamedTuple):
    """What a premised lower base value rests on (`Base.premises`): the `validate` ``check`` confirming it on op
    ``source``'s executions, within ``bound`` where it reads one."""
    check: str
    source: str
    bound: float | None = None


class Base(NamedTuple):
    """A tensor's RMS at the base build per unit of the open base constants (`declared_base`), and how it bounds the
    executed one: `EXACT`, `AT_MOST`, `AT_LEAST`, or `PREMISED` (none without its premises). ``lower``: a lower one
    under ``premises`` (`Premise`: e.g. a floored norm's rows above eps, `assumptions.floor_rows_above_eps`), which
    only places crossover locations (`premised_base`, `solve._eps_crossovers`). ``centred``: the dims over which its
    entries are zero-mean and pairwise uncorrelated at init (a fresh draw's output dims), so a centred statistic over
    them keeps all but one entry's share of the moment. ``mean_over``: dims over which the entries' mean has an RMS
    bounded like the value too (exact copies along them, and stream updates that keep that mean's moment,
    `defn.retention`)."""
    value: float
    side: str
    lower: float | None = None
    centred: frozenset = frozenset()
    mean_over: frozenset = frozenset()
    premises: frozenset = frozenset()       # what ``lower`` rests on

    def scaled(self, factor: float) -> "Base":
        return self._replace(value=factor * self.value, lower=None if self.lower is None else factor * self.lower)

    def premised(self) -> "Base | None":
        """Its reading under its premises. `AT_MOST` or `PREMISED`: its ``lower`` as `AT_LEAST`, resting on its
        premises (the mean over ``mean_over`` kept only for `PREMISED`: an upper bound's says nothing of it from
        below); None without one. Any other side: itself, resting on nothing."""
        if self.side not in (AT_MOST, PREMISED):
            return self._replace(lower=None, premises=frozenset())
        if self.lower is None:
            return None
        return Base(self.lower, AT_LEAST, centred=self.centred,
                    mean_over=self.mean_over if self.side == PREMISED else frozenset(), premises=self.premises)


def bounding(*sides: str) -> str:
    """How a quantity monotone in values bounded on ``sides`` is bounded: `EXACT` if every one is; one direction if
    every other is exact; else `UNIT` (no side)."""
    found = set(sides) - {EXACT}
    return EXACT if not found else found.pop() if len(found) == 1 and UNIT not in found else UNIT


def above_floor(found: tuple) -> bool:
    """Whether an `eps_moment` proves its quantity above its epsilon at the base build."""
    return found[1] < 1 and found[2] in (EXACT, AT_LEAST)


def declared_base(t: Tensor, graph=None) -> Base | None:
    """``t``'s RMS at the base build per unit of the base constants the rules leave open (the data's scale, the init
    constants): a graph input's declared encoding's (`_input_base`), else its producer's `base_value` rule times
    its fused multiplier's base value (``base_factor``); None: not derived (or `PREMISED` only, `premised_base`).
    Without ``graph`` a stream gives none: it gives only a lower side (`defn.retention.start`), which `floor_bound` never
    reads."""
    return _bases(t, graph)[0]


def premised_base(t: Tensor, graph) -> Base | None:
    """``t``'s base value read under premises (`Base.premises`, `AT_LEAST` or `EXACT`): `declared_base`'s where it
    bounds ``t`` from below or holds a lower bound of its own (`Base.premised`), else its producer's rule on its
    inputs' premised readings, resting on those it needs; None: none derived (a side that is no lower bound:
    `declared_base`'s)."""
    return _bases(t, graph)[1]


def _bases(t: Tensor, graph) -> tuple[Base | None, Base | None]:
    """``t``'s `declared_base` and `premised_base`, upstream tensors first."""
    from . import of
    plain: dict[Tensor, Base | None] = {}
    under: dict[Tensor, Base | None] = {}
    # tensor -> its pair, once both are read: once per graph within a derive's scope (`provenance.memoized`)
    done = provenance.once_in_scope("bases", (id(graph), core.available()), graph, dict)
    pending = [t]
    while pending:
        out = pending[-1]
        op = out.producer
        if out in done:
            plain[out], under[out] = done[pending.pop()]
        elif op is None:
            plain[out] = _input_base(pending.pop())
            under[out] = plain[out]
        elif missing := [x for x in op.inputs if x not in plain]:
            pending += missing
        else:
            rule = of(op)

            def value(bases):
                found = rule.base_value(op, bases, graph)
                return None if found is None else found.scaled(abs(op.attrs.get("base_factor", 1.0)))
            found = value([plain[x] for x in op.inputs])
            plain[pending.pop()] = None if found is None or found.side == PREMISED else found
            reading = None if found is None else found.premised()
            if not _from_below(reading) and any(under[x] != plain[x] for x in op.inputs):
                read = [under[x] for x in op.inputs]
                premised = value(read)
                premised = None if premised is None else premised.premised()
                if _from_below(premised):
                    for i, x in enumerate(op.inputs):       # an input the reading holds without: its own, unpremised
                        if read[i] != plain[x] and _same(value(read[:i] + [plain[x]] + read[i + 1:]), premised):
                            read[i] = plain[x]
                    rests = frozenset().union(*(under[x].premises for x, b in zip(op.inputs, read)
                                                if b is not None and b is under[x]))
                    reading = premised._replace(premises=premised.premises | rests)
            under[out] = reading
            done[out] = plain[out], reading
    return plain[t], under[t]


def _from_below(base: Base | None) -> bool:
    return base is not None and base.side in (EXACT, AT_LEAST)


def _same(found: Base | None, premised: Base) -> bool:
    """Whether a rule's ``found`` reads as ``premised`` from below, whatever each rests on."""
    found = None if found is None else found.premised()
    return found is not None and found._replace(premises=frozenset()) == premised._replace(premises=frozenset())


def lower_premises(op: Op, graph) -> frozenset:
    """The premises (`Premise`) ``op``'s inputs' premised readings rest on (`premised_base`)."""
    return frozenset().union(*(b.premises for x in op.inputs if (b := premised_base(x, graph)) is not None))


def introduced_premises(t: Tensor, graph) -> frozenset:
    """The premises ``t``'s own `premised_base` value is an obligation of: those its producer's rule gives on its
    inputs' premised readings stripped of theirs, or all of them where the rule places no value without them (a
    value placed only on an input's premise, as a hyper-residual's carried stream is, `defn.retention.step`);
    not one an input's value carries forward through a rule that holds without it."""
    from . import of
    base, op = premised_base(t, graph), t.producer
    rule = None if op is None else of(op)
    if base is None or rule is None:
        return frozenset()
    read = [premised_base(x, graph) for x in op.inputs]
    own = rule.base_value(op, [None if b is None else b._replace(premises=frozenset()) for b in read], graph)
    return base.premises if own is None else base.premises & own.premises


def _input_base(t: Tensor) -> Base | None:
    """A graph input's RMS: a lookup encoding holds one entry 1 among its size (None: a size not declared); dense
    data's scale is the open base constant 1."""
    if not is_lookup_input(t):
        return Base(1.0, EXACT)
    sizes = [dim.base_size for dim in t.dims]
    return None if None in sizes else Base(math.prod(sizes) ** -0.5, EXACT)


def floor_bound(op: Op) -> bool:
    """Whether ``op``'s `Primitive.eps_moment` is proved at or below its epsilon at the base build: its rules then
    read the divisor at the epsilon (floor-bound branch), else at the quantity (eps-free). Read without the graph
    (a rule's op): only upper or exact sides decide it, which a stream never adds (`declared_base`)."""
    from . import of
    found = of(op).eps_moment(op, [ONE] * len(op.inputs), [declared_base(t) for t in op.inputs])
    return found is not None and found[1] >= 1 and found[2] in (EXACT, AT_MOST)


def floor_certificate(op: Op, d: Derivation, side: str) -> str | None:
    """Why ``side`` (`assumptions.FLOOR_SIDES`) of ``op``'s floored divisor is attained at init (None: stated): the
    output side from its rows' floor (`Primitive.floor_rows`, `measurable.Rows`); the gradient side reads a joint law
    no row floor gives."""
    from . import of
    rule = of(op)
    over = rule.floor_rows(op)
    level = measurable.rows(d).of(op.output, over) if side == "output" and over else None
    if level is None:
        return None
    found = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs],
                              [declared_base(t, d.graph) for t in op.inputs])
    onset = provenance.count_grows(found[0]) and not above_floor(found)
    return (f"{level} of its output rows keeps m at least a constant times E m at init (`measurable.Rows`)"
            + (", E m above eps past the recorded onset (`solve._eps_crossovers`)" if onset else ""))


def floor_premises(op: Op, d: Derivation, side: str) -> tuple[Stated | Decided, ...]:
    """What reading ``side`` of ``op``'s floored divisor as attained rests on (`assumptions.floor_attained`): its init
    part derived where a certificate gives it (`floor_certificate`), stated otherwise; training's stated."""
    init = floor_attained(side, op.output.name)
    why = floor_certificate(op, d, side)
    return (init if why is None else Decided(init.name, Decision.DERIVED, f"{op.output.name}: {why}"), init.remainder)


def reads_scale(op: Op, d: Derivation, readers: Mapping[Tensor, list[Op]]) -> bool:
    """Whether a consumer reads the scale of ``op``'s output: the loss or the returned outputs, or an op through a slot
    it is not exactly invariant to (`Primitive.invariance`'s `SCALE` on a slot its `Rescaling.stated` leaves bare)."""
    from . import of
    out = op.output
    if out in d.graph.loss_inputs or out in d.graph.return_inputs:
        return True
    for reader in readers[out]:
        kinds = of(reader).invariance(reader, frozenset(), [frozenset()] * len(reader.inputs))
        stated = of(reader).rescaling(reader).stated
        slots = enumerate(zip(reader.inputs, kinds))
        if any(t is out and (SCALE not in kind or stated.get(i)) for i, (t, kind) in slots):
            return True
    return False


def floor_ratio(eps: float, base: Base | None) -> float | None:
    """``eps`` over a moment of base value ``base`` squared (None: unknown, or a square past the float range; inf
    where that square is 0)."""
    if base is None:
        return None
    moment = base.value * base.value
    if math.isinf(moment):              # an overflowed moment places nothing
        return None
    return eps / moment if moment else math.inf


def branch_stated(op: Op, d: Derivation) -> Stated | None:
    """`assumptions.floor_branch` of ``op``: the branch its rules read, wherever they read one (None: no floor). Where
    the moment moves on no axis at the solution the branches still differ at the LP's other points."""
    from . import of
    bases = {t.name: declared_base(t, d.graph) for t in op.inputs}
    found = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs], list(bases.values()))
    if found is None:
        return None
    read = ", ".join(f"{name}: {'not derived' if base is None else f'{base.side} {base.value:g}'}"
                     for name, base in bases.items())
    eps = default_eps(op) if found[2] != UNIT else None
    default = "" if eps is None else f" against its default epsilon at the traced dtype ({eps:g})"
    return floor_branch(op.output.name, floor_bound(op), f"its inputs' declared base values ({read}){default}")


def default_eps(op: Op, dtype=None) -> float | None:
    """``op``'s epsilon where it is a dtype's machine epsilon (attr ``default_eps``): ``dtype``'s, the traced one's
    without; None: a fixed epsilon, the same in every run."""
    if not op.attrs.get("default_eps"):
        return None
    if dtype is None:
        return op.attrs["eps"]
    import torch
    return torch.finfo(dtype).eps


def other_eps(op: Op, d: Derivation, dtype) -> str | None:
    """Why a run in ``dtype`` (None: the traced one) is off the branch ``op`` states (`branch_stated`): it executes
    another default epsilon than the one the base moment was read against. None: the same, or none was read."""
    from . import of
    read = default_eps(op)
    if dtype is None or read is None or (run := default_eps(op, dtype)) == read:
        return None
    found = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs],
                              [declared_base(t, d.graph) for t in op.inputs])
    if found[2] == UNIT:
        return None
    return (f"its branch is read against its default epsilon at the traced dtype ({read:g}); this run executes "
            f"{dtype}'s ({run:g})")


def floor_read(op: Op, d: Derivation, readers: Mapping[Tensor, list[Op]],
               output: bool | None = None) -> tuple[Stated | Decided, ...]:
    """What reading ``op``'s floored divisor rests on, per side read (`floor_premises`), with its branch
    (`branch_stated`): the output's scale (``output``; default `reads_scale`); the factor 1 / D where the backward
    forms an input's gradient for a trainable parameter upstream, or the output read passes on an input's change."""
    from ..solve import upstream_params     # cycle: solve imports the primitives
    read = reads_scale(op, d, readers) if output is None else output
    formed = any(gradient_formed(op, d, i) for i in range(len(op.inputs)))
    passed = (formed and bool(upstream_params(list(op.inputs)) & d.params.keys())
              or read and any(d.delta.get(t.name) is not None for t in op.inputs))
    out = (floor_premises(op, d, "output") if read else ()) + (floor_premises(op, d, "gradient") if passed else ())
    branch = branch_stated(op, d) if out else None
    return out if branch is None else (branch, *out)


def gradient_formed(op: Op, d: Derivation, index: int) -> bool:
    """Whether the backward pass forms input ``index``'s gradient (a graph input's is not)."""
    x = op.inputs[index]
    return d.grad.get(op.output.name) is not None and x.producer is not None and d.grad.get(x.name) is not None


def stream_depth_sums(op: Op, d: Derivation, branch: str,
                      assumes: tuple[Stated, ...] = ()) -> tuple[Accumulation, ...]:
    """A stream update's sums over the depth (``op.attrs["depth"]`` blocks): one write of ``branch`` per block, its
    init, own and propagated parts adding as `rules.depth_coherence` reads them (resting on ``assumes``); backward,
    one branch gradient per block."""
    depth, tied = op.attrs["depth"], rules.stream_depth_tied(op, d.assumptions)
    mean = d.write_means.get(op.output.name)             # the writes' part identical in every block (`solve`)
    parts = [(d.forward[branch], Coherence.ALIGNED if tied else Coherence.INDEPENDENT),
             (mean, Coherence.ALIGNED),
             (d.own.get(branch), rules.depth_coherence(rules.Channel.SHARED, op, d.assumptions)),
             (d.delta.get(branch), rules.depth_coherence(rules.Channel.PROP, op, d.assumptions))]
    present = [(scale, how) for scale, how in parts if scale is not None]
    gain = (mono_max([scale + rules.aligned_gain(depth, how) for scale, how in present])
            - mono_max([scale for scale, _ in present]))
    sums = (forward_accumulation(op, "depth", gain, assumes + ((TRAINED_GAIN_READING,) if len(present) > 1 else ())),)
    if d.grad.get(op.output.name) is None:
        return sums
    # the transposed blocks' maps: init (untied blocks' Jacobians independent) or grown, as the forward reads them
    how, stated = backward_coherence(d)
    channel = rules.Channel.PROP if how == Coherence.INDEPENDENT else rules.Channel.PROP_GROWN
    how = rules.depth_coherence(channel, op, d.assumptions)
    return sums + (Accumulation("depth gradient", depth, rules.aligned_gain(depth, how), stated, forward=False),)


IDENTICAL_PART = ("the writes' part identical in every block coherently, or built from zero by the blocks' updates at "
                  "the stated depth coherence (aligned: claims.RESIDUAL_DEPTH_SUMS (2)), the mean-zero rest a CLT sum "
                  "(claims.SUM_OF_MEAN_PLUS_NOISE, `Derivation.write_means`)")


def identical_share(op: Op, d: Derivation) -> Mono | None:
    """At init, the depth sum of the stream update's writes' coherent part (`Derivation.write_means`):
    its forward rule's depth bound read as for one vector, at that part's scale, plus the stream (None: no such
    part)."""
    from .. import roles
    from . import of
    mean = d.write_means.get(op.output.name)
    if mean is None:
        return None
    one_vector = replace(d.assumptions, depth_tied=(*(d.assumptions.depth_tied or ()), op.output.name))
    forward = {**d.forward, **{op.inputs[i].name: mean for i in roles.summed_writes(op)}}
    required, _ = of(op).depth_rules(op, replace(d, assumptions=one_vector, forward=forward),
                                               [None] * len(op.inputs))
    return mono_max(required) + d.forward[op.inputs[0].name]


BUFFERS_DIFFER = ("the per-layer buffers read as differing across blocks (a sign-symmetric per-block draw): read as "
                  "coinciding, their part adds coherently, the bound the stability rows read (`per-layer buffers "
                  "coincide`)")


def buffers_differ(op: Op, d: Derivation) -> Derivation | None:
    """``d`` with the per-layer buffers feeding the stream update ``op``'s writes read as differing across blocks
    (`Derivation.buffered_means`), the attained reading of its init sum where the coherent one rests on their values
    coinciding; None where it does not."""
    from .. import rules
    name = op.output.name
    if name not in d.buffered_means:
        return None
    means = {k: v for k, v in d.write_means.items() if k != name}
    if d.buffered_means[name] is not None:
        means[name] = d.buffered_means[name]
    a = d.assumptions
    if rules.stream_depth_tied(op, a):
        a = replace(a, depth_tied=tuple(n for n in a.depth_tied if n != name))
    return replace(d, assumptions=a, write_means=means,
                   buffered_means={k: v for k, v in d.buffered_means.items() if k != name})


def derived_factor(op: Op, d: Derivation) -> Mono:
    """The op's multiplier exponent: its fixed one, else the derivation's."""
    return op.factor if op.factor is not None else d.evaluated_factors[op.output.name]


# ----- shared execution helpers -------------------------------------------------------------------------------------

@dataclass(frozen=True)
class OwnGains:
    """An own component's coefficient through an op: ``gains(xs, y, a)`` gives each input's gain (None: dropped) from
    the inputs' and output's init scales in the caller's algebra ``a`` (`solve.OwnExponents`: exponents, c_out =
    max_i (c_i + g_i); `own_rows.OwnNumbers`: coefficients, c_out = sum_i g_i c_i), from ``a.one``, ``a.number(v)``
    (a constant; None at 0), ``a.factor(op)``, ``a.param(op)`` (the parameter's init value), ``a.sign``, ``a.mul``,
    ``a.div``, ``a.blocks(op)`` (how many of a stream's blocks add the op's write into the value read: their writes of
    the same rows add aligned) and, in an ``inexact`` rule only, ``a.size(dims)`` (their count, exponents only) and a
    tuple of gains for one input (paths whose terms add, `gain_paths`). ``inexact``: why the gains are an exponent
    reading only (no numeric coefficient); None: exact at leading order in the width limit (a draw's or an added
    noise's while it stays o(sqrt n) of the own component)."""
    gains: Any
    inexact: str | None = None


def gain_paths(gain) -> tuple:
    """An `OwnGains` gain's paths: none where dropped, several where a tuple."""
    return () if gain is None else gain if isinstance(gain, tuple) else (gain,)


class Passes:
    """`OwnGains`' algebra reading only which inputs pass (a gain not None) and whether the gains read
    the op's parameter value (``read``)."""
    one = ONE
    read = False

    def number(self, v):
        return ONE if v else None

    def factor(self, op):
        return ONE

    def param(self, op):
        self.read = True
        return ONE

    def size(self, dims):
        return ONE

    def sign(self, gain):
        return ONE

    def blocks(self, op):
        return ONE

    def mul(self, *gains):
        return None if None in gains else ONE

    def div(self, gain, by):
        return None if gain is None or by is None else ONE


def own_first(inexact: str | None = None) -> OwnGains:
    """The first input's own component passes unchanged, the others' are dropped."""
    return OwnGains(lambda xs, y, a: (a.one,) + (None,) * (len(xs) - 1), inexact)


def own_sum(inexact: str | None = None) -> OwnGains:
    """Every input's own component adds unchanged."""
    return OwnGains(lambda xs, y, a: (a.one,) * len(xs), inexact)


MOVES_COORDINATES = "its output's coordinates are not its input's, which the own rows' are read at"


def init_gain(op: Op, ctx) -> float | None:
    """A constant-init parameter's stored entries at init before its parameter map: its own start at the rule's scale
    (`Primitive.init` on one entry; an unknown value: its RMS) times its multiplier; None at a zero init."""
    from . import of
    scale = ctx.init_scale(op)
    if scale is None:
        return None
    if unknown_value(op) is not None:
        return scale * start_value(op, ctx) * ctx.multiplier(op)
    return float(of(op).init(op, [1] * len(op.param.shape), scale, ctx).reshape(-1)[0]) * ctx.multiplier(op)


def init_value(op: Op, ctx) -> float:
    """The effective value of a constant-init parameter's entries at init (gains start at their scale; 0 at a zero
    init), through its parameter map."""
    value = init_gain(op, ctx)
    if "parameter_map" in op.attrs:
        value, _ = mapped_parameter(op.attrs["parameter_map"], value)
    return 0.0 if value is None else value


def draw(op: Op, shape, std: float, ctx):
    """Entries of RMS ``std`` drawn from ``ctx.init_law`` (`init_law`; each group member's out x in matrix is one
    orthogonal draw)."""
    import torch
    from ..init_law import InitLaw, matrices
    from ..setup_runtime import orthogonal_, uniform_
    if ctx.init_law == InitLaw.ORTHOGONAL:
        return orthogonal_(torch.empty(shape), std, *matrices(op.param, ctx.numel, _stored_transposed(op)))
    if ctx.init_law == InitLaw.UNIFORM:
        return uniform_(torch.empty(shape), std)
    return torch.randn(shape) * std


def zero_write(b: Tensor) -> bool:
    """A verified zero write at the effective start."""
    from ..defn.writes import witness
    return witness(b).kind == "z"


def _upstream_ops(t: Tensor) -> list[Op]:
    found, seen, pending = [], set(), [t]
    while pending:
        x = pending.pop()
        if id(x) in seen or x.producer is None:
            continue
        seen.add(id(x))
        found.append(x.producer)
        pending += x.producer.inputs
    return found


def _upstream_params(t: Tensor) -> frozenset[str]:
    """The parameters ``t`` is computed from: once per tensor within a `provenance.memoized` derive (producers and
    inputs are fixed at trace)."""
    params = lambda: frozenset(op.param.name for op in _upstream_ops(t) if op.param is not None)     # noqa: E731
    return provenance.once_in_scope("upstream_params", id(t), t, params, False)


def fresh_use(op: Op) -> bool:
    """Whether ``op``'s inputs are computed from no use of its parameter, so it reads the draw afresh: an untied one,
    or a tied one's use upstream of its others; a depth-tied one never (its later layers read it), nor one reading a
    stream (`Primitive.stream_role`): its value is the last layer's, which a use in the block may compute (the
    back-edge no producer records)."""
    p = op.param
    if not p.tied:
        return True
    return not p.depth_tied and not any(o.param is not None and o.param.name == p.name or o.stream_role is not None
                                        for x in op.inputs for o in _upstream_ops(x))


def centred_write(b: Tensor, *given: Tensor) -> frozenset | None:
    """Axes with uncorrelated entries of a conditionally centred write, or None without a flip."""
    from ..defn.writes import witness
    proof = witness(b, *given)
    return proof.axes if proof.kind != "_" else None


def conditional_mean(t: Tensor, *given: Tensor) -> Fraction | None:
    """The constant E[t_i | given] of every entry of ``t`` at init: 0 where ``t`` is zero or odd in a fresh draw none of
    ``given`` is computed from (`centred_write`: the flip fixes them and negates ``t``); else its producer's rule
    (`Primitive.conditional_mean`); None: not derived."""
    from . import of
    if centred_write(t, *given) is not None:
        return Fraction(0)
    rule = None if t.producer is None else of(t.producer)
    return rule.conditional_mean(t.producer, given) if rule is not None else None


@memo.dependent
def default_start(op: Op) -> term.Start:
    """The parameter leaf's default. Check the pre-binding declaration used by the per-kind obligations."""
    from . import of
    primitive = of(op)
    definition = term_for(primitive, op)
    starts = {w.start for w in term.walk(definition.out) if isinstance(w, term.Param)}
    if starts != {getattr(primitive, "initial", term.Start.DRAW)}:
        raise ValueError(f"{op.output.name}: inconsistent parameter initialisation {starts}")
    return next(iter(starts))


def parameter_law(op: Op, *, synthetic=False) -> str:
    """Stored law shared by every use. GraphModel synthesises placeholders instead of loading external state."""
    p = op.param
    if not synthetic and p.pretrained is not None:
        return "pretrained"
    if p.zero_init:
        return "zero"
    if p.init_law is not None and not (synthetic and p.init_law == "rescaled"):
        return p.init_law
    return "normal" if default_start(p.init_use or op) is term.Start.DRAW else "const"


def sign_symmetric_draw(op: Op) -> bool:
    """The stored parameter is redrawn from the engine's zero-mean law (each InitLaw is sign symmetric)."""
    return parameter_law(op) == "normal"


def unknown_value(op: Op) -> str | None:
    """What leaves a stored parameter's value unknown at init."""
    law = parameter_law(op)
    if law in ("zero", "const"):
        return None
    if law == "pretrained":
        return "pretrained value"
    return "random draw" if law == "normal" else f"{law} init"


def refuse_unknown_gain(op: Op) -> None:
    """Refuse first-step coefficients through a gain whose value is unknown at init (`unknown_value`: a random draw, a
    kept or pretrained value): they read it as one known value, but g z is a scale mixture (an independent Gaussian
    gain times a normalised Gaussian has kurtosis 9, not 3)."""
    if op.param is not None and (unknown := unknown_value(op)):
        raise FirstStepRefused(f"first-step coefficients of {op.output.name}: its gain {op.param.name} is a "
                               f"{unknown} at init, read as a known value")


def start_value(op: Op, ctx) -> float:
    """A constant-param op's entries per unit init scale: a traced constant (`Param.init_constant`, as `Traced.init_plan`
    keeps it: unit scaling keeps only whether it is zero), a traced draw's std (`base_std`'s override), else 1."""
    p = op.param
    if p.init_law == "const" and (p.init_constant == 0 or not ctx.unit):
        return p.init_constant
    return 1.0 if ctx.unit else ctx.base_std.get(p.name, 1.0)


def unit_start(op: Op) -> bool:
    """Whether a constant-param op's parameter starts at RMS 1 per unit of its base constant (`Primitive.init`), as it
    multiplies: not zero, pretrained, a kept module's ("rescaled") or read through a parameter map."""
    p = op.param
    return (not p.zero_init and p.pretrained is None and p.init_law != "rescaled"
            and "parameter_map" not in op.attrs)


def base_std(op: Op, ctx) -> float:
    """Base entry RMS of the op's parameter: a traced constant's |value| (`start_value`), an override, 1 for unit
    scaling, else the base gain of the use it is initialised at (`Context.init_op`; a shared weight's later uses read
    the same entries)."""
    from . import of
    if op.param.init_law == "const":
        return abs(start_value(op, ctx))
    first = ctx.init_op(op) if ctx.init_op is not None else op
    return ctx.base_std.get(op.param.name, 1.0 if ctx.unit else of(first).base_gain(first, ctx))


def stored_std(op: Op, ctx) -> float:
    """Entry std of an op's stored parameter at init, from the rules (0: a zero init)."""
    scale = ctx.init_scale(op)
    return 0.0 if scale is None else base_std(op, ctx) * scale


def weight_std(op: Op, ctx) -> float:
    """Entry std of an op's effective weight (multiplier x stored) at init, from the rules."""
    return stored_std(op, ctx) * ctx.multiplier(op)


def loaded_table_stated(self, op: Op, assumptions=None) -> tuple[Stated, ...]:
    """`Primitive.stated` of an op that may read a module buffer loaded at each scale."""
    return (LOADED_TABLE_ENTRIES,) if "buffer" in op.attrs else ()


def loaded_table_tail(self, op: Op, tails) -> Tail | None:
    """`Primitive.entry_tail` of an op that may read a module buffer loaded at each scale: such a table grows with the
    scale (`LOADED_TABLE_ENTRIES` bounds its RMS, not its largest entry), so no tail is derived; a recorded one is
    fixed."""
    return None if "buffer" in op.attrs else Primitive.entry_tail(self, op, tails)


_VISIBLE: contextvars.ContextVar = contextvars.ContextVar("visible_keys", default=None)
_PAIR_LAYOUT: contextvars.ContextVar = contextvars.ContextVar("pair_layout", default=None)


def own_pairs(t) -> bool:
    """The pair sources and intervening position/key maps, once per producer."""
    from ..defn.reads import aligned
    from . import of
    pending = [(t, False)]
    order = {}
    records = []
    while pending:
        x, done = pending.pop()
        if x in order:
            continue
        op = x.producer
        if op is None:
            row = "unknown"
        elif of(op).contracts_pairs(op):
            row = "pair" if key_position_count(op) is None else "separate"
        else:
            passed = of(op).pair_pullback_inputs(op)
            if not done:
                pending.append((x, True))
                pending.extend((op.inputs[i], False) for i in passed)
                continue
            maps = of(op).index_map(op).inputs
            row = " ".join(["via", str(len(passed)), *(f"{order[op.inputs[i]]} {maps[i].kind} {maps[i].keys}"
                                                        for i in passed)])
        order[x] = len(records)
        records.append(row)
    return aligned(records)


def _upstream_fact(t, active, empty, read):
    """Terms can ask for their inputs' facts while the walk is reading those terms. Visit inputs first, once."""
    if t.producer is None:
        return empty
    memo = active.get()
    if memo is not None:
        return memo[t.producer]
    memo = scoped_memo(active.name)
    token = active.set(memo)
    try:
        for op in _upstream(t, memo):
            memo[op] = read(op, memo)
    finally:
        active.reset(token)
    return memo[t.producer]


def visible_keys(t) -> KeyRestriction | None:
    """A pairwise tensor's key restriction from its producer (`Primitive.visible_keys`), or None."""
    from . import of
    return _upstream_fact(t, _VISIBLE, None, lambda op, _: of(op).visible_keys(op))


def heavier(op: Op, *tails: Tail | None) -> Tail | None:
    """The join of the entry tails (`Tail`) of ``op``'s operands: its inputs, then its parameter if one more tail is
    given. The heavier law, None (no tail derived) the heaviest: per entry, a sum of bounded or sub-Gaussian terms
    (||a + b||_psi2 <= ||a||_psi2 + ||b||_psi2) and a product with a bounded factor (|a b| <= M |b|) stay sub-Gaussian
    at every size, whatever the operands' dependence. Independent along the dims all are only if the operands are
    independent as whole vectors (`independent_operands`): coordinatewise independence of each does not make their
    product's terms independent (U_i and B_i = Z U_i on an event of probability 1/n, else V_i, random signs:
    E e^(lambda sum_i U_i B_i / sqrt n) >= cosh(lambda sqrt n) / n), so otherwise along none (conservative: a function
    of the other operand's own entries, tanh(h) h, would keep it)."""
    if None in tails:
        return None
    if any(t.law == NORMALISED for t in tails):
        return tails[0] if len(tails) == 1 else None
    law = SUBGAUSSIAN if any(t.law == SUBGAUSSIAN for t in tails) else BOUNDED
    if not independent_operands(op, len(tails) > len(op.inputs)):
        return Tail(law)
    return Tail(law, frozenset.intersection(*(t.along for t in tails)))


STREAMED = ("stream",)  # a residual stream's draws (`random_sources`): those of the layers before, not in the graph


def independent_operands(op: Op, with_param: bool = False) -> bool:
    """Whether ``op``'s inputs (and its parameter, ``with_param``) are independent as whole vectors given the graph's
    data: their random sources (`random_sources`) are disjoint, and a residual stream's (`STREAMED`) meet any other."""
    sets = [random_sources(x) for x in op.inputs] + ([_draws(op)] if with_param else [])
    seen: frozenset = frozenset()
    for s in sets:
        if s & seen or s and seen and STREAMED in s | seen:
            return False
        seen |= s
    return True


@dataclass(frozen=True)
class ProductSources:
    draws: frozenset
    risk: Op | None = None
    multiplied: bool = False
    separated: bool = True
    square: bool = False    # every entry the square of one subterm: a sum of them reads `SUM_OF_SQUARES`


def _same_value(a, b, tensors) -> bool:
    """Whether subterms ``a`` and ``b`` compute the same value: equal fields, ports equal when they read one tensor;
    two draws are independent samples whatever their fields."""
    if a is b:
        return True
    if type(a) is not type(b) or isinstance(a, term.Draw):
        return False
    if isinstance(a, term.Input):
        return tensors[a.index] is tensors[b.index] and a.labels == b.labels and a.one_hot == b.one_hot
    for f in fields(a):
        x, y = getattr(a, f.name), getattr(b, f.name)
        if isinstance(x, term.Term) and isinstance(y, term.Term):
            if not _same_value(x, y, tensors):
                return False
        elif (isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y)
              and any(isinstance(v, term.Term) for v in x + y)):
            if not all(isinstance(u, term.Term) and isinstance(v, term.Term) and _same_value(u, v, tensors)
                       for u, v in zip(x, y)):
                return False
        elif x is not y and x != y:
            return False
    return True


def squared(out, tensors) -> bool:
    """Whether ``out`` is the product of one subterm with itself, its ports read as ``tensors``."""
    return (isinstance(out, term.Co) and out.fn == "mul" and len(out.args) == 2 and out.attr is None
            and _same_value(*out.args, tensors))


def _product_supports(out, inputs):
    """Supports of both input-derived factors at each executed product, even through views."""
    supports = {}
    for node in term.walk(out):
        if isinstance(node, term.Input):
            supports[node] = inputs[node.index].draws
            continue
        parts = [supports[x] for x in node.operands]
        if isinstance(node, term.Co) and node.fn == "mul" and len(parts) == 2 and all(parts):
            yield parts
        supports[node] = frozenset().union(*parts)


def product_sources(t, memo):
    """Keep the first potentially fixed sum across *all* ancestor paths, including joint
    centring over a group. This is a conservative barrier, never a proof of cancellation.
    """
    from . import of
    from ..defn import contractions, evidence, normalise

    def known(x):
        if x.producer is None:
            return ProductSources(frozenset({("input", x.source)}))
        return memo[x.producer]

    for op in _upstream(t, memo):
        own = _draws(op)
        if op.param is not None:
            own = own | {("param", op.param.name)}
        inputs = [known(x) for x in op.inputs]
        primitive = of(op)
        definition = term_for(primitive, op)
        # A monomial law covers the pointwise product, not the sum over its entries.
        multiplied = any(x.multiplied for x in inputs)
        separated = all(x.separated for x in inputs)
        # Single-port scalar regions carry their own higher-moment law.
        if definition is not None and len(inputs) > 1:
            for factors in _product_supports(definition.out, inputs):
                multiplied = True
                separated = separated and evidence.proves("apart", *evidence.supports(*factors))
        risk = next((x.risk for x in inputs if x.risk is not None), None)
        if risk is None:
            projection = normalise.parts(definition.out) if definition else None
            if (primitive.fixed_sums(op) or projection is not None
                    and contractions.centred_source(projection[2]) is not None):
                risk = op
        for source in inputs:
            own = source.draws if not own else own | source.draws
        memo[op] = ProductSources(own, risk, multiplied, separated,
                                  definition is not None and squared(definition.out, op.inputs))
    return known(t)


def random_sources(t) -> frozenset:
    """The random draws ``t``'s entries depend on at init given the graph's data (`_draws`), each upstream op's, each op
    evaluated once (`scoped_memo`)."""
    out = scoped_memo("random sources")
    for op in _upstream(t, out):
        out[op] = frozenset().union(_draws(op), *(out[x.producer] for x in op.inputs if x.producer is not None))
    return frozenset() if t.producer is None else out[t.producer]


def _draws(op: Op) -> frozenset:
    """``op``'s own random draws at init: its parameter if drawn at random (not zero, constant or pretrained; tied uses
    share its name), a fresh noise draw (`Primitive.noise_channel`), and for a residual stream op the draws of the
    layers before its typical one and what they read (`STREAMED`, which the graph does not list)."""
    from . import of
    primitive, p = of(op), op.param
    own = set()
    if p is not None and parameter_law(op) not in ("zero", "const", "pretrained"):
        own.add(("param", p.name))
    if primitive.noise_channel(op) is not None:
        own.add(("noise", op.output.name))
    if op.stream_role is not None:
        own.add(STREAMED)
    return frozenset(own)


def restricted(tail: Tail | None, dims) -> Tail | None:
    """``tail`` independent only along those of its dims in ``dims``."""
    return None if tail is None else tail._replace(along=tail.along & frozenset(dims))


def param_along(op: Op, dims) -> frozenset:
    """The output dims among ``dims`` (some of ``op``'s parameter's) its slices of the parameter are independent along:
    none for a tied parameter (`Param.tied`), whose entries another use also reads."""
    return frozenset() if op.param.tied else frozenset(dims) & frozenset(op.output.dims)


def bounded(tail: Tail | None) -> bool:
    """Whether entries of tail ``tail`` are bounded (`Tail`)."""
    return tail is not None and tail.law == BOUNDED


def normalised_over(tail: Tail | None, dims) -> bool:
    """Whether each slice of entries of tail ``tail`` over ``dims`` has a mean square at most a fixed multiple of their
    squared scale almost surely: bounded entries, or a `NORMALISED` tail whose groups ``dims`` cover."""
    return bounded(tail) or tail is not None and tail.law == NORMALISED and tail.over <= frozenset(dims)


def subgaussian(tail: Tail | None) -> bool:
    """Whether entries of tail ``tail`` are sub-Gaussian and not derived bounded (`Tail`)."""
    return tail is not None and tail.law == SUBGAUSSIAN


def independent_along(tail: Tail | None, dims) -> bool:
    """Whether a sum over ``dims`` of entries of tail ``tail`` adds independent terms (`Tail.along`): the growing
    ones among them are all in ``along`` (a fixed count adds O(1) blocks, each one term)."""
    return tail is not None and {d for d in dims if provenance.count_grows(d.size)} <= tail.along


def scaled_tail(op: Op, tail: Tail | None) -> Tail | None:
    """The tail of ``op``'s output entries of tail ``tail`` times its fused multiplier: none or a fixed one of exponent
    <= 0 (O(1) at every size) keeps it; any other is a derived or growing scale (`derived_scale_tail`)."""
    if not op.has_factor or (op.factor is not None and op.factor.le(ONE)):
        return tail
    return derived_scale_tail(tail)


def derived_scale_tail(tail: Tail | None) -> Tail | None:
    """The tail of entries of tail ``tail`` times a derived, possibly growing scale: no longer a bounded range, but
    sub-Gaussian at its scale (a bounded entry is, ||x||_psi2 <= M / sqrt(ln 2)), independent along the same dims; a
    mean-square bound is homogeneous, so a `NORMALISED` tail is kept."""
    if tail is None or tail.law == NORMALISED:
        return tail
    return Tail(SUBGAUSSIAN, tail.along)


def entry_tail(t, unassumed=None) -> Tail | None:
    """The tail of ``t``'s entries at init at every size, from the graph's structure (`Primitive.entry_tail`): each
    upstream producer's `Primitive.entry_tail`, evaluated once, inputs first. A one-hot or position-index graph
    input is bounded, as is a frontend feature map through a capped map; dense data too (`assumptions.bounded_data`)
    unless it is ``unassumed``; none of them independent along any dim. A fixed projection or uncapped feature map
    derives none (`graph.INPUT_ORIGINS`)."""
    from . import of

    def given(x):
        if x.producer is not None:
            return out[x.producer]
        if is_lookup_input(x) or x.origin == "capped_map":
            return Tail(BOUNDED)
        return Tail(BOUNDED) if _assumed_data(x) and x is not unassumed else None

    out = scoped_memo("entry tails", unassumed)
    for op in _upstream(t, out):
        out[op] = of(op).entry_tail(op, [given(x) for x in op.inputs])
    return given(t)


def entry_floor(t, precision="exact") -> str | None:
    """The theory reads exact literals. Row evidence reads each upstream literal in the execution dtype."""
    from . import of
    out = scoped_memo("entry floors" if precision == "exact" else f"entry floors {precision}")
    for op in _upstream(t, out):
        floors = [None if x.producer is None else out[x.producer] for x in op.inputs]
        defn = term_for(of(op), op)
        out[op] = (of(op).entry_floor(op, floors) if precision == "exact" or defn is None
                   else lower(op, defn, floors, precision))
    return None if t.producer is None else out[t.producer]


def entry_ceiling(t) -> str | None:
    """NONPOSITIVE when ``t``'s entries are at most 0 at every size and step, from the graph's structure: each upstream
    producer's `Primitive.entry_ceiling`, evaluated once, inputs first (their floors beside, `entry_floor`); a graph
    input has none."""
    from . import of
    floors, out = scoped_memo("entry floors"), scoped_memo("entry ceilings")
    for op in _upstream(t, out):
        if op not in floors:
            floors[op] = of(op).entry_floor(op, [None if x.producer is None else floors[x.producer] for x in op.inputs])
        out[op] = of(op).entry_ceiling(op, [None if x.producer is None else floors[x.producer] for x in op.inputs],
                                       [None if x.producer is None else out[x.producer] for x in op.inputs])
    return None if t.producer is None else out[t.producer]


def _assumed_data(x) -> bool:
    """Whether graph input ``x`` is dense data, whose entries are taken bounded (`assumptions.bounded_data`)."""
    return x.encoding == DENSE and x.origin == "data"


def data_premises(t) -> tuple[str, ...]:
    """The dense data inputs whose assumed bounded entries ``t``'s entry tail rests on (`entry_tail`); it rests on them
    jointly. Each is found by dropping it alone, which misses none while no rule takes the lighter of two tails."""
    inputs = {id(x): x for op in _upstream(t) for x in op.inputs if x.producer is None}
    if t.producer is None:
        inputs[id(t)] = t
    tail = entry_tail(t)
    return tuple(sorted(x.name for x in inputs.values() if _assumed_data(x) and entry_tail(t, unassumed=x) != tail))


def _reads(op, defn):
    memo = scoped_memo("term reads")
    if op not in memo:
        memo[op] = derived_reads(op, defn)
    return memo[op]


def scoped_memo(name: str, *kept) -> dict:
    """A structural table per reading, invalidated on graph edits; outside a scope, a fresh one per call."""
    return memo.table((name, *kept) if kept else name)


def _upstream(t, known=()) -> list:
    """The ops ``t`` depends on, each once, inputs first, short of those in ``known`` (ops) and their inputs."""
    order, seen, stack = [], set(), [] if t.producer is None or t.producer in known else [(t.producer, False)]
    while stack:
        op, expanded = stack.pop()
        if expanded:
            order.append(op)
        elif op not in seen and op not in known:
            seen.add(op)
            stack.append((op, True))
            stack.extend((x.producer, False) for x in op.inputs if x.producer is not None)
    return order


def visible_counts(t, hidden: str) -> PairCounts | None:
    """The pair counts of ``t``'s key restriction when its hidden entries are held at ``hidden``, None when they are
    not; a restriction whose counts are not derived refuses to be read."""
    restriction = visible_keys(t)
    if restriction is None or restriction.hidden != hidden:
        return None
    if restriction.pairs is None:
        raise DerivationError(f"the keys of {t.name} are needed: {restriction.why}")
    return restriction.pairs


def _largest_pair_counts(counts: list[PairCounts]) -> PairCounts:
    queries = [p.queries for p in counts]
    return PairCounts(mono_max([p.keys for p in counts]), None if None in queries else mono_max(queries))


def _join_axis(out):
    return out.ix.out if isinstance(out, term.Move) and isinstance(out.ix, term.Cat) else None


def _same_pairs(out, index):
    source = next(t for t in term.walk(out) if isinstance(t, term.Input) and t.index == index)
    return all(source.labels.index(l) == j for j, l in enumerate(out.labels)
               if l.sort in (term.POSITION, term.KEY))


def _joined_keys(op, parts, axis):
    restricted = [r for r in parts if r is not None]
    hidden = min((r.hidden for r in restricted), key=lambda h: h != MASKED)
    if axis.sort in (term.POSITION, term.KEY) and all(r.hidden == hidden for r in restricted):
        plain = [contracted_pairs(x) for x, r in zip(op.inputs, parts) if r is None]
        if plain and hidden == ZERO:
            return None
        if None not in plain:
            return union_restrictions(restricted + [KeyRestriction(p, hidden) for p in plain], hidden,
                                      axis.sort == term.KEY)
    along = "features" if axis.sort == term.FEATURE else "positions"
    return KeyRestriction(None, hidden, f"{op.kind} {op.output.name} joins {HELD[hidden]} with other parts along "
                                        f"{along}")


def union_restrictions(parts: list[KeyRestriction], hidden: str, along_keys: bool, signs=()) -> KeyRestriction:
    """The restriction of weights summed or joined along keys (``along_keys``, else joined along queries) from
    restricted ``parts`` held at ``hidden``: as many keys (and queries) as the largest part, to leading order (an
    underived part's restriction stands); a row is empty when every part's may be (along keys) or any part's (queries)."""
    unknown = next((r for r in parts if r.pairs is None), None)
    if unknown is not None:
        return unknown
    union = _largest_pair_counts([r.pairs for r in parts])
    if not is_mono(union.keys) or union.queries is not None and not is_mono(union.queries):
        return KeyRestriction(None, hidden, f"the joined parts' pair counts {[r.pairs for r in parts]} grow "
                                            "differently by direction")
    return KeyRestriction(union, hidden, empty=union_empty(parts, along_keys, signs))


def _reached(t):
    """Pull a read of ``t`` back to its contractions, tightening pair restrictions and stopping at cut edges."""
    from . import of
    seen, stack = set(), [(t, None, False)]
    while stack:
        x, shown, partial = stack.pop()
        op = x.producer
        if op is None or (id(op), shown, partial) in seen:
            continue
        seen.add((id(op), shown, partial))
        primitive = of(op)
        if primitive.contracts_pairs(op):
            yield op, shown, partial
            continue
        passed = primitive.pair_pullback_inputs(op)
        if not passed:
            continue
        stopped = backward_cuts(op)[0]
        restricted = primitive.pair_restriction(op)
        if restricted is not None:
            shown = _tighter(shown, restricted.pairs, op)
            partial = partial or not restricted.diagonal
        stack.extend((op.inputs[i], shown, partial) for i in passed if not stopped[i])


def backward_cuts(op) -> tuple[list[bool], bool | None]:
    """Which of ``op``'s inputs it sends no gradient to, and whether its parameter gets none, with every input and the
    parameter nonzero (`Primitive.backward_zero`)."""
    from . import of
    return of(op).backward_zero(op, [False] * len(op.inputs), None if op.param is None else False)


def own_counts(op) -> PairCounts:
    """A contraction's own pair counts (before any read narrowed them)."""
    return op.own_pairs or PairCounts(op.attrs["keys"], op.attrs["queries"])


_PRESERVED_QUERIES = object()


def pair_query_scale(op, default):
    """The declared output query scale after a broadcast; None means unresolved."""
    return op.attrs.get("pair_query_scale", default)


def _pair_sources(t):
    """Contractions supplying pairs to ``t``, with any downstream broadcast query scale (None: unresolved)."""
    from . import of
    seen, stack = set(), [(t, _PRESERVED_QUERIES)]
    while stack:
        x, queries = stack.pop()
        op = x.producer
        if op is None or (op, queries) in seen:
            continue
        seen.add((op, queries))
        prim = of(op)
        if prim.contracts_pairs(op):
            yield op, own_counts(op).queries if queries is _PRESERVED_QUERIES else queries
            continue
        if queries is _PRESERVED_QUERIES:
            queries = pair_query_scale(op, _PRESERVED_QUERIES)
        stack.extend((op.inputs[i], queries) for i in prim.pair_inputs(op))


def pairwise_contractions(t) -> tuple:
    """The contractions whose (query, key) pairs ``t`` holds (none: ``t`` is not pairwise)."""
    return tuple(dict.fromkeys(op for op, _ in _pair_sources(t)))


def key_axis(t) -> bool | None:
    """Whether ``t``'s layout has a key axis: a contraction formed it and the ops since kept it
    (`Primitive.key_inputs`), none consumed it (`Primitive.key_consumed`); None where that is not determined (an op
    whose other inputs may have one: it may keep or drop it; a graph input whose recorded layout is not (batch,
    positions, *dims)). Two undetermined layouts are not told apart (`Residual.run` runs them alike)."""
    from . import of
    found: dict = {}
    stack = [t]
    while stack:
        x = stack[-1]
        op = x.producer
        if x in found:
            pass
        elif op is None:
            layout = x.physical_layout
            found[x] = False if layout is None or len(layout) == 2 + len(x.dims) else None
        elif of(op).contracts_pairs(op):
            found[x] = True
        elif pending := [y for y in op.inputs if y not in found]:
            stack.extend(pending)
            continue
        else:
            kept, consumed = of(op).key_inputs(op), of(op).key_consumed(op)
            ins = [found[y] for y in op.inputs]
            found[x] = (True if any(ins[i] for i in kept) else
                        None if any(v is not False for i, v in enumerate(ins) if i not in consumed) else False)
        stack.pop()
    return found[t]


def own_position(op: Op) -> bool | None:
    """Whether the mask includes the diagonal, conditional on matching extents."""
    from . import of
    defn = term_for(of(op), op)
    return None if defn is None else derived_keys(op, defn).diagonal


_PAIRWISE: contextvars.ContextVar = contextvars.ContextVar("laid_out_pairwise", default=None)


def laid_out_pairwise(t) -> bool:
    """Whether ``t`` is laid out (batch, queries, keys, ...): a contraction's output through ops keeping its key axis
    where so laid out (`Primitive.key_inputs`), each reading it at its own positions or a selection or part
    of them, however it reads the keys (`index_map`; an integer pick or a permute changes which axis is which)."""
    memo = _PAIRWISE.get()
    if memo is None:        # the walk's `index_map`s ask again of tensors upstream: once each per outer call
        token = _PAIRWISE.set(memo := {})
        try:
            return laid_out_pairwise(t)
        finally:
            _PAIRWISE.reset(token)
    if id(t) not in memo:
        memo[id(t)] = (t, _laid_out_pairwise(t))      # ``t`` kept alive with its id
    return memo[id(t)][1]


def _laid_out_pairwise(t) -> bool:
    from . import of

    def pair(op, known):
        primitive = of(op)
        if primitive.contracts_pairs(op):
            return True
        if not any(known.get(x.producer) for x in op.inputs):
            return False
        kept = [i for i in primitive.key_inputs(op) if known.get(op.inputs[i].producer)]
        if not kept:
            return False
        maps = primitive.index_map(op).inputs
        return any(maps[i].kind in ("identity", "slice", "part") for i in kept)

    return _upstream_fact(t, _PAIR_LAYOUT, False, pair)


def contracted_pairs(t) -> PairCounts | None:
    """Unrestricted scores' largest source counts, with the output query scale where broadcast."""
    counts = [PairCounts(own_counts(op).keys, queries) for op, queries in _pair_sources(t)]
    return _largest_pair_counts(counts) if counts else None


def score_source(t):
    """The logits behind unary entry maps preserving masked entries."""
    from . import of
    from ..index_maps import entry
    while (op := t.producer) is not None and entry(op, of(op).index_map(op))[0]:
        t = op.inputs[0]
    return op


def loss_key_count(t: Tensor) -> tuple[CountExpr, tuple[Mono, ...]]:
    """The finite key count or cap and the per-row growth of a pairwise loss input (none: not derived)."""
    from . import of

    op = score_source(t)
    extent = None if op is None else of(op).visible_key_extent(op)
    restriction = visible_keys(t)
    if restriction is not None and restriction.hidden == MASKED:
        return extent, () if restriction.keys is None else (restriction.keys,)
    if (pairs := contracted_pairs(t)) is not None:
        return extent, (pairs.keys,)
    return None, ()


def read_by(op) -> None:
    """Record ``op``'s reads of the contractions behind the inputs it sends a gradient to (`read_pairs`), unless it only
    passes their restrictions on (`Primitive.pair_pullback_inputs`)."""
    from . import of
    passed = of(op).pair_pullback_inputs(op)
    for i, (x, stopped) in enumerate(zip(op.inputs, backward_cuts(op)[0])):
        if not stopped and i not in passed:
            read_pairs(x)


def read_pairs(t) -> None:
    """Record a read of ``t``: each contraction behind it sums its gradient over the union of the pairs its reads see
    (the largest counts; through key masks their pairs, capped by the contraction's own, else all of them)."""
    for op, shown, partial in _reached(t):
        if partial:
            op.attrs["restricted_keys"] = True       # counts alone don't identify the keys a read reaches
        shown = _capped(shown, own_counts(op), op)
        current = shown if op.own_pairs is None else PairCounts(mono_max([op.attrs["keys"], shown.keys]),
                                                                mono_max([op.attrs["queries"], shown.queries]))
        if not is_mono(current.keys) or not is_mono(current.queries):
            raise DerivationError(f"{op.output.name}: its readers' pair counts {current} grow differently by direction")
        op.own_pairs = own_counts(op)
        op.attrs.update(keys=current.keys, queries=current.queries)


def _capped(shown: PairCounts | None, own: PairCounts, op) -> PairCounts:
    """A read's pairs capped by the contraction's ``own``, count by count; where a count and its cap grow along
    different axes, one the caller gave is kept and a derived one fails closed."""
    if shown is None:
        return own
    capped = []
    for count, bound, given in zip(shown[:2], own[:2], shown.given):
        if count is None:
            capped.append(bound)       # no justified narrowing of this count
            continue
        least = mono_min([count, bound])
        if not is_mono(least) and not given:
            raise DerivationError(f"{op.output.name}: a read's pair counts {shown} and its own {own} grow differently by "
                                  "direction")
        capped.append(least if is_mono(least) else count)
    return PairCounts(*capped)


def _tighter(shown: PairCounts | None, counts: PairCounts, op) -> PairCounts:
    """The pairs both an outer restriction (``shown``) and a mask's ``counts`` show: the fewest."""
    if shown is None:
        return counts
    query_counts = shown.queries, counts.queries
    tighter = PairCounts(mono_min([shown.keys, counts.keys]), None if None in query_counts else mono_min(query_counts),
                         (shown.given[0] and counts.given[0], shown.given[1] and counts.given[1]))
    if not is_mono(tighter.keys) or tighter.queries is not None and not is_mono(tighter.queries):
        raise DerivationError(f"{op.output.name}: nested key masks show pair counts {shown}, {counts} that grow differently "
                              "by direction")
    return tighter


def count_attrs(graph, key_count) -> dict:
    """The op attribute of a finite key-position count expression (none: the keys are the queries' positions)."""
    if key_count is None:
        return {}
    # Compact shared sums before the expression is copied into attributes and used as a label.
    return {"position_count": physical_count(graph, key_count)}


def key_position_count(op: Op) -> CountExpr:
    return op.attrs.get("position_count")


def finite_keys(op, ctx) -> int:
    """The number of key positions an attention op mixes over: its finite count at the context's shape."""
    return ctx.position_count(key_position_count(op))


def key_domain(op, ctx, inherited):
    """All physical key counts. An omitted consumer declaration inherits the producer's, even the sequence."""
    keys = {ctx.position_count(e) for e in inherited}
    # Without the core an omitted consumer count still has to match its own sequence default.
    if not keys or key_position_count(op) is not None or not core.available():
        keys.add(finite_keys(op, ctx))
    return keys


def first_step_keys(op, sc, source, inherited=()) -> int:
    """Check declared counts against the key-side operand's position extent."""
    keys = key_domain(op, sc.ctx, inherited)
    if keys != {sc.extent(source)}:
        counts = " and ".join(map(str, sorted(keys)))
        raise UnsupportedFirstStepError(
            op.kind, op, f"its key-side operand has {sc.extent(source)} positions but the op counts {counts} keys")
    return keys.pop()


def mix(a: Moments, b: Moments) -> Moments:
    """Sum of two independent tensors: RMS and correlation combine by power."""
    (ra, pa), (rb, pb) = a, b
    power = ra * ra + rb * rb
    return math.sqrt(power), ((ra * ra * pa + rb * rb * pb) / power if power > 0 else 0.0)


def linked_slots(op: Op, groups) -> dict:
    """Each slot of ``groups`` (`Primitive.axis_links`) -> every slot of the op linked to it, itself included."""
    from ..tp.spaces import Union
    union = Union()
    for group in groups:
        union.join(group)
    members: dict = {}
    for slot in union.parent:
        members.setdefault(union.find(slot), []).append(slot)
    return {slot: members[union.find(slot)] for slot in union.parent}


def attr_axes(prim: "Primitive", op: Op, i: int | None, key: str) -> tuple[int, ...]:
    """The axis linked to each entry of attribute ``key``'s dims, in order (`Primitive.axis_links`): input ``i``'s, or
    the output's (None); empty where no entry is linked (a grouped softmax normalises over a position axis)."""
    linked = linked_slots(op, prim.axis_links(op))
    side = ("out",) if i is None else ("in", i)
    entries = sorted(slot for slot in linked if slot[:2] == ("attr", key))
    axes = [[s[-1] for s in linked[entry] if s[:-1] == side] for entry in entries]
    if not all(axes):
        raise DerivationError(f"{op.output.name}: {' '.join(map(str, side))} has no axis linked to every entry of {key!r}")
    return tuple(a[0] for a in axes)


def grown_attr_axes(prim: "Primitive", op: Op, i: int, key: str) -> tuple[int, ...]:
    """`attr_axes` of input ``i`` whose dims grow."""
    t = op.inputs[i]
    return tuple(k for k in attr_axes(prim, op, i, key) if provenance.grows((t.dims[k],)))


def same_axes(op: Op, inputs) -> list[list]:
    """Output axis k with axis k of each of ``inputs``."""
    return [[("out", k), *(("in", i, k) for i in inputs)] for k in range(len(op.output.dims))]


def feature_sum_axis(input_index: int, layout: tuple, dims: tuple, axis: int, dim: Dim) -> tuple | PhysicalSumAxis:
    """Keep the physical reduction's dim even where its logical slot cannot be identified."""
    slot = known_feature_axis(layout, dims, axis)
    return PhysicalSumAxis(input_index, axis % len(layout), dim) if slot is None else ("in", input_index, slot)


def feature_axis(layout, dims: tuple, physical: int) -> int:
    """The feature axis (of ``dims``) at physical axis ``physical`` of ``layout``: its dim's, where that dim is unique
    in ``dims``; else by position, where the layout's feature entries are ``dims`` in order; refused otherwise (which
    feature axis it is is not recorded)."""
    if (axis := known_feature_axis(layout, dims, physical)) is not None:
        return axis
    raise DerivationError(f"physical axis {physical % len(layout)} of {layout}: no feature axis of {dims} determined")


def known_feature_axis(layout, dims: tuple, physical: int) -> int | None:
    """`feature_axis`'s positional evidence, or None when an axis cannot be identified."""
    physical %= len(layout)
    features = [i for i, a in enumerate(layout) if isinstance(a, Dim)]
    if physical in features and list(dims).count(layout[physical]) == 1:
        return dims.index(layout[physical])
    if physical in features and [layout[i] for i in features] == list(dims):
        return features.index(physical)
    return None
