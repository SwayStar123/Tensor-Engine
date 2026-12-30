"""Derive the maximal stable (sigma, mu) exponents for every parameter of a graph.

Desiderata, applied to every tensor the graph computes:

* stability at init:     forward scale  <= 1 (entries O(1));
* stability in training: delta scale    <= 1 (an update changes entries by O(1));
* maximality:            every sigma, mu and free multiplier as large as allowed,
                         upstream first;
* nondegeneracy, non-laziness (`Assumptions.desiderata`): tensors read by saturating ops are Theta(1) in training
                         (init scale or change per step), and
                         no computed tensor is lazy. Lower bounds on scales, which the upper-bound variables
                         cannot express as rows; each is a disjunction over the terms of a max (`Desideratum`),
                         enforced by case split where the pure order violates it (`desiderata.enforce`).

The constraints are linear in the exponents, so this is a linear program, solved
separately per scaling axis. Each tensor gets auxiliary upper-bound variables for
its forward and delta scales, which keeps constraint count linear in graph size.

A tensor's change per step is tracked in four channels (see `rules.delta`): "shared"
(set directly by a parameter update), "local" (update-driven change rotated by a random
init matrix), and inherited stream changes propagated through init or grown maps. They differ in how
they add up over depth. A residual stream's two accumulated propagated changes are separate
variables per stream that appear on both sides of their constraints (the stream feeds
its own blocks); the LP handles that directly, and evaluation iterates to the fixed
point.

A fresh-per-step perturbation (a dropout mask, `Primitive.noise_channel`) is tracked in its own noise channels
(`rules.NOISE_CHANNELS`): the change rules read under `rules.noise_assumptions` (independent through every sum for a
per-coordinate mask), applied to every tensor at its trained scale (init or change, whichever is larger), with
parameters frozen. They only add "noise <= 1" constraints and the `Derivation.noise` report, and are swept only for
graphs with a noise source: other graphs are untouched.

A frozen parameter (`Param.trainable` False) has no update variable: its scales are (sigma, no update, no grown
part) in every channel, so the existing rules give its effect on a change through its init part only. A pretrained
one (`Param.pretrained`) also carries the grown part training gave it: (sigma, no update, grown), with sigma and
grown = mu read off the pretraining derivation (`_pretraining`); its grown part acts like an update (aligned).

Maximality is lexicographic in the structural op order (`Graph.canonical_ops`): each op's exponents are maximised
with all earlier ones fixed. Maximising a *sum* of exponents is wrong: the graph has reparameterisation symmetries (e.g.
a norm gain feeding three projections can shrink while all three weights grow), and a sum rewards making an upstream
tensor vanish so that downstream parameters get larger. Upstream-first means no tensor is sacrificed for later ones,
and the result is unique by construction. "Upstream" is that of the unrolled network: a residual stream's change is
maximised before the representative block that reads it (`_objective_order`). Siblings at one depth are ranked by
their scales' reads, then by the operand walk, a spelling: where the walk decides between orders an exact rescaling
of the loss relates, the solution is their mean (the exchange split equally); where an order decides otherwise, the
selection is stated (`_order_choices`).

The solution is then re-evaluated exactly with `Mono` arithmetic, which checks all
constraints and assumptions and computes backward (gradient) scales.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager, nullcontext
from contextvars import ContextVar
from collections import ChainMap, Counter, defaultdict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field, fields, replace
from fractions import Fraction
from typing import Annotated, NamedTuple, TypeVar

import copy
import itertools
import math
import re
import sys
import warnings
from functools import cache, cached_property, reduce, wraps
from math import gcd
from typing import TYPE_CHECKING

import highspy
import numpy as np

from . import (absorption, backward_scale, certified, coordinates, copies, crossover, entrywise_cones, fixpoint,
               index_maps, kernel_regularity, measurable, parts, provenance,
               primitives, rule_memo, rules)
from .core import (UNKNOWN as CORE_UNKNOWN, UNAVAILABLE, available as core_available, consumer_dominates,
                   le as core_le, sign_of_product, witness as core_witness)
from .crossover import BaseCount, Crossover, Rise
from .primitives.base import (AT_LEAST, AT_MOST, EXACT, DepthScales, declared_base, floor_bound, lower_premises,
                              premised_base, backward_cuts, loss_key_count, pairwise_contractions,
                              positions_stated, sum_growth_limits, unknown_value, use_positions)
from .defn.contractions import contracts_joined_axis
from .primitives.base import ForwardSum, StreamHorizon, UndeclaredSums, gain_paths, refresh_use_attrs, term_for
from .primitives.route import (coherence_bands, coherence_crossovers, refresh_routed_support, selection_crossovers,
                               support_stated)
from .desiderata import (MAX_CASES, Below, Desideratum, DesiderataReport, RayScale, Read, SearchRows, desideratum_level,
                         enforce as _enforce, point_violations as _violates)
from .claims.core import (captured_regimes, claim_reads, claims_computed, claims_used, log_regimes, regimes_read,
                          shifted, shifting, unlogged)
from .claims import TRANSPOSE_REUSE_STEIN, rests as premises_table
from .claims.attainment import (SYM, InitStructure, Symbolic, Unattained, attains_table, concrete, forward_attained,
                                operand_names, role_prefix, sym)
from .assumptions import (ASSERTED_DEPTH_COHERENCE, AUXILIARY_SELECTOR_OBJECTIVE, BLOCKS_FIT, BROAD_PREMISE_EXPORT, COHERENT_AVERAGE,
                          BUILT_READ_COHERENCE, COPY_TIE_PAIRING, CROSSED_FAN_INITS, DECAYED_UPDATE_OPERATOR,
                          DEPTH_COHERENCE, DESIDERATA, EPS_BELOW_TRAINED_GRADIENT, EPS_DAMPED_ONSET, EXTENTS_AT_LEAST_ONE,
                          EXACT_CANCELLATION, GRADIENT_CUT_PARAMETER, GROWN_MAP_ATTAINMENT, GROWN_MAP_NEAR_IDENTITY,
                          GROWN_UPDATE_OPERATOR, INIT_SIZED_STEP, SUM_TERM_MOMENTS,
                          INPUT_PROPORTIONAL_UPDATE, LOSS_INVARIANT_PARAMETER, NESTED_BUILT_SHARE, PEAK_STEP_ONSET,
                          PROPAGATION_START,
                          RANDOM_BACKWARD_INDEPENDENCE, RANDOM_READER_CLT, RETRACTED_UPDATE_OPERATOR, SGD_PEAK,
                          SMOOTH_ZDOT_INPUT, TRAINED_DEPTH_COHERENCE, UNDERIVED_DEPTH_SUM, UNIT_LOSS_GRADIENT,
                          UNREACHED_PARAMETER, USE_EFFECTIVE_POSITIONS, USE_POSITIONS, USE_SUM_NONCANCELLATION,
                          ZDOT_OWN_TERM, ZERO_PRODUCTS, Beta,
                          Checked, Coherence, Decided, Decision, Deduplicated, ExactRank, GradientScale, NotDerived, NotMaximal,
                          Propagation, Stated, Structure, Verdict, attained_change_uncancelled, attained_divisors,
                          beside, consumer_sum_noncancellation, entry_name, lower_premise, held, joint_rule,
                          name_fields, nested_share, non_lazy_tensor, nondegenerate_read, propagation_start,
                          one_sided_gradient_coefficients, previous_solve_fixed_point, readout_coherence, with_held)
from .checks import Fired, Passed, Record
from .errors import (CoherentCopySum, CaseSplitLimitError, CertificateValidationError, CoreUnavailableWarning,
                     DerivationError, EngineBug, ScaleTooComplex)
from .exponents import (ONE, Affine, Envelope, Mono, NotUniform, Scale, Var, exact_key,
                        free, free_budget, freed, is_envelope, is_mono, message, mono_max, mono_min, ray_label, swept,
                        normal, search_steps_remaining, sweeping, unswept, vanishes_where_grows, witness)
from .bound_types import Divisors, lower, marked, quantity_types, typed, typed_run, unmarked
from .fixpoint import Diverges, Jumps, Unsolved, substituted
from .grades import rescaled
from .counts import CountAnalysis, absolute, count_scale, layout_lead, position_counts, scale_grows
from .graph import AVERAGED, Dim, Graph, Op, Param, Tensor, along_scale, batch_factor, total_size
from .objectives import seed as objective_seed, seed_attained
from .lp import Certificate as SolveCertificate
from .defn import fold, memo as structural, signed_reads
from .lp import Polyhedron, SearchCertificate, SearchNode, highs_status
from .lp import (FeasibleRows, Inexact, Row, adjusted, exact_dual, farkas_support, infeasibility_witness,
                 rational_point, recession, witness_on)
from .lp import verify as verify_certificate
from .norm_ball import ball_effects, manifold_issues
from .overdrive import overdrive_issues
from .param_geometry import ParamGeometry, param_geometry, sequence_uses, support_premises, use_norm
from .parametric import ParametricBranch, ParametricFamily, ParametricPin, ParametricRow
from ._parametric_affine import WorkBudgetExceeded, _memoised_feasibility
from .parametric_explore import AtlasUncertified, explore
from .parametric_verify import atlas_envelope
from .calculus import ManifoldStep, Optimizer, RowBlocks, counted_rank, flat_rank_premise, read_rank
from .contract import Contract, update_contract
from .provenance import (PROJECTION_MOMENTS, DILUTED_READS, NONCANCELLING, PRE_FIXED_READ, WHOLE_CHANGE_READ, ReadRegimes,
                         across_overlaps, core_overlaps, overlap_premises, along_ray, gradient_premises,
                         backward_regimes, backward_regimes_at,
                         broadcast_parameter_means, built_ceilings, capped_share, coherent_averages, CopySum,
                         bounded_copy_sums, coherent_copies_stated, coherent_reads, contractions, copy_common,
                         copy_sum_readers, copy_sums, correlated_operands, damp_propagation, depth_copy_sums,
                         derive_propagation, extrapolate_propagation, gradient_sources, init_coherence,
                         nonlinear_gradients, own_reading, reads_copies_coherent, score_readers, share_owners,
                         stated_for, sum_kind, UNDECIDED_SUMS, coherent_at_init, premised_sums, undecided_sums)
from .rules import Assumptions, Channel, ParamScales
from .rulelang.semantics import unrecorded
from .rulelang.vocabulary import earliest as at_earliest

if TYPE_CHECKING:
    from .sde import Exposure, Undetermined
    from .exchange import Certificate as ExchangeCertificate
    from .roles import Block

STREAM_OPS = primitives.stream_kinds()       # ("stream", "residual"): the kinds with a `Primitive.stream_role`
CHANNELS = rules.CHANGE_CHANNELS
NO_CHANGE = {c: None for c in CHANNELS}


@dataclass(frozen=True)
class Conflict:
    """A canonical conflict (`_minimal_conflict`): its rows' reasons, its desiderata (stability case splits included)
    and the pinned variables it needs."""
    rows: tuple[str, ...]
    desiderata: tuple[Desideratum, ...] = ()
    pins: tuple[str, ...] = ()

    def __str__(self) -> str:
        parts = [f"{what}: {'; '.join(named)}" for what, named in (
            ("rows", self.rows), ("desiderata", [item.why for item in self.desiderata])) if named]
        return ("conflicting " + ", with ".join(parts)
                + (f", under the pinned values of {', '.join(self.pins)}" if self.pins else ""))


class Infeasible(DerivationError):
    """No point satisfies the rows (with the pins). Pruned branches raise it routinely, so ``find`` (a callable
    returning its `Conflict`) runs only when the conflict or the message is read."""

    def __init__(self, reason: str, axis=None, find=None):
        super().__init__(reason if axis is None else f"[{axis}] {reason}")
        self._reason, self._axis, self._find = reason, axis, find
        self._conflict, self._failure, self._unnamed = None, None, None

    @property
    def conflict(self) -> Conflict | None:
        """None when none is named (no search, or it reached its case limit). Raises the CertificateValidationError of
        a failed conflict witness on every read."""
        if self._find is not None:      # any other error propagates, and is raised again on the next read
            try:
                self._conflict = self._find()
            except CertificateValidationError as error:
                self._failure = error
            except CaseSplitLimitError as error:
                self._unnamed = str(error)
            self._find = None
        if self._failure is not None:      # a fresh copy: re-raising one instance grows its traceback per read
            raise type(self._failure)(*self._failure.args) from self._failure.__cause__
        return self._conflict

    @property
    def reason(self) -> str:
        return _infeasible_reason(self._reason, self.conflict, self._unnamed)

    def _text(self) -> str:
        try:
            return self.reason
        except CertificateValidationError as error:      # `str` must not fail: tracebacks and logs would hide it
            return f"{self._reason} (conflict witness failed: {error})"

    def __str__(self) -> str:
        return self._text() if self._axis is None else f"[{self._axis}] {self._text()}"

    def __reduce__(self):
        self._text()
        return type(self), (self._reason, self._axis), {"_conflict": self._conflict, "_failure": self._failure,
                                                        "_unnamed": self._unnamed}


def _infeasible_reason(message: str, conflict: Conflict | None, unnamed: str | None) -> str:
    if conflict is not None:
        return f"{message}; {conflict}"
    return message if unnamed is None else f"{message}; no conflict is named: {unnamed}"


@dataclass(frozen=True)
class DesiderataConflict:
    """A ray where stability proves the stated desiderata infeasible: the infeasibility's message, its `Conflict` (or
    why none is named, ``unnamed``) and the note on `Frozen` splits (`_frozen_note`)."""
    message: str
    conflict: Conflict | None
    unnamed: str | None = None
    frozen: str = ""
    conditional: bool = False   # relies on coverage by the upper alternatives, not verified by the core

    def __str__(self) -> str:
        reason = _infeasible_reason(self.message, self.conflict, self.unnamed)
        note = ("; conditional on the upper alternatives covering every possible contribution "
                "(coverage not checked by the verified core)" if self.conditional else "")
        return f"the stated desiderata conflict with stability ({reason}){self.frozen}{note}"


class InvalidState(DerivationError):
    """A state's rules raise issues (`state`, `forward_scales`): no scales to read there."""


class Unbounded(DerivationError):
    """A maximised objective has no upper bound over the rows: it does not affect any constrained tensor. ``ray``: the
    variables a direction of unbounded increase moves."""

    def __init__(self, reason: str, ray: frozenset = frozenset(), axis=None):
        super().__init__(reason if axis is None else f"[{axis}] {reason}")
        self.reason = reason
        self.ray = ray


class Frozen(str):
    """The reason of an LP row built from the exact forward scales of the previous solve (a rule that reads a scale
    negatively, `_LPContext.sound`): its constants are the scales of the tensors at x*, so a rescaling that moves such a
    tensor's scale is a symmetry of the derivation (`derive` re-solves its fixed point) but changes these rows."""


@dataclass(frozen=True)
class PruningStep:
    """One ordered rewrite made by `_pruned`; implications are (source, target), with None meaning everywhere."""
    kind: str
    position: int
    source: Desideratum
    target: Desideratum | None
    implications: tuple[tuple[Affine | None, Affine], ...]


@dataclass(frozen=True)
class Pruning:
    before: tuple[Desideratum, ...]
    after: tuple[Desideratum, ...]
    steps: tuple[PruningStep, ...]


@dataclass(frozen=True)
class Build:
    rows: list
    stability: tuple[Desideratum, ...]
    desiderata: tuple[Desideratum, ...]
    reads: tuple[Read, ...]
    exempt: frozenset[str]
    attained_compared: frozenset[str]      # outputs whose non-lazy row compares their attained change terms alone
    divided: frozenset[str]
    forward_attainment: dict
    imposed: tuple[tuple[frozenset[str], Desideratum], ...]
    pruning: Pruning
    # what `splits` are made from, on first use (`_LPContext`): the bound variables' terms, those on `Frozen` rows, and
    # the exact minimums' pieces
    terms: dict = field(compare=False)
    frozen_terms: frozenset = field(compare=False)
    pieces: dict = field(compare=False)
    held: frozenset = field(compare=False)     # the variables its rows and stability already hold at their terms
    frozen_reads: frozenset = field(compare=False)     # what `Frozen` rows read at the previous solve's scale
    frozen_params: frozenset = field(compare=False)    # the parameters they bound (noise channels' rows aside)
    capped: frozenset = field(compare=False)    # `_LPContext.capped`
    known_read: frozenset = field(compare=False)    # the tensors whose previous-solve scale a row read
    # the tensors whose non-lazy row reads their identity stream's start change (`_carry`) -> the streams
    carried_reads: dict = field(compare=False)
    met: dict = field(compare=False)    # the tensors whose row meets two copies of one source's change -> the sources
    refusal_only_attainment: frozenset[str] = frozenset()
    uncapped: frozenset[Var] = frozenset()   # bound variables without a unit cap; not implication witnesses

    @cached_property
    def splits(self) -> tuple[Desideratum, ...]:
        """What the desiderata solve adds to make them exact (`_term_splits`)."""
        return _term_splits(self.desiderata, self.terms, self.frozen_terms, self.pieces, self.held, self.uncapped)

    @cached_property
    def necessary(self) -> tuple[Desideratum, ...]:
        """An outer bound only. Widen before pruning: a stronger witness may no longer imply its neighbour."""
        rows = _pruned([d.necessary() for d in self.pruning.before], self.uncapped).after
        return rows + _term_splits(rows, self.terms, self.frozen_terms, self.pieces, self.held, self.uncapped)

    @property
    def frozen_splits(self) -> tuple[Desideratum, ...]:
        """Those of them built on `Frozen` term rows."""
        return tuple(split for split in self.splits if split.frozen)


@dataclass
class ParamResult:
    param: Param
    sigma: Mono | None   # effective weight entries at init (None: zero init)
    mu: Mono | None      # effective weight entry change per step (None: frozen or `onset.untrained`)
    grad: Mono | None    # entry scale of the gradient w.r.t. the effective parameter, its uses' largest (`_param_uses`; None: none, `onset.untrained`)
    geometry: ParamGeometry   # its operator geometry (`param_geometry`), which an optimizer assignment reads
    structure: Structure | Beta = Structure.ALIGNED   # matrix-update structure the derivation assumed
    # the gradient a step linear in it is sized by, its run's peak (`onset.peak_gradients`, under
    # `GradientScale.TRAINING`); None: sized by ``grad`` (`Optimizer.step_gradient`)
    grad_peak: Scale | None = None
    # the gradient its damping eps is sized at (None: its own): its run's smallest reading (`size_eps`), else the
    # smallest row slice's (`parts.row_block_steps`)
    eps_gradient: Mono | Envelope | None = None
    # where some read of it is not placed (`unproven_edges`), its gradient through the placed ones alone: a lower
    # bound its eps reads (None: none placed)
    unproven: bool = False
    proven_grad: Mono | Envelope | None = None
    # where its stream blocks' layers read it differently, the representative layer's gradient, then each differing
    # earliest layer's (`earliest_layer`): ``grad`` is their largest, its eps reads them all
    layer_grads: tuple[Mono | Envelope, ...] = ()
    # The gradient lower bound without each conditional index-read premise, where weaker.
    eps_support: tuple[tuple[Stated, Scale | None], ...] = ()
    # Dependencies of the rendered coefficient beyond the primary parameter gradient (other scale or slice).
    eps_failures: tuple[Violation, ...] = ()


@dataclass(frozen=True)
class Violation:
    """A failed requirement of the ``quantity`` reading at ``tensor`` (an op's output, or a stream for its
    O(1) check), on the rays where ``excess`` (the checked scale over its bound) grows; no bound is claimed past
    it. ``issue``: its text in `Derivation.issues`; ``rule``: the requirement is a rule's (`_EvalContext.rule`), else a
    tensor's, stream's or noise channel's O(1) check."""
    tensor: str
    quantity: str
    issue: str
    excess: Mono
    rule: bool = True
    forward_domain: bool = False   # delta row from a forward effect, rather than a change cap
    init_deviation: bool = False   # part of the INIT copy state, not just a trained change

    def dependency(self):
        """For backwards requirements, use the op's own operand dependencies, not a joined cotangent.
        Its change reads all those forward and change scales (conservative for an init VJP)."""
        return ("delta" if self.quantity in ("backward", "param_activation") else self.quantity, self.tensor)



@dataclass(frozen=True)
class HeldCheck:
    """The held ``inits`` floated over the cone of ``axes``: each rule's certified maximum (``floated``) and, where one
    is not the returned rule, the maximum with them held (``held``). It proves nothing if ``unchecked`` or, with
    ``reads``, until `_check_previous_solve` certifies them (``reads_certified``; even then a gap is a relaxation's)."""
    axes: tuple[str, ...]
    inits: tuple[str, ...]
    floated: dict[str, Envelope | Mono] | None = None
    held: dict[str, Envelope | Mono] | None = None
    unchecked: str = ""
    reads: tuple[str, ...] = ()
    reads_certified: bool = False


class RayBinding(NamedTuple):
    """Where the desiderata bound an enforced joint-ray solve (`_couplings`): the ray, its rates, that solution and,
    by desideratum, the rule variables it moved (`_bound_by`)."""
    label: str
    rates: dict[str, Fraction]
    solution: dict[Var, Fraction]
    moved: dict[str, frozenset[Var]]


class IdMemo(dict):
    """A memo keyed on object ids: a pickle or a copy of the memo starts empty, since its keys name this process's
    objects (a shallow copy of its owner shares it)."""

    def __reduce__(self):
        return IdMemo, ()
@dataclass(frozen=True)
class RayLimit:
    """A derivation reading ``output`` is undetermined wherever ``growth`` is positive."""
    output: str
    growth: Scale
    reason: str


@dataclass(frozen=True)
class FaceAtlas:
    """An exact LP rule vector on one nonnegative coordinate face, not an executable parameterization."""
    axes: tuple[str, ...]
    _rules: Mapping[Var, Scale]

    def covers(self, rates: Mapping[str, Fraction]) -> bool:
        return all(rate >= 0 and (not rate or axis in self.axes) for axis, rate in rates.items())

    def at(self, rates: Mapping[str, Fraction]) -> dict[Var, Fraction] | None:
        if not self.covers(rates):
            return None
        return {v: rule.at(rates) for v, rule in self._rules.items()}


@dataclass(frozen=True)
class FaceReadings:
    """The certified faces, their point solver and the diagonals discovery could not compare."""
    components: tuple[frozenset[str], ...]
    atlases: tuple[FaceAtlas, ...]
    _solve_point: Callable[[dict[str, Fraction]], dict[Var, Fraction] | None] = field(repr=False, compare=False)
    skipped_diagonals: Mapping[tuple[str, ...], Undetermined] = field(default_factory=dict)

    def skipped_refusal(self, rates: Mapping[str, Fraction]) -> Undetermined | None:
        """A missing diagonal is not evidence that the two axes have independent rules."""
        from .sde import Undetermined
        skipped = [why.reason for pair, why in self.skipped_diagonals.items() if all(rates.get(a) for a in pair)]
        if skipped and not any(atlas.covers(rates) for atlas in self.atlases):
            return Undetermined(f"joint reading undetermined along {ray_label(rates)}: "
                                "coupling discovery skipped the excluded diagonal(s): " + "; ".join(skipped))
        return None

    def needs_reading(self, rates: Mapping[str, Fraction]) -> bool:
        support = {axis for axis, rate in rates.items() if rate}
        return (any(len(component & support) > 1 for component in self.components)
                or any(support.issuperset(pair) for pair in self.skipped_diagonals))

    def _on_admitted_ray(self, rates: Mapping[str, Fraction]) -> dict[Var, Fraction] | Undetermined:
        from .sde import Undetermined
        at = [point for atlas in self.atlases if (point := atlas.at(rates)) is not None]
        if at and all(point == at[0] for point in at):
            return at[0]
        if (point := self._solve_point(dict(rates))) is not None:
            return point
        return Undetermined(f"no certified joint point along admitted ray {ray_label(rates)}")


@dataclass
class Derivation(DesiderataReport):
    """What `derive` / `derive_for` return: each parameter's and tensor's exponents, the derived multipliers
    (``factors``), the assumptions read (``stated``) and the unresolved ``issues``; `parameterize` renders it.
    Use `exponent_at`, never raw projection of ``forward``, ``delta``, ``grad`` or ``params``, to read exponents along a ray."""
    graph: Graph
    assumptions: Assumptions
    params: dict[str, ParamResult]
    forward: dict[str, Mono]
    delta: dict[str, Mono | None]      # total change per step
    own: dict[str, Mono | None]        # change caused by parameter updates (shared or local channel)
    grad: dict[str, Mono | None]
    ray_limits: tuple[RayLimit, ...] = ()
    outside_domain: Undetermined | None = None    # a refused axis: no solve was run
    face_readings: FaceReadings | None = field(default=None, repr=False, compare=False)
    # the part of it resting on attained claims and updates only (`_propagate`); a missing tensor has none
    attained_delta: dict[str, Mono | None] = field(default_factory=dict)
    # a change with an unattained part (beside `attained_delta`): a bound on that part, its unattained claims' terms
    # where those alone are unattained, else the whole change (`solve._propagate`)
    unattained_delta: dict[str, Mono | None] = field(default_factory=dict)
    attained_own: dict[str, Mono | None] = field(default_factory=dict)     # `attained_delta`'s own channels' part
    # the parameters and tensors whose gradient is only an upper bound (`_attained_by_order`)
    unattained_grads: tuple[frozenset[str], frozenset[str]] = (frozenset(), frozenset())
    # the (op output name, input index) edges whose backward is cut by an unattained claim, a coherent copy sum or a
    # weight zero at init (`unattained_paths`)
    unattained_cuts: frozenset[tuple[str, int]] = frozenset()
    issues: list[str] = field(default_factory=list)       # violated checks after solving
    # (quantity, name) -> the violations of rule readings (`Violation.rule`) its exponent rests on
    # (`_unsound`); quantity: forward, delta, grad, param (an own component above its use's input, `_own_fractions`,
    # too)
    unsound: dict[tuple[str, str], tuple[Violation, ...]] = field(default_factory=dict)
    # Joins where the effective backward contributions are not the raw per-op rows (e.g. repeated reads).
    adjusted_consumers: frozenset[str] | None = field(default=None, repr=False, compare=False)
    strict_consumers: frozenset[str] = field(default=frozenset(), repr=False, compare=False)
    # every failed requirement attributed to a row: the rules' and the O(1) checks'. Unattributed, in `issues` only:
    # the unit-scale check (`_propagate`), primitives' `issues` and `issue` calls (rope's), `_across_issues`,
    # `_buffer_issues`
    violations: tuple[Violation, ...] = ()
    # (quantity, name) -> the crossovers its exponent rests on (`_crossovers`: a closure that over-includes;
    # `crossover_reach` keeps the rows each one moves, with its direction); a gradient row's: the floored divisors'
    # only; a "param" row's: those, its gradient rule's own (`_param_crossovers`), and those of the other gradient
    # scale's its eps is sized at
    crossovers: dict[tuple[str, str], tuple[Crossover, ...]] = field(default_factory=dict)
    # the finite-size factors the rules read at their asymptote (`crossover.Rise`), from the ops stating them
    rises: tuple[Rise, ...] = ()
    # own rows read over a fixed count: the CLT exponent holds below a crossover (`_own_row_notes`)
    assumed: list[str] = field(default_factory=list)
    own_fractions: dict[str, OwnFraction] = field(default_factory=dict)   # by use output (`_own_fractions`)
    # by stream update, the scale of its writes' part identical in every block (`_write_means`)
    write_means: dict[str, Mono] = field(default_factory=dict)
    # by stream update whose coherent reading rests on per-layer buffers coinciding (`_buffered_updates`), the scale of
    # its writes' part identical in every block with the buffers read as differing (None: none, `_write_means`)
    buffered_means: dict[str, Mono | None] = field(default_factory=dict)
    factors: dict[str, Mono | Envelope | Undetermined] = field(default_factory=dict)  # free multipliers, by tensor
    # Numeric op attributes whose value must transfer with the graph axes: (output, attribute) -> (scale, reason).
    numeric_scales: dict[tuple[str, str], tuple[Mono, str]] = field(default_factory=dict)
    # coupled rules, by variable: either certified on the cone or certificate-checked on sampled rays
    coupled: dict[str, Verdict] = field(default_factory=dict)
    floated_inits: tuple[str, ...] = ()   # the crossed fans whose init a joint-ray solve floated (`_crossed_fans`)
    held_inits: tuple[str, ...] = ()      # the other solved inits, held at their per-axis products on joint rays
    # (quantity, output) -> the regimes its forward or change rule logged (`claims.core.regimes_read`, gated by count)
    row_regimes: dict[tuple[str, str], tuple] = field(default_factory=dict, repr=False, compare=False)
    held_check: HeldCheck | None = None   # those inits floated over the whole cone (`_float_held`)
    held_maximal: tuple[str, ...] = ()    # the held inits it proves maximal on every joint ray (`_held_outcome`)
    joint_optimality_unchecked: list[Verdict] = field(default_factory=list)  # rules left at the product, inits held
    # use -> why the evaluation of its built share is past a tractability bound (`provenance.derive_propagation`)
    capped_shares: dict[str, str] = field(default_factory=dict)
    # use -> the note of its built share above its per-axis product, read by a held init (`under_read`):
    # pinned at the bound (`Checked.BOUNDED`) or kept (`Checked.KEPT`)
    under_read: dict[str, Verdict] = field(default_factory=dict)
    # use -> the change of its input, for every contraction (`provenance.derive_propagation`)
    built_changes: dict[str, Mono | Envelope | None] = field(default_factory=dict)
    # the engine's conventions it read (`Stated.convention`): no premise on the model, never in ``stated``
    conventions: tuple[Stated, ...] = ()
    # Graph.stated plus the primitives' assumptions, each once in graph order, the backward regimes (`derive`) and the
    # exported rule premises (`_export_premises`); `derive_for` appends those of the transforms the trained parameters
    # run (`calculus.Transform.assumes`).
    stated: tuple[Stated, ...] = ()
    # What each trained parameter rests on: the regimes of the backward readings its gradient passes (`derive`), the
    # premises of the rows its rule reads (`_export_premises`), and the optimizer transform's assumptions (`derive_for`).
    param_stated: dict[str, tuple[Stated, ...]] = field(default_factory=dict)
    # by use output, the derived premises (`claims.rests.DERIVED`) its rows' reads logged (`_export_premises`)
    op_stated: dict[str, tuple[Stated, ...]] = field(default_factory=dict)
    decided: tuple[Decided, ...] = ()       # obligations the engine decided in place of stating them
    refuted_premises: frozenset[tuple[str, str]] = frozenset()  # (use output, premise name), withheld from export
    # by tensor in a divisor's cone, the largest of its forward scale's attained alternatives (`_unattained_divisors`);
    # equal to ``forward``: its scale is attained at init. Empty for an evaluation
    attained_forward: dict[str, Mono] = field(default_factory=dict)
    refusal_only_attainment: frozenset[str] = frozenset()     # extra attained rows unavailable to ordinary floor reads
    # the stepped parameters a coefficient of whose step is read from the gradient's scale (`_use_crossovers`)
    gradient_sized: frozenset[str] = frozenset()
    claims_read: frozenset[str] = frozenset()   # the claims the derivation computed from (`claims_computed`)
    # input-capture certificates of the parameters whose transform states the capture lr contract (`capture`)
    capture: dict = field(default_factory=dict)
    # per parameter, the stated assumptions dropped beside one implying them (`calculus.deduplicated`)
    deduplicated: dict[str, tuple[Deduplicated, ...]] = field(default_factory=dict)
    pretraining: dict = field(default_factory=dict)        # pretrained parameters' (sigma, grown), `_pretraining`
    # fresh-per-step mask noise per tensor (the max over the noise channels; None: no noise reaches it); empty for a
    # graph without a noise source
    noise: dict[str, Mono | None] = field(default_factory=dict)
    # by (tensor, copy axis): the deviation from the copies' symmetric point (None: exact copies) at the reported gradient
    # scale (`copies`); empty without copies
    deviation: dict[tuple[str, str], Mono | None] = field(default_factory=dict)
    # each residual stream's accumulated change per propagated channel (PROP, PROP_GROWN), the fixed point `_sweep` ends at
    streams: dict[str, dict] = field(default_factory=dict)
    # by use output, each grown map's update-operator reading of its transform's step (`_grown_maps`; the step's other
    # parts: `_descriptor_operators`): () certified, the stated readings, None refuted
    grown_operators: dict[str, tuple[Stated, ...] | None] = field(default_factory=dict)
    # the output names of the parameter uses a gradient reaches (`_param_uses`; at the init scale, copies broken too)
    gradient_uses: frozenset[str] = frozenset()
    # by tensor whose stream block's layers read it differently, its representative layer's gradient then its earliest
    # one's (`earliest_layer`): ``grad`` holds their largest (a parameter's are `ParamResult.layer_grads`)
    tensor_layers: dict[str, tuple] = field(default_factory=dict)
    # derive's own arguments (init_independent_of, init), so `uniqueness.report` can re-run the solves it made
    derived_with: tuple = ()
    # an evaluation's zero set (`evaluate`: the parameters given no init scale), which `provenance.zero_set` reads
    evaluated_zero: dict[str, str] = field(default_factory=dict)
    # the graph `derive` was given (``graph``: its copy without the steps it does not take), and the parameters given no
    # optimizer coefficients, each with why (`unstepped_graph`): unreached (not in ``graph``), or loss-invariant (frozen
    # in ``graph``, or dropped when identically zero); parameters the user froze are not listed
    source: Graph | None = None
    unstepped: dict[str, tuple[Stated, ...]] = field(default_factory=dict)
    unreached: frozenset[str] = frozenset()     # the unstepped parameters no loss reaches
    # the init scales it was given, per parameter (pretrained, ``init``, a fixed constant): `_derive_with`'s ``fixed``
    given_inits: dict[str, Mono] = field(default_factory=dict)
    # the (sigma, mu, grown) scales and free multipliers the derivation was evaluated at, per parameter: what
    # `provenance.derive_propagation` re-evaluates
    scales: dict[str, ParamScales] = field(default_factory=dict)
    evaluated_factors: dict[str, Mono] = field(default_factory=dict)
    # `onset.orders` and readings memoised on this derivation; every copy (`dataclasses.replace`) starts its own, since
    # the keys do not read every field a copy may change
    orders_memo: dict = field(default_factory=IdMemo, init=False, repr=False, compare=False)
    eps_sized: object | None = field(default=None, repr=False, compare=False)    # the optimizer `size_eps` sized for
    # its unsettled reasons (`size_eps`, `_steps_hold`), dropped by a copy for another (`eps_sized_for`)
    eps_unsettled: tuple[str, ...] = field(default=(), repr=False, compare=False)
    # each stepped parameter's optimizer contract (`contract.update_contract`), recorded by `derive_for` (and its order
    # points, `exchange.order_point`) only: what `parameterize` renders and `param_groups` executes against; None:
    # derived without an optimizer's update reads
    contract: Mapping[str, Contract] | None = field(default=None, repr=False, compare=False)
    # the inputs ops read against an O(1) scale of their own (`rules._regime`), which `regimes` checks, and (built on
    # first use, `desiderata`) the requirements beyond stability the final solve enforced where the order violated one
    reads: tuple[Read, ...] | None = None
    exempt: frozenset[str] | None = None    # skip own-update enforcement only, not the total
    attained_compared: frozenset[str] | None = None    # `Build.attained_compared` (`lazy` reads them so)
    # by desideratum, the axes and joint rays where it bound: on one whose enforced solution was kept, the rule
    # variables dropping it moves (`_bound_by`); on an axis at the order's point, those it moved in an order choice's
    # probe (`_solve_rows`' ``probe``)
    enforced: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # by desideratum, the rules (a parameter, or a param-less multiplier's tensor) where it bound: they rest on its
    # open and failed members (`_decide_desiderata`)
    bound: dict[str, tuple[str, ...]] = field(default_factory=dict)
    # the joint rays' binding records (`_couplings`), until `_at_returned_rules` commits them to ``enforced``
    ray_binding: list[RayBinding] = field(default_factory=list, repr=False, compare=False)
    coupled_unmet: dict[str, str] = field(default_factory=dict)  # ray (an axis or sampled) -> why enforcement failed
    desiderata_conflicts: dict[str, DesiderataConflict] = field(default_factory=dict)  # rays stability makes infeasible
    open_rays: frozenset[str] = frozenset()  # the order meets the upper bounds but lacks a sufficient witness
    # The actual axis diagnostics, not just their labels: joint boundary samples can have the same labels.
    axis_reports: tuple[frozenset[str], tuple, tuple] = (frozenset(), (), ())
    desiderata_built: tuple[Desideratum, ...] = field(default=(), repr=False, compare=False)
    pruning: Pruning | None = field(default=None, repr=False, compare=False)
    uniqueness_report: object = field(default=None, repr=False, compare=False)
    # Coordinate axes in the LP rows, including those introduced by non-graph inputs.
    solve_axes: frozenset[str] = field(default_factory=frozenset, repr=False)
    certificates: tuple[SolveCertificate | SearchCertificate, ...] = field(default=(), repr=False, compare=False)
    certification: tuple[str, ...] = ()
    unsettled: tuple[str, ...] = ()     # why fixed points were not reached (each also an issue); empty: settled
    # (optimizer, `parts.RowBlockSteps`): the step its sliced parameters' row slices take (None: not derived, `derive`)
    row_steps: tuple | None = field(default=None, repr=False, compare=False)
    # the final solve's held reads whose proof search stopped at MAX_PROOF_FORMS: held at their terms (exact, one more
    # case split each) where a longer search might have proved them non-binding
    proof_forms_capped: tuple[str, ...] = ()
    reach: dict[str, dict] = field(default_factory=dict, repr=False, compare=False)    # `crossover_reach`, by axis
    exchanges: tuple[Exchange, ...] = ()    # the final solve's exchanges fixed at their midpoint (`_order_choices`)
    # the `exchange.Certificate`s showing an exchange's midpoint trains as each order's maximal point (not stated)
    exchange_certificates: tuple[ExchangeCertificate, ...] = ()
    uncertified_exchanges: dict[tuple[str, ...], str] = field(default_factory=dict)    # the others' params -> why
    # the tensors whose non-lazy rows read their identity stream's start change -> the streams (`Build.carried_reads`)
    carried_reads: dict[str, str] = field(default_factory=dict)
    met: dict[str, tuple[str, ...]] = field(default_factory=dict)    # `Build.met` (`_unresolved_meetings`)

    def stated_at(self, op: Op, facts) -> tuple[Stated, ...]:
        """The premises stated at ``op``: its readings left undischarged (`measurable.stated`) but those refuted there,
        and the derived ones its rows' reads logged (`op_stated`)."""
        hooks = tuple(s for s in measurable.stated(op, facts, self.assumptions)
                      if (op.output.name, s.name) not in self.refuted_premises)
        derived = tuple(s for s in self.op_stated.get(op.output.name, ())
                        if (op.output.name, s.name) not in self.refuted_premises)
        return tuple(dict.fromkeys(hooks + derived))

    @cached_property
    def row_floors(self):
        """`measurable.Rows` of this derivation, built once (a shallow copy or a pickle carries the built one)."""
        from .measurable import Rows    # cycle: measurable imports provenance, which imports this module
        return Rows(self)

    @property
    def settled(self) -> bool:
        return not self.unsettled

    @property
    def stepped(self) -> frozenset[str]:
        """The parameters with a step (mu is not None): neither frozen nor unstepped."""
        return frozenset(name for name, r in self.params.items() if r.mu is not None)

    @property
    def copy_sites(self) -> tuple[frozenset[str], frozenset[str]]:
        """`provenance.copy_sum_sites` at its graph, assumptions and zero set."""
        from .provenance import copy_sum_sites, zero_set     # cycle: provenance imports solve
        return copy_sum_sites(self.graph, self.assumptions, zero_set(self))

    @property
    def trained_uses(self) -> frozenset[str]:
        """The output names of the stepped parameters' uses a gradient reaches (`gradient_uses`): the data they see."""
        stepped = self.stepped
        return frozenset(op.output.name for op in self.graph.ops if op.param is not None
                         and op.param.name in stepped and op.output.name in self.gradient_uses)

    @cached_property
    def schedule_exposures(self) -> tuple[dict[str, Exposure], dict[str, str]]:
        """The exposures and gradient-unit refusals shared by all schedules on this derivation."""
        from .sde import exposure_unit_errors, parameter_exposures
        uses = self.trained_uses
        exposures = parameter_exposures(self.graph, uses)
        return exposures, exposure_unit_errors(self, exposures, uses)

    @property
    def dropped(self) -> frozenset[str]:
        """The unstepped parameters `unstepped_graph` drops: zero at init with an identically zero gradient (loss
        invariance or a cut path, e.g. a stop_gradient); a nonzero-init one is kept, frozen."""
        if self.source is None:
            return frozenset()
        return frozenset(self.source.params.keys() - self.graph.params.keys() - self.unreached)

    def ray_refusal(self, rates: Mapping[str, Fraction]) -> Undetermined | None:
        """Why the whole derivation has no reading along this direction."""
        if not self.settled:
            from .sde import Undetermined
            return Undetermined(str(Unsettled(self.unsettled)))
        if refusal := self.outside_domain or _domain_refusal(self.ray_limits, rates):
            return refusal
        return None if self.face_readings is None else self.face_readings.skipped_refusal(rates)

    def _point_along(self, rates: Mapping[str, Fraction]) -> dict[Var, Fraction] | Undetermined:
        if refusal := self.ray_refusal(rates):
            return refusal
        faces = self.face_readings
        return faces._on_admitted_ray(rates) if faces is not None and faces.needs_reading(rates) else {}

    def exponent_at(self, quantity: str, name: str, rates: Mapping[str, Fraction]) -> Fraction | None | Undetermined:
        """Read a tensor exponent or a rule variable on an admitted ray, not an extrapolation from a face."""
        from .sde import Undetermined
        if self.settled and self.outside_domain is None:
            self._validate_rates(rates)
        if quantity in ("sigma", "mu", "alpha"):
            point = self._point_along(rates)
            return point if isinstance(point, Undetermined) else self._coefficient_at(Var(quantity, name), rates, point)
        if refusal := self.ray_refusal(rates):
            return refusal
        source = self
        if self._needs_face(rates):
            # Tensor scales depend on the face's solved steps too, not the product's.
            try:
                source, rates = self._comparison_point(rates)
            except CertificateValidationError:
                raise
            except DerivationError as error:
                return Undetermined(str(error))
        values = source.params if quantity == "param" else getattr(source, quantity)
        if source is not self and name not in values:
            return Undetermined(f"{quantity} of {name} unavailable on the evaluated face")
        scale = values[name].grad if quantity == "param" else values[name]
        return None if scale is None else scale.at(rates)

    def _coefficient_at(self, v: Var, rates: Mapping[str, Fraction], point: Mapping[Var, Fraction]) -> Fraction | None:
        if v in point:
            return point[v]
        scale = self.factors[v.owner] if v.kind == "alpha" else getattr(self.params[v.owner], v.kind)
        return None if scale is None else scale.at(rates)

    def rules_along(self, rates: Mapping[str, Fraction]) -> dict[str, Fraction | None] | Undetermined:
        """The solved rule variables on an admitted ray. Face and point readings are not rendered for execution."""
        from .sde import Undetermined
        point = self._point_along(rates)
        if isinstance(point, Undetermined):
            return point
        variables = [Var(part, name) for name in self.params for part in ("sigma", "mu")]
        variables += [Var("alpha", name) for name in self.factors]
        return {str(v): self._coefficient_at(v, rates, point) for v in variables}

    def unsound_along(self, rates: dict[str, Fraction]) -> dict[tuple[str, str], tuple[Violation, ...]] | Undetermined:
        """`unsound` on the ray ``rates`` (`Mono.at`): only the violations failing there. A stream member's row is every
        layer's, so its violation also counts where the stream's depth grows (an over-approximation: the layers may then
        differ in scale, and a reading over them mixes the first block's with the others')."""
        if refusal := self.ray_refusal(rates):
            return refusal

        def failing(v: Violation) -> bool:
            if v.excess.at(rates) > 0:
                return True
            t = self.graph.tensors.get(v.tensor)
            if t is None or t.producer is None or not _in_stream(t.producer):
                return False
            start = Graph.stream_of(t)
            return primitives.of(start.producer).stream_depth(start.producer).at(rates) > 0

        along = {key: tuple(v for v in rests if failing(v)) for key, rests in self.unsound.items()}
        return {key: rests for key, rests in along.items() if rests}

    def eps_crossovers(self) -> set[tuple[str, str]]:
        """(op, axis) of every op whose floored divisor changes branch along the axis (`_eps_crossovers`)."""
        return {(c.tensor, c.axis) for found in self.crossovers.values() for c in found
                if c.claim == crossover.FLOORED_DIVISOR}

    def crossovers_along(self, axis: str, *, step: int) -> dict[tuple[str, str], tuple[Crossover, ...]]:
        """`crossovers` along ``axis`` that bound a measurement of optimizer step ``step`` (`Crossover.applies`)."""
        along = {key: tuple(c for c in found if c.axis == axis and c.applies(step))
                 for key, found in self.crossovers.items()}
        return {key: found for key, found in along.items() if found}

    def crossed_along(self, axis: str, ratios: Sequence[float], *, step: int,
                      tolerance: float | None = None) -> dict[tuple[str, str], tuple[Crossover, ...]]:
        """The crossovers along ``axis`` a measurement of optimizer step ``step`` over ``ratios`` crosses
        (`crossovers_along`, `Crossover.crossed_by` at slope ``tolerance``): there the row's derived exponent does not
        hold, so it bounds nothing over them. A law's location is its build's (`Crossover.held`): the measurement is
        taken to hold that build (`validate._held_located` reads it unknown at another)."""
        lowest, widest = min(ratios), max(ratios)
        along = {key: tuple(c for c in found if c.crossed_by(lowest, widest, tolerance))
                 for key, found in self.crossovers_along(axis, step=step).items()}
        return {key: found for key, found in along.items() if found}

    def coherence_bands(self) -> list[str]:
        """The bands along experts where a routed member's sign gain grows (`route.coherence_bands` of each parameter
        tensor's own change-row crossovers)."""
        return coherence_bands(c for (quantity, tensor), found in self.crossovers.items() if quantity == "delta"
                               for c in found if c.tensor == tensor)

    def crossover_reach(self, axis: str) -> dict[tuple[str, str], tuple[crossover.Reach, ...]]:
        """By forward or change row, the probed crossovers along ``axis`` that move its slope and how (`_reach`)."""
        if axis not in self.reach:
            from .provenance import scoped, zero_set     # cycle: provenance imports solve
            with scoped(zero_set(self)), structural.scope():   # every probe reads the same init provenance and terms
                self.reach[axis] = _reach(self, axis)
        return self.reach[axis]

    @property
    def unresolved(self) -> list[str]:
        """Its issues but the `NotMaximal` ones, whose rules are sound below their maximum."""
        return [issue for issue in self.issues if not isinstance(issue, NotMaximal)]

    def trained(self, name: str) -> Mono:
        """A tensor's scale in training: its init scale or its change per step, whichever is larger."""
        return mono_max([self.forward[name]] + [v for v in (self.delta[name],) if v is not None])

    def noise_ratio(self) -> dict[str, Mono]:
        """Noise-to-signal exponent of every tensor the noise reaches: its noise minus its trained scale. 0: the
        noise is a Theta(1) part of the tensor (its effect does not vanish); negative: it fades with scale."""
        return {t: n - self.trained(t) for t, n in self.noise.items() if n is not None}

    def vanishing(self) -> dict[str, Mono]:
        """Tensors that go to zero with scale at init (fine for logits, suspicious elsewhere)."""
        return {t: s for t, s in self.forward.items() if s != ONE and s.le(ONE)}

    def lazy(self, weights: dict[str, Fraction] | None = None,
             reported: bool = False) -> dict[str, Mono | RayScale | None]:
        """Computed tensors that do not learn: their change per step is small relative to their
        natural scale (their init scale, capped at 1), either in total or in the part caused
        by parameter updates (the layer is then asymptotically linear in its parameters,
        CompleteP's "lazy" regime), as their non-lazy rows compare them (`_lazy_change`). Entries: the offending
        change. ``weights``: compared along that ray (axis -> rate), not on every axis. ``reported``: those the
        non-lazy desideratum enforces (`unmet`, `desiderata.violates`): an exempt member's own
        update is diagnostic only. Its total change is still required."""
        self._require_comparison_point()
        if weights is not None:
            point, rates = self._comparison_point(weights)
            if point is not self:
                return {t.name: RayScale.projected(bad[0], weights) for t in point._learning()
                        if (bad := point._lazy_change(t.name, rates, reported=reported))}
        self._structure()
        return {t.name: found[0] for t in self._learning() if (found := self._lazy_change(t.name, weights,
                                                                                          reported=reported))}

    def _lazy_change(self, name: str, weights: dict[str, Fraction] | None = None, attained: bool = False,
                     reported: bool = False) -> Annotated[tuple[Mono | RayScale | None, ...], Record]:
        """``(change,)``: the change ``name``'s non-lazy comparison finds below its natural scale (None: no such
        change), else ``()``. Compare the whole change, then the own channels with their budget. Only an upper
        bound below the target proves laziness. With ``attained`` also check the witness, to identify open rows.
        ``reported``: an `exempt` tensor's whole change alone (exemption waives the part's comparison, never a proved
        laziness). ``weights``: along that ray (axis -> rate), not on every axis."""
        for _, change, _ in self._change_shortages(name, weights, attained, reported):
            return (change,)
        return ()

    def _change_shortages(self, name, weights=None, attained=False, reported=False):
        """One shortfall per comparison with the evidence and budget it actually used."""
        self._require_comparison_point()
        if self.delta[name] is None:
            return    # a function of the inputs only: no parameter can change it
        yield from _shortages(self.forward[name].min(ONE), self._change_bounds(name, reported), weights, attained,
                              self)
        if weights is None and self.face_readings is not None:
            key = non_lazy_tensor(name).name
            for rates, members in self._face_samples.values():
                if key in members:
                    m = members[key]
                    bounds = m.comparisons[:1] if reported and name in self.exempt else m.comparisons
                    for part, change, gain in _shortages(m.target, bounds, {"t": Fraction(1)}, attained):
                        scale = None if change is None else RayScale.projected(change, rates)
                        yield part, scale, gain if gain == ONE else RayScale.projected(gain, rates)

    def desiderata_at(self, rates: Mapping[str, Fraction]) -> dict[str, str]:
        """Each enabled member on this ray: failed even at the upper bound, open, or witnessed
        under its premises. Unlike open_rays (a search diagnostic), this works at evaluated points too.
        Includes own-update diagnostics even when they are exempt from enforcement in unmet().
        Unverified comparisons are undetermined, never a positive or negative verdict."""
        self._check_direction(rates)
        self._structure()
        face = self._face_members(rates)
        return {m.premise.name: m.reading(rates, face) for family in self.assumptions.desiderata
                for m in _members(self.graph, self, family)}

    def _require_comparison_point(self):
        """Neither an excluded axis (no solve) nor a last iterate has usable comparison scales."""
        if self.outside_domain is not None:
            raise DerivationError(str(self.outside_domain))
        _settled(self, False)

    def _validate_rates(self, rates):
        if (not rates or not any(rates.values()) or set(rates) - self._comparison_axes
                or any(not isinstance(rate, (int, Fraction)) or rate < 0 for rate in rates.values())):
            raise ValueError("expected a nonzero nonnegative rational direction on the scaling axes")

    def _check_direction(self, rates):
        self._require_comparison_point()
        self._validate_rates(rates)
        if refusal := self.ray_refusal(rates):
            raise DerivationError(str(refusal))

    def _needs_face(self, rates):
        return self.face_readings is not None and self.face_readings.needs_reading(rates)

    def _comparison_point(self, rates):
        """One reading for all weighted queries. An unavailable face is not the product."""
        self._check_direction(rates)
        if not self._needs_face(rates):
            return self, rates

        def replay():
            from .sde import Undetermined
            point = self._point_along(rates)
            if isinstance(point, Undetermined) or not point:
                raise DerivationError(f"no evaluated joint reading on {ray_label(rates)}: {point}")
            _, _, evaluate = _ray_evaluator(self, dict(rates))
            try:
                return evaluate(point)[0]
            except KeyError as error:
                raise DerivationError(f"incomplete certified point on {ray_label(rates)}: {error}") from error

        point = rule_memo.once(("face point", id(self), tuple(sorted(rates.items()))), self, replay)
        return point, {"t": Fraction(1)}

    def _face_members(self, rates):
        """A missing replay (empty) is distinct from a product reading (None)."""
        if not self._needs_face(rates):
            return None
        try:
            point, _ = self._comparison_point(rates)
        except CertificateValidationError:
            raise
        except DerivationError:
            return {}    # every member undetermined
        return {m.premise.name: m for family in DESIDERATA
                for m in _members(point.graph, point, family, diagnostics=True)}

    def _atlas_proposals(self, atlas):
        """Search the comparisons evaluated on this atlas's *rule envelopes*. These
        are proposals only: the projected graph, assumptions and branch choices may
        differ. Only the point replay in _face_samples can establish a failure."""
        if not core_available():
            return
        def covered(var):
            if var not in atlas._rules:
                raise DerivationError(f"the atlas has no rule envelope for {var}")
            return atlas._rules[var]

        try:
            point = _replay_rules(self, self.graph, self.assumptions, self.reads, covered, lambda value: value)[0]
            seen = set()
            for family in DESIDERATA:
                for m in _members(point.graph, point, family, diagnostics=True):
                    for _, upper, _, gain in m.comparisons:
                        key = m.target, upper + gain
                        if key in seen:
                            continue
                        seen.add(key)
                        if core_le(*key) is True:
                            continue
                        try:
                            rates = _propose_ray(self, (), (key[0] - key[1],), face=atlas.axes)
                        except (Inexact, ScaleTooComplex):
                            continue
                        if rates and self._needs_face(rates):
                            yield rates
        except CertificateValidationError:
            raise
        except DerivationError:
            return      # missing coverage never licenses an unrestricted premise

    def _face_obligations(self):
        """Independent point solves have no verified all-ray member coverage.
        Keep each obligation at its site, but not as a global fallback on the wire."""
        if self.face_readings is None:
            return {}
        sites = {nondegenerate_read(r.tensor, r.op, r.input_index, r.what).name: r.op
                 for r in self.reads if r.enforced}
        sites.update((non_lazy_tensor(t.name).name, t.name) for t in self._learning())
        return sites

    @cached_property
    def _face_samples(self):
        """Admitted diagonals, returned samples and candidate shortfalls from the actual atlases.
        Store only comparison scales, not a projected graph per ray. These are witnesses, not a
        claim that the samples cover the entire domain."""
        faces = self.face_readings
        candidates = [face.axes for face in faces.atlases]
        for component in faces.components:
            candidates.extend(_admitted_faces(self.ray_limits, sorted(component)))
            candidates.extend(itertools.combinations(sorted(component), 2))
        directions = [dict.fromkeys(axes, Fraction(1)) for axes in candidates]
        directions.extend(c.weights for c in self.certificates if c.point and c.weights)
        for atlas in faces.atlases:
            directions.extend(self._atlas_proposals(atlas))
        unique = {}
        for w in directions:
            if self._needs_face(w) and not self.ray_refusal(w):
                unique.setdefault(ray_label(w), w)
        return {label: (w, self._face_members(w)) for label, w in unique.items()}

    def _admitted_failure(self, target, value, *, reporting=False):
        """An actual shortfall in the rule domain. An excluded witness is not a failure, nor does
        it rule out an admitted one. No proposal means no reportable refutation, not a proof."""
        rates = core_witness(target, value)
        if rates is CORE_UNKNOWN:
            return None
        if not rates or not (self.ray_refusal(rates) or self._needs_face(rates)):
            return rates
        try:
            candidate = _propose_ray(self, (), (target - value,))
        except (Inexact, ScaleTooComplex):
            if reporting:
                raise
            candidate = None
        if candidate and _projected_le(target, value, candidate) is False:
            return candidate
        # The auxiliary search does not supersede the finite, independently checked
        # witnesses used for the member decisions. Faces have their own replay.
        return next((w for w in self._comparison_rays() if not self.ray_refusal(w) and not self._needs_face(w)
                     and _projected_le(target, value, w) is False), None)

    def _comparison_rays(self):
        axes = self._comparison_axes
        for axis in sorted(axes):
            yield {axis: Fraction(1)}
        if axes:
            yield dict.fromkeys(axes, Fraction(1))
        yield from (c.weights for c in self.certificates if c.point and c.weights)

    @cached_property
    def _comparison_axes(self):
        # Even a parameter unrelated to this member can introduce an axis on which its terms tie.
        axes = self.graph.scaling_axes
        for scales in self.scales.values():
            for value in (scales.sigma, scales.mu, scales.grown):
                if value is not None:
                    axes.update(value.axes)
        for cert in self.certificates:
            axes.update(cert.weights)
        # Joint solves can introduce a coordinate absent from a constant product.
        if self.face_readings is not None:
            for component in self.face_readings.components:
                axes.update(component)
            for atlas in self.face_readings.atlases:
                axes.update(atlas.axes)
            for pair in self.face_readings.skipped_diagonals:
                axes.update(pair)
        for readings in (self.evaluated_factors, self.factors, self.forward, self.delta, self.own,
                         self.attained_delta, self.attained_own):
            for value in readings.values():
                if value is not None:
                    axes.update(value.axes)
        return frozenset(axes)

    def _change_bounds(self, name, reported=False):
        """Bounds and gain for each independent non-lazy comparison. Only own updates have a depth budget."""
        yield "total", self.delta[name], self.attained_delta.get(name), ONE
        if self.own[name] is not None and not (reported and name in self.exempt):
            yield "own", self.own[name], self.attained_own.get(name), self._own_budget(name)

    def _learning(self) -> list[Tensor]:
        """The tensors the non-lazy desideratum reads: every computed one outside the streams (`_in_stream`)."""
        return [t for t in self.graph.tensors.values() if t.producer is not None and not _in_stream(t.producer)]

    @cached_property
    def _own_budgets(self):
        from .roles import stream_maps
        maps = stream_maps(self.graph)
        return {op.output.name: _own_budget(op, maps) for op in self.graph.ops}

    def _own_budget(self, name: str) -> Mono:
        return self._own_budgets[name]

    def uncancelled_non_lazy(self) -> list[str]:
        """Retain noncancellation for each comparison relying on a witness beside an unattained remainder.
        Strict separation on just the axes the two powers mention does not discharge it on other rays."""
        self._require_comparison_point()
        self._structure()
        return [t.name for t in self._learning() if self.delta[t.name] is not None
                and (self.face_readings is not None or
                     (self.unattained_delta.get(t.name) is not None and
                      any(change is not None for _, _, change, _ in self._change_bounds(t.name))))]


# ----- building the linear program ------------------------------------------------------------

class _Channels:
    """Shared by both contexts: the current change channel, terms emitted to others and the tensors' deviations from
    their copies' symmetric point (`copies`)."""
    channel = Channel.SHARED
    deviation_axis = None          # the copy axis a `Channel.DEVIATION` call propagates along
    tied = False                   # a tied parameter's update read as its own copy deviation (`copies.trained_terms`)
    requirements_only = False      # a rule call whose terms are discarded (`_forward_with_trained_stream`)
    checking = True                # whether rules' requirements are imposed (`_forward_with_trained_stream`)
    emitted: dict[str, list]
    deviations: dict

    def domain(self, op, xs, p, quantity, activations=None):
        """The LP imposes forward requirements in its forward rows; evaluation checks each concrete reading."""

    def emit(self, channel: Channel, term) -> None:
        self.emitted[channel].append(term)

    @contextmanager
    def rule(self, op: Op, quantity: str, kept_as: str | None = None):
        """Attribution of failing requirements to op's rule: only evaluation records it (`_EvalContext`)."""
        yield

    def deviation(self, t: Tensor, axis: str):
        """Terms of t's trained deviation from its copies' symmetric point along ``axis`` ([] for exact copies), or None
        for a tensor off that copy flow (it is its own deviation)."""
        if (t, axis) not in self.deviations:
            return None
        value = self.deviations[(t, axis)]
        return [] if value is None else [value]


def _blurred(op: Op) -> dict[Tensor, dict]:
    """The operands part of whose change ``op`` absorbs, unless it absorbs every change (`absorption.refresh`): its
    attained change is read without them, its own non-laziness left open."""
    absorbed = op.attrs.get("absorbed", {})
    return {} if op.attrs.get("silent") else {t: NO_CHANGE for t in op.inputs if t.name in absorbed}


def _delta_terms(op: Op, xs: list, change: dict, live, frozen, ctx) -> dict[str, list]:
    """Delta terms of op's output in every channel, from its operands' (`rules.operands`) scales ``xs`` and changes;
    parameters are live only in "shared". An op that absorbs every change reaching it (`absorption`) has none."""
    ctx.emitted = {c: [] for c in CHANNELS}
    if op.attrs.get("silent"):
        return {c: [] for c in CHANNELS}
    terms = {}
    operands = rules.operands(op)
    for c in CHANNELS:
        ctx.channel = c
        terms[c] = rule_delta(op, xs, [change[t][c] for t in operands], live if c == Channel.SHARED else frozen, ctx)
    return {c: [ctx.sound(t) for t in terms[c] + ctx.emitted[c]] for c in CHANNELS}


_formal_axes: ContextVar[frozenset[str]] = ContextVar("_formal_axes", default=frozenset())     # `formal`


@contextmanager
def formal(axes):
    """A build swept along ``axes`` (`exponents.swept`: each branch reading them answers alike at every value of them).
    `_LPContext.saturate` and `_proved` run unswept but decide by `_proof`, checked along ``axes``: their other side
    (an exact minimum, a read held at its terms) is exact anywhere, and their unswept dedup only renames variables."""
    token = _formal_axes.set(frozenset(axes))
    try:
        with swept(axes):
            yield
    finally:
        _formal_axes.reset(token)


def _formal_choice(method):
    """``method`` unswept along a `formal` build's axes, but for its `_proof`s."""
    @wraps(method)
    def run(*args, **kwargs):
        axes = _formal_axes.get()
        if not axes:
            return method(*args, **kwargs)
        with unswept(axes):
            return method(*args, **kwargs)
    return run


def _proof(expr: Affine, uncapped=frozenset()) -> bool:
    """`nonpositive`, in a `formal` build only where it holds at every value of its axes (swept: a true comparison
    holds on every ray of them; an answer that can differ between their values is no proof)."""
    axes = _formal_axes.get()
    if not axes:
        return nonpositive(expr, uncapped=uncapped)
    try:
        with swept(axes):
            return nonpositive(expr, uncapped=uncapped)
    except NotUniform:
        return False


def rule_forward(op: Op, xs: list, p, ctx, phase: str = "forward") -> list:
    """`rules.forward`, logged under ``phase`` where ``ctx`` is an LP context and a `row_log` is live."""
    log = _row_log.get()
    if isinstance(ctx, _EvalContext):
        outer, ctx.in_domain = ctx.in_domain, True
        try:
            return rules.forward(op, xs, p, ctx)
        finally:
            ctx.in_domain = outer
    if log is None or not isinstance(ctx, _LPContext):
        return rules.forward(op, xs, p, ctx)
    return log.called(ctx, op, phase, (xs, None, p), lambda: rules.forward(op, xs, p, ctx), "forward")


def _consume(ctx, op, xs, p, direction, read, *args, activations=None):
    """Concrete rule boundary. A change memo records the same obligation; the LP has its own forward rows."""
    if primitives.of(op).conditional(op):
        # Changes carry their own channel. Cotangents read the ordinary (shared) forward, never
        # whatever channel a preceding delta sweep left in the scratch context.
        outer = ctx.channel
        if direction != "delta":
            ctx.channel = Channel.SHARED
        try:
            ctx.domain(op, xs, p, direction, activations)
        finally:
            ctx.channel = outer
    return read(op, xs, *args)


def rule_delta(op: Op, xs: list, dxs: list, p, ctx) -> list:
    """`rules.delta` in ``ctx``'s channel, logged where ``ctx`` is an LP context and a `row_log` is live."""
    log = _row_log.get()
    if log is None or not isinstance(ctx, _LPContext):
        return _consume(ctx, op, xs, p, "delta", rules.delta, dxs, p, ctx)
    return log.called(ctx, op, str(ctx.channel), (xs, dxs, p), lambda: rules.delta(op, xs, dxs, p, ctx))


class _LPContext(_Channels):
    def __init__(self, assumptions: Assumptions, known: dict[str, Mono]):
        self.assumptions = assumptions
        self.deviations = {}
        self.deviation_parts = {}       # by (tensor, copy axis) its (init, trained) parts (`_deviation_var`)
        self.known = known   # exact forward scales from the previous solve, by tensor name
        self.exact: dict[str, Affine] = {}     # forward scales read positively as exact affine expressions (`sound`)
        # the exact affine forward scales so far (single-term rules on the whole path, witnessed): what a negative
        # read takes
        self.divisors = Divisors()
        self.rows: list[tuple[Affine, str]] = []   # each row means: expr <= 0
        self.disjunctions: list[Desideratum] = []  # the stability case splits of the exact minimums (`minimum`)
        self.minimums: dict[tuple, Affine] = {}
        self.terms: dict[Var, list] = {}       # each upper-bound variable's terms (`_bound_var`)
        self.frozen_terms: set[Var] = set()    # those whose term rows are `Frozen`
        self.term_rows: dict[int, Var] = {}    # the index in `rows` of each term row, and its variable
        self.pieces: dict[Var, tuple] = {}     # each exact minimum's rows below its two pieces (`minimum`)
        self.minimum_rows = self.rows          # where `minimum` puts its rows (the main build's, in a scratch run)
        self.feeds = self.rows                 # the rows its terms bound (the main build's, in an attained re-run)
        # for the op being built: its operands (None outside its forward rule's first call), and the inputs its rule
        # reads against an O(1) scale of its own (`rules._regime`)
        self.operands: tuple[Tensor, ...] | None = None
        self.reads: list[tuple[int | None, str, bool, Mono]] = []
        self.used_known = False        # the rule being built read the previous solve's scales (`sound`)
        self.frozen = False            # rows being added come from such rules
        self.divided: set[str] = set()     # tensors a rule reads negatively (divides by)
        # forward scales read negatively without an exact affine form: held at one of their terms (`build`), so the
        # read is exact, not the previous solve's
        self.held: dict[Var, None] = {}
        self.known_reads: dict[Var, None] = {}   # the variables read at the previous solve's scale (`_known_reads`)
        self.noise_rows: set[int] = set()        # indices in ``rows`` of the noise channels' rows
        self.uncapped: set[Var] = set()    # maxima not constrained to be O(1) (`_bound_var`)
        self.capped: dict[Var, None] = {}   # held reads whose proof search hit MAX_PROOF_FORMS (`_proved`)

    def le(self, expr, bound: Mono, why: str, source: RowSource | None = None, rows: list | None = None) -> None:
        if not isinstance(expr, Affine):
            expr = Affine(expr)
        (self.rows if rows is None else rows).append((expr - bound, Frozen(why) if self.frozen else why))
        if (log := _row_log.get()) is not None:
            log.row(self, source)

    def regime(self, input_index: int | None, what: str, saturates: bool, gain: Mono) -> None:
        if self.operands is None:           # the rule re-read at exact or earlier scales (`build`)
            return
        if input_index is not None and not 0 <= input_index < len(self.operands):
            raise EngineBug(
                f"a rule reads its {what} from input {input_index}, but the op has {len(self.operands)} inputs")
        self.reads.append((input_index, what, saturates, gain))

    def require_le(self, expr, bound: Mono, why: str) -> None:
        if not self.checking:
            return
        used, frozen, self.used_known = self.used_known, self.frozen, False
        expr = self.sound(expr)
        self.frozen = frozen or self.used_known
        self.le(expr, bound, why)
        self.frozen, self.used_known = frozen, used

    def sound(self, expr):
        """``expr`` as an upper bound. A forward scale read negatively takes its exact affine form where every rule on
        its path is single-term (`divisors`), else its variable held at one of its terms (`held`); a trained scale read
        negatively takes the previous solve's (`derive` iterates to the fixed point; the rows are `Frozen`); a change
        read negatively is an error. A forward scale read positively is its ``exact`` affine form where given
        (`build`'s exact-scale terms). A constant (a rule's unit term) is its affine form."""
        if is_mono(expr):
            return Affine(expr)
        if not isinstance(expr, Affine):
            return expr
        expr = self._known_reads(expr)
        return substitute(expr, {v: self.exact[v.owner] for v, _ in expr.coeffs if v.kind == "F" and v.owner in self.exact})

    def _known_reads(self, expr: Affine, hold: bool = True) -> Affine:
        """``expr`` with every forward scale it reads negatively at its exact affine form or, where it has none, its
        variable (held at one of its terms; without ``hold``, the previous solve's), and every trained scale at the
        previous solve's forward scale."""
        exact, held, known = self.read_values(expr, hold)
        self.held.update(dict.fromkeys(held))
        self.used_known = self.used_known or bool(known)
        self.known_reads.update(dict.fromkeys(known))
        self.divided |= {v.owner for v, c in expr.coeffs if c < 0 and _bound(v) and v.kind == "F"}
        return substitute(expr, {**exact, **known})

    def read_values(self, expr: Affine, hold: bool = True) -> tuple[dict, list, dict]:
        """`_known_reads`' values of ``expr``'s negative reads, without its effects: (exact affine forms, the held
        variables, the previous solve's scales)."""
        negative = [v for v, c in expr.coeffs if c < 0 and _bound(v)]
        wrong = [v for v in negative if v.kind not in ("F", "T")]
        if wrong:
            raise DerivationError(f"a rule reads the change {wrong[0]} negatively; the LP has no lower bound for it")
        exact = {v: self.divisors[v.owner].terms[0] for v in negative if v.kind == "F" and v.owner in self.divisors}
        held = [v for v in negative if v.kind == "F" and v not in exact] if hold else []
        known = {v: self.known.get(v.owner, ONE) for v in negative if v not in exact and v not in held}
        return exact, held, known

    @_formal_choice
    def saturate(self, op: Op, x, cap):
        """min(x, cap), which is not linear: x where every feasible point has x <= cap (their difference is a
        nonnegative sum of upper-bound variables, each <= 1, plus a constant <= 1 on every ray), else the exact
        minimum (`minimum`). The negative reads in x take the previous solve's scales where they have no exact affine
        form (`_known_reads` without ``hold``; the rows are `Frozen`): held, each saturation of a stream's norm would
        add a case split per stream tensor."""
        used, frozen, self.used_known = self.used_known, self.frozen, False
        if isinstance(x, Affine):
            x = self._known_reads(x, hold=False)
        if _proof(self._known_reads(Affine(ONE) + x - cap, hold=False), self.uncapped):
            result = x
        else:
            self.frozen = frozen or self.used_known
            result = self.minimum(op, x, cap)
        self.frozen, self.used_known = frozen, used or self.used_known
        return result

    @_formal_choice
    def _proved(self, expr: Affine, read: Var, owner: Var | None) -> bool:
        """Whether ``expr`` <= 0 at every point of the rows (`nonpositive`), with a forward scale it reads negatively
        replaced by any one of its terms, each a lower bound of it (its term rows), except ``owner`` (the variable
        whose term row ``expr`` is: one of its terms is ``expr``'s own, reading ``read`` unheld). Past MAX_PROOF_FORMS
        forms, False and ``read`` is recorded in `capped` (it is then held at its terms: exact, one more case split)."""
        forms, seen = [expr], set()
        while forms and len(seen) < MAX_PROOF_FORMS:
            form = forms.pop()
            if form in seen:
                continue
            seen.add(form)
            if _proof(form, self.uncapped):
                return True
            held = next((v for v, c in form.coeffs if c < 0 and v.kind == "F" and v in self.terms and v != owner),
                        None)
            if held is not None:
                forms += [substitute(form, {held: term if isinstance(term, Affine) else Affine(term)})
                          for term in self.terms[held]]
        if any(form not in seen for form in forms):
            self.capped[read] = None
        return False

    def issue(self, message: str) -> None:
        # Structural diagnostics belong to the concrete derivation, not each intermediate LP build.
        return None

    def minimum(self, op: Op, left, right):
        """min(left, right) exactly: an auxiliary variable below both, and the case split (a stability disjunction)
        that it attains one of them. Shared between the main build and its exact-scale terms (`build`)."""
        pieces = frozenset(Affine(piece) if is_mono(piece) else piece for piece in (left, right))
        key = (op.output.name, self.channel, pieces)
        if key not in self.minimums:
            name = f"{op.output.name}:{self.channel.value}"
            count = sum(1 for other in self.minimums if other[:2] == key[:2])   # distinct pieces, distinct variable
            minimum = Var("M", f"{name}:{count}" if count else name)
            variable = Affine.var(minimum)
            self.minimums[key] = variable
            self.pieces[minimum] = (variable - left, variable - right)
            why = f"saturated change of {op.output.name}"
            self.le(variable - left, ONE, why, rows=self.minimum_rows)
            self.le(variable - right, ONE, why, rows=self.minimum_rows)
            self.disjunctions.append(Desideratum("stability", (left - variable, right - variable), why))
        return self.minimums[key]

    def read_vars(self, term: Affine) -> set[Var]:
        """The variables ``term`` reads, through each exact minimum's pieces."""
        found = set()
        for v, c in term.coeffs:
            if c and v in self.pieces:
                found |= {u for piece in self.pieces[v] for u in self.read_vars(Affine.var(v) - piece) if u != v}
            elif c:
                found.add(v)
        return found

    def factor(self, op: Op):
        fixed = op.factor
        return fixed if fixed is not None else Affine.var(Var("alpha", op.output.name))


MAX_PROOF_FORMS = 64     # term substitutions `_LPContext._proved` tries before it reads a held scale as binding


def substitute(expr: Affine, values: dict) -> Affine:
    """``expr`` with the given variables replaced by the given scales or affine expressions."""
    if not values:
        return expr
    out = Affine._make(expr.const, {v: c for v, c in expr.coeffs if v not in values})
    for v, c in expr.coeffs:
        if v in values:
            out = out + values[v] * c
    return out


def _symbolic_forward(op: Op, concrete: ParamScales | None, a: Assumptions, ctx) -> tuple[list, dict]:
    """The op's forward rule attributed (`attainment.Symbolic`, once per op, assumptions and parameter scales read),
    and the values that put its terms over `_role_terms`' symbolic inputs."""
    kinds = ("sigma", "mu", "grown")
    read = None if concrete is None else tuple(getattr(concrete, kind) is not None for kind in kinds)
    params = None if read is None else ParamScales(*(sym(k) if on else None for k, on in zip(kinds, read)))
    same = rule_memo.token(a)
    found = rule_memo.once(("symbolic forward", op, id(same), read), same,
                           lambda: Symbolic().run(op, "forward", None, a, params, (True,) * len(op.inputs)))
    values = {f"x{name}": Affine.var(Var("F", t.name))
              for name, t in zip(operand_names(op), rules.operands(op), strict=True)}
    values |= {k: Affine.var(Var(k, op.param.name)) for k, on in zip(kinds, read or ()) if on}
    if any(SYM + "factor" in f.term.axes for f in found or ()):
        values["factor"] = ctx.factor(op)
    return found, values


def _symbolic_readings(op: Op, concrete: ParamScales | None, a: Assumptions, ctx, own: Own | None,
                       means: dict | None = None) -> list:
    """`_symbolic_forward`'s (values, attributed terms) of each rule call `_forward` makes: the coherent reading at each
    own scale (input 0's value), the remainder's under the incoherent reading; the writes' identical parts' coherent
    readings (``means``)."""
    found, values = _symbolic_forward(op, concrete, a, ctx)
    if means is not None:
        coherent, at = _symbolic_forward(op, concrete, _one_vector(a, op), ctx)
        return _symbolic_readings(op, concrete, a, ctx, own) + [
            ({**at, **{f"x{i}": part for i, part in zip(means, parts)}}, coherent)
            for parts in itertools.product(*means.values())]
    if own is None:
        return [(values, found)]
    rest, at_input = _symbolic_forward(op, concrete, _incoherent(a, op), ctx)
    return [({**values, "x0": o}, found) for o in own.scales] + [(at_input, rest)]


def _readings_of(role: Affine, readings: list) -> list:
    """The (values, attributed terms) of ``readings`` with a term equal to ``role`` (none: the first, where
    `forward_attained` names what is missing)."""
    return [(values, found) for values, found in readings
            if any(concrete(f.term, values) == role or concrete(f.returned, values) == role for f in found or ())
            ] or readings[:1]


def _role_terms(op: Op, concrete: ParamScales | None, a: Assumptions, known: dict[str, Mono], count: int,
                own: Own | None, means: dict | None, uncapped=frozenset()) -> list[Affine]:
    """The op's forward terms over symbolic inputs and parameter scales (``own``, ``means``: `_forward`'s), to name
    each term's role."""
    name = op.param.name if op.param else None
    ctx = _LPContext(a, known)
    ctx.uncapped = uncapped
    ctx.operands = op.inputs
    param = None if concrete is None else ParamScales(
        *(Affine.var(Var(kind, name)) if getattr(concrete, kind) is not None else None
          for kind in ("sigma", "mu", "grown")))
    terms = _forward(op, [Affine.var(Var("F", t.name)) for t in rules.operands(op)], param, ctx, own, means)
    if len(terms) != count:
        raise EngineBug(f"{op.output.name}: symbolic forward alternatives do not match the scale rule")
    return [term if isinstance(term, Affine) else Affine(term) for term in terms]


def _unattained_divisors(d: Derivation, divided: frozenset[str], alternatives: dict[Tensor, list]) -> frozenset[str]:
    """Divisors whose maximal forward envelope has no attained alternative in some region; records the attained
    envelopes it finds (`Derivation.attained_forward`)."""
    attained = {t.name: d.forward[t.name] for t in d.graph.tensors.values() if t.producer is None}
    trained_streams = _trained_stream_reads(d.graph, d)

    def value(variable: Var, use_attained: bool):
        if variable.kind == "T" and variable.owner in trained_streams:
            return trained_streams[variable.owner]
        if variable.kind == "F":
            return attained[variable.owner] if use_attained else d.forward[variable.owner]
        if variable.kind == "alpha":
            return d.evaluated_factors[variable.owner]
        if variable.kind in ("sigma", "mu", "grown"):
            source = d.scales[variable.owner] if variable.kind == "grown" else d.params[variable.owner]
            scale = getattr(source, variable.kind)
            if scale is None:     # the symbolic pass only names scales the concrete rule read, so a parameter has them
                raise EngineBug(f"forward alternative reads absent {variable}")
            return scale
        raise EngineBug(f"forward alternative reads unsupported {variable}")

    for op in d.graph.ops:
        if op.output not in alternatives:
            continue
        all_terms = []
        attained_terms = []
        for term, locally_attained in alternatives[op.output]:
            all_terms.append(substitute(term, {v: value(v, False) for v, _ in term.coeffs}).const)
            dependencies = [v for v, coefficient in term.coeffs if v.kind == "F" and coefficient]
            if (locally_attained and all(v.owner in attained for v in dependencies)
                    and all(attained[v.owner] == d.forward[v.owner]
                            for v, coefficient in term.coeffs if v.kind == "F" and coefficient < 0)):
                attained_terms.append(substitute(term, {v: value(v, True) for v, _ in term.coeffs}).const)
        full = mono_max(all_terms)
        if full != d.forward[op.output.name]:
            raise EngineBug(f"forward alternatives for {op.output.name} do not reproduce its derived scale")
        if attained_terms:
            attained[op.output.name] = mono_max(attained_terms)
    d.attained_forward = attained
    return frozenset(name for name in divided if attained.get(name) != d.forward[name])


# upper-bound variables (each <= 1 by its own row unless in `uncapped`): forward, trained, stream change,
# copy deviation (and its init and trained parts), and per-channel change, attained change and noise
BOUND_KINDS = frozenset({"F", "T", "S", "Sprop", "V", "Vi", "Vt", *(k + c for k in "DAN" for c in Channel)})


def _bound(v: Var) -> bool:
    """Whether an LP variable is an upper-bound variable, not a parameter's exponent, a multiplier or an exact minimum
    (`_LPContext.minimum`, which has no upper bound of its own)."""
    if v.kind in BOUND_KINDS:
        return True
    if v.kind in ("sigma", "mu", "alpha", "M"):
        return False
    raise ValueError(f"unknown LP variable kind {v.kind!r}")


def nonpositive(expr: Affine, minus: Affine | None = None, *, uncapped=frozenset()) -> bool:
    """Whether ``expr`` (minus ``minus``) <= 0 at every point of the rows on every ray: a nonnegative sum of upper-bound
    variables with a unit cap plus a constant <= 1. Read off the coefficients, without building the difference."""
    rest = dict(minus.coeffs) if minus is not None else {}
    for v, c in expr.coeffs:
        difference = c - rest.pop(v, 0)
        if difference < 0 or (difference > 0 and (v in uncapped or not _bound(v))):
            return False
    const = expr.const if minus is None else expr.const + -minus.const
    return all(c < 0 and v not in uncapped and _bound(v) for v, c in rest.items()) and const.le(ONE)


def _pruned(desiderata: list[Desideratum], uncapped=frozenset()) -> Pruning:
    """The desiderata without what changes no feasible point (so neither the union of polyhedra nor its lexicographic
    maximum): an alternative another alternative of the same desideratum implies (b <= a everywhere, so a <= 0 gives
    b <= 0: a adds no point), a desideratum one of whose alternatives every point satisfies, and a desideratum another
    one implies (each of the other's alternatives implies one of its own)."""
    def implies(a: Affine, b: Affine) -> bool:
        return nonpositive(b, a, uncapped=uncapped)

    current = list(desiderata)
    steps = []
    position = 0
    while position < len(current):
        d = current[position]
        alternatives = list(d.alternatives)
        seen = []
        index = 0
        while index < len(alternatives):
            alternative = alternatives[index]
            if alternative in seen:
                del alternatives[index]
                replacement = replace(d, alternatives=tuple(alternatives))
                steps.append(PruningStep("duplicate", position, d, replacement, ((alternative, alternative),)))
                current[position] = replacement
                d = replacement
            else:
                seen.append(alternative)
                index += 1
        for a in list(alternatives):
            target = next((b for b in alternatives if b != a and implies(a, b)), None)
            if target is not None:
                replacement = replace(d, alternatives=tuple(x for x in alternatives if x != a))
                steps.append(PruningStep("alternative", position, d, replacement, ((a, target),)))
                current[position] = replacement
                d = replacement
                alternatives.remove(a)
        always = next((a for a in alternatives if nonpositive(a, uncapped=uncapped)), None)
        if always is not None:
            steps.append(PruningStep("always", position, d, None, ((None, always),)))
            del current[position]
        else:
            position += 1
    # `implies` needs equal coefficients off the upper-bound variables, and x's positive variables among y's: compare
    # those first (cheap, exact)
    signatures = {id(d): frozenset(tuple((v, c) for v, c in a.coeffs if not _bound(v)) for a in d.alternatives)
                  for d in current}
    positive = {id(d): frozenset(v for a in d.alternatives for v, c in a.coeffs if c > 0) for d in current}
    support = {id(d): frozenset(v for a in d.alternatives for v, _ in a.coeffs) for d in current}
    position = 0
    while position < len(current):
        d = current[position]
        witness = next((e for e in current if e is not d and positive[id(e)] <= support[id(d)]
                        and signatures[id(e)] <= signatures[id(d)]
                        and all(any(implies(x, y) for y in d.alternatives) for x in e.alternatives)), None)
        if witness is not None:
            pairs = tuple((x, next(y for y in d.alternatives if implies(x, y))) for x in witness.alternatives)
            steps.append(PruningStep("desideratum", position, d, witness, pairs))
            del current[position]
        else:
            position += 1
    return Pruning(tuple(desiderata), tuple(current), tuple(steps))


def _bound_var(ctx: _LPContext, terms: list, var: Var, target_why: str, kind: str = "term", capped: bool = True):
    """An upper-bound variable for max(terms), itself required to be <= 1 where ``capped``; ``kind``: its term rows'
    `RowSource`."""
    if not terms:
        return None
    v = Affine.var(var)
    if var in ctx.terms:      # a second term list would leave the first's rows unsplit
        raise EngineBug(f"{var} is bound twice")
    ctx.terms[var] = terms
    if ctx.frozen:
        ctx.frozen_terms.add(var)
    for term in terms:
        ctx.term_rows[len(ctx.rows)] = var          # the index of the one row `le` appends next
        ctx.le(term - v, ONE, f"term of {var}", RowSource(kind, var))
    if capped:
        ctx.le(v, ONE, target_why, RowSource("bound", var))
    else:
        ctx.uncapped.add(var)
    return v


def _forward_paths(op: Op, terms: list[Affine], paths_of: dict[Tensor, list[Affine]]) -> list[Affine]:
    """Expand only maxima that coexist in one primitive forward term: of the tensors it reads (its inputs, or the
    upstream ones an own-row term reads, `_own_scales`), from ``paths_of``."""
    alternatives = []
    by_name = {tensor.name: paths for tensor, paths in paths_of.items()}
    for term in terms:
        if is_mono(term):
            term = Affine(term)
        base = Affine(term.const, tuple((var, coefficient) for var, coefficient in term.coeffs if var.kind != "F"))
        paths = [base]
        for var, coefficient in term.coeffs:
            if var.kind != "F":
                continue
            if var.owner not in by_name:
                raise EngineBug(
                    f"{op.kind} op {op.output.name!r} has forward term referring to unknown tensor {var.owner!r}")
            # a negative read is a min of its alternatives: its upper-bound variable is the lower bound kept
            reads = by_name[var.owner] if coefficient > 0 else [Affine.var(var)]
            paths = [path + coefficient * alternative for path in paths for alternative in reads]
        alternatives.extend(paths)
    return list(dict.fromkeys(alternatives))


def _imposed_ancestors(graph: Graph) -> set[Tensor]:
    """Tensors whose exact forward alternatives feed an imposed-scale input."""
    roots = (op.inputs[index] for op in graph.ops for index in op.attrs.get("imposed_scale_inputs", ()))
    needed = set(roots)
    todo = list(needed)
    while todo:
        tensor = todo.pop()
        if tensor.producer is None:
            continue
        for input_tensor in tensor.producer.inputs:
            if input_tensor not in needed:
                needed.add(input_tensor)
                todo.append(input_tensor)
    return needed


def _unattained(graph: Graph, zero: set[str], a: Assumptions, structure: InitStructure | None = None) -> Unattained:
    """`attainment.Unattained` on ``structure``, else the init structure at ``zero``, built where a gate reads it (one
    per graph, zero set and assumptions within a `rule_memo` scope)."""
    if structure is not None:
        return Unattained(graph, lambda: structure)
    held, frozen = rule_memo.token(a), frozenset(zero)
    return rule_memo.once(("unattained", graph, frozen, id(held)), (graph, held),
                          lambda: Unattained(graph, cache(lambda: _init_structure(graph, frozen, a))))


def _claimed(unattained: Unattained, op: Op, used, direction: str) -> dict[int, tuple[str, ...]]:
    """`Unattained.inputs` of a ``direction`` rule call at op, each with the names of the claims cutting it."""
    found: dict[int, tuple[str, ...]] = {}
    for claim in dict.fromkeys(used):        # (a claim's hash reads all its terms)
        for i in unattained.inputs(op, [claim], direction):
            found[i] = found.get(i, ()) + (claim.name,)
    return found


def unattained_reasons(d: Derivation, name: str) -> tuple[str, ...]:
    """What leaves parameter ``name``'s gradient only an upper bound (`unattained_paths` under ``d``'s zero-initialised
    parameters, as `_attained_by_order`): the claims whose unattained readings (`attainment.Unattained`), or the
    coherent copy sums, cut its own use or an edge downstream of it. Empty where only the order refinement does
    (`_attained_by_order`)."""
    from .provenance import zero_set     # cycle: provenance imports solve
    graph = d.graph
    with _scoped(zero_set(d)):
        why = unattained_paths(graph, d.assumptions, {n for n in graph.params if _zero_init(d.scales.get(n))}).why
    ops = {id(op): op for op in graph.ops}
    own = [op for op in graph.ops if op.param is not None and op.param.name == name]
    below = {op.output for op in own}
    for op in graph.ops:        # in order: what the parameter's outputs reach
        if any(t in below for t in op.inputs):
            below.add(op.output)
    found = [reason for op in own for reason in why.get(op.output.name, ())]
    found += [reason for key, reasons in why.items() if isinstance(key, tuple)
              and ops[key[0]].inputs[key[1]] in below for reason in reasons]
    return tuple(dict.fromkeys(found))


def unattained_gradients(graph: Graph, a: Assumptions, zero: set[str]) -> tuple[set[str], set[Tensor]]:
    """The parameters and tensors whose gradient is only an upper bound by the graph's structure, so that a parameter's
    update (`Param.mu`) is not attained at its scale: no attained path reaches them (`unattained_paths`). The solve
    reads this; an evaluation also refines it by order (`_attained_by_order`: an attained path below the bound's order
    does not attain it)."""
    paths = unattained_paths(graph, a, zero)
    return set(paths.weak), set(paths.tensors)


class UnattainedPaths(NamedTuple):
    """`unattained_paths`' result."""
    weak: frozenset[str]                    # parameters no attained path reaches
    tensors: frozenset[Tensor]              # tensors no attained path reaches
    unwitnessed: frozenset[str]             # parameters no witnessed part of any order reaches (`_attained_by_order`)
    unreached: frozenset[Tensor]            # tensors no witnessed part of any order reaches
    edges: frozenset[tuple[int, int]]       # unattained edges (id(op), input index)
    uses: frozenset[str]                    # unattained uses, by output name
    uncounted: frozenset[tuple[int, int]]   # edges unattained or gradient-free other than by a `Claim.unattained` claim
    typed_edges: frozenset[tuple[int, int]]  # edges cut by a claim reading alone: their witnessed part passes
    typed_uses: frozenset[str]              # uses cut by a claim reading alone: their witnessed part counts
    zeroed: frozenset[tuple[int, int]]      # edges a weight zero at init passes no gradient through
    # what cuts each edge (id(op), input index) or use (output name): its claims' names, or a coherent copy sum (a
    # zero-init weight's grown-only edge names none)
    why: dict


def unattained_paths(graph: Graph, a: Assumptions, zero: set[str]) -> UnattainedPaths:
    """Where no attained path reaches (`UnattainedPaths`; its parameter and tensor sets only where a gradient does,
    `onset.gradient_reach`). An edge
    (consumer, input) is unattained where the consumer's backward result for that input reads an unattained claim
    (`attainment.Unattained.inputs`) or a sum over copies read coherent as a bound (`provenance.bounded_copy_sums`: an
    expand's input); a use where its `param_activation` reads either (a broadcast parameter's own gradient). A gradient
    is reached by an attained path if some path from the loss to it passes no unattained edge; a zero-init weight's
    input edge is unattained where only its grown part passes a gradient. Which claims a rule reads does not depend on
    the scale values, so they are evaluated at O(1). An UPPER claim's unattained terms cut the inputs their roles name;
    a primitive that reads a `Claim.unattained` claim for one input only says so in `Primitive.unattained_inputs`. Once
    per graph, assumptions (`rule_memo.token`), zero set and enclosing `provenance.memoized` zero set (the copy sums'
    verdicts read it) within a `rule_memo` scope."""
    from .provenance import memoized_state, zero_params     # the copy sums' verdicts read the enclosing zero set
    same, state = rule_memo.token(a), memoized_state()
    held = zero_params(graph, {} if state is None else state["init"])
    return rule_memo.once(("unattained gradients", graph, id(same), frozenset(zero), held), same,
                          lambda: _unattained_paths_of(graph, a, zero))


def copy_cut_sites(graph: Graph, a: Assumptions) -> tuple[set[str], set[str]]:
    """The ops (by output name) whose coherent sum over copies not identical (over depth or not, a training-built common
    part included) is a bound: an expand's or a use's members' sum over its input's gradient, and a parameter use's
    own gradient."""
    bounded = bounded_copy_sums(graph, a)
    inputs = {c.site for c in bounded if sum_kind(graph, c) != "use"}
    own = {c.site for c in bounded if c.site not in inputs} | {
        c.site for c in _depth_copy_sums(graph, a) if c.bound or c.common and a.gradient_scale == GradientScale.TRAINING}
    return inputs, own


def _unattained_paths_of(graph: Graph, a: Assumptions, zero: set[str]) -> UnattainedPaths:
    from .onset import gradient_reach         # cycle: onset imports solve
    attained: set[Tensor] = set(graph.loss_inputs)
    reached: set[Tensor] = set(graph.loss_inputs)
    strong: set[str] = set()
    witnessed: set[str] = set()
    edges: set[tuple[int, int]] = set()
    zeroed: set[tuple[int, int]] = set()
    uses: set[str] = set()
    uncounted: set[tuple[int, int]] = set()
    typed_edges: set[tuple[int, int]] = set()
    typed_uses: set[str] = set()
    why: dict = {}
    inputs, own = copy_cut_sites(graph, a)
    unattained = _unattained(graph, zero, a)
    gradients, live_uses = gradient_reach(graph)        # the rest's gradient is identically zero: no bound
    live_tensors = [t for t in graph.tensors.values() if t.name in gradients]
    for op in reversed(graph.ops):
        ones = [ONE] * len(op.inputs)
        p = None
        if op.param is not None:
            p = ParamScales(None if op.param.name in zero else ONE, ONE if op.param.trainable else None, None)
        with claims_used() as used:
            gxs = rules.backward(op, ones, ONE, p, ONE if op.has_factor else None, a)
        summed = op.output.name in inputs           # an expand's, a use's members' sum over its input's gradient
        claimed = _claimed(unattained, op, used, "backward")
        typed = frozenset(claimed)
        copies = (f"a coherent copy sum at {op.output.name}",) if summed or op.output.name in own else ()
        cut = typed | (frozenset(range(len(op.inputs))) if summed else frozenset())
        other = unattained.inputs(op, [claim for claim in used if not claim.unattained], "backward") | (
            cut if summed else frozenset())
        passing = cut
        if not summed:
            # a witnessed part passes: at the whole value on every input it is attained, else whether it reaches the
            # gradient's order is `_attained_by_order`'s
            some, whole = _witnessed(unattained, op, "backward", typed, a)
            passing, cut = cut - some, cut - whole
            typed_edges.update((id(op), i) for i in typed - whole)
        why |= {(id(op), i): claimed.get(i, ()) + (copies if summed else ()) for i in cut}
        if p is not None and p.sigma is None:       # a weight zero at init passes a gradient only once grown
            # a deliberate second backward call (grown=ONE), outside `claims_used`: its claims are not attributed
            grown = rules.backward(op, ones, ONE, replace(p, grown=ONE), ONE if op.has_factor else None, a)
            cut |= {i for i, (gx, gg) in enumerate(zip(gxs, grown)) if gx is None and gg is not None}
        edges |= {(id(op), i) for i in cut}
        uncounted |= {(id(op), i) for i, gx in enumerate(gxs) if i in other or gx is None}
        if op.param is not None and op.param.name in zero:
            zeroed |= {(id(op), i) for i, gx in enumerate(gxs) if gx is None}
        sends = [op.output.name in gradients and not stopped for stopped in backward_cuts(op)[0]]
        attained.update(t for i, (t, gx) in enumerate(zip(op.inputs, gxs))
                        if op.output in attained and sends[i] and i not in cut and gx is not None)
        reached.update(t for i, (t, gx) in enumerate(zip(op.inputs, gxs))
                       if op.output in reached and sends[i] and i not in passing and gx is not None)
        if p is not None:
            with claims_used() as used:
                rules.param_activation(op, ones, a, ONE)
            claimed = _claimed(unattained, op, used, "param_activation")
            typed = frozenset(claimed)
            summed = op.output.name in own
            some, whole = (frozenset(), frozenset()) if summed or not typed else _witnessed(
                unattained, op, "param_activation", {0}, a)
            if summed or (typed and not whole):
                uses.add(op.output.name)
                why[op.output.name] = tuple(dict.fromkeys(name for names in claimed.values() for name in names)) + copies
                if not summed:
                    typed_uses.add(op.output.name)
            elif op.output in attained and op.output.name in live_uses:
                strong.add(op.param.name)
            if not summed and (not typed or some) and op.output in reached and op.output.name in live_uses:
                witnessed.add(op.param.name)
    live = frozenset(op.param.name for op in graph.ops if op.output.name in live_uses)
    return UnattainedPaths(live - strong,
                           frozenset(t for t in live_tensors if t not in attained), live - witnessed,
                           frozenset(t for t in live_tensors if t not in reached), frozenset(edges),
                           frozenset(uses), frozenset(uncounted), frozenset(typed_edges), frozenset(typed_uses),
                           frozenset(zeroed), why)


def _witnessed(unattained: Unattained, op: Op, direction: str, keys, a: Assumptions) -> tuple[frozenset, frozenset]:
    """The ``keys`` (inputs of a backward, 0 for a param_activation) of op's rule call on symbolic inputs (one axis per
    input, gradient, parameter scale and factor) with a witnessed part (`bound_types.typed_run`), and those whose
    witnessed part is the whole value at every input."""
    xs = [sym(f"x{i}") for i in range(len(op.inputs))]
    factor = sym("factor") if op.has_factor else None
    p = None if op.param is None else ParamScales(sym("sigma"), sym("mu"), sym("grown"))

    def run() -> dict:
        if direction == "backward":
            return {i: [] if gx is None else [gx]
                    for i, gx in enumerate(rules.backward(op, xs, sym("g"), p, factor, a))}
        return {0: [rules.param_activation(op, xs, a, factor if factor is not None else ONE)]}
    typed = typed_run(unattained, op, direction, run)
    if typed is None:
        return frozenset(), frozenset()
    some = frozenset(k for k in keys if typed.lo.get(k))
    return some, frozenset(k for k in some if mono_max(typed.lo[k]) == mono_max(typed.hi[k]))


def _cut_edges(graph: Graph, a: Assumptions, zero: set[str]) -> frozenset[tuple[str, int]]:
    """`unattained_paths`' unattained and zero-cut edges by (op output name, input index)."""
    paths = unattained_paths(graph, a, zero)
    names = {id(op): op.output.name for op in graph.ops}
    return frozenset((names[o], i) for o, i in paths.edges | paths.zeroed)


def unproven_edges(graph: Graph) -> frozenset[tuple[int, int]]:
    """The edges (id(op), input index) whose read is unknown (`index_maps.Reads.unknown`: possibly none, no stream's
    branch read): the gradient they send may not reach their input."""
    _, edges = position_reads(graph)
    branch = {key for _, keys in _branch_reads(graph) for key in keys}
    return frozenset(key for key, read in edges.items() if read.unknown and key not in branch)


def _unplaced_tables(graph):
    """Indexed uses with no row witness, or whose pairs can be hidden on the way to or from the table."""
    from .primitives.base import visible_keys
    tables = [op for op in graph.ops if op.param is not None and primitives.of(op).index_map(op).indexed]
    if not tables:
        return ()
    reads, _ = position_reads(graph)
    masked = set()
    for op in reversed(graph.ops):
        prim = primitives.of(op)
        if op.output in masked or prim.index_map(op).mask is not None and not reads[op.output].unread:
            masked.update(op.inputs[i] for i in prim.pair_pullback_inputs(op))
    return tuple(op for op in tables if not reads[op.output].some or op.output in masked
                 or visible_keys(op.output) is not None)


def _proven_grads(graph: Graph, acts: dict, scales: dict, ctx, symmetry, full: dict,
                  seen: dict, edges: frozenset) -> dict[str, Scale | None]:
    """Where withholding ``edges`` changes a gradient's lower bound, the bound through the other edges alone."""
    # An indexed parameter needs a witness at its table entries, not just at its input row.
    indexed = rule_memo.once(("unplaced tables", graph), graph, lambda: _unplaced_tables(graph))
    if not edges and not indexed:
        return {}
    scratch = _EvalContext(graph, ctx.assumptions, ctx.factors, like=ctx)
    scratch.deviations = ctx.deviations
    uses = _param_uses(graph, _backward(graph, acts, scales, scratch, symmetry=symmetry, withheld=edges)[0], acts,
                       scales, scratch, seen)
    for op in indexed:
        uses.get(op.param.name, {}).pop(op.output.name, None)
    failed = scratch.restricted_failures(ctx, uses)
    for name in full:
        if ("param", name) in failed:
            uses.pop(name, None)
    proven = {name: mono_max(by.values()) if by else None for name, by in uses.items()}
    return {name: proven.get(name) for name, g in full.items() if proven.get(name) != g}


def _conditional_read_edges(graph: Graph) -> dict[Stated, frozenset]:
    """Live index-map reads whose certainty rests on the same premise."""
    from .assumptions import DENSE_GRADIENT_SUPPORT, READER_TOUCHES_SHOWN

    def certain(read):
        return read.some or read.must is None or bool(read.must)

    def find():
        _, reads = position_reads(graph)
        groups = defaultdict(set)
        for premise, lost in index_maps.premised_reads(graph, _branched(graph), reads).items():
            groups[premise].update(lost)
        for op in graph.ops:
            decl = primitives.of(op).index_map(op)
            if decl.mask is not None and certain(reads[id(op), 0]):
                groups[DENSE_GRADIENT_SUPPORT].add((id(op), 0))
                groups[READER_TOUCHES_SHOWN].add((id(op), 0))
            for i, m in enumerate(decl.inputs):
                edge = id(op), i
                if m.key_support is not None and certain(reads[edge]):
                    groups[m.key_support[1]].add(edge)
                if certain(reads[edge]):
                    for premise in m.assumes:
                        groups[premise].add(edge)
        return {premise: frozenset(edges) for premise, edges in groups.items()}
    return rule_memo.once(("conditional index reads", graph), graph, find)


def _eps_support(graph, acts, scales, ctx, symmetry, seen, nominal, proven, edges) -> dict:
    """The lower support lost if a read premise isn't assumed, without changing the nominal derivation."""
    groups = _conditional_read_edges(graph)
    result = defaultdict(list)
    if groups:
        baseline = {name: proven.get(name, grad) for name, grad in nominal.items()}
        for premise, conditional in groups.items():
            with unlogged():       # a counterfactual is not a rule the derivation computed from
                without = _proven_grads(graph, acts, scales, ctx, symmetry, baseline, seen, edges | conditional)
            for name, bound in without.items():
                grad = baseline[name]
                if grad is not None and (bound is None or above_somewhere(grad, bound)):
                    result[name].append((premise, bound))
    return result


def _attained_by_order(graph: Graph, grad: dict, uses: dict, acts: dict, scales: dict, ctx, symmetry,
                       zero: set[str], seen: dict, limit: Callable | None) -> tuple[set[str], set[Tensor]]:
    """`unattained_gradients` refined at the evaluated scales: a gradient (a tensor's, a parameter's) counts as
    attained only where its attained paths alone (`unattained_paths`' edges and uses left out) reach its whole value
    on every axis: a bounded or unattained path of at least an attained one's order sets the reading, which is then an
    upper bound. An edge or use cut by a claim reading alone passes its witnessed part (`bound_types.typed_run`).
    Incomparable envelopes read unattained (the conservative side). ``limit``: the limit both are compared in, the one
    the rows are read in (`onset.init_reading`'s zero-init limit; None vanishes)."""
    paths = unattained_paths(graph, ctx.assumptions, zero)
    weak, unattained = paths.unwitnessed, paths.unreached      # the structural sets, refined here
    edges, cut = paths.edges, paths.uses
    if not edges and not cut:           # every path attained: nothing to refine
        return weak, unattained
    scratch = _EvalContext(graph, ctx.assumptions, ctx.factors, like=ctx)
    scratch.deviations = ctx.deviations
    typing = _unattained(graph, zero, ctx.assumptions)
    attained, _ = _backward(graph, acts, scales, scratch, symmetry=symmetry, drop=edges - paths.typed_edges,
                            lower=Lowering(typing, paths.typed_edges))
    for why in scratch.unsettled:       # no attainment is read off an unsettled sweep
        ctx.unsettle(f"attained gradients: {why}")

    def reaches(part, whole) -> bool:       # a representation mismatch of equal scales, or no limit, errs unattained
        from .onset import NoLimit      # cycle: onset imports solve
        if limit is not None:
            try:
                part, whole = (None if v is None else limit(v) for v in (part, whole))
            except NoLimit:
                return False
        return whole is None or (part is not None and mono_max([part, whole]) == mono_max([part]))
    own = _param_uses(graph, attained, acts, scales, scratch, seen, lower=Lowering(typing, paths.typed_uses))
    counted = cut - paths.typed_uses
    for by in own.values():
        for use in list(by):
            if use in counted:
                del by[use]
    failed = scratch.restricted_failures(ctx, own)
    for name in uses:
        if ("param", name) in failed:
            own.pop(name, None)
    for t in grad:
        if ("grad", t.name) in failed:
            attained[t] = None
    params = {name for name, by in uses.items()
              if not reaches(mono_max(own.get(name, {}).values()), mono_max(by.values()))}
    tensors = {t for t in graph.tensors.values() if not reaches(attained.get(t), grad.get(t))}
    return set(weak) | params, set(unattained) | tensors


def _attained_terms(unattained: Unattained, op: Op, run: Callable[[], dict]) -> dict | None:
    """The witnessed terms per channel of ``run()`` (a delta rule call reading an upper-only claim term,
    `bound_types.typed_run`); None where none is witnessed or it reads none (conservative)."""
    typed = typed_run(unattained, op, "delta", run)
    return None if typed is None or not typed.tagged else typed.lo


def _carries_attained(op: Op, unattained: set[Tensor]) -> bool:
    """Whether op's attained re-run reads its partial inputs' attained parts: not where its output gradient is
    unattained (`unattained_gradients`). There the updates the gradient drives are not attained (a weak parameter's
    grown part, a fused weight's rows in that region, the part of an input change built through a use's transpose
    seeded by that gradient), and the attained parts upstream may rest on them: the inputs contribute none."""
    return op.output not in unattained


def _uncancelled_reads(d: Derivation) -> list[Read]:
    """Keep noncancellation even when the change witnesses only some rays. It cannot be needed
    if the verified core shows the witnessed init covers the target or dominates that change.
    A product comparison cannot discharge the premise on an independently solved face: retain
    it wherever the member can use a change (as for uncancelled_non_lazy)."""
    def relies(read):
        change = d.attained_delta.get(read.tensor)
        if change is None:
            return False
        if read.forward is None:
            return True
        init = d.forward[read.tensor]
        return core_le(ONE, init + read.gain) is not True and core_le(change, init) is not True

    return [read for read in d.reads
            if not read.parameter and not read.ratio and read.change is not None
            and (d.face_readings is not None or d.unattained_delta.get(read.tensor) is not None and relies(read))]


def _state_uncancelled(graph: Graph, d: Derivation, non_lazy: bool) -> None:
    """State `attained_change_uncancelled` for the `_uncancelled_reads` and, under the non-lazy desideratum, the
    `Derivation.uncancelled_non_lazy` tensors and the `Derivation.carried_reads`, on the parameters nearest each."""
    from .findings import nearest_params     # (it reads the primitives' rescalings: not a graph walk alone)
    reads = _uncancelled_reads(d)
    tensors = d.uncancelled_non_lazy() if non_lazy else []
    # a non-lazy row reading a stream start's change rests on the blocks' writes not cancelling it, binding or not:
    # which fixed point the solves reach can rest on it where the last solve's row is slack (the gainless stack)
    carried = d.carried_reads if non_lazy else {}
    if not reads and not tensors and not carried:
        return
    summed = _summed_streams(graph)
    starts, writes, _ = _stream_index(graph) if summed else ({}, {}, {})

    def beside(name: str) -> str:        # the summed streams a tensor reads: their writes are what may cancel it
        op = graph.tensors[name].producer
        streams = dict.fromkeys(starts[t] for t in rules.operands(op) if starts.get(t) in summed)
        return "".join(f", beside stream {s}'s writes {', '.join(writes.get(s, ()))}" for s in streams)
    statement = attained_change_uncancelled([(read.tensor, f"read by {read.op}") for read in reads]
                                            + [(name, f"non-lazy{beside(name)}") for name in tensors]
                                            + [(name, f"non-lazy, its stream {stream}'s start change")
                                               for name, stream in carried.items()])
    d.stated += (statement,)
    for name in nearest_params(graph, *statement.at):
        d.param_stated[name] = d.param_stated.get(name, ()) + (statement,)


def _meeting_step(op, roots, owners):
    root = owners.single[op.param.name] if op.param is not None and op.param.trainable else 0
    for t in op.inputs:
        root = owners.union(root, roots.get(t, 0))
    return root


def _unresolved_meetings(d: Derivation) -> list[NotDerived]:
    """Each upstream op once, one root per tensor. Enumerate only final meeting sets."""
    if not d.met:
        return []
    reached = {op.output for op in Graph.upstream_ops(tuple(d.graph.tensors[n] for n in d.met))}
    ops = [op for op in d.graph.ops if op.output in reached]
    from .findings import ParameterSets
    owners = ParameterSets(op.param.name for op in ops if op.param is not None and op.param.trainable)
    roots, materialized = {}, {}
    for op in ops:
        roots[op.output] = _meeting_step(op, roots, owners)

    @cache
    def members(root):
        return tuple(owners.members(root))

    for name in d.met:
        materialized[name] = members(roots[d.graph.tensors[name]])
    return [NotDerived(f"unresolved: {', '.join(params)}, upstream of {name}'s non-lazy row: copies of the "
                       f"change of {', '.join(sources)} meet there and may cancel (premise: change copies not "
                       "cancelling)", params)
            for name, sources in d.met.items() if (params := materialized[name])]


def _report_desiderata(d: Derivation) -> None:
    """The same member obligations at a solved or directly evaluated point, independent of any search."""
    d._structure()
    with rule_memo.scope():
        _state_uncancelled(d.graph, d, "non_lazy" in d.assumptions.desiderata)
        _decide_desiderata(d.graph, d)


def _shortages(target, comparisons, weights, attained, d=None):
    def short(scale, gain):
        if scale is None:
            return True
        if weights is not None:
            return _projected_le(target, scale + gain, weights) is False
        return d._admitted_failure(target, scale + gain) is not None

    for part, upper, lower, gain in comparisons:
        for scale in (upper, lower) if attained else (upper,):
            if short(scale, gain):
                yield part, scale, gain
                break


def _projected_le(left, right, rates):
    """The core orders the projected *forms*, including their max/min choices. Its single
    nonnegative axis scales along this ray, so non-domination means a strict shortfall here."""
    def projected(x):
        return Envelope(tuple(tuple(along_scale(m, rates) for m in g) for g in _monomial_groups(x)))
    return core_le(projected(left), projected(right))


class _Member(NamedTuple):
    premise: Stated
    why: str
    target: Scale
    comparisons: tuple    # (part, upper, witness, gain); none for a structural failure
    row_witness: Scale | None = None    # a read's LP witness can differ from its attained part
    parameter_read: bool = False       # a parameter slot, never inferred from a tensor's spelling

    def owners(self, nearest):
        """Actual parameter uses and factors carrying the scale of this open comparison."""
        name, = self.premise.at
        return {name} if self.parameter_read else set(nearest(name))

    def reading(self, rates, face):
        if face is None:
            return self.at(rates)
        other = face.get(self.premise.name)
        return "undetermined" if other is None else other.at({"t": Fraction(1)})

    def at(self, rates):
        if not self.comparisons:
            return "failed"    # structural absorption
        pending = False
        for _, upper, lower, gain in self.comparisons:
            meets = _projected_le(self.target, upper + gain, rates)
            if meets is CORE_UNKNOWN:
                return "undetermined"
            if not meets:
                return "failed"
            if lower is None or _projected_le(self.target, lower + gain, rates) is not True:
                pending = True
        return "open" if pending else "witnessed"


def _members(graph, d, family, *, diagnostics=False):
    if family == "non_lazy":
        absorbed = {op.output.name for op in graph.ops if op.attrs.get("silent")}
        for t in d._learning():
            if t.name not in absorbed and d.delta[t.name] is not None:
                yield _Member(non_lazy_tensor(t.name), t.name, d.forward[t.name].min(ONE),
                              tuple(d._change_bounds(t.name)))
        for name in sorted(absorbed):
            yield _Member(non_lazy_tensor(name), f"{name} (absorbs every change)", ONE, ())
    else:
        for r in d.reads:
            if r.enforced or diagnostics:
                yield _Member(nondegenerate_read(r.tensor, r.op, r.input_index, r.what),
                              f"{r.tensor} (read by {r.op})", ONE, (("read", r.scale(d), r.attained_scale(d), ONE),),
                              r.witnessed_scale(d) if diagnostics else None, parameter_read=r.parameter)


def _propose_ray(d, weak, strong, *, face=None):
    """Propose a ray satisfying every weak inequality and at least one strict one.
    Each maximum chooses a group. Cut the nonnegative orthant by each term's closed half-space:
    retain its nonnegative generators and intersect rays of opposite signs with the boundary.
    A feasible strict term is positive on some remaining generator, hence on their sum.
    All arithmetic is rational; only a positive proposal verified on the original scales is used."""
    weak = list(dict.fromkeys([*weak, *(-limit.growth for limit in d.ray_limits)]))
    axes = face if face is not None else sorted(d._comparison_axes.union(*(x.axes for x in (*weak, *strong))))
    if face is None and d.face_readings is not None:
        # These are product margins. Compare dedicated faces at their own points instead.
        pairs = set(d.face_readings.skipped_diagonals)
        for comp in d.face_readings.components:
            pairs.update(itertools.combinations(sorted(comp), 2))
        weak.extend(mono_max(Mono.of(**{a: -1}) for a in pair) for pair in sorted(pairs))
    groups = [_monomial_groups(scale) for scale in weak]
    remaining = MAX_CASES
    for short in strong:
        for choice in itertools.product(_monomial_groups(short), *groups):
            generators = [{a: Fraction(1)} for a in axes]
            for row in itertools.chain.from_iterable(choice):
                if not generators:
                    break
                values = [(row.at(v), v) for v in generators]
                pos = [(x, v) for x, v in values if x > 0]
                neg = [(x, v) for x, v in values if x < 0]
                remaining -= 1 + len(pos) * len(neg)
                if remaining < 0:
                    raise Inexact("desideratum ray search budget exhausted")
                generators = [v for x, v in values if x >= 0]
                for (p, u), (q, v) in itertools.product(pos, neg):
                    generators.append({a: (p * v.get(a, 0) - q * u.get(a, 0)) / (p - q)
                                       for a in u.keys() | v.keys()})
            if generators:
                rates = dict(sum((Counter(v) for v in generators), Counter()))
                if (not d.ray_refusal(rates) and _projected_le(short, ONE, rates) is False
                        and all(_projected_le(ONE, x, rates) is True for x in weak)):
                    return rates
    return None


def _member_scopes(d, member, directions, faces):
    """Bind each refutation to its actual ray. A sample can label an obligation, never
    remove it on unsampled rays, even if a separate search found no example."""
    if not member.comparisons:
        return None, [Decided(member.premise.name, Decision.FAILED, member.why)], False
    missed = [(upper, gain) for _, upper, _, gain in member.comparisons
              if core_le(member.target, upper + gain) is not True]
    parts = [part for part, _, lower, gain in member.comparisons
             if lower is None or core_le(member.target, lower + gain) is not True]
    failures, openings, witnessed = {}, {}, []
    premise = member.premise
    if missed or faces or parts:
        directions = dict(directions)
        axes = set(d._comparison_axes)
        for _, upper, lower, gain in member.comparisons:
            for scale in (member.target, upper, lower, gain):
                if scale is not None:
                    axes.update(scale.axes)
        for axis in axes - d._comparison_axes:
            rates = {axis: Fraction(1)}
            directions[ray_label(rates)] = rates
        uncertain = False
        for upper, gain in missed:
            try:
                if rates := d._admitted_failure(member.target, upper + gain, reporting=True):
                    directions[ray_label(rates)] = rates
            except (Inexact, ScaleTooComplex):
                uncertain = True
        for label, rates in directions.items():
            if d.ray_refusal(rates):
                continue
            outcome = member.reading(rates, faces.get(label))
            if outcome == "failed":
                failures[label] = Decided(premise.name, Decision.FAILED, member.why, label)
            elif outcome == "open":
                openings[label] = rates
            elif outcome == "witnessed":
                witnessed.append(label)
            else:
                why = UNAVAILABLE.name if not core_available() else "no evaluated joint reading"
                failures[label] = Decided(premise.name, Decision.UNDECIDED, why, label)
        if len(axes) == 1 and any(o.outcome is Decision.FAILED for o in failures.values()):
            return None, list(failures.values()), False
        if parts and not openings and core_available():
            try:
                weak = [upper + gain - member.target for _, upper, _, gain in member.comparisons]
                strong = [member.target - (lower + gain) if lower is not None else Mono.of(**dict.fromkeys(axes, 1))
                          for _, _, lower, gain in member.comparisons]
                rates = _propose_ray(d, weak, strong)
            except (Inexact, ScaleTooComplex):
                rates, uncertain = None, True
            if rates and member.at(rates) == "open":
                openings[ray_label(rates)] = rates
        if uncertain:
            reason = f"unresolved: {premise.name}: admitted ray search inconclusive (complexity or budget limit)"
            d.issues.append(NotDerived(reason, ()))
        if not core_available():
            rays = "; ".join(sorted(failures))
            why = f"ray comparisons unverified on {rays}: {UNAVAILABLE.name}" if rays else UNAVAILABLE.name
            premise = replace(premise, reasons=(*premise.reasons, why))
        # The statement is conditional even if we could exhibit no remaining ray.
        premise = replace(premise, statement="Only on admitted rays where this member is not refuted by its "
                          "upper bounds: " + premise.statement)
    reasons = list(premise.reasons)
    if d.face_readings is not None:
        reasons.append("joint coverage unchecked beyond verified rays; no unrestricted certificate premise")
    if witnessed:
        reasons.append(f"{premise.name}: witnessed under its premises on " + "; ".join(sorted(witnessed)))
    if openings:
        gaps = defaultdict(list)
        for label, rates in openings.items():
            actual = faces[label][premise.name] if label in faces else member
            weights = {"t": Fraction(1)} if label in faces else rates
            for part, _, _ in _shortages(actual.target, actual.comparisons, weights, True):
                gaps[part].append(label)

        def listed(labels):
            return "; ".join(sorted(labels, key=lambda label: (len(openings[label]), label)))

        why = f"{premise.name}: open on " + listed(openings) + ", rests on unwitnessed terms"
        for part, labels in sorted(gaps.items()):
            if part != "read":
                what = "total change" if part == "total" else "own update"
                why += f"; unwitnessed {what} on " + listed(labels)
        reasons.append(why)
    if openings or missed or failures or faces:
        reasons.append(f"{premise.name}: on other admitted rays where an upper bound suffices but a witness "
                       "falls short, the comparison remains open and rests on unwitnessed terms")
    return replace(premise, reasons=tuple(reasons)), list(failures.values()), bool(openings)


def _decide_desiderata(graph: Graph, d: Derivation) -> None:
    """Scope each member independently: a depth failure cannot clear a width premise."""
    from .findings import NearestParams
    nearest = None
    directions = {ray_label(w): w for w in d._comparison_rays()}
    faces = {}
    if d.face_readings is not None:
        for label, (rates, point) in d._face_samples.items():
            directions[label] = rates
            faces[label] = point
        for label, rates in directions.items():
            if label not in faces and d._needs_face(rates) and not d.ray_refusal(rates):
                faces[label] = d._face_members(rates)
    by_owner = defaultdict(list)
    for family in d.assumptions.desiderata:
        members, failed = [], []
        bound = frozenset(d.bound.get(family, ()))
        for member in _members(graph, d, family):
            premise, decisions, opened = _member_scopes(d, member, directions, faces)
            failed.extend(decisions)
            if premise is not None:
                if bound and premise != member.premise:
                    why = "coefficient choices using this comparison assume its bound is attained"
                    premise = replace(premise, reasons=(*premise.reasons, why))
                members.append(premise)
                if opened:
                    # An opening need not bind an LP row. Put it on the local rules
                    # that carry its scale even at a supplied point with no solve.
                    if nearest is None:
                        nearest = NearestParams(graph, contributing=True)
                    for owner in member.owners(nearest) - bound:
                        by_owner[owner].append(premise)
        items = tuple(dict.fromkeys(members))
        d.stated += items
        for name in bound:
            by_owner[name].extend(items)
        d.decided += tuple(sorted(set(failed), key=lambda o: (o.name, o.ray or "")))
    for name in sorted(by_owner):
        d.param_stated[name] = d.param_stated.get(name, ()) + tuple(by_owner[name])


def _read_premises(graph: Graph, d: Derivation, assumptions: Assumptions) -> None:
    """What ``d``'s reads rest on at its returned scales: attained changes not cancelling (`_state_uncancelled`), the
    desiderata's members, the ops' decided obligations and exact copies."""
    from .copies import exact_copies
    _report_desiderata(d)
    d.decided += _decided_by_ops(graph, assumptions)
    d.stated += exact_copies(graph)


def _decided_by_ops(graph: Graph, assumptions: Assumptions) -> tuple[Decided, ...]:
    """The ops' decided obligations (`Primitive.decided`, and the readings `measurable` certifies), one per name and
    outcome, their reasons joined and their ops united (every op if one names none)."""
    facts = measurable.analyse(graph)
    reasons: dict[tuple[str, Decision], set[str]] = {}
    scopes: dict[tuple[str, Decision], set[str] | None] = {}
    for op in graph.ops:
        for item in primitives.of(op).decided(op, assumptions) + measurable.decided(op, facts, assumptions):
            key = (item.name, item.outcome)
            reasons.setdefault(key, set()).add(item.reason)
            scope = scopes.setdefault(key, set())
            scopes[key] = None if scope is None or not item.at else scope | set(item.at)
    return tuple(Decided(name, outcome, "; ".join(sorted(why)), at=tuple(sorted(scopes[name, outcome] or ())))
                 for (name, outcome), why in sorted(reasons.items()))


def uncancelled(attained, rest) -> bool:
    """Whether a change's unattained part (``rest``; None: none) is shown strictly below its ``attained`` part."""
    if rest is None:
        return True
    return attained is not None and _strictly_below(rest, attained)


def _strictly_below(low, high) -> bool:
    """Whether ``low`` (a scale or envelope) grows strictly slower than ``high`` on every axis either grows on: each of
    ``low``'s groups has a member strictly below every member of one of ``high``'s groups (a lower bound of it)."""
    lows, highs = (x.groups if is_envelope(x) else ((x,),) for x in (low, high))
    return any(all(any(all(m.strictly_below(h) for h in floor) for m in group) for group in lows) for floor in highs)


def _attained_change(unattained: Unattained, op, xs, change, live, frozen, partial, carried, update_ok, claims_ok, a,
                     known, ctx, exact) -> dict:
    """The change terms per channel of ``op`` that rest on attained claims and updates only: its delta rule re-run with
    each input whose change is not wholly attained at its attained part (``partial``: tensor -> per channel its
    attained-change variable, `build`, or None; absent unless ``carried``, `_carries_attained`), if its update is not
    attained its parameter frozen, and where it reads an unattained claim (not ``claims_ok``) without that claim's
    terms (`_attained_terms`). An attained term is read as a lower bound of the change, assuming it does not cancel
    against the unattained contributions; a lower input gives a lower term because the main build ran the same rule on
    the upper-bound variables, where reading a change negatively is refused (`_LPContext.read_values`), and no branch
    reads a change's value. The exact minimums its first (untagged, `bound_types.typed_run`) run adds join the LP with their
    rows and case splits (`_LPContext.minimum`); its other rows are dropped. ``exact``: the exact forward scales of
    the inputs, for the desiderata."""
    name = op.param.name if op.param else None
    if _in_stream(op):
        return {}
    inputs = {t: change[t] if t not in partial else partial[t] if carried else NO_CHANGE for t in rules.operands(op)}
    runs = []

    def run() -> dict:
        scratch = _scratch(ctx, {t.name: exact[t] for t in op.inputs} if exact is not None else {})
        runs.append(scratch)
        return _delta_terms(op, xs, inputs, live.get(name) if update_ok else frozen.get(name), frozen.get(name),
                            scratch)
    terms = run() if claims_ok else _attained_terms(unattained, op, run)
    if terms is None:
        return {}
    _keep_minimums(ctx, runs[0])
    params = _delta_params(op, live, frozen, update_ok)
    readings = _delta_readings(unattained, op, inputs, params, a)
    if not _role_gaps(readings):
        return terms
    xs_read = [xs] + ([] if exact is None else
                      [[x if exact.get(t) is None else exact[t] for t, x in zip(rules.operands(op), xs)]])
    return _attained_roles(op, terms, readings, xs_read, inputs, params, ctx)


_KINDS = ("sigma", "mu", "grown")


def _delta_params(op: Op, live: dict, frozen: dict, update_ok: bool) -> dict:
    """The parameter scales op's delta rule reads per channel (`_delta_terms`): live (if ``update_ok``) in "shared"."""
    name = op.param.name if op.param else None
    shared = live.get(name) if update_ok else frozen.get(name)
    return {c: shared if c == Channel.SHARED else frozen.get(name) for c in CHANNELS}


def _delta_readings(unattained: Unattained, op: Op, inputs: dict, params: dict, a: Assumptions) -> dict:
    """Per channel: op's delta rule re-run symbolically (`attainment.Symbolic`, None where it refuses) on the operand
    changes ``inputs`` has there, and the roles of its claims no attained entry covers (`Unattained.gaps`)."""
    operands = rules.operands(op)
    same = rule_memo.token(a)
    reads = tuple(None if params[c] is None else tuple(getattr(params[c], k) is not None for k in _KINDS)
                  for c in CHANNELS)
    presents = tuple(tuple(inputs[t][c] is not None for t in operands) for c in CHANNELS)

    def compute() -> dict:
        out = {}
        for c, read, present in zip(CHANNELS, reads, presents):
            found = rule_memo.once(("symbolic delta", op, id(same), c, read, present), same, lambda: Symbolic().run(
                op, "delta", c, a, None if read is None else ParamScales(*(sym(k) if on else None
                                                                           for k, on in zip(_KINDS, read))), present))
            claims = frozenset(claim for f in found or () for factor in f.factors for claim, _ in factor) - {
                "passthrough"}
            absent = frozenset(n for n, on in zip(operand_names(op), present) if not on)
            out[c] = found, unattained.gaps(op, "delta", claims, absent)
        return out
    # what it reads: the op, the assumptions, which parameter scales and operand changes are present, ``unattained``
    return rule_memo.once(("delta readings", op, id(same), id(unattained), reads, presents), (same, unattained),
                          compute)


def _role_gaps(readings: dict) -> bool:
    """Whether a lower replay of the run `_delta_readings` describes drops a role (or cannot name them)."""
    return any(found is None or gone for found, gone in readings.values())


def _attained_roles(op: Op, terms: dict, readings: dict, xs_read: list[list], inputs: dict, params: dict, ctx) -> dict:
    """``terms`` (a delta run's, per channel) without each term that no reading of a role outside the gaps gives
    (`_delta_readings` at each operand scale list of ``xs_read``): the core's lower replay (`Expr.dropRoles`). A term
    no reading gives is dropped (conservative), and so is every term of a run with gaps and an unrouted term (a claim
    read at its root, `Attributed.routed`). This approximates the core's routes (`directRoutes`, `Expr.dropSlots`,
    `Expr.avoids`) from both sides; the core decides (open: query it instead)."""
    prefix = role_prefix(op)
    kept = {c: [] for c in CHANNELS}            # by target channel: (values, attributed term) of a role not gone
    for c, (found, gone) in readings.items():
        if gone and not all(f.routed for f in found or ()):
            continue
        values = {f"dx{n}": inputs[t][c] for n, t in zip(operand_names(op), rules.operands(op))
                  if inputs[t][c] is not None}
        values |= {k: getattr(params[c], k) for k in _KINDS
                   if params[c] is not None and getattr(params[c], k) is not None}
        if any(SYM + "factor" in f.term.axes for f in found or ()):
            values["factor"] = ctx.factor(op)
        for xs in xs_read:
            at = values | {f"x{n}": x for n, x in zip(operand_names(op), xs)}
            for f in found or ():
                if f.role[len(prefix):] not in gone:
                    target = f.slot[len("emit "):-len(": ")] if f.slot.startswith("emit ") else c
                    kept[target].append((at, f))
    return {c: [t for t in ts if any(_gives(f, at, t) for at, f in kept[c])] for c, ts in terms.items()}


def _gives(f, values: dict, t) -> bool:
    """Whether attributed term ``f`` (or the max or envelope it is a piece of) at ``values`` is ``t``."""
    t = t if isinstance(t, Affine) else Affine(t)
    return concrete(f.term, values) == t or (f.returned is not f.term and concrete(f.returned, values) == t)


def _scratch(ctx: _LPContext, exact: dict[str, Affine]) -> _LPContext:
    """A re-run's context: ``ctx``'s divisors, deviations and exact minimums so far, ``exact`` the forward scales read
    positively at their exact forms. Its `held` is not kept: the main build ran the same rule on the upper-bound
    variables."""
    scratch = _LPContext(ctx.assumptions, ctx.known)
    scratch.uncapped = ctx.uncapped
    scratch.divisors, scratch.deviations, scratch.exact = ctx.divisors, ctx.deviations, exact
    scratch.minimums, scratch.pieces, scratch.minimum_rows = dict(ctx.minimums), dict(ctx.pieces), []
    scratch.feeds = ctx.rows               # `RowLog.keep`
    return scratch


def _keep_minimums(ctx: _LPContext, scratch: _LPContext) -> None:
    """The exact minimums a re-run (`_scratch`) added join the LP with their rows and case splits (`minimum`)."""
    ctx.minimums.update(scratch.minimums)
    ctx.pieces.update(scratch.pieces)
    was_frozen, ctx.frozen = ctx.frozen, False
    for expr, why in scratch.minimum_rows:        # through `le`, as the main build's own rows
        ctx.le(expr, ONE, why)
    ctx.frozen = was_frozen
    ctx.disjunctions.extend(scratch.disjunctions)
    ctx.known_reads.update(scratch.known_reads)


def _attained_runs(op: Op, xs: list, carried: dict[Tensor, dict], ctx: _LPContext, exact: dict) -> dict[str, list]:
    """``op``'s change per channel from the attained changes ``carried`` (operand -> per channel its terms) alone, its
    other operands and parameter unchanged: its delta rule run on each operand's i-th terms together, at its inputs'
    exact forward scales where they have one. Terms reading an upper bound positively are dropped, so each kept term
    is a lower bound of the part the carried changes build (they do not cancel against the rest: stated where read,
    `attained_change_uncancelled`). None where a run read the previous solve's scales (a divisor without an exact
    form, `saturate`): that bound would rest on the fixed point."""
    scratch = _scratch(ctx, {t.name: exact[t] for t in op.inputs if exact[t] is not None})
    found = {c: [] for c in CHANNELS}
    # (each run reads one term per channel, each a lower bound of that channel's change: so is what the rule builds)
    for i in range(max((len(terms) for change in carried.values() for terms in change.values()), default=0)):
        change = {t: dict(NO_CHANGE) for t in rules.operands(op)}
        for t, terms in carried.items():
            change[t] = {c: terms[c][i] if i < len(terms.get(c, ())) else None for c in CHANNELS}
        for c, terms in _delta_terms(op, xs, change, None, None, scratch).items():
            found[c] += [term for term in terms if not isinstance(term, Affine)     # a scale reads no variable
                         or not any(k > 0 and _bound(v) for v, k in term.coeffs)]
    if scratch.known_reads:
        return {c: [] for c in CHANNELS}
    _keep_minimums(ctx, scratch)
    return found


def _init_structure(graph: Graph, zero: set[str], a: Assumptions) -> InitStructure:
    from .onset import zero_at_init           # (imports solve)
    return InitStructure(graph, *zero_at_init(graph, zero), a)


def build(graph: Graph, a: Assumptions, known: dict[str, Mono], zero: set[str], grown: dict[str, Mono],
          with_desiderata: bool = False, structure: InitStructure | None = None) -> Build:
    """`_build_rows`, its rows' provenance logged where a `row_log` is live."""
    log = _row_log.get()
    if log is None:
        return _build_rows(graph, a, known, zero, grown, with_desiderata, structure)
    log.begin()
    try:
        built = _build_rows(graph, a, known, zero, grown, with_desiderata, structure)
    finally:
        log.building = False
    log.keep(built)
    return built


def _build_rows(graph: Graph, a: Assumptions, known: dict[str, Mono], zero: set[str], grown: dict[str, Mono],
                with_desiderata: bool = False, structure: InitStructure | None = None) -> Build:
    """Build the LP rows and metadata, including negatively read forward tensors and each output's classified
    forward alternatives.

    Desiderata are lower bounds, so they read a tensor's exact affine scale where every rule on its path is a single
    term and its terms otherwise, and a change at the exact input scales or at bound variables held at one of their terms
    (`_term_splits`); where a term is only an upper bound they relax the exact requirement
    (`Derivation.degenerate` / `lazy` check it on the derived point)."""
    known = _Recorded(known)
    ctx = _LPContext(a, known)
    desiderata: list[Desideratum] = []

    def compare(family, why, offset, witness, whole, cap=None):
        # The lower replay can substitute attained input variables, not just remove alternatives.
        form = Below(offset, cap)
        alternatives = tuple(a for t in witness.terms for a in form(t))
        seen = set(witness.terms)
        possible = tuple(a for t in dict.fromkeys(whole) if t not in seen for a in form(t))
        desiderata.append(Desideratum(family, alternatives, why, witness=witness, form=form, possible=possible))

    imposed: list[tuple[frozenset[str], Desideratum]] = []
    reads: list[Read] = []
    exempt: list[str] = []
    attained_compared: list[str] = []
    forward_terms_of: dict[Tensor, list] = {}
    # each tensor's forward scale (exact where single-term, else its terms) typed (`bound_types.typed`): upper-only
    # where it rests on an upper-only forward claim reading or on an upper-only scale its terms read
    forward_typed: dict[Tensor, list] = {}
    forward_alternatives: dict[Tensor, list] = {}
    imposed_ancestors = _imposed_ancestors(graph)
    init_zero: dict[Tensor, bool] = {}
    change_terms_of: dict[Tensor, list] = {}     # a tensor's change terms in every channel, for nondegeneracy
    attained_terms_of: dict[Tensor, dict] = {}   # per channel, the part of those resting on attained claims and updates
    forward_metadata: dict[Tensor, tuple[Op, list[Affine], bool, list]] = {}
    own_of: dict[Tensor, Own | None] = {}       # a use's own component (`_own_scales`), read by `_forward`
    means_of: dict[Tensor, dict | None] = {}    # an update's writes' identical parts (`_write_means`), likewise
    # tensors with change terms resting on an unattained claim or update -> per channel their attained-change variable
    # (bounded and split at its terms as a change variable is: `_term_splits`), None where nothing is attained
    partial: dict[Tensor, dict] = {}
    summed = _summed_streams(graph)
    # partial only through a stream's change (a stream op, or an op otherwise whole reading one): a start's carried change
    # (`_carry`, its noncancellation stated) still passes, being no part of the stream's variables
    streamed: set[Tensor] = set()
    weak_params, unattained = unattained_gradients(graph, a, zero)
    readings = _unattained(graph, zero, a, structure)
    interior = graph.factor_interior()
    gauged = {t for _, t in graph.factor_absorbers(zero).values()}
    from .roles import identity_streams, stream_maps
    maps = stream_maps(graph)
    # Under non_lazy, in both builds alike (their exact minimums are variables of both): a tensor -> (the sources of
    # the attained change it carries, that change per channel) (`_carry`), seeded by the parameters feeding an identity
    # stream's start (`roles.identity_streams`) and passed on through the start to every view of its stream
    non_lazy = "non_lazy" in a.desiderata
    starts = identity_streams(graph) if non_lazy else frozenset()
    seeds = _feeding(starts)
    carried_of: dict[Tensor, _Carried] = {}
    carried_reads: dict[str, str] = {}
    met: dict[str, tuple[str, ...]] = {}
    weak_updates = frozenset(Var("mu", name) for name in weak_params)   # updates whose gradient is only an upper bound
    live, mapped = {}, graph.fixed_inits
    for name, p in graph.params.items():
        mu = Affine.var(Var("mu", name)) if p.trainable else None      # a frozen parameter has no updates
        sigma = None if name in zero else Affine.var(Var("sigma", name))
        live[name] = _scales(p, sigma, mu, Affine(grown[name]) if name in grown else None)
        if name in mapped and mu is not None:      # a map f(p) reads p as a power law only for O(1) steps
            ctx.le(mu, ONE, f"{name}'s step is at most its fixed constant")
    frozen = {name: ParamScales(s.sigma, None, s.grown) for name, s in live.items()}
    fwd: dict[Tensor, object] = {}
    exact: dict[Tensor, object] = {}   # exact affine forward scale where every rule on the path is single-term
    change: dict[Tensor, dict] = {}
    noisy = _noise_channels(graph)
    noise: dict[Tensor, dict] = {}     # per noise channel
    flows = copies.flows(graph)
    trained: dict[Tensor, object] = {}  # upper bound on the trained scale (forward or change): noise and deviation rules
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], exact[t], change[t] = ONE, ONE, NO_CHANGE
            forward_typed[t] = [ONE]
            init_zero[t] = False
            ctx.divisors[t.name] = lower([ONE], f"divisor {t.name}")
            if t in imposed_ancestors:
                forward_alternatives[t] = [Affine(ONE)]
            noise[t], trained[t] = {c: None for c in noisy}, ONE
    for flow in flows:
        ctx.deviations.update({(t, flow.axis): trained[t] for t in copies.inputs(graph, flow)})
        ctx.deviation_parts.update({(t, flow.axis): (fwd[t], None) for t in copies.inputs(graph, flow)})

    for op in graph.ops:
        out = op.output
        name = op.param.name if op.param else None
        ctx.divided.update(op.inputs[read.input_index].name for read in primitives.of(op).regime_reads(op)
                           if read.divisor and read.input_index is not None)
        xs = [fwd[t] for t in rules.operands(op)]
        ctx.operands, ctx.reads = op.inputs, []
        with claims_used() as used:      # reset however the op's rules end
            ctx.used_known = False
            ctx.channel = Channel.SHARED
            _, read = _start_change(op, change, a, init_zero)
            if read:
                stream_read = _bound_var(ctx, [xs[op.stream_input], *read], Var("T", out.name + TRAINED_STREAM),
                                         f"{out.name}'s stream is O(1) in training")
                raw_forward_terms = _forward_with_trained_stream(op, xs, stream_read, live.get(name), ctx)
            else:
                own_of[out] = (_own_scales(graph, op, fwd, OwnExponents(live, ctx)) if reads_own_row(op, a)
                               else None)
                means_of[out] = _write_means(graph, op, fwd, OwnExponents(live, ctx))
                raw_forward_terms = _forward(op, xs, live.get(name), ctx, own_of[out], means_of[out])
            forward_terms = [ctx.sound(t) for t in raw_forward_terms]
            ctx.operands = None
            forward_frozen = ctx.used_known
            # per op, not per term: any unattained claim the op reads marks all its terms unattained (conservative)
            claims_attained = not any(claim.unattained for claim in used)
            affine_terms = [term if isinstance(term, Affine) else Affine(term) for term in raw_forward_terms]
            upper = bool(readings.inputs(op, used, "forward")) or _reads_upper(affine_terms, op, forward_typed)
            # each term's claim classification below also takes its inputs' and updates' types: an upper-only term is
            # no attained divisor
            forward_metadata[out] = (op, affine_terms, claims_attained,
                                     [typed([t], _reads_upper([t], op, forward_typed), weak_updates)[0]
                                      for t in affine_terms])
            init_zero[out] = primitives.of(op).forward_zero(
                op, [init_zero[t] for t in op.inputs], name in zero if name is not None else None)
            forward_terms_of[out] = forward_terms
            if out in imposed_ancestors:
                forward_alternatives[out] = typed(_forward_paths(op, forward_terms, forward_alternatives), upper,
                                                  weak_updates)
            for index in op.attrs.get("imposed_scale_inputs", ()):
                if init_zero[op.inputs[index]]:        # exactly zero at init (a zero-init writer): no scale to impose
                    continue
                terms = forward_alternatives[op.inputs[index]]
                if (op.param is not None and index in primitives.of(op).parameter_scaled_inputs(op)
                        and live[name].sigma is not None):
                    terms = [term + live[name].sigma for term in terms]
                parameters = sorted({var.owner for term in terms for var, coefficient in term.coeffs
                                     if var.kind == "sigma" and coefficient})
                label = "parameter" if len(parameters) == 1 else "parameters"
                suffix = f" ({label} {', '.join(repr(name) for name in parameters)})" if parameters else ""
                why = f"{op.kind} op {out.name!r} has imposed scale on input {index}{suffix}"
                witness = lower(terms, why, required=True)
                imposed.append((op.factor.axes, Desideratum("imposed_scale", tuple(-term for term in witness.terms), why,
                                                            witness=witness, form=Below())))
            exact_inputs = [exact[t] for t in rules.operands(op)]
            # (a stream read in training has no exact init form: its rule's requirements are read at the bound above)
            # (a use split by its own fraction is a max of terms: no exact form)
            exact_terms = list(dict.fromkeys(rule_forward(op, exact_inputs, live.get(name), ctx)
                                             if None not in exact_inputs and not read and own_of.get(out) is None
                                             and means_of.get(out) is None
                                             else []))   # equal terms: one
            exact[out] = exact_terms[0] if len(exact_terms) == 1 else None
            forward_typed[out] = typed([exact[out]] if exact[out] is not None else forward_terms, upper, weak_updates)
            if exact[out] is not None and (divisor := lower(forward_typed[out], f"divisor {out.name}")):
                ctx.divisors[out.name] = divisor        # an upper-only one is held or read at the previous solve's
            if out in graph.unit_tensors:
                # "Exactly unit" is also a lower bound, which upper-bound variables cannot express.
                # Use the exact expression when there is one, else the previous solve's exact scales.
                if exact[out] is None:
                    at_known = _KnownReads(exact, known, fwd)
                    own = None if own_of.get(out) is None else _own_scales(graph, op, at_known,
                                                                            OwnExponents(live, ctx))
                    # (the inputs at the previous solve's scales, as a single-term rule reads them; exact forms above)
                    why = f"{out.name} is exactly unit scale at init"
                    fallback = lower(typed(_forward(op, [known.get(t.name, x) for t, x in zip(rules.operands(op), xs)],
                                                    live.get(name), ctx, own, means_of.get(out)), upper, weak_updates),
                                     why, True)
                    if len(fallback.terms) == 1:
                        ctx.frozen = True               # built from the previous solve's scales
                        ctx.le(-fallback.terms[0], ONE, why)
                        ctx.frozen = False
                    elif own is not None or means_of.get(out) is not None:     # a max of terms: one is unit
                        ctx.disjunctions.append(Desideratum("stability", tuple(Affine(ONE) - t for t in fallback.terms),
                                                            why, True, witness=fallback))
                    else:
                        raise DerivationError(f"unit scale of {out.name} needs a single-term forward rule")
                else:
                    why = f"{out.name} is exactly unit scale at init"
                    ctx.le(-lower(forward_typed[out], why, True).terms[0], ONE, why)
            ctx.frozen = forward_frozen
            # a tensor a free multiplier's placement rescales has no O(1) scale of its own (`Graph.factor_interior`); a
            # parameter's use absorbing one keeps its init row alone, the gauge of the two (`Graph.factor_absorbers`)
            fwd[out] = _bound_var(ctx, forward_terms, Var("F", out.name), f"{out.name} is O(1) at init",
                                  capped=out.name not in interior or _in_stream(op))
            capped = out.name not in interior | gauged or _in_stream(op)
            ctx.frozen = ctx.used_known = False
            delta_before = len(used)
            operand_xs = [fwd[t] for t in rules.operands(op)]
            terms = _delta_terms(op, operand_xs, change, live.get(name), frozen.get(name), ctx)
            ctx.frozen = ctx.used_known
        # The desiderata are lower bounds: none rests on a claim term that is not attained (`attainment.Unattained`).
        # A part an op may absorb (`_blurred`) leaves its verdicts open (`evaluate`), not its rows.
        claims_ok = not readings.inputs(op, used[delta_before:], "delta")
        fwd_attained = not readings.inputs(op, used[:delta_before], "forward")
        attained = claims_ok and fwd_attained
        carries = claims_ok and name not in weak_params and not any(t in partial and t not in streamed
                                                                    for t in rules.operands(op))
        whole = (claims_ok and name not in weak_params and not any(t in partial for t in rules.operands(op))
                 and not (_in_stream(op) and graph.stream_of(out).name in summed)
                 and (_in_stream(op) or not _role_gaps(_delta_readings(
                     readings, op, change, _delta_params(op, live, frozen, True), a))))
        if not whole and (carries or _in_stream(op)):
            streamed.add(out)
        if not whole:
            partial[out] = dict(NO_CHANGE)
        required = {(read.input_index, read.what)
                    for read in primitives.of(op).regime_reads(op) if read.desideratum}
        for index, what, saturates, gain in dict.fromkeys(ctx.reads):
            t = name if index is None else op.inputs[index]
            if isinstance(t, str):        # the op's own parameter: its init scale and its update
                sigma, mu, grown = live[t].sigma, live[t].mu, live[t].grown
                # a pretrained frozen zero-init parameter's init is the grown size its pretraining updates gave it,
                # witnessed iff those updates are (the same backward structure: `weak_params`)
                weak = t in weak_params
                forward_scale = [sigma] if sigma is not None else typed([grown], weak) if mu is None and grown is not None else []
                change_scale = [] if mu is None else typed([mu], weak)
                why = f"parameter {t} is Theta(1) in training (read by {out.name})"
                read = Read(out.name, op.kind, t, what, saturates, gain, lower(forward_scale, why),
                            lower(change_scale, why), index, desideratum=(index, what) in required)
                reads.append(read)
                witness = lower(forward_scale + change_scale, why)
                if with_desiderata and "nondegenerate" in a.desiderata and witness and read.enforced:
                    compare("nondegenerate", why, Affine(-gain), witness, map(unmarked, forward_scale + change_scale))
                continue
            if t.producer is None:
                continue                      # a graph input has scale exactly 1
            if init_zero[t] and not change_terms_of.get(t) and saturates and (index, what) not in required:
                continue          # zero at every step and every size (a `zero` op's output): no ray where it vanishes
            forward_scale = forward_typed[t]
            # an absorbed change is not read; one the op may absorb part of is not known attained (`absorption`)
            absorbed = op.attrs.get("absorbed", {})
            change_scale = [] if absorbed.get(t.name) else [term for terms in attained_terms_of.get(t, {}).values()
                                                             for term in terms]
            why = f"{t.name} is Theta(1) in training (read by {out.name})"
            read = Read(out.name, op.kind, t.name, what, saturates, gain, lower(forward_scale, why),
                        None if t.name in absorbed else lower(change_scale, why), index,
                        desideratum=(index, what) in required,
                        change_seen=not absorbed.get(t.name), change_open=bool(change_scale) and t.name in absorbed)
            reads.append(read)
            witness = lower(forward_scale + change_scale, why)
            if with_desiderata and "nondegenerate" in a.desiderata and witness and read.enforced:
                visible = change_terms_of[t] if read.change_seen else []
                compare("nondegenerate", why, Affine(-gain), witness, [*map(unmarked, forward_scale), *visible])
        for read in primitives.of(op).regime_reads(op):
            if read.ratio_of is not None:
                t = read.ratio_of
                reads.append(Read(out.name, op.kind, t.name, read.what, read.saturates, read.gain,
                                  lower(forward_typed[t], f"{t.name}'s init over trained scale (read by {out.name})"),
                                  None, None, ratio=True, diagnostic=read.diagnostic))
        at_exact = None                      # the change terms at the inputs' exact scales, for the desiderata
        # the inputs' exact scales an attained change reads: none for one exactly zero at init (`init_zero`: a zero
        # op's output, a zero-init writer's), whose exact form is only a bound
        nonzero = {t: None if init_zero[t] else exact[t] for t in op.inputs}
        # (and for a parameter feeding an identity stream's start, in both builds: `carried_of`)
        if (with_desiderata or out in seeds) and not _in_stream(op):
            at_exact = terms
            if None not in exact_inputs:
                # the same rule with positive reads exact: its minimums are the main build's (negative reads already
                # take `divisors`), and its rows are the main rows with an upper bound F replaced by a smaller value
                # (not `_scratch`: it shares the main build's minimums, adding none)
                scratch = _LPContext(a, known)
                scratch.uncapped = ctx.uncapped
                scratch.exact = {t.name: exact[t] for t in op.inputs}
                # (its `held` is not kept: these terms feed only the desiderata, whose `_term_splits` hold them)
                scratch.divisors, scratch.minimums = ctx.divisors, ctx.minimums
                scratch.deviations = ctx.deviations
                count = len(ctx.minimums)
                at_exact = _delta_terms(op, operand_xs, change, live.get(name), frozen.get(name), scratch)
                assert len(ctx.minimums) == count, "the exact-scale terms introduced a minimum of their own"
            at_exact = at_exact if with_desiderata else None
        learns = non_lazy and not _in_stream(op) and attained
        # an op whose change reads an unattained claim term compares its attained init with its attained change terms
        # alone (`_attained_change`); it is exempt only where none is attained
        witnessed = None
        if not claims_ok and fwd_attained and not _in_stream(op):
            witnessed = _attained_change(readings, op, operand_xs, change, live, frozen, partial,
                                         _carries_attained(op, unattained), name not in weak_params, claims_ok, a,
                                         known, ctx, exact if (with_desiderata or out in seeds)
                                         and None not in exact_inputs else None)
        if not attained and not (witnessed and any(witnessed.values())):
            exempt.append(out.name)
        elif not attained:
            attained_compared.append(out.name)
        has_change = any(terms.values())       # (an op that never changes carries none)
        if learns and carries and op.param is None and id(op) not in maps and has_change:
            carried = _carry(op, operand_xs, carried_of, ctx, nonzero)
            if carried is not None:
                carried_of[out] = carried
        carried = carried_of.get(out) if op.param is None else None
        start_terms = [term for terms in carried.change.values() for term in terms] if carried else []
        if with_desiderata and non_lazy and not _in_stream(op) and (attained or witnessed):
            why = f"{out.name}'s own change is not below its init scale"
            # no own terms: the change is all inherited, through init and grown maps alike (`Derivation.lazy`'s total),
            # but only through witnessed terms: none reading the change of an input with an unattained part (a partial
            # stream's grown sum is its writes' coherent bound), and the stream start's carried change (`_carry`, its
            # noncancellation stated); with none, the tensor is left open
            unwitnessed = {v for t in rules.operands(op) if t in partial for x in change[t].values() if x is not None
                           for v, _ in x.coeffs}
            # (an unattained op carries no start change, `carried_of` holding one for a learning op's output alone:
            # its row is `Derivation._lazy_change`'s attained reading)
            compared = at_exact if attained else {c: witnessed.get(c, []) for c in CHANNELS}
            inherited = [t for t in compared[Channel.PROP] + compared[Channel.PROP_GROWN]
                         if not ctx.read_vars(t) & unwitnessed] + start_terms
            # Choose the channels before restricting to witnesses. A missing own term is not an inherited row.
            own_channels = at_exact[Channel.SHARED] + at_exact[Channel.LOCAL]
            selected = compared[Channel.SHARED] + compared[Channel.LOCAL] if own_channels else inherited
            own = lower(typed(selected, False, weak_updates), why)
            if own is None and (not attained or at_exact[Channel.PROP] + at_exact[Channel.PROP_GROWN]):
                exempt.append(out.name)
            if start_terms and not own_channels:
                carried_reads[out.name] = ", ".join(s.removeprefix("stream ") for s in carried.sources
                                                    if s.startswith("stream "))
            if carried and carried.met:
                met[out.name] = carried.met
            init = [exact[out]] if exact[out] is not None else forward_terms
            budget = _own_budget(op, maps)
            for f in init if own else ():
                possible = own_channels or at_exact[Channel.PROP] + at_exact[Channel.PROP_GROWN]
                # min(init, 1) is the target even where a multiplier's interior has no unit cap.
                cap = Affine(-budget) if Var("F", out.name) in ctx.uncapped else None
                compare("non_lazy", why, Affine(ONE) + f - budget, own, possible, cap)

        if _in_stream(op):
            stream = graph.stream_of(out).name
            prop_var, grown_var = Var("Sprop", stream), Var("S", stream)
            prop, grown = Affine.var(prop_var), Affine.var(grown_var)
            for term in terms[Channel.PROP]:
                ctx.le(term - prop, ONE, f"init-map change of stream {stream}", RowSource("stream", prop_var))
            for term in terms[Channel.PROP_GROWN] + terms[Channel.SHARED] + terms[Channel.LOCAL]:
                ctx.le(term - grown, ONE, f"grown-map change of stream {stream}", RowSource("stream", grown_var))
            ctx.le(prop, ONE, f"stream {stream}'s init-map change is O(1) per step", RowSource("bound", prop_var))
            ctx.le(grown, ONE, f"stream {stream}'s grown-map change is O(1) per step", RowSource("bound", grown_var))
            if out in starts and claims_ok and op.param is None:
                start = _carry(op, operand_xs, carried_of, ctx, nonzero) or _Carried((), {}, ())
                # every view of the stream carries it as the stream's variables take it: init-map change in Sprop
                carried_of[out] = _Carried((f"stream {out.name}", *start.sources), {
                    **{c: [] for c in CHANNELS}, Channel.PROP: start.change.get(Channel.PROP, []),
                    Channel.PROP_GROWN: [term for c in CHANNELS if c != Channel.PROP
                                         for term in start.change.get(c, ())]}, start.met)
            elif (stream_carry := carried_of.get(Graph.stream_of(out))) is not None:
                # a write copying one of the start carry's sources (a re-read of the stream, a tied parameter) can
                # cancel it: no view from here on carries it, so no row reads it (they stay open)
                writes = [t for t in op.inputs if t.producer is None or not _in_stream(t.producer)]
                if set(stream_carry.sources) & {s for t in writes for s in _copy_sources(t)}:
                    del carried_of[Graph.stream_of(out)]
                else:
                    carried_of[out] = stream_carry
            change[out] = {**NO_CHANGE, Channel.PROP: prop, Channel.PROP_GROWN: grown}
            change_terms_of[out] = [prop, grown]
            # a partial stream op carries no attained change: its change is the stream's S, which has no lower-bound form
            attained_terms_of[out] = {Channel.PROP: [prop], Channel.PROP_GROWN: [grown]} if whole else {}
        else:
            # (without desiderata only the presence of an alternative is read: the upper-bound terms, not the exact ones)
            own_terms = terms if at_exact is None else at_exact
            change_terms_of[out] = [term for c in CHANNELS for term in own_terms[c]]
            attained_terms_of[out] = own_terms if whole else witnessed if witnessed is not None else _attained_change(
                readings, op, operand_xs, change, live, frozen, partial, _carries_attained(op, unattained),
                name not in weak_params, claims_ok, a, known, ctx,
                exact if (with_desiderata or out in seeds) and None not in exact_inputs else None)
            if out in seeds and op.param is not None and name not in weak_params and None not in nonzero.values():
                # its own update's witnessed change alone (`_attained_change`'s, whatever else its rule reads): what
                # its inputs' changes build reads their bounds
                carried_of[out] = _Carried((f"parameter {name}",), {
                    c: attained_terms_of[out].get(c, []) if c in (Channel.SHARED, Channel.LOCAL) else []
                    for c in CHANNELS}, ())
            change[out] = {c: _bound_var(ctx, terms[c], Var("D" + c, out.name), f"{out.name} changes by O(1) per step",
                                         capped=capped) for c in CHANNELS}
            if not whole:
                partial[out] = {c: _bound_var(ctx, attained_terms_of[out].get(c, []), Var("A" + c, out.name),
                                              f"{out.name}'s attained change is O(1) per step", capped=capped)
                                for c in CHANNELS}
        ctx.frozen = False
        if noisy or flows:
            scales = [fwd[out]] + [change[out][c] for c in CHANNELS if change[out][c] is not None]
            trained[out] = _bound_var(ctx, scales, Var("T", out.name), f"{out.name} is O(1) in training",
                                      capped=capped)
        for flow in flows:
            if out.name in flow.tensors:
                ctx.deviations[(out, flow.axis)] = _deviation_var(graph, op, fwd, change, trained, live.get(name), ctx,
                                                                  flow)
        if noisy:
            noise[out] = {}
            first = len(ctx.rows)
            for c in noisy:
                ctx.used_known = False
                operands = rules.operands(op)
                noise_terms = _noise_terms(op, [trained[t] for t in operands], [noise[t][c] for t in operands],
                                           frozen.get(name), ctx, c)
                ctx.frozen = ctx.used_known     # rows built from the previous solve's scales
                if _in_stream(op):
                    stream = graph.stream_of(out).name
                    N = Affine.var(Var("N" + c, stream))
                    for term in noise_terms:
                        ctx.le(term - N, ONE, f"{c} of stream {stream}")
                    ctx.le(N, ONE, f"stream {stream}'s {c} is O(1)")
                    noise[out][c] = N
                else:
                    noise[out][c] = _bound_var(ctx, noise_terms, Var("N" + c, out.name), f"{out.name}'s {c} is O(1)",
                                               capped=capped)
                ctx.frozen = ctx.used_known = False
            ctx.noise_rows.update(range(first, len(ctx.rows)))
    relevant = set(ctx.divided)
    diagnostic = {t.name for op in graph.ops
                  for t in primitives.of(op).premise_scale_inputs(op, init_zero.__getitem__)}
    role_terms_of = {}
    for out in reversed(tuple(forward_metadata)):
        if out.name in relevant or out.name in diagnostic:
            op = forward_metadata[out][0]
            role_terms_of[out] = _role_terms(op, live.get(op.param.name if op.param else None), a, known,
                                             len(forward_metadata[out][1]), own_of.get(out), means_of.get(out),
                                             ctx.uncapped)
            inputs = {var.owner for term in role_terms_of[out] for var, coefficient in term.coeffs
                      if var.kind == "F" and coefficient}
            if out.name in relevant:
                relevant.update(inputs)
            if out.name in diagnostic:
                diagnostic.update(inputs)
    positivity, structure = attains_table(), readings.structure()
    forward_attainment = {}
    for out, roles in role_terms_of.items():
        op, terms, claims_attained, typed_terms = forward_metadata[out]
        readings = _symbolic_readings(op, live.get(op.param.name if op.param else None), a, ctx, own_of.get(out),
                                      means_of.get(out))
        term_attained = [any(forward_attained(op, role, values, found, positivity, structure)
                             for values, found in _readings_of(role, readings)) for role in roles]
        forward_attainment[out] = [(term, value and claims_attained and not marked(t))
                                   for term, value, t in zip(terms, term_attained, typed_terms)]
    pruning = _pruned(desiderata, ctx.uncapped)
    binding = _binding_reads(ctx)
    termless = [v for v in binding if v not in ctx.terms]
    if termless:
        raise EngineBug(f"{termless[0]} is read negatively but has no terms to hold it at")
    held, holding = _held_at_terms(binding, ctx.terms, frozenset(ctx.frozen_terms), ctx.pieces, uncapped=ctx.uncapped)
    for split in held:            # a split with one term is a row
        if len(split.alternatives) == 1:
            ctx.frozen = split.frozen
            ctx.le(split.alternatives[0], ONE, split.why)
    ctx.frozen = False
    stability = tuple(ctx.disjunctions) + tuple(split for split in held if len(split.alternatives) > 1)
    frozen_rows = [expr for expr, why in ctx.rows if isinstance(why, Frozen)]
    # a noise channel's rows bound the noise, at most r = O(1) times the trained scale the rule rows already bound
    # (claims.DROPOUT_NOISE): they rest the noise report on the fixed point, not a parameter's rule
    rule_rows = [expr for i, (expr, why) in enumerate(ctx.rows) if isinstance(why, Frozen) and i not in ctx.noise_rows]
    return Build(rows=ctx.rows, stability=stability, desiderata=pruning.after,
                 reads=tuple(reads), exempt=frozenset(exempt),
                 attained_compared=frozenset(attained_compared).difference(exempt),
                 divided=frozenset(ctx.divided),
                 forward_attainment=forward_attainment, imposed=tuple(imposed), pruning=pruning,
                 terms=dict(ctx.terms), frozen_terms=frozenset(ctx.frozen_terms), pieces=dict(ctx.pieces),
                 held=holding, uncapped=frozenset(ctx.uncapped),
                 frozen_reads=frozenset(ctx.known_reads) if frozen_rows else frozenset(),
                 frozen_params=frozenset(v.owner for expr in rule_rows for v, c in expr.coeffs
                                         if c and v.kind in ("sigma", "mu")),
                 capped=frozenset(ctx.capped), known_read=frozenset(known.read), carried_reads=carried_reads,
                 met=met, refusal_only_attainment=frozenset(out.name for out in role_terms_of if out.name not in relevant))


def _reads_upper(terms: list[Affine], op: Op, forward_typed: dict[Tensor, list]) -> bool:
    """Whether op's forward terms read an upper-only typed scale: a tensor's (its variable, or op's trained stream read
    over its first input), which their type then carries."""
    upper = {t.name for t, typed_terms in forward_typed.items() if any(map(marked, typed_terms))}
    stream = op.output.name + TRAINED_STREAM
    return any(c and (v.kind == "F" and v.owner in upper or v.kind == "T" and v.owner == stream
                      and op.inputs[0].name in upper) for term in terms for v, c in term.coeffs)


def _binding_reads(ctx: _LPContext) -> list[Var]:
    """The held forward scales (`_LPContext.held`) some row or stability alternative needs exact: one it reads them in
    that their term rows do not already prove (`_LPContext._proved`), or a case split's alternative."""
    rows = [(expr, ctx.term_rows.get(i), True) for i, (expr, _) in enumerate(ctx.rows)]
    reading = rows + [(alternative, None, False) for d in ctx.disjunctions for alternative in d.alternatives]
    return [v for v in ctx.held
            if any(dict(expr.coeffs).get(v, 0) < 0 and owner != v and not (row and ctx._proved(expr, v, owner))
                   for expr, owner, row in reading)]


def _term_splits(desiderata: tuple[Desideratum, ...], terms: dict[Var, list], frozen_terms: frozenset[Var],
                 pieces: dict[Var, tuple], held: frozenset[Var] = frozenset(),
                 uncapped=frozenset()) -> tuple[Desideratum, ...]:
    """Stability case splits holding each upper-bound variable the desiderata bound from below at one of its terms, and
    so on through those terms and the pieces of exact minimums (`_LPContext.minimum`); pruned as the desiderata are
    (`_pruned`). Only the desiderata solve needs them: every point of the rows has a completion meeting them with the
    same rule exponents. A `Frozen` term reads the previous solve's scales (a saturation's divisor, a trained scale:
    `_frozen_note`), so a split on one (the second result, last in the first) can cut a point whose true divisor is
    smaller (marked ``frozen``). A stream's variables (S, N, V) have no terms and stay loose: its change is the fixed
    point's. Variables the build already ``held`` (`build`: their splits are its rows and stability) are skipped."""
    return _held_at_terms([v for d in desiderata for alternative in d.alternatives for v, c in alternative.coeffs
                           if c < 0], terms, frozen_terms, pieces, held, uncapped)[0]


def _held_at_terms(todo, terms: dict[Var, list], frozen_terms: frozenset[Var], pieces: dict[Var, tuple],
                   held: frozenset[Var] = frozenset(),
                   uncapped=frozenset()) -> tuple[tuple[Desideratum, ...], frozenset[Var]]:
    """`_term_splits` from the variables ``todo``: each held at one of its terms, and so on through those terms, the
    `Frozen` ones last; and every variable reached."""
    found = []
    seen = set(held)
    todo = list(todo)
    while todo:
        v = todo.pop()
        if v in seen:
            continue
        seen.add(v)
        if v in terms:
            alternatives = tuple(Affine.var(v) - term for term in terms[v])
            found.append(Desideratum("stability", alternatives, f"{v} attains one of its terms", v in frozen_terms))
        else:
            alternatives = pieces.get(v, ())
        todo += [u for alternative in alternatives for u, c in alternative.coeffs if c < 0]
    kept = _pruned(found, uncapped).after
    return tuple(d for d in kept if not d.frozen) + tuple(d for d in kept if d.frozen), frozenset(seen - held)


_BUILD_ROW_KEYS = "build row keys"


def _built(graph: Graph, a: Assumptions, known: dict[str, Mono], zero: set[str], grown: dict[str, Mono],
           with_desiderata: bool = False, structure: InitStructure | None = None) -> Build:
    """`build`, once per equal inputs within a `derive` call (`_solve_memo`), a hit replaying the logs the build
    wrote. The key is every input `build` reads; nothing mutates a `Build`."""
    memo = _solve_memo.get()
    if memo is None:
        return build(graph, a, known, zero, grown, with_desiderata, structure)
    # the graph hashes by identity; ``a`` by its `rule_memo.token`'s (its propagation shares can be equal
    # `Envelope`s that print differently), both kept alive by the entry; scales by representation (`Envelope` equality
    # is semantic); ``structure`` is not keyed: it is a function of the graph and ``zero``
    same = rule_memo.token(a)
    key = ("build", graph, id(same), tuple((n, exact_key(v)) for n, v in known.items()), frozenset(zero),
           tuple((n, exact_key(v)) for n, v in grown.items()), with_desiderata)
    if key not in memo:
        made, logs = rule_memo.recorded(lambda: build(graph, a, known, zero, grown, with_desiderata, structure))
        memo[key] = (same, made, logs)
        # Hold the read-only row list while its identity indexes the expression tuple.
        memo.setdefault(_BUILD_ROW_KEYS, {})[id(made.rows)] = (made.rows, tuple(expr for expr, _ in made.rows))
        return made
    memo[key][2].replay()       # the claim reads and branches the skipped build logged
    return memo[key][1]


class _KnownReads(dict):
    """Forward scales by tensor: the exact affine form where there is one, else the previous solve's (``known``, by
    name), else the build's."""
    def __init__(self, exact: dict, known: dict[str, Mono], fwd: dict):
        super().__init__()
        self.exact, self.known, self.fwd = exact, known, fwd

    def __missing__(self, t: Tensor):
        return self.exact[t] if self.exact[t] is not None else self.known.get(t.name, self.fwd[t])


class _Recorded(dict):
    """The previous solve's scales, recording the names read (every read in `build` is a ``get``)."""

    def __init__(self, scales: dict[str, Mono]):
        super().__init__(scales)
        self.read: set[str] = set()

    def get(self, name, default=None):
        self.read.add(name)
        return super().get(name, default)


def _deviation_var(graph: Graph, op: Op, fwd: dict, change: dict, trained: dict, live, ctx: _LPContext, flow):
    """The LP's bound on op's output's trained deviation along the flow's axis (`copies`): the trained scale for a fully
    deviating tensor, else a variable above its init part (none where exact at init, `copies.init_terms`) and its
    trained part (`copies.trained_terms`), kept in ``ctx.deviation_parts``; a stream's one variable of each above every
    stream op's terms, registered at the first stream op visited where the stream can deviate (`Flow.streams`);
    None for copies exact at init that nothing makes deviate. Uncapped: each bound's own O(1) row, no min with the
    trained scale (a case split per tensor; `copies.COPY_DEVIATION`; capping it is open)."""
    out, axis = op.output, flow.axis
    moved = [v for v in change[out].values() if v is not None]
    if out.name not in flow.derived:
        ctx.deviation_parts[(out, axis)] = (fwd[out], _bound_var(ctx, moved, Var("Vt", f"{out.name}@{axis}"),
                                                                 f"{out.name}'s trained deviation is O(1)", "own"))
        return trained[out]
    operands = rules.operands(op)
    parts = [ctx.deviation_parts.get((t, axis), (None, None)) for t in operands]
    inits, trains = [part[0] for part in parts], [part[1] for part in parts]
    xs = [trained[t] for t in operands]
    ctx.used_known = False
    channels = {c: [change[t][c] for t in operands] for c in CHANNELS}
    def terms(inits: list, trains: list) -> tuple[list, list]:
        return ([] if out.name in flow.exact else copies.init_terms(op, xs, inits, live, ctx, flow),
                copies.trained_terms(op, xs, inits, trains, channels, live, None if live is None else live.mu, ctx,
                                     flow))
    init_terms, trained_terms = terms(inits, trains)
    if fold.kept_count(op, axis) is not None:
        alone = terms(copies.cut_stream(op, inits), copies.cut_stream(op, trains))
        init, trained_part = copies.kept_over_depth(graph, op, axis, *alone, ctx.assumptions)
        init_terms += init
        trained_terms += trained_part
    ctx.frozen = ctx.used_known         # rows built from the previous solve's scales (`exact`)
    if not init_terms and not trained_terms and not (_in_stream(op) and graph.stream_of(out).name in flow.streams):
        ctx.frozen = False
        return None
    try:
        if not _in_stream(op):
            found = tuple(_bound_var(ctx, terms, Var(kind, f"{out.name}@{axis}"), f"{out.name}'s {what} is O(1)")
                          for terms, kind, what in ((init_terms, "Vi", "init deviation"),
                                                    (trained_terms, "Vt", "trained deviation")))
            ctx.deviation_parts[(out, axis)] = found
            return _bound_var(ctx, [v for v in found if v is not None], Var("V", f"{out.name}@{axis}"),
                              f"{out.name}'s deviation is O(1)")
        stream = graph.stream_of(out).name
        found = tuple(Affine.var(Var(kind, f"{stream}@{axis}")) for kind in ("Vi", "Vt", "V"))
        for terms, var, what in ((init_terms, found[0], "init deviation"), (trained_terms, found[1], "trained deviation"),
                                 (found[:2], found[2], "deviation")):
            for term in terms:
                ctx.le(term - var, ONE, f"{what} of stream {stream}")
            ctx.le(var, ONE, f"stream {stream}'s {what} is O(1)")
        ctx.deviation_parts[(out, axis)] = found[:2]
        return found[2]
    finally:
        ctx.frozen = False


def _noise_channels(graph: Graph) -> tuple:
    """The noise channels some op of the graph injects into (`Primitive.noise_channel`), in `rules.NOISE_CHANNELS`
    order; empty for most graphs, which then never meet a noise rule."""
    sources = {primitives.of(op).noise_channel(op) for op in graph.ops}
    return tuple(c for c in rules.NOISE_CHANNELS if c in sources)


def _noise_terms(op: Op, xs: list, dxs: list, frozen, ctx, channel) -> list:
    """Terms of op's output noise in a noise channel: its delta rule called in that channel under the channel's
    assumptions (`rules.noise_assumptions`), with the inputs at their trained scales ``xs`` and parameters frozen."""
    saved = ctx.assumptions
    ctx.assumptions, ctx.channel = rules.noise_assumptions(saved, channel), channel
    ctx.emitted = {c: [] for c in Channel}
    try:
        return [ctx.sound(t) for t in rule_delta(op, xs, dxs, frozen, ctx) + ctx.emitted[channel]]
    finally:
        ctx.assumptions, ctx.channel = saved, Channel.SHARED


def _objective_order(graph: Graph, zero: set[str], streams=frozenset()) -> list[Var]:
    """`_objective_segments`, flattened."""
    return [v for _, segment in _objective_segments(graph, zero, streams) for v in segment]


def _objective_segments(graph: Graph, zero: set[str], streams=frozenset()) -> list[tuple[Op, list[Var]]]:
    """Lexicographic maximisation order, by the op each variable is ordered at: `Graph.canonical_ops`, upstream first; a
    parameter at its first use there. Inside a residual stream, the ops are one representative block standing for all L,
    and every block but the first reads the change earlier blocks made to the stream, which the unrolled network
    computes before the block's stream-reading inits: so the stream's init-map and grown-map changes (``Var("Sprop",
    stream)``, ``Var("S", stream)``) are maximised where it starts. Otherwise those inits take what only the first block
    can afford (e.g. after frozen layers), capping the others' change: a lazy stack.
    `_solve` lowers the maximised change to the one the stream's own update terms attain; ``streams``: those ordered
    (`derive` leaves out the ones the op order already attains: the same optimum). Likewise a block's parameters acting
    only on what earlier blocks wrote (`Primitive.deferred_inputs`, e.g. multi-stream mixing) come right after the op
    that writes. A free multiplier a parameter absorbs (`Graph.factor_absorbers`) comes right after that parameter's
    init, the gauge its output's O(1) init row fixes: the two trade, so its init and factor together are maximised before
    its lr (as one weight's init is), whichever op writes the factor."""
    deferred = _deferred_params(graph)
    late = {name for names in deferred.values() for name in names}
    segments, seen = [], set()
    absorbed: dict[str, list[Var]] = {}
    for name, (param, _) in graph.factor_absorbers(zero).items():
        absorbed.setdefault(param, []).append(Var("alpha", name))
    placed = {v for factors in absorbed.values() for v in factors}

    def add(order, p) -> None:
        if p.name not in zero:
            order.append(Var("sigma", p.name))
        order.extend(absorbed.get(p.name, ()))
        if p.trainable:
            order.append(Var("mu", p.name))

    for op in graph.canonical_ops():
        order = []
        if op.stream_role == "start" and op.output.name in streams:
            order.extend((Var("Sprop", op.output.name), Var("S", op.output.name)))
        p = op.param
        if p is not None and p.name not in seen and p.name not in late:   # a shared parameter: at its first use
            seen.add(p.name)
            add(order, p)
        if op.is_free_scale and Var("alpha", op.output.name) not in placed:
            order.append(Var("alpha", op.output.name))
        for name in deferred.get(id(op), ()):
            if name not in seen:
                seen.add(name)
                add(order, graph.params[name])
        segments.append((op, order))
    return segments


Probe = Callable[..., dict[Var, Fraction]]
MAX_ORDERS = 24         # the orders of one trading group `_order_choices` solves (a group of four); beyond: unchecked


class OrderUnchecked(Exception):
    """A probe of `_order_choices` that cannot conclude (its case split over the desiderata ran out of budget)."""


@dataclass(frozen=True)
class Exchange:
    """An exchange `_order_choices` fixed at its midpoint: its statement, the parameters that trade, and how many
    orders' maximal points (the walk's first) the midpoint is the mean of."""
    stated: Stated
    params: tuple[str, ...]
    orders: int


@dataclass
class _Choices:
    """What `_order_choices` found: the rows fixing exchanges at their midpoint (``exchanges``, with the moves they
    make, ``moved``, and each `Exchange`, ``exchanged``) and automorphic ties at their symmetric point (``symmetric``;
    each group's parameters and each variable's lowest and highest value over the group's orders,
    ``symmetric_groups``, stated once solved), the statements, and the statements each parameter's rule rests on
    (``by_param``)."""
    exchanges: list = field(default_factory=list)
    moved: dict = field(default_factory=dict)
    exchanged: list = field(default_factory=list)
    symmetric: list = field(default_factory=list)
    symmetric_groups: list = field(default_factory=list)
    stated: list = field(default_factory=list)
    by_param: dict = field(default_factory=dict)

    def state(self, statement: Stated, params) -> None:
        self.stated.append(statement)
        for name in params:
            self.by_param[name] = self.by_param.get(name, ()) + (statement,)

    def merge(self, other: "_Choices") -> None:
        self.exchanges += other.exchanges
        self.moved.update(other.moved)
        self.exchanged += other.exchanged
        self.symmetric += other.symmetric
        self.symmetric_groups += other.symmetric_groups
        self.stated += other.stated
        for name, items in other.by_param.items():
            self.by_param[name] = self.by_param.get(name, ()) + items


def _order_choices(graph: Graph, segments: list[tuple[Op, list[Var]]], order: list[Var], axes: list[str],
                   values: dict[Var, dict[str, Fraction]], probe: Probe, respects: Callable[[dict[str, str]], bool],
                   levels: dict | None = None) -> _Choices:
    """Where the order within a depth of `Graph.canonical_classes` decides the solution ``values``: an op's variables
    below what they reach maximised first among the depth's (``probe``: the lexicographic maximum of the objectives with
    the given variables held, on one axis; without the desiderata if ``kept`` is False; `OrderUnchecked` where it
    cannot conclude). A tie class (its order a spelling) splits into the groups that trade. A group whose orders all
    differ by exact rescalings of the loss (`_is_exchange`) is fixed at the mean of their solutions, the exchange split
    equally; else one an automorphism of the graph exchanges (`Graph.automorphism`) that also ``respects`` what the
    solve reads beside the graph (what the assumptions hold for each name, given inits) at its symmetric point (equal
    rules); else, as where the read counts decide, the order is a selection, stated on the derivation and on each
    parameter's rule. ``levels``: the depths to check (`_level_key` -> their trading groups, which are not searched
    again; None: every depth, searched); each group checked is added to `_exchanged_levels`."""
    live = set(order)
    of_op = {id(op): [v for v in segment if v in live] for op, segment in segments}
    found = _Choices()

    def tail(ops: list[Op]) -> tuple[list[Var], dict[str, dict[Var, Fraction]]]:
        """The order from the ops' first variable on, and per axis the solution's values held before it."""
        start = order.index(of_op[id(ops[0])][0])
        return order[start:], {axis: {v: values[v][axis] for v in order[:start]} for axis in axes}

    def rises(op: Op, held: dict[str, dict[Var, Fraction]], kept: bool) -> bool:
        return any(probe(of_op[id(op)], axis, held[axis], kept)[v] > values[v][axis]
                   for axis in axes for v in of_op[id(op)])

    def below(ops: list[Op]) -> list[Op]:
        _, held = tail(ops)
        # the first is at its maximum; the desiderata only lower one: checked where the solve without them rises
        return [op for op in ops[1:] if rises(op, held, False) and rises(op, held, True)]

    def solutions(ops: list[Op], ranked: list[list[Op]]) -> list[dict[Var, dict[str, Fraction]]]:
        """The solutions with ``ops`` (consecutive in the order) maximised in each ranking."""
        rest, held = tail(ops)
        rest = rest[sum(len(of_op[id(op)]) for op in ops):]
        points = []
        for ranking in ranked:
            objectives = [v for op in ranking for v in of_op[id(op)]] + rest
            per_axis = {axis: probe(objectives, axis, held[axis]) for axis in axes}
            points.append({v: {axis: per_axis[axis][v] for axis in axes} for v in objectives})
        return points

    def trading(members: list[Op], lowered: list[Op]) -> list[list[Op]]:
        """The members in groups that trade, in walk order; groups of one dropped. A lowered member is linked with each
        earlier one whose release alone (the other earlier ones held) lets it rise, or with all earlier ones if none
        alone does; groups move independently, so only orders within a group matter."""
        _, before = tail(members)
        group = {id(op): {id(op)} for op in members}
        for op in lowered:
            earlier = members[:members.index(op)]

            def held_scales(free: Op) -> dict[str, dict[Var, Fraction]]:
                return {axis: {**before[axis], **{v: values[v][axis] for m in earlier if m is not free
                                                  for v in of_op[id(m)]}} for axis in axes}
            for other in [m for m in earlier if rises(op, held_scales(m), False)] or earlier:
                joined = group[id(op)] | group[id(other)]
                for key in joined:
                    group[key] = joined
        groups = {id(g): g for g in group.values() if len(g) > 1}.values()
        return [[op for op in members if id(op) in g] for g in groups]

    def orders(members: list[Op], group: list[Op]) -> list[list[Op]]:
        """``members`` with ``group``'s places taken by each other order of it."""
        ranked = []
        for permuted in list(itertools.permutations(group))[1:]:
            rest = iter(permuted)
            ranked.append([next(rest) if op in group else op for op in members])
        return ranked

    def listed(ops: list[Op]) -> tuple[str, ...]:
        return tuple(sorted(op.param.name if op.param is not None else op.output.name for op in ops))

    def named(ops: list[Op]) -> str:
        return ", ".join(listed(ops))

    def params(ops: list[Op]) -> list[str]:
        return [op.param.name for op in ops if op.param is not None]

    def midpoint(group: list[Op], points) -> dict[Var, Mono]:
        """Each moved variable's mean over the orders' solutions (``values`` the walk's, then ``points``), or its value
        at the order `exchange_orders` names for the moved parameters."""
        solutions = [values, *points]
        moved = [v for op in group for v in of_op[id(op)] if any(
            point[v][axis] != values[v][axis] for point in points for axis in axes)]
        order = (exchange_orders.get() or {}).get(tuple(sorted({v.owner for v in moved})))

        def at(v: Var, axis: str) -> Fraction:
            if order is None:
                return sum(solution[v][axis] for solution in solutions) / len(solutions)
            return solutions[order][v][axis]
        return {v: Mono.from_dict({axis: at(v, axis) for axis in axes}) for v in moved}

    def symmetric(group: list[Op]) -> list[tuple[Op, Op]] | None:
        """Pairs of the group the graph's automorphisms exchange, connecting all of it; None if they do not."""
        def exchanges(a: Op, b: Op) -> bool:
            if a.param is None or b.param is None or [v.kind for v in of_op[id(a)]] != [v.kind for v in of_op[id(b)]]:
                return False
            names = _automorphism(graph, a.param.name, b.param.name)
            return names is not None and respects(names)
        pairs = [(a, b) for a, b in itertools.combinations(group, 2) if exchanges(a, b)]
        linked = {id(group[0])}
        for _ in group:
            linked |= {id(x) for a, b in pairs for x in (a, b) if id(a) in linked or id(b) in linked}
        return pairs if len(linked) == len(group) else None

    def fix(group: list[Op], ranked, points, how: str, structural: bool = False) -> None:
        """``structural``: the order is the read counts', kept where every other order is a rescaling of it."""
        if all(_is_exchange(graph, point, values) for point in points):
            if structural:
                return
            mean = midpoint(group, points)
            if not mean:
                return
            owners = tuple(sorted({v.owner for v in mean}))
            traded = ", ".join(owners)
            why = f"the exchange of {traded} at its midpoint"
            found.exchanges += [row for v, m in mean.items()
                                for row in ((Affine.var(v) - m, why), (m - Affine.var(v), why))]
            found.moved.update(mean)
            taken = {owner: ", ".join(f"{v} = {m}" for v, m in sorted(mean.items(), key=str) if v.owner == owner)
                     for owner in owners}
            statement = Stated(EXCHANGE_MIDPOINT, f"They trade exactly (a rescaling of the loss) and only the {how} "
                               "ranks them; each is taken at the mean of its maximal points over every order of the "
                               "members that trade.", at=owners,
                               reasons=tuple(f"{owner}: {taken[owner]}" for owner in owners))
            found.state(statement, ())
            found.exchanged.append(Exchange(statement, owners, len(points) + 1))
            return
        pairs = symmetric(group)
        if pairs is not None:
            why = f"the symmetric point of {named(group)}"
            found.symmetric += [row for a, b in pairs for u, w in zip(of_op[id(a)], of_op[id(b)])
                                for row in ((Affine.var(u) - Affine.var(w), why), (Affine.var(w) - Affine.var(u), why))]
            spread = {v: tuple(Mono.from_dict({axis: pick(p[v][axis] for p in (values, *points)) for axis in axes})
                               for pick in (min, max)) for op in group for v in of_op[id(op)]}
            found.symmetric_groups.append((params(group), spread))
            return
        ranking, point = next((r, point) for r, point in zip(ranked, points) if not _is_exchange(graph, point, values))
        moved, laws = _rescaled(point, values), rescalings(graph)
        rests = laws.rests_on(moved) if moved is not None and laws.spanned(moved) else ()
        only = f" (one exact only under {', '.join(s.name for s in rests)} does)" if rests else ""
        found.state(Stated(ORDER_SELECTION, f"The {how} orders them; maximised in the order "
                           f"{', '.join(named([op]) for op in ranking)} they give a point no exact rescaling of the "
                           f"loss maps to the derived one{only}, and no automorphism of the graph exchanges them.",
                           at=listed(group)), params(group))

    def unchecked(ops: list[Op], why: str) -> None:
        found.state(Stated(ORDER_UNCHECKED, "Whether their order decides the rules is not checked.", at=listed(ops),
                           reasons=(f"{named(ops)}: {why}",)), params(ops))

    remembered, whole = _exchanged_levels(), found
    for level in graph.canonical_classes():
        key = _level_key(level)
        if levels is not None and key not in levels:
            continue
        ops = [op for tied in level for op in tied if of_op[id(op)]]
        found, checked = _Choices(), set()      # the level's, kept only if all of it concludes
        try:
            lowered = below(ops) if levels is None and len(ops) > 1 else []
            if levels is None and not lowered:
                continue
            decided = []
            for tied in level:
                members = [op for op in tied if of_op[id(op)]]
                if levels is not None:          # the groups an earlier check found (`_exchanged_levels`)
                    groups = [g for g in ([op for op in members if op.output.name in names] for names in levels[key])
                              if len(g) > 1]
                elif len(members) < 2 or not (risen := below(members)):
                    continue
                else:
                    groups = trading(members, risen)
                decided += members
                for group in groups:
                    checked.add(tuple(op.output.name for op in group))
                    if math.factorial(len(group)) - 1 > MAX_ORDERS:
                        unchecked(group, f"{len(group)} members trade: more orders than MAX_ORDERS = {MAX_ORDERS}")
                        continue
                    ranked = orders(members, group)
                    fix(group, ranked, solutions(members, ranked), "operand walk")
            late = [op for op in lowered if op not in decided]
            if late:
                ranked = [late[:1] + [op for op in ops if op is not late[0]]]
                fix(ops, ranked, solutions(ops, ranked), "read-count tie-break", structural=True)
        except OrderUnchecked as error:     # the whole level stays at the walk's point
            found = _Choices()
            unchecked(ops, f"{error}; the depth is left at the operand walk's point")
        else:
            remembered.setdefault(key, set()).update(checked)
        whole.merge(found)
    return whole


def _automorphism(graph: Graph, a: str, b: str) -> dict[str, str] | None:
    """`Graph.automorphism` exchanging ``a`` and ``b``, once per `derive` call (`_solve_memo`; the entry keeps the
    graph)."""
    memo = _solve_memo.get()
    if memo is None:
        return graph.automorphism({a: b, b: a})
    known = memo.setdefault("automorphisms", {})
    if (id(graph), a, b) not in known:
        known[id(graph), a, b] = graph, graph.automorphism({a: b, b: a})
    return known[id(graph), a, b][1]


def _respects(names: dict[str, str], assumptions: Assumptions, given: dict[str, dict]) -> bool:
    """Whether renaming by ``names`` (`Graph.automorphism`) also maps what the solve reads beside the graph onto
    itself: what ``assumptions`` hold for each name (`Assumptions.held_for`: the optimizer reaches the solve only
    there, `_for`) and the ``given`` tables (inits, zero inits, pretrained parts, multipliers, by name)."""
    return all(assumptions.held_for(names.get(n, n)) == assumptions.held_for(n)
               and all(table.get(names.get(n, n)) == table.get(n) for table in given.values()) for n in names)


def _level_key(level: list[list[Op]]) -> tuple[str, ...]:
    return tuple(sorted(op.output.name for tied in level for op in tied))


def _exchanged_levels() -> dict:
    """The depths (`_level_key` -> their groups' op outputs) where `_order_choices` fixed an exchange in this `derive`
    call (`_solve_memo`): the solves before the final ones check only these; a fresh dict outside a `derive` call."""
    memo = _solve_memo.get()
    return {} if memo is None else memo.setdefault("exchanged levels", {})


# `_order_choices`' statements; each text opens with the parameters it names
EXCHANGE_MIDPOINT = "exchange midpoint"
SYMMETRIC_POINT = "symmetric point"
ORDER_SELECTION = "order selection"
ORDER_UNCHECKED = "order choice unchecked"


def _is_exchange(graph: Graph, point: dict[Var, dict[str, Fraction]], values: dict[Var, dict[str, Fraction]]) -> bool:
    """Whether ``point`` is ``values`` rescaled exactly (`rescaling.Rescalings.exact`: resting on nothing)."""
    moved = _rescaled(point, values)
    return moved is not None and rescalings(graph).exact(moved)


def _rescaled(point: dict[Var, dict[str, Fraction]], values: dict[Var, dict[str, Fraction]]) -> dict[str, Mono] | None:
    """Each parameter's move from ``values`` to ``point``, its sigma and mu moved by one scale; None where they move
    apart or anything else moves."""
    moved: dict[str, Mono] = {}
    for v, by_axis in point.items():
        shift = Mono.from_dict({axis: x - values[v][axis] for axis, x in by_axis.items()})
        if v.kind not in ("sigma", "mu"):
            if shift != ONE:
                return None
        elif moved.setdefault(v.owner, shift) != shift:
            return None
    return moved


def rescalings(graph: Graph):
    """`rescaling.Rescalings` of ``graph``, built once per `derive` call (`_solve_memo`; the entry keeps the graph)."""
    from .rescaling import Rescalings        # (imports solve)
    memo = _solve_memo.get()
    if memo is None:
        return Rescalings.of(graph)
    built = memo.setdefault("rescalings", {})
    if id(graph) not in built:
        built[id(graph)] = graph, Rescalings.of(graph)
    return built[id(graph)][1]


@contextmanager
def _probing():
    """The context of `_order_choices`' solves: uncertified, memoised apart from the derivation's own solves."""
    memo = _solve_memo.get()
    tokens = [(var, var.set(value)) for var, value in ((_solve_memo, None if memo is None else memo.setdefault(
        "probes", {})), (_solve_certificates, None), (_branch_requests, None), (probing, True))]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _deferred_params(graph: Graph) -> dict[int, list[str]]:
    """id(op) -> the parameters ordered right after that op (`Primitive.deferred_inputs`): those upstream of its
    deferred inputs within its stream's block and not upstream of its other inputs, in canonical order."""
    out: dict[int, list[str]] = {}
    ops = graph.canonical_ops()
    for op in ops:
        inputs = primitives.of(op).deferred_inputs(op)
        if not inputs:
            continue
        from .roles import blocks                       # (roles imports the primitives, as this module does)
        block = {id(o) for b in blocks(graph).values() for o in b.ops}
        keep = upstream_params([t for i, t in enumerate(op.inputs) if i not in inputs])
        late = upstream_params([op.inputs[i] for i in inputs], within=block) - keep
        names: list[str] = []
        for o in ops:
            if o.param is not None and o.param.name in late and o.param.name not in names:
                names.append(o.param.name)
        out[id(op)] = names
    return out


def upstream_ops(tensors: list[Tensor], within: set[int] | None = None, *, seen=None) -> list[Op]:
    """Upstream ops (only in ``within`` if given). Share ``seen`` across roots for a single traversal."""
    found, seen, todo = [], set() if seen is None else seen, list(tensors)
    while todo:
        t = todo.pop()
        op = t.producer
        if op is None or id(op) in seen or (within is not None and id(op) not in within):
            continue
        seen.add(id(op))
        found.append(op)
        todo.extend(op.inputs)
    return found


def upstream_params(tensors: list[Tensor], within: set[int] | None = None) -> set[str]:
    """The parameters of the ops the tensors are computed from (only ops in ``within``, by id, if given)."""
    return {op.param.name for op in upstream_ops(tensors, within) if op.param is not None}


def downstream(graph: Graph, starts) -> set[Tensor]:
    """``starts`` and the tensors computed from them."""
    found = set(starts)
    for op in graph.ops:
        if found.intersection(op.inputs):
            found.add(op.output)
    return found


def _entry_rows(d: Derivation, key, op: Op) -> list[tuple[str, str]]:
    """The rows an ATTAINS entry ``key`` of ``op`` sits on, as `rests_on` keys, its role read as `attainment.symbols`
    names operands: its forward row; its change row where each change it reads (``dx<name>``, ``mu``) is live; the
    gradient of the input its backward role names (``in<name>:``; every input's without one); its parameter's row.
    Empty for an entry naming an absent optional slot (`attainment.input_names`): it is not a term of op's rules. Any
    other name op lacks raises; a slot name op lacks reads as absent (no kind declares its slots)."""
    direction, out, names = key[1], op.output.name, operand_names(op)
    role = key[4].removeprefix(role_prefix(op))
    head, named, terms = role.partition(": ")
    tokens = [token.rpartition("*")[2] for token in re.split("[+-]", terms if named else role)]
    absent = {token[token.startswith("dx") + 1:] for token in tokens if token.startswith(("x", "dx"))} - set(names)
    if named and direction == "backward":
        absent |= {head.removeprefix("in") if head.startswith("in") else head} - set(names)
    if absent:
        if "slots" in op.attrs and all(name.startswith("_") for name in absent):
            return []
        raise ValueError(f"entry {key} names operands {sorted(absent)} that {op.kind} {out!r} lacks ({names})")
    if direction == "forward":
        return [("forward", out)]
    if direction == "param_activation":
        return [] if op.param is None else [("param", op.param.name)]
    if direction == "backward":
        return [("grad", t.name) for i, t in enumerate(op.inputs) if not named or f"in{names[i]}" == head]
    if direction != "delta":
        raise ValueError(f"entry {key}: no direction {direction!r}")
    return [("delta", out)] if all(_change_live(d, op, names, token) for token in tokens) else []


def _change_live(d: Derivation, op: Op, names: tuple[str, ...], token: str) -> bool:
    """Whether a change role's ``token`` is live: ``mu`` a trainable parameter's, ``dx<name>`` an operand's that
    changes; any other token reads no change."""
    if token == "mu":
        return op.param is not None and op.param.trainable
    return not token.startswith("dx") or d.delta[rules.operands(op)[names.index(token[2:])].name] is not None


def _premises_by_rule(d: Derivation, structure: InitStructure, gradient_sized, decided: frozenset = frozenset(),
                      placed: dict[int, list[Stated]] | None = None) -> dict[str, tuple[Stated, ...]]:
    """Per trainable parameter, the premises under the rows its rule reads (`rests_on` at the training gradient scale, a
    superset of the init one's reads, ``gradient_sized`` its changes reading their parameters' gradients): its uses'
    forward and change rows and its gradient row, and the premises on the change rows its uses feed (where its change
    is attained; their closure is the other steps', not its own). On the rows: the regimes each row's rule logs, each
    charged entry's reading (`InitStructure.charged`), only where its op's rule reads it if its rules gate it on a
    count (`_count_gated`), and each reading an op's certificates leave undischarged (`measurable.stated`) on the rows
    whose rule logs it (`_op_rows_logging`), on all its rows where none does (its op's declared scope, marked
    `BROAD_PREMISE_EXPORT`), except those the derivation decided at that op (``decided``: (id(op), premise) pairs).
    ``placed``: filled with the derived premises (`claims.rests.DERIVED`) each op's rows logged, by id(op).
    `upstream_stated` premises are a separate channel (`_state_upstream_premises`)."""
    own, closure = _row_premises(d, structure, gradient_sized, decided, placed)
    found = {}
    for name, p in d.graph.params.items():
        uses = [op.output for op in d.graph.ops if op.param is p]
        fed = downstream(d.graph, uses)
        rows = [(quantity, t.name) for t in uses for quantity in ("forward", "delta")] + [("param", name)]
        crossed = (own.get(("delta", t.name), ()) for t in fed)
        if p.trainable and (premises := _union(*(closure.get(row, ()) for row in rows), *crossed)):
            found[name] = tuple(sorted(premises, key=lambda s: s.name))    # canonical: no op order leaks in
    return found


def forward_premises(d: Derivation, name: str) -> tuple[Stated, ...]:
    """What tensor ``name``'s init order rests on: the premises under its forward row and the rows it rests on, those on
    its cone's rows (`_row_premises`: a positivity reading sits on its op's gradient rows) and the init law's
    noncancellation of the cone's correlated operands (`provenance.correlated_operands`)."""
    from .provenance import correlated_operands, noncancelling, scoped, zero_set     # cycle: provenance imports solve
    cone = upstream_ops([d.graph.tensors[name]])
    with scoped(zero_set(d)):
        zero = {p for p, s in d.scales.items() if s.sigma is None}
        own, closure = _row_premises(d, _init_structure(d.graph, zero, d.assumptions), d.gradient_sized)
    rows = [row for op in cone for row in (("forward", op.output.name), *(("grad", t.name) for t in op.inputs))]
    met = [c for c in correlated_operands(d.graph)[0]
           if c.op in {op.output.name for op in cone} and c.premised]
    found = _union(closure.get(("forward", name), ()), *(own.get(row, ()) for row in rows))
    found = {s for s in found if s is not BROAD_PREMISE_EXPORT} | ({noncancelling(met)} if met else set())
    return tuple(sorted(found, key=lambda s: s.name))


def _row_premises(d: Derivation, structure: InitStructure, gradient_sized, decided: frozenset = frozenset(),
                  placed: dict[int, list[Stated]] | None = None) -> tuple[dict, dict]:
    """(by row, the premises on it; by row, those under it and the rows it rests on: `rests_on`), as
    `_premises_by_rule` places them (``placed`` as there)."""
    facts, own = measurable.analyse(d.graph), {}
    trained = replace(d.assumptions, gradient_scale=GradientScale.TRAINING)
    logging = _op_rows_logging(d, trained)
    count_gated: dict[int, set[str]] = {}     # per op, not per charged entry
    for reading, charging in structure.charged().items():
        for key, op in charging:
            if id(op) not in count_gated:
                count_gated[id(op)] = _count_gated(op)
            gated = _matches(reading, count_gated[id(op)])
            for row in _entry_rows(d, key, op):
                if not gated or _matches(reading, logging.get((id(op), row), set())):
                    own[row] = _union(own.get(row, ()), (reading,))
    held = {id(op): measurable.discharged(op, facts) for op in d.graph.ops}
    outputs = {id(op): op.output.name for op in d.graph.ops}
    for (at, row), regimes in logging.items():
        logged = tuple(r for r in regimes.values()
                       if r.name not in HELD_KINDS and (at, r) not in decided and r not in held.get(at, ()))
        own[row] = _union(own.get(row, ()), logged)
        if placed is not None:
            placed.setdefault(at, []).extend(r for r in logged if r.name in premises_table.DERIVED
                                             and (outputs[at], r.name) not in d.refuted_premises)
    for op in d.graph.ops:
        rows = [("forward", op.output.name), ("delta", op.output.name)] + [("grad", t.name) for t in op.inputs] + (
            [] if op.param is None else [("param", op.param.name)])
        for premise in measurable.stated(op, facts, d.assumptions):
            if (id(op), premise) in decided or (op.output.name, premise.name) in d.refuted_premises:
                continue
            read = [row for row in rows if _matches(premise, logging.get((id(op), row), set()))]
            for row in read or rows:
                own[row] = _union(own.get(row, ()), (premise,) if read else (premise, BROAD_PREMISE_EXPORT))
    return own, rests_on(d.graph, own, trained, gradient_sized)


def _matches(premise: Stated, logged) -> bool:
    """Whether ``premise`` is among ``logged`` (names), at either gradient scale (`Stated.trained`)."""
    return premise.name in logged or (premise.trained is not None and premise.trained.name in logged)


def _op_rows_logging(d: Derivation, assumptions: Assumptions) -> dict[tuple[int, tuple[str, str]], dict[str, Stated]]:
    """By (id(op), row) the regimes op's rule for that row logged, by name (`claims.core.regimes_read`, gated by
    the count each sums over): its forward and change rules' in the derivation's passes (`Derivation.row_regimes`),
    its backward's per input gradient and its parameter's own gradient reading's (`provenance._gradient_flow`), where
    the loss gradient reaches it and a trained parameter lies upstream of the input (`provenance.backward_regimes`)."""
    from .provenance import _gradient_flow      # cycle: provenance imports solve
    flows, own_readings, _, live, upstream = _gradient_flow(d.graph, assumptions, d.scales, solve_axes=d.solve_axes)
    out: dict[tuple[int, tuple[str, str]], dict[str, Stated]] = {}

    def add(op, row, regimes):
        out.setdefault((id(op), row), {}).update((r.name, r) for r in regimes)
    for op in d.graph.ops:
        for quantity in ("forward", "delta"):
            add(op, (quantity, op.output.name), d.row_regimes.get((quantity, op.output.name), ()))
        if op.output.name not in live:      # the loss gradient never reaches it: its backward is not read
            continue
        for name, regimes in flows[op]:
            if upstream[name]:              # kept where a trained parameter upstream of the input reads its gradient
                add(op, ("grad", name), regimes)
        if op in own_readings:
            add(op, ("param", op.param.name), own_readings[op])
    return out


def _count_gated(op: Op) -> set[str]:
    """The names of the regimes op's rules read only over a growing count: their `rulelang.Under`s with a count and the
    regimes of the claims they read that declare one (`Claim.over`). Empty for an op without a rule set."""
    from . import claims, rulelang              # cycle: the rule language imports solve's modules
    rule_set = primitives.of(op).rule_set
    if rule_set is None:
        return set()
    nodes = [n for _, roots in rule_set.roots() for r in roots for n in rulelang.walk(r)]
    gated = {s.name for n in nodes if isinstance(n, rulelang.Under) and n.over is not None for s in n.stated}
    read = (getattr(claims, name) for name in rule_set.claims())
    return gated | {c.regime.name for c in read if c.regime is not None and c.over is not None}


def _export_premises(d: Derivation, gradient_sized, decided: frozenset = frozenset()) -> None:
    """Adds each rule's `_premises_by_rule` to `param_stated` and `stated`, under the derivation's zero set, and
    `BROAD_PREMISE_EXPORT` to `conventions` where some rule reads a premise placed on all its op's rows;
    ``gradient_sized``: the parameters whose step reads its gradient's scale (`rests_on`); ``decided``: the op premises
    the derivation decided (`_premises_by_rule`)."""
    from .provenance import scoped, zero_set     # cycle: provenance imports solve
    with scoped(zero_set(d)):
        zero = {name for name, s in d.scales.items() if s.sigma is None}
        structure = _init_structure(d.graph, zero, d.assumptions)
        placed: dict[int, list[Stated]] = {}
        by_rule = _premises_by_rule(d, structure, gradient_sized, decided, placed)
        outputs = {id(op): op.output.name for op in d.graph.ops}
        d.op_stated = {**d.op_stated, **{outputs[at]: tuple(dict.fromkeys(d.op_stated.get(outputs[at], ()) + tuple(found)))
                                         for at, found in placed.items() if found}}
        for name, found in by_rule.items():
            stated = tuple(s for s in found if s is not BROAD_PREMISE_EXPORT)
            d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + stated))
            d.stated = tuple(dict.fromkeys(d.stated + tuple(s for s in stated if s.name not in HELD_KINDS)))
            if len(stated) < len(found):        # some rule reads a premise placed on all its op's rows
                d.conventions = tuple(dict.fromkeys(d.conventions + (BROAD_PREMISE_EXPORT,)))
        # Every public gradient report, including evaluation at given scales,
        # reads consumer sums under the zero set of these very rows.
        _state_consumer_sums(d)


class RowSource(NamedTuple):
    """What an LP row bounds, recorded where `build` emits it: ``kind`` "term" (a term of the upper-bound variable
    ``var``), "own" (a term of ``var`` that is its tensor's own change: its definition), "stream" (a term of the
    residual stream change ``var``) or "bound" (``var`` <= 1)."""
    kind: str
    var: Var


class RowLog:
    """The provenance of the LP rows `build` emits while a `row_log` is live, by build (the id of its rows): per row
    the op and phase ("forward" or a change channel) of the rule call running, else of the last top-level one, and its
    `RowSource`; per (id(op), phase) the records ``call(op, direction, xs, dxs, p, ctx)`` makes of the rule calls whose
    terms the build's rows bound (each carrying ``feeds``, the id of its context's `_LPContext.feeds`); and the build's
    exact-minimum pieces."""

    def __init__(self, call: Callable):
        self.call = call
        self.builds: dict[int, tuple] = {}
        self.building = False

    def begin(self) -> None:
        """Not reentrant: a `build` nested in the one running would reset its rows (`_build_rows` nests none)."""
        self.building = True
        self.op, self.phase, self.nested = None, "", False
        self.calls: dict[tuple[int, str], list] = {}
        self.rows: list[tuple] = []         # (op, phase, the context the row went to, its source)

    def row(self, ctx: _LPContext, source: RowSource | None) -> None:
        if self.building:
            self.rows.append((self.op, self.phase, ctx, source))

    def called(self, ctx: _LPContext, op: Op, phase: str, args: tuple, run: Callable, direction: str = "delta"):
        """``run()``, a ``direction`` rule call of ``op`` in ``ctx`` logged under ``phase``: recorded (once per equal
        record) unless its terms are dropped, and the rows emitted meanwhile attributed to it; a top-level call's
        attribution stays for the rows of its terms."""
        if not self.building:
            return run()
        if not ctx.requirements_only:
            calls = self.calls.setdefault((id(op), phase), [])
            made = self.call(op, direction, *args, ctx)
            if made not in calls:
                calls.append(made)
        outer = self.op, self.phase, self.nested
        self.op, self.phase, self.nested = op, phase, True
        try:
            return run()
        finally:
            self.nested = outer[2]
            if outer[2]:
                self.op, self.phase = outer[:2]

    def keep(self, built: Build) -> None:
        """The build's log: only its main context's rows, and the calls whose terms they bound (`_LPContext.feeds`).
        Keyed by ``id(rows)``: the entry holds ``rows``, so no other list takes that id while the log lives."""
        rows = built.rows
        sources = [(op, phase, source) for op, phase, ctx, source in self.rows if ctx.rows is rows]
        calls = {key: kept for key, records in self.calls.items()
                 if (kept := [record for record in records if record.feeds == id(rows)])}
        self.builds[id(rows)] = (rows, sources, calls, dict(built.pieces))

    def extended(self, rows: list, base: list) -> None:
        """``rows``: a kept build's ``base`` rows, then rows no rule emitted (`_solve_rows`' exchange midpoints). An
        unkept ``base`` (built before the log) keeps ``rows`` unkept too."""
        if id(base) in self.builds:
            _, sources, calls, pieces = self.builds[id(base)]
            self.builds[id(rows)] = (rows, sources + [(None, "", None)] * (len(rows) - len(base)), calls, pieces)


class AxisSolve(NamedTuple):
    """One `_solve_axis` call: its inputs and solution (`solve_log`)."""
    rows: list
    variables: list[Var]
    order: list[Var]
    axis: str | dict
    pinned: dict[Var, Fraction]
    solution: dict[Var, Fraction]
    desiderata: tuple


@dataclass
class LoggedSolve:
    """One coupled `_solve`: the `_solve_axis` calls made while it ran, the derivation it returned and, where
    `_check_previous_solve` certified its frozen reads, the formal system (`frozen_reads.Formal`) and its build."""
    calls: list[AxisSolve] = field(default_factory=list)
    derivation: Derivation | None = None
    fixed_point: tuple | None = None


class SolveLog:
    """The `_solve`s that looked for couplings (`derive`'s final ones, one per share step) while a `solve_log` is live.
    A solve made after one returned (a check on its result) is none of its calls. An exchange's certifying re-derives
    (`exchange.certify`, under `exchange_orders`) are not logged."""

    def __init__(self):
        self.solves: list[LoggedSolve] = []
        self.running: LoggedSolve | None = None

    def of(self, derivation) -> LoggedSolve | None:
        """The last solve that returned ``derivation`` or what it is a copy of: copies share its pruning trace, which
        every coupled solve sets (`_solve_rows`)."""
        if derivation.pruning is None:
            raise ValueError("the derivation has no pruning trace, so no logged solve is identified as its own")
        return next((made for made in reversed(self.solves) if made.derivation.pruning is derivation.pruning), None)


@contextmanager
def row_log(call: Callable):
    """Log the provenance of every LP row built meanwhile (`RowLog`; ``call`` makes a rule call's record)."""
    log = RowLog(call)
    token = _row_log.set(log)
    try:
        yield log
    finally:
        _row_log.reset(token)


@contextmanager
def solve_log():
    """Log the final solve's axis solves meanwhile (`SolveLog`)."""
    log = SolveLog()
    token = _solve_log.set(log)
    try:
        yield log
    finally:
        _solve_log.reset(token)


_row_log: ContextVar[RowLog | None] = ContextVar("_row_log", default=None)
_solve_log: ContextVar[SolveLog | None] = ContextVar("_solve_log", default=None)     # `_logged_solve`
_solve_memo: ContextVar[dict | None] = ContextVar("_solve_memo", default=None)     # `_solve_axis` solutions, `_built`
_solve_certificates: ContextVar[list[SolveCertificate] | None] = ContextVar("_solve_certificates", default=None)
_branch_requests: ContextVar[list | None] = ContextVar("_branch_requests", default=None)
# id(certificate) -> (the certificate, kept alive so its id is not reused, its gradient evaluator)
_gradient_evaluators: ContextVar[MutableMapping[int, tuple[object, Callable]] | None] = ContextVar(
    "_gradient_evaluators", default=None)
probing: ContextVar[bool] = ContextVar("probing", default=False)      # inside `_order_choices`' probe solves
# traded parameters -> the order (0: the walk's) whose maximal point `_order_choices` fixes instead of the orders' mean
exchange_orders: ContextVar[dict[tuple[str, ...], int] | None] = ContextVar("exchange_orders", default=None)


def _logged_solve() -> SolveLog | None:
    """The live `solve_log`, outside an exchange's certifying re-derives."""
    return _solve_log.get() if exchange_orders.get() is None else None


def _solve_axis(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
                pinned: dict[Var, Fraction], desiderata: tuple[Desideratum, ...] = ()) -> dict[Var, Fraction]:
    """`_solve_axis_unlogged`, logged where a `solve_log` is live: a running coupled `_solve`'s calls outside probes."""
    solution = _solve_axis_unlogged(rows, variables, order, axis, pinned, desiderata)
    log = _logged_solve()
    if log is not None and log.running is not None and not probing.get():
        log.running.calls.append(AxisSolve(rows, list(variables), list(order), axis, dict(pinned), dict(solution),
                                           tuple(desiderata)))
    return solution


def _solve_axis_unlogged(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
                         pinned: dict[Var, Fraction], desiderata: tuple[Desideratum, ...] = ()) -> dict[Var, Fraction]:
    """Maximise lexicographically as ``axis`` grows, or several axes grow together at the given rates (log-sizes
    proportional to them), over the points that also satisfy each of ``desiderata`` (`desiderata.enforce`).

    Memoised within one `derive` call (`_solve_memo`) on the inputs' exact content but the rows' reasons (a hit's
    certificates carry the first call's; an infeasible solve is keyed by them too, its conflict names the rows); a hit
    returns a copy of the solution or raises its failure."""
    def run() -> dict[Var, Fraction]:
        certificates = _solve_certificates.get()
        before = len(certificates) if certificates is not None else 0
        if desiderata:
            if certificates is None:
                result = _enforce(rows, variables, order, axis, pinned, desiderata)
            else:
                try:
                    result = _enforce(rows, variables, order, axis, pinned, desiderata)
                except CaseSplitLimitError:
                    del certificates[before:]
                    raise                     # an abandoned search proves nothing: nothing to certify (`_solve`)
                except (Infeasible, Unbounded):
                    del certificates[before:]
                    requests = _branch_requests.get()
                    if requests is not None:
                        requests.append([list(rows), list(variables), list(order), axis, dict(pinned), desiderata, None])
                    raise
                else:
                    del certificates[before:]
                    requests = _branch_requests.get()
                    if requests is not None:
                        requests.append([list(rows), list(variables), list(order), axis, dict(pinned), desiderata, dict(result)])
        else:
            result = _lexicographic_max(rows, variables, order, axis, pinned)
        _require_result_coordinates(result, order, pinned, axis)
        if certificates is not None:
            emitted = certificates[before:]
            variable_index = {variable: i for i, variable in enumerate(variables)}
            weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
            for certificate in emitted:
                certificate.disjunctions = [
                    [({variable_index[variable]: Fraction(coefficient) for variable, coefficient in alternative.coeffs},
                      -alternative.const.at(weights))
                     for alternative in item.alternatives]
                    for item in desiderata if len(item.alternatives) > 1
                ]
                certificate.disjunction_whys = [item.why for item in desiderata if len(item.alternatives) > 1]
                certificate.levels = [desideratum_level(rows, certificate.point) for rows in certificate.disjunctions]
            expected = {index: result[var] for index, var in enumerate(variables) if var in order or var in pinned}
            if expected and not desiderata and not any(all(certificate.point[i] == value for i, value in expected.items())
                                    for certificate in emitted):
                wrong = next((variables[i] for i, value in expected.items()
                              if not any(certificate.point[i] == value for certificate in emitted)), order[0])
                raise CertificateValidationError(
                    f"[{axis}] certificate stage {wrong}: solver result differs from certified primal")
        return result

    memo = _solve_memo.get()
    if memo is None:
        return run()
    key = _memo_key(rows, variables, order, axis, pinned, desiderata)
    named = (key, _whys(rows))      # an infeasibility's conflict names its rows: kept by reason
    certificates, requests = _solve_certificates.get(), _branch_requests.get()
    failure = None
    hit = key if key in memo else named if named in memo else None
    if hit is None:
        before = len(certificates) if certificates is not None else 0
        asked = len(requests) if requests is not None else 0
        hit = key
        try:
            outcome = run()
        except (CaseSplitLimitError, Unbounded) as error:
            outcome = failure = error
        except Infeasible as error:
            outcome = failure = error
            hit = named
        memo[hit] = (outcome, [] if certificates is None else certificates[before:],
                     [] if requests is None else requests[asked:])
    else:                                        # the reused solve's certificates and searches certify this one too
        if certificates is not None:
            certificates.extend(memo[hit][1])
        if requests is not None:
            requests.extend(memo[hit][2])
        if isinstance(memo[hit][0], Exception):     # a failed solve fails again on the same LP
            raise memo[hit][0].with_traceback(None)
    if failure is not None:
        raise failure
    return dict(memo[hit][0])


def _memo_key(rows, variables, order, axis, pinned, desiderata) -> tuple:
    memo = _solve_memo.get()
    row_keys = None if memo is None else memo.get(_BUILD_ROW_KEYS)
    built = None if row_keys is None else row_keys.get(id(rows))
    expressions = tuple(expr for expr, _ in rows) if built is None else built[1]
    return (expressions, _shared(tuple(variables)), _shared(tuple(order)),
            axis if isinstance(axis, str) else tuple(sorted(axis.items())), _shared(tuple(pinned.items())), desiderata)


def _shared(value):
    """The `derive` call's one object equal to ``value`` (`_solve_memo`): what a case split's solves repeat."""
    memo = _solve_memo.get()
    return value if memo is None else memo.setdefault(("shared", value), value)


def _names(variables) -> list[str]:
    return list(_shared(tuple(f"{v.kind}[{v.owner}]" for v in variables)))


def _whys(rows) -> tuple[str, ...]:
    return _shared(tuple(_shared(str(why)) for _, why in rows))


def _require_result_coordinates(result, order, pinned, axis):
    for variable in dict.fromkeys([*order, *pinned]):
        if variable not in result:
            raise CertificateValidationError(f"[{axis}] solver result missing requested coordinate {variable}")


def _row_entries(rows, index: dict[Var, int], weights) -> list[tuple[tuple, Row]]:
    """Each ``expr <= 0`` of ``rows`` as ((exact form, bound, float form, float bound), (exact form, bound)) along
    ``weights``; shared read-only within a `derive` call (`_solve_memo`) per expression, ``index`` and ``weights`` (a row
    is a function of the expression's value: an `Envelope` constant is read at ``weights``, where equal envelopes agree),
    so the certificates of a case split's solves hold each exact row once."""
    def entry(expr) -> tuple[tuple, Row]:
        bound = -expr.const.at(weights)
        exact = {index[v]: Fraction(c) for v, c in expr.coeffs}
        return (exact, bound, {index[v]: float(c) for v, c in expr.coeffs}, float(bound)), (exact, bound)  # boundary: float — HiGHS row form

    memo = _solve_memo.get()
    if memo is None:
        return [entry(expr) for expr in rows]
    known = memo.setdefault(("rows", tuple(index.items()), tuple(weights.items())), {})     # expression -> row
    entries = []
    for expr in rows:
        found = known.get(expr)
        if found is None:
            found = known[expr] = entry(expr)
        entries.append(found)
    return entries


def _exact_rows(rows, index: dict[Var, int], weights) -> list[Row]:
    """`_row_entries`' exact (form, bound) rows."""
    return [exact for _, exact in _row_entries(rows, index, weights)]


def _certify_branches(rows, variables, order, axis, pinned, desiderata, result, evaluator=None):
    """Certify the adaptive desiderata search tree and its lexicographic maximum."""
    if result is not None:
        _require_result_coordinates(result, order, pinned, axis)
    emitted = []
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
    index = {variable: i for i, variable in enumerate(variables)}
    requested_pins = {index[v]: value for v, value in pinned.items() if v in index}
    objectives = [index[v] for v in order if v not in pinned]
    budget = [MAX_CASES]

    def empty_certificate(branch_rows, path):
        entries = projected.entries_at(path)
        if _solve_memo.get() is None:
            # Each standalone leaf owns its coefficients independently of the request and its siblings.
            exact_rows = [(form.copy(), bound) for _, (form, bound) in entries]
        else:
            exact_rows = [row for _, row in entries]
        witness = infeasibility_witness(exact_rows, len(variables), requested_pins)
        empty_point = [requested_pins.get(i, Fraction(0)) for i in range(len(variables))]
        certificate = SolveCertificate(str(axis), _names(variables), list(_whys(branch_rows)), exact_rows,
                                       sorted(requested_pins), empty_point, [], objectives=[],
                                       pin_values=requested_pins, weights=dict(weights), infeasible=witness)
        problems = verify_certificate(certificate, rows=exact_rows, objectives=[], pins=requested_pins)
        if problems:
            raise CertificateValidationError(f"[{axis}] invalid empty-branch certificate: {'; '.join(problems)}")
        return certificate

    def certify(path, remaining):
        budget[0] -= 1
        if budget[0] < 0:
            raise CaseSplitLimitError("the certified case split over the desiderata is too large")
        solve_rows = projected.rows_at(path)
        start = len(emitted)
        token = _solve_certificates.set(emitted)
        try:
            try:
                solution = _lexicographic_max(solve_rows, variables, order, axis, pinned)
            except Unbounded as unbounded:
                if not remaining:
                    raise
                chosen = projected.unbounded_group(remaining, unbounded.ray)
            else:
                certificate = emitted[-1]
                completion = projected.complete(path, remaining, order, pinned, solution, certificate.point)
                if completion is not None:
                    certificate.point = completion
                groups = projected.groups_left(projected.alternatives(remaining))
                chosen = next((group for group in groups
                               if any(desideratum_level(alternatives[d], certificate.point) < 0 for d in group)), None)
        except Infeasible:
            return SearchNode(leaf=empty_certificate(solve_rows, path)), None
        finally:
            _solve_certificates.reset(token)
        if chosen is None:
            certificate = emitted[-1]
            certificate.pins = sorted(certificate.pins)
            certified = {v: certificate.point[index[v]] for v in variables}
            return SearchNode(leaf=certificate), (tuple(certified[v] for v in order if v not in pinned), certified)
        del emitted[start:]
        children = []
        feasible = []
        for child_path, rest in projected.children(path, remaining, chosen):
            child, branch = certify(child_path, rest)
            children.append(child)
            if branch is not None:
                feasible.append(branch)
        split = tuple(first_position[id(disjunctions[d])] for d in chosen)
        return SearchNode(split=split, children=children), (max(feasible, key=lambda item: item[0]) if feasible else None)

    plain = [(item.alternatives[0], item.why) for item in desiderata if len(item.alternatives) == 1]
    disjunctions = [item for item in desiderata if len(item.alternatives) > 1]
    projected = SearchRows(rows, disjunctions, index, weights)
    remaining = range(len(disjunctions))
    alternatives = [[row for _, row in entries] for entries in projected.alternatives(remaining).values()]
    projected.rows = rows + plain  # replay reads the disjunctions before assembling the root
    first_position = {}
    for d, item in enumerate(disjunctions):
        first_position.setdefault(id(item), d)
    tree, best = certify([], remaining)
    exact_base = [row for _, row in projected.entries_at([])]
    result_point = (None if result is None or best is None else
                    [result.get(v, best[1][v]) for v in variables])
    if result is not None and any(result[v] != value for v, value in pinned.items()):
        raise CertificateValidationError(f"[{axis}] invalid search certificate: solver result violates a requested pin")
    search = SearchCertificate(str(axis), _names(variables), list(_whys(rows + plain)), exact_base, objectives,
                               requested_pins, alternatives, [item.why for item in disjunctions], tree, result_point,
                               ([desideratum_level(exact, result_point) for exact in alternatives]
                                if result_point is not None else []), dict(weights))
    problems = verify_certificate(search, rows=exact_base, objectives=objectives, pins=requested_pins)
    if problems:
        raise CertificateValidationError(f"[{axis}] invalid search certificate: {'; '.join(problems)}")
    if result is not None:
        if best is None:
            raise CertificateValidationError(f"[{axis}] branch certificates contain no feasible leaf")
        certified = best[1]
        if any(certified[v] != result[v] for v in order if v not in pinned):
            raise CertificateValidationError(
                f"[{axis}] invalid search certificate: solver result is not the certified maximum across branches")
    if evaluator is not None and search.result is not None:
        _record_gradient_samples(search, *evaluator)
    return search


def _minimal_conflict(elements, n: int, pins: dict[int, Fraction]) -> tuple[list[int], list[int]]:
    """The canonical minimal conflict of ``elements`` (each a list of exact rows, one of which must hold) and the pins
    it needs: the deletion filter in reverse element order, then over the pins its rows read. A property of the
    subsets, so independent of the solver's vertices and the case split's choices; early elements are kept (on the
    shipped models they name the stated bounds). Raises CaseSplitLimitError from a refutation past its node limit and
    ValueError when the solver contradicts itself."""
    def needed(found, piece, fixed, what) -> bool:
        if found is not None:
            return False
        try:
            result = Polyhedron(piece, n).maximize({}, fixed)
            if result.optimal:
                rational_point(piece, fixed, result.x)
        except ValueError as error:
            raise ValueError(f"no exact point proves {what} of the conflict needed: {error}") from error
        if not result.optimal:
            raise ValueError(f"no exact point proves {what} of the conflict needed: the Farkas system finds rows "
                             f"feasible that HiGHS calls {result.status}")
        return True

    kept = list(range(len(elements)))
    cores: list = []        # the infeasible cores `_refute` learns, shared by its calls
    # `_refute`'s Farkas witnesses, steered toward early elements, drop elements without a search
    witness, _ = _refute(elements, kept, n, pins, cores)
    if witness is None:
        raise FeasibleRows("the rows are feasible")
    for r in reversed(range(len(elements))):
        if r not in witness:
            kept.remove(r)
            continue
        rest = [i for i in kept if i != r]
        found, piece = _refute(elements, rest, n, pins, cores)
        if not needed(found, piece, pins, f"element {r}"):
            kept, witness = rest, found
    read = {i for e in kept for form, _ in elements[e] for i in form}
    held = {i: value for i, value in pins.items() if i in read}
    for i in sorted(held, reverse=True):
        free = {j: value for j, value in held.items() if j != i}
        if not needed(*_refute(elements, kept, n, free, cores), free, f"pin {i}"):
            held = free
    if _refute(elements, kept, n, held, [], exact=True)[0] is None:
        raise ValueError("the exact refutation of the conflict finds a point")
    return kept, sorted(held)


def _refute(elements, subset: list[int], n: int, pins: dict[int, Fraction], cores: list,
            exact: bool = False) -> tuple[set[int] | None, list | None]:
    """A case split over the alternatives of ``subset``, at most MAX_CASES nodes: (the elements its leaves' Farkas
    witnesses use, None) when every leaf is infeasible, else (None, the rows of a feasible piece).
    ``cores``: the (alternatives, pins they read) of earlier witnesses, which refute a node without an LP; new ones are
    added. A witness is sought only where HiGHS finds no point, and is exact (a steered support that `witness_on` cannot
    repair falls back to `infeasibility_witness`). ``exact``: not steered toward early elements."""
    nodes = 0

    def witness(rows: list, chosen: list[tuple[int, int]]) -> list[int] | None:
        if not exact:
            support = farkas_support(rows, n, pins, [float(e + 1) for e, _ in chosen])  # boundary: float — HiGHS steering weights
            repaired = None if support is None else witness_on(rows, n, pins, support)
            if repaired is not None:
                return list(repaired)
        try:
            return list(infeasibility_witness(rows, n, pins))
        except FeasibleRows:
            return None

    def refute(chosen: list[tuple[int, int]], pending: list[int]):
        nonlocal nodes
        nodes += 1
        if nodes > MAX_CASES:
            raise CaseSplitLimitError("the conflict search is too large")
        held = set(chosen)
        core = next((core for core, read in cores if core <= held and read.items() <= pins.items()), None)
        if core is not None:
            return {e for e, _ in core}, None
        rows = [elements[e][k] for e, k in chosen]
        result = Polyhedron(rows, n).maximize({}, pins)

        def refuted(support: list[int]):
            read = {i for r in support for i in rows[r][0]}
            cores.append((frozenset(chosen[r] for r in support), {i: x for i, x in pins.items() if i in read}))
            return {chosen[r][0] for r in support}, None

        def inexact(piece: list) -> ValueError | None:      # HiGHS's point made exact: a float "feasible" is no verdict
            try:
                rational_point(piece, pins, result.x)
            except Inexact as error:
                return error
            return None
        if not result.optimal:
            support = witness(rows, chosen)
            if support is None:
                raise ValueError(f"no exact Farkas witness for rows HiGHS calls {result.status}")
            return refuted(support)
        if (error := inexact(rows)) is not None:
            try:
                return refuted(list(infeasibility_witness(rows, n, pins)))
            except FeasibleRows:
                raise ValueError(f"rows HiGHS finds feasible have no exact point ({error}) nor an exact "
                                 "witness") from error
        if not pending:
            return None, rows

        def level(row) -> float:
            return sum(float(c) * result.x[i] for i, c in row[0].items()) - float(row[1])  # boundary: float — HiGHS point read back

        selected = []
        for split in pending:
            row, minimum = min(((row, level(row)) for row in elements[split]), key=lambda item: item[1])
            if minimum > 1e-9:  # boundary: float — HiGHS candidate proposal
                break
            selected.append(row)
        else:
            if inexact(rows + selected) is None:
                return None, rows + selected
            split = pending[0]
        rest = [e for e in pending if e != split]
        used = {split}
        for k in range(len(elements[split])):
            found, piece = refute(chosen + [(split, k)], rest)
            if found is None:
                return None, piece
            used |= found
        return used, None

    return refute([(e, 0) for e in subset if len(elements[e]) == 1], [e for e in subset if len(elements[e]) > 1])


def _named_conflict(rows, variables: list[Var], axis, pinned: dict[Var, Fraction], desiderata,
                    failed: str) -> Conflict:
    """The `Conflict` of infeasible rows and desiderata (`_minimal_conflict` over the rows, then the desiderata, in
    order). A witness that cannot be built is a solver or certificate bug: ``failed`` says what was reported."""
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
    index = {v: i for i, v in enumerate(variables)}
    elements = ([[row] for row in _exact_rows([expr for expr, _ in rows], index, weights)]
                + [_exact_rows(item.alternatives, index, weights) for item in desiderata])
    pins = {index[v]: value for v, value in pinned.items() if v in index}
    try:
        kept, needed = _minimal_conflict(elements, len(variables), pins)
    except ValueError as error:
        ray = axis if isinstance(axis, str) else ray_label(axis)
        raise CertificateValidationError(f"[{ray}] {failed} but its conflict is not certified: {error}") from error
    return Conflict(tuple(dict.fromkeys(str(rows[r][1]) for r in kept if r < len(rows))),
                    tuple(desiderata[r - len(rows)] for r in kept if r >= len(rows)),
                    tuple(str(variables[i]) for i in needed))


def _infeasible(constraint_set: str, rows, variables: list[Var], pinned: dict[Var, Fraction], axis,
                status: str) -> Infeasible:
    """The error of an infeasible LP; its conflict names a minimal set of conflicting rows (their tensors and ops) and
    the pinned variables the conflict uses."""
    rows, pinned = list(rows), dict(pinned)
    return Infeasible(f"no stable parameterization exists: HiGHS {status}; {constraint_set} are infeasible", axis=axis,
                      find=lambda: _named_conflict(rows, variables, axis, pinned, (),
                                                   f"HiGHS {status}: {constraint_set} reported infeasible"))


def _lexicographic_max(rows, variables: list[Var], order: list[Var], axis: str | dict[str, Fraction],
                       pinned: dict[Var, Fraction], point: list | None = None,
                       constraint_set: str = "stability constraints") -> dict[Var, Fraction]:
    """`_lexicographic_solve`, memoised within a `derive` call (`_solve_memo`) on everything it returns or certifies;
    a hit replays ``point`` (the exact attaining point) and copies the solution and certificate."""
    memo = _solve_memo.get()
    if memo is None:
        return _lexicographic_solve(rows, variables, order, axis, pinned, point, constraint_set)
    certificates = _solve_certificates.get()
    key = ("lexmax", _memo_key(rows, variables, order, axis, pinned, ()), tuple(type(x) for x in pinned.values()),
           None if certificates is None else (str(axis), _whys(rows)))
    if key not in memo:
        values: list = []
        emitted = None if certificates is None else []
        token = _solve_certificates.set(emitted)
        try:
            solution = _lexicographic_solve(rows, variables, order, axis, pinned, values, constraint_set)
        finally:
            _solve_certificates.reset(token)
            if point is not None and values:
                point[:] = values
        memo[key] = (solution, values, emitted)
    solution, values, emitted = memo[key]
    if point is not None and values:
        point[:] = values
    if certificates is not None:
        certificates.extend(map(_fresh_certificate, emitted))
    return dict(solution)


def _fresh_certificate(certificate: SolveCertificate) -> SolveCertificate:
    """A copy of a certificate with its own lists and dicts; the rows' forms and the steps' duals inside them are
    read-only and shared (as `_row_entries` shares the forms)."""
    return replace(certificate, **{f.name: type(value)(value) for f in fields(certificate)
                                   if isinstance(value := getattr(certificate, f.name), (list, dict))})


def _lexicographic_solve(rows, variables: list[Var], order: list[Var],
                         axis: str | dict[str, Fraction], pinned: dict[Var, Fraction], point: list | None = None,
                         constraint_set: str = "stability constraints") -> dict[Var, Fraction]:
    """The LPs of `_solve_axis`: one persistent HiGHS model (`highspy`) per call, one LP per ordered variable with only
    the objective and the solved variable's bounds changing between solves. ``point`` receives the exact point attaining
    every stage (bound variables included), for `desiderata.enforce`'s checks. An infeasible LP is remembered for the
    `derive` call (`_solve_memo`)."""
    weights = {axis: Fraction(1)} if isinstance(axis, str) else axis
    index = {v: i for i, v in enumerate(variables)}
    entries = _row_entries([expr for expr, _ in rows], index, weights)
    forms = [form for form, _ in entries]
    exact_rows = [exact for _, exact in entries]
    requested_pins = {index[v]: value for v, value in pinned.items() if v in index}
    memo = _solve_memo.get()
    infeasible = None if memo is None else ("infeasible", *_memo_key(rows, variables, order, axis, pinned, ()))
    if memo is not None and infeasible in memo:
        raise _infeasible(constraint_set, rows, variables, pinned, axis, memo[infeasible])
    model = _highs_model(forms, variables, index, pinned)

    solution = dict(pinned)
    certifying = _solve_certificates.get() is not None
    fixed_indices = dict(requested_pins)       # grows by each solved variable
    steps = []
    previous = None
    for v in order:
        if v in pinned:
            continue
        i = index[v]
        if previous is not None:
            model.changeColCost(previous, 0.0)  # boundary: float — HiGHS objective handoff
        model.changeColCost(i, -1.0)  # boundary: float — HiGHS objective handoff
        previous = i
        status = highs_status(model)
        if status == highspy.HighsModelStatus.kUnbounded:
            try:        # the status and the moved variables (a split's order) from an exact point and ray
                _, ray = recession(exact_rows, len(variables), fixed_indices, {i: Fraction(1)})
            except ValueError as error:
                raise _undecided(axis, v, "unbounded", error) from error
            raise Unbounded(f"{v} is unbounded: it does not affect any constrained tensor",
                            frozenset(u for u, d in zip(variables, ray) if d), axis=axis)
        if status != highspy.HighsModelStatus.kOptimal:
            name = model.modelStatusToString(status)
            _certify_infeasible(exact_rows, len(variables), requested_pins, axis, v, name)
            if memo is not None:
                memo[infeasible] = name
            raise _infeasible(constraint_set, rows, variables, pinned, axis, name)
        solved = model.getSolution()
        try:
            dual = exact_dual(exact_rows, fixed_indices, {i: Fraction(1)},  # boundary: float — HiGHS dual read back
                              np.maximum(-np.array(solved.row_dual), 0.0))
        except ValueError as error:
            raise CertificateValidationError(f"[{axis}] exact dual of stage {v}: {error}") from error
        # fix the exact upper bound of a feasible dual, attained by the exact point after the loop
        value = sum(y * adjusted(exact_rows[r], fixed_indices) for r, y in dual.items())
        solution[v] = value
        if certifying:
            steps.append((i, dual))
        fixed_indices[i] = value
        model.changeColBounds(i, float(value), float(value))  # boundary: float — HiGHS bound handoff
    status = highs_status(model) if previous is None else None    # nothing was maximised (or all pinned)
    if status is not None and status != highspy.HighsModelStatus.kOptimal:
        name = model.modelStatusToString(status)
        _certify_infeasible(exact_rows, len(variables), requested_pins, axis, None, name)
        raise _infeasible(constraint_set, rows, variables, pinned, axis, name)
    try:        # every stage's bound is attained: an exact point of the rows at all of them
        primal = rational_point(exact_rows, fixed_indices, model.getSolution().col_value)
    except Inexact as error:      # HiGHS's rows are the exact ones rounded: they can be feasible where these are not
        try:
            infeasibility_witness(exact_rows, len(variables), requested_pins)
        except (Inexact, FeasibleRows):
            raise CertificateValidationError(f"[{axis}] the exact bounds are not attained: {error}") from error
        raise _infeasible(constraint_set, rows, variables, pinned, axis, "infeasible exactly (HiGHS: optimal)")
    if point is not None:
        point[:] = primal
    certificates = _solve_certificates.get()
    if certificates is not None:
        requested_objectives = [index[v] for v in order if v not in pinned]
        certificate = SolveCertificate(
            label=str(axis),
            names=_names(variables),
            whys=list(_whys(rows)),
            rows=exact_rows,
            pins=sorted(index[v] for v in pinned if v in index),
            point=primal,
            steps=steps,
            objectives=list(requested_objectives),
            pin_values=requested_pins,
            weights=dict(weights),
        )
        problems = verify_certificate(certificate, rows=exact_rows,
                                      objectives=requested_objectives, pins=requested_pins)
        if problems:
            raise CertificateValidationError(f"[{axis}] invalid solve certificate: {'; '.join(problems)}")
        certificates.append(certificate)
    return solution


def _highs_model(forms, variables: list[Var], index: dict[Var, int], pinned: dict[Var, Fraction]) -> highspy.Highs:
    """`_lexicographic_solve`'s HiGHS model: the float forms of `_row_entries` as ``row <= bound``, pins as fixed
    columns, a zero objective."""
    from scipy import sparse

    columns = [floats for _, _, floats, _ in forms]
    A = sparse.csc_matrix(sparse.csr_matrix(([x for row in columns for x in row.values()],  # boundary: float — HiGHS model marshalling
                                             [j for row in columns for j in row],
                                             np.cumsum([0] + [len(row) for row in columns])),
                                            shape=(len(forms), len(variables))))
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = len(variables), len(forms)
    lower = np.full(len(variables), -inf)  # boundary: float — HiGHS model marshalling
    upper = np.full(len(variables), inf)  # boundary: float — HiGHS model marshalling
    for v, value in pinned.items():
        if v in index:
            lower[index[v]] = upper[index[v]] = float(value)  # boundary: float — HiGHS model marshalling
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = np.zeros(len(variables)), lower, upper  # boundary: float — HiGHS model marshalling
    lp.row_lower_ = np.full(len(forms), -inf)  # boundary: float — HiGHS model marshalling
    lp.row_upper_ = np.array([bound for _, _, _, bound in forms])  # boundary: float — HiGHS model marshalling
    lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    model = highspy.Highs()
    model.setOptionValue("output_flag", False)
    model.passModel(lp)
    return model


def _undecided(axis, v, status: str, error: Exception) -> CertificateValidationError:
    """HiGHS's non-optimal status at stage ``v`` (None: the feasibility solve) that no exact certificate shows."""
    stage = "the feasibility solve" if v is None else f"stage {v}"
    return CertificateValidationError(f"[{axis}] {stage}: HiGHS reports {status}, but no exact certificate shows it "
                                      f"({error}): the LP status is undecided")


def _certify_infeasible(exact_rows: list[Row], n: int, pins: dict[int, Fraction], axis, v, status: str) -> None:
    """Raise `_undecided` unless an exact Farkas witness shows the rows infeasible with the pins."""
    try:
        infeasibility_witness(exact_rows, n, pins)
    except ValueError as error:
        raise _undecided(axis, v, status, error) from error



_deriving: ContextVar[bool] = ContextVar("_deriving", default=False)


def _warning_without_core(entry):
    """``entry`` warns `CoreUnavailableWarning` before it derives without the core, once per outermost derivation, at
    the first frame outside the package."""
    @wraps(entry)
    def warned(*args, **kwargs):
        if not _deriving.get() and not core_available():
            caller = sys._getframe(1)
            while caller.f_back is not None and caller.f_globals.get("__name__", "").split(".")[0] == __package__:
                caller = caller.f_back
            warnings.warn_explicit(     # no registry: every derivation warns, not once per call site
                f"{UNAVAILABLE.name}: product comparisons and nontrivial exposure shifts are refused; "
                "fallback coefficients may differ (see Derivation.stated). Build with `python tools/build_core.py`.",
                CoreUnavailableWarning,
                caller.f_code.co_filename, caller.f_lineno, caller.f_globals.get("__name__"))
        token = _deriving.set(True)
        try:
            return entry(*args, **kwargs)
        finally:
            _deriving.reset(token)
    return warned


@_warning_without_core
@structural.scope()
def derive_for(graph: Graph, optimizer, assumptions: Assumptions = Assumptions(),
               init_independent_of: tuple[str, ...] = (), init: dict[str, Mono | str] | None = None) -> Derivation:
    """Derive scales using an optimizer's per-parameter update structure.

    Args:
        graph: Structural computation graph to analyze.
        optimizer: Optimizer descriptor supplying transforms, geometry, and noise powers.
        assumptions: Explicit alignment, propagation, and gradient-scale assumptions.
        init_independent_of: Axes forbidden from changing effective initialization.
        init: Optional effective initialization overrides, or ``"zero"`` by parameter.

    Returns:
        The stable :class:`Derivation`, including every assumption read: maximal where its desiderata are met
        (`Derivation.unmet`; some premises state that maximality is not checked). Where its fixed points were not
        reached it is returned as a diagnostic (`Derivation.unsettled` names why): its raw ``params`` / ``factors``
        are not usable coefficients, and `parameterize` / `export_rules` refuse it.

    Assumptions:
        Besides ``assumptions``, the result records assumptions declared by each
        transform selected from parameter geometry; no role or name selects a rule.
    """
    if not isinstance(graph, Graph):
        raise TypeError(f"derive_for takes a Graph (a trace's: traced.graph), not {type(graph).__name__}")
    if not isinstance(optimizer, Optimizer):
        raise TypeError(f"derive_for takes an engine optimizer descriptor (e.g. tensor_engine.ADAM, SGD, MUON), not "
                        f"{optimizer!r}")
    from .provenance import memoized     # cycle: provenance imports solve
    # the parameters' stated conditions read the derivation's zero set; one rule memo serves the derivation and the
    # readings of it after (`onset.orders`' recurrence repeats its rule calls)
    with claims_computed() as read, memoized(dict(init or {})), rule_memo.scope():
        d = derive_uncertified(graph, optimizer, assumptions, init_independent_of, init)
        if d.exchanges:
            from .exchange import certify     # cycle: exchange re-derives through this module
            certify(d, optimizer, assumptions, init_independent_of, init)
    d.claims_read = frozenset(read)
    return d


def above_somewhere(x: Mono | Envelope, y: Mono | Envelope) -> bool:
    """Whether ``x`` exceeds ``y`` on some ray (is not at most it on every ray)."""
    return not x.le(y)


# row-block shares whose eps reads the whole matrix (statistics pooled over rows, spanned or equalised blocks); an
# undeclared (None) step is read per slice
WHOLE_MATRIX_EPS = (RowBlocks.POOLED, RowBlocks.SPANNED, RowBlocks.SPANNED_BAND, RowBlocks.RATIO, RowBlocks.EQUAL,
                    RowBlocks.THRESHOLD)


def eps_params(d: Derivation, optimizer) -> list[str]:
    """The trained parameters whose step has an eps (`Optimizer.has_eps`)."""
    return [name for name, r in d.params.items() if r.mu is not None and r.grad is not None
            and optimizer.has_eps(r.param, r.geometry)]


def _column_blocks_unread(d: Derivation, other: Derivation, name: str) -> bool:
    """Whether ``name`` reads, along one of its fan-in dims, the joined axis of a feature concat
    (`INPUT_PROPORTIONAL_UPDATE`) whose parts' scales differ on some ray at either gradient scale (``other``: the other
    one): its gradient's column blocks then differ, and none is read."""
    fan_in = {dim.name for dim in d.graph.params[name].in_dims}
    return any(dim.name in fan_in and _joins_unequal_parts(d, other, t, axis)
               for op in d.graph.ops if op.param is not None and op.param.name == name
               for t in op.inputs for axis, dim in enumerate(t.dims))


def _joins_unequal_parts(d: Derivation, other: Derivation, t, axis: int) -> bool:
    """Whether ``t``'s ``axis`` is a feature concat's joined axis with parts of differing scales
    (`_column_blocks_unread`), followed back through each op that links it to one input's axis alone
    (`Primitive.axis_links`: an elementwise map, a norm) or holds that axis's coordinates as it whole (`_held_whole`: a
    regroup into another dim), which keeps every coordinate in its part's block."""
    while (op := t.producer) is not None:
        if _unequal_concat(d, other, op):
            joined = {dim.name for dim in op.output.dims} - set.intersection(
                *({dim.name for dim in part.dims} for part in op.inputs))
            return t.dims[axis].name in joined
        try:
            links = primitives.of(op).axis_links(op)
        except (NotImplementedError, DerivationError):  # links undeclared or underived: any upstream such concat counts
            return _unequal_concat_upstream(d, other, op)
        linked = [slot[1:] for group in links if ("out", axis) in group for slot in group if slot[0] == "in"]
        linked = linked or _held_whole(op, axis)
        if len(linked) != 1:
            return False
        (index, axis), = linked
        t = op.inputs[index]
    return False


def _held_whole(op, axis: int) -> list[tuple[int, int]]:
    """[(input, axis)] whose coordinates ``op``'s output ``axis`` holds, whole and alone, by its exact coordinate map
    (`Primitive.held_coordinates`); [] if none. An axis link joins one dim's slots only (`tp.spaces`), so a regroup
    into another dim of the same extent is read here."""
    primitive = primitives.of(op)
    for index in primitive.value_preserving_inputs(op):
        x = op.inputs[index]
        held = primitive.held_coordinates(op, coordinates.source(x.name, x.dims))
        if held is not None and len(held[axis]) == 1 and isinstance(held[axis][0], coordinates.Root):
            return [(index, held[axis][0].axis)]
    return []


def _unequal_concat(d: Derivation, other: Derivation, op) -> bool:
    """Whether ``op`` is a feature concat (`INPUT_PROPORTIONAL_UPDATE`) whose parts' scales differ at either gradient
    scale."""
    return (INPUT_PROPORTIONAL_UPDATE in primitives.of(op).stated(op, d.assumptions)
            and any(len({at.forward[part.name] for part in op.inputs}) > 1 for at in (d, other)))


def _unequal_concat_upstream(d: Derivation, other: Derivation, op) -> bool:
    seen, todo = set(), [op]
    while todo:
        op = todo.pop()
        if op.output.name in seen:
            continue
        seen.add(op.output.name)
        if _unequal_concat(d, other, op):
            return True
        todo += [t.producer for t in op.inputs if t.producer is not None]
    return False


def merged_counts(graph: Graph) -> dict[str, list[Mono]]:
    """Per parameter, the absolute position counts its gradient's terms are merged over: its uses' outputs' and every
    tensor's on a path from one to the loss (each op's count rule, `counts.position_counts`: a reduction merging
    positions lowers it, so the cotangents of its input positions share its output's)."""
    counts, losses = position_counts(graph), {t.name for t in graph.loss_inputs}
    consumers: dict[str, list[str]] = {}
    for op in graph.ops:
        for t in op.inputs:
            consumers.setdefault(t.name, []).append(op.output.name)
    reaching = set(losses)
    for op in reversed(graph.ops):
        if op.output.name in reaching:
            reaching |= {t.name for t in op.inputs}
    found: dict[str, list[Mono]] = {}
    for op in graph.ops:
        if op.param is None or op.output.name not in reaching:
            continue
        seen, todo = set(), [op.output.name]
        while todo:
            name = todo.pop()
            if name in seen or name not in reaching:
                continue
            seen.add(name)
            todo += consumers.get(name, [])
            if (count := absolute(counts.get(name))) is not None and count.source is None:
                found.setdefault(op.param.name, []).append(count.scale)
    return found


class EpsReading(NamedTuple):
    """One gradient reading eps is sized on (`labelled_eps_readings`): a gradient ``scale``'s state (``step`` None), or
    onset step ``step`` of the undamped recurrence's ``bracket`` ("aligned" or "lower", `onset.Orders.lower`); of the
    whole parameter (``slice`` None) or of its row slice ``slice``; ``earliest``: a block parameter's at its stream
    block's earliest layer (`earliest_layer`); ``open_mean``: the shrinking count of
    positions its init gradient's mean is not derived over, along whose axes no step reading is the executed step's;
    ``upper``: not certified attained, so its true gradient may sit below it: an upper reading (`onset.Orders.upper`),
    a parameter or slice gradient only an upper bound (`unattained_readings`, `parts.slice_gradients`), or a reading
    attainment is not refined for (an earliest layer's, a placed reads' lower bound)."""
    gradient: Mono | Envelope | None
    scale: str | None = None
    step: int | None = None
    bracket: str | None = None
    slice: str | None = None
    earliest: bool = False
    open_mean: Mono | None = None
    upper: bool = False


def labelled_eps_readings(d: Derivation, optimizer, names: list[str], other: Derivation | DerivationError,
                          scale: GradientScale, rows: Collection[str] | None = None, support=None):
    """Each of ``names``' readings (`EpsReading`): both gradient scales' (``other`` read at ``scale``); where eps is per
    entry (not `WHOLE_MATRIX_EPS`, or ``rows``: the parameters per entry as executed) each row slice's at both scales
    and at each step of the split graph's recurrence (`parts.slice_steps`); each step of the undamped onset recurrence
    (`onset.orders`), both brackets. With the parameters read per slice, those per entry and the split evaluations'
    regimes; None where a reading is refused or not settled."""
    if isinstance(other, DerivationError) or other.unsettled:
        return None
    from .onset import orders     # cycle: onset imports solve
    try:        # a refused reading is stated; any other error is a bug and raises
        run = orders(d, optimizer, damping=False)
        per_row = {n for n in names if (optimizer.transform_for(d.params[n].param, d.params[n].geometry).row_blocks
                                        not in WHOLE_MATRIX_EPS if rows is None else n in rows)}
        sliced, sliced_regimes, sliced_weak = zip(*(parts.slice_gradients(d, s, owners=per_row, support=support)
                                                    for s in (d.assumptions.gradient_scale, scale)))
        stepped = parts.slice_steps(d, optimizer, None, per_row, support)
    except DerivationError:
        return None
    if not run.bracketed:      # a bracket refused or cut: its readings are not all read
        return None
    slices = parts.slices_of(d.graph)
    merged = merged_counts(d.graph)
    unattained = unattained_readings(d, other)
    found, by_slice, per_entry_names = {}, [], set()
    scales = (d.assumptions.gradient_scale.value, scale.value)
    for name in names:
        # the other gradient scale's reading too: a state at no one time (an extra reading only lowers eps)
        r = parameter_read(support, d, name)
        alternate = parameter_read(support, other, name)
        readings = [EpsReading(r.grad, scales[0]),
                    EpsReading(alternate.grad if alternate is not None else None, scales[1])]
        # a block parameter's layers' readings, the earliest one's too (`earliest_layer`): its attainment not refined
        readings += [EpsReading(g, at_scale, earliest=k > 0, upper=k > 0) for at, at_scale in zip((d, other), scales)
                     if name in at.params for k, g in enumerate(at.params[name].layer_grads)]
        # a gradient an unplaced read may not send: its placed reads' alone, a lower bound (None: no size derived);
        # their own attainment is not refined, so it is not certified (an over-statement where they are attained)
        readings += [EpsReading(at.params[name].proven_grad, at_scale, upper=True)
                     for at, at_scale in zip((d, other), scales) if name in at.params and at.params[name].unproven]
        per_entry = name in per_row
        if per_entry:
            per_entry_names.add(name)
        # a gradient-free slice (None) and a step before its onset have no gradient and take no step (no eps to size);
        # an exactly zero gradient at a gradient scale is not skipped
        if per_entry and name in sliced[0]:
            by_slice.append(name)
            own = [(part_name, part.reader) for part_name, part in slices.parts.items() if part.param == name]
            # each slice's layers' readings (`parts.slice_gradients`)
            readings += [EpsReading(g, at_scale, slice=reader, earliest=k > 0, upper=k > 0 or part_name in weak)
                         for at, weak, at_scale in zip(sliced, sliced_weak, scales)
                         for (part_name, reader), found in zip(own, at[name]) for k, g in enumerate(found)]
            readings += stepped.get(name, [])
        readings += [EpsReading(step[name], step=k, bracket=bracket, upper=name in at.upper[k - 1]["grad"])
                     for bracket, at in (("aligned", run), ("lower", run.lower))
                     for k, step in enumerate(at.grad, 1) if step[name] is not None]
        # each step's layers' readings (`onset.Orders.layer_grad`)
        readings += [EpsReading(g, step=k, bracket=bracket, earliest=j > 0,
                                upper=j > 0 or name in at.upper[k - 1]["grad"])
                     for bracket, at in (("aligned", run), ("lower", run.lower))
                     for k, step in enumerate(at.layer_grad, 1) for j, g in enumerate(step.get(name, ()))]
        # what the step executes: one use's reading s is the mean's coherent part (`rules.param_activation`); the mean of
        # K terms is max(m, s K^-1/2) (claims.SUM_OF_MEAN_PLUS_NOISE), m not derived (no symmetry argument proves it
        # zero). Where K shrinks along an axis the executed gradient rests on that open mean, so no step reading is the
        # step's (`EpsReading.open_mean`): the fewest groups its terms are merged into (`merged_counts`)
        shrinking = [scale for scale in merged.get(name, ()) if not ONE.le(scale)]
        open_mean = next((s for s in shrinking if all(s.le(t) for t in shrinking)), shrinking[0]) if shrinking else None
        attained = reading_attained(name, unattained)
        found[name] = [reading._replace(open_mean=open_mean, upper=reading.upper or not attained)
                       for reading in readings]
    return found, by_slice, per_entry_names, sliced_regimes


def parameter_read(support: dict | None, at: Derivation, name: str, owner: str | None = None) -> ParamResult | None:
    """Read the whole parameter row (including layers). Charge the caller's local support or refuse."""
    if failures := at.unsound.get(("param", name)):
        if support is None:
            raise InvalidState(f"unsupported gradient of {name}: {failures[0].issue}")
        key = name if owner is None else owner
        support[key] = _union(support.get(key, ()), failures)
    return at.params.get(name)


def training_gradient(d: Derivation, other: Derivation | DerivationError, name: str, support=None) -> Scale | None:
    """``name``'s training-scale gradient, which a falling step is sized by and its eps defaults to (`onset._eps_at`):
    ``d``'s, or ``other``'s where ``d`` reads the init scale (None where that evaluation was refused)."""
    at = d if d.assumptions.gradient_scale is GradientScale.TRAINING else other
    r = None if isinstance(at, DerivationError) or at is None or at.unsettled else parameter_read(support, at, name)
    return None if r is None else r.grad


def eps_readings(d: Derivation, optimizer, names: list[str], other: Derivation | DerivationError,
                 scale: GradientScale, rows: Collection[str] | None = None, support=None
                 ) -> tuple[dict[str, Mono | Envelope | None], ReadRegimes, dict[str, list[EpsReading]]] | None:
    """Each of ``names``' eps size: the smallest gradient of every reading of its run (`labelled_eps_readings`), so it
    damps no step; a falling step's, its sizing gradient (`training_gradient`), even where a reading sits below it
    (`size_eps` states that). None for a zero or unplaced gradient, or unread column blocks. With the backward
    regimes those readings rest on, by parameter: ``other``'s, and a per-entry eps's split evaluations' at both scales
    (the split recurrence reads those two), and the readings themselves. None where a reading is refused or not
    settled."""
    read = labelled_eps_readings(d, optimizer, names, other, scale, rows, support)
    if read is None:
        return None
    found, by_slice, per_entry, sliced_regimes = read
    sizes = {}
    for name in names:
        r = d.params[name]
        readings = [reading.gradient for reading in found[name]]
        if any(g is None for g in readings) or (name in per_entry and _column_blocks_unread(d, other, name)):
            sizes[name] = None          # a zero or unplaced gradient, or column blocks unread: no size derived
        elif optimizer.noise_powers(r.param, r.geometry)[0] < 0:   # eps caps a falling step at its sizing gradient
            sizes[name] = r.eps_gradient or training_gradient(d, other, name, support)   # None: neither derived
        else:       # an envelope where readings cross: `Transform.eps`, the rules, their export and range read one
            sizes[name] = mono_min(readings)
    regimes = backward_regimes_at(d.graph, other.assumptions, other.scales, scale, names,
                                  solve_axes=d.solve_axes).merged({})
    at_scale = replace(other.assumptions, gradient_scale=scale)
    own: dict[str, tuple[Stated, ...]] = {}
    for op in d.graph.ops:
        if op.param is not None and op.param.name in names:
            own[op.param.name] = own.get(op.param.name, ()) + own_reading(op, at_scale)[1]
    regimes = ReadRegimes(own).merged(regimes)
    for split in sliced_regimes if by_slice else ():
        regimes = split(by_slice).merged(regimes)
    return sizes, ReadRegimes(regimes), found


def executed_eps_readings(d: Derivation, optimizer, names: list[str], rows: Collection[str]):
    """``names``' `EpsReading`s and eps sizes, as `size_eps` reads them but per entry exactly where ``rows`` (as
    executed: `validate`'s damped rows); None where refused."""
    support = {}
    read = eps_readings(d, optimizer, names, _at_other_scale(d), _other_scale(d), rows, support)
    if read is None:
        return None
    sizes, _, readings = read
    for name in support:
        readings[name], sizes[name] = [], None
    return readings, sizes


def _other_scale(d: Derivation) -> GradientScale:
    return GradientScale.INIT if d.assumptions.gradient_scale == GradientScale.TRAINING else GradientScale.TRAINING


def size_eps(d: Derivation, optimizer, names: list[str], other: Derivation | DerivationError | None) -> list[str]:
    """Sizes each of ``names``' eps (`ParamResult.eps_gradient`) at `eps_readings`', for ``optimizer``
    (`Derivation.eps_sized`). Returns those it may still damp (`EPS_DAMPED_ONSET`): unsized, or below their size in the
    damped recurrence those change, or with a reading below its size (a falling step's) or one not certified attained
    (`EpsReading.upper`: its true gradient may sit below the size), so the allowlist states the rest exactly."""
    d.eps_sized = optimizer
    mandatory = {}
    for name in names:      # a falling step's size needs no reading: the recurrence and execution read it (`_eps_at`)
        r = d.params[name]
        if optimizer.noise_powers(r.param, r.geometry)[0] < 0 and r.eps_gradient is None:
            r.eps_gradient = training_gradient(d, other, name, mandatory)
            r.eps_failures = mandatory.get(name, ())
            if r.eps_gradient is None:
                why = f"{name}: its falling step's eps has no training-scale gradient to be sized at"
                d.unsettled += (why,)
                d.eps_unsettled += (why,)
                d.issues = [*d.issues, why]     # a copy's own (`eps_sized_for`)
    support = {}
    if names and isinstance(other, Derivation) and other.settled:
        # A falling step retains the training reading even if the remaining sizing fails.
        _state_consumer_sums(other, report=d, names=names)
    read = eps_readings(d, optimizer, names, other, _other_scale(d), support=support) if names else (
        {}, ReadRegimes({}), {})

    def finish(result, uniform=frozenset()):
        _state_consumer_sums(d, names=names, recurrence=True, uniform=uniform)
        return result

    if read is None:
        return finish(names)
    sizes, regimes, readings = read
    from .onset import orders     # cycle: onset imports solve
    free = orders(d, optimizer, damping=False) if names else None  # bracketed in labelled_eps_readings
    uniform = free.uniform_consumers & free.lower.uniform_consumers if free is not None else set()
    loose = [name for name in names if sizes[name] is not None and any(
        reading.upper or not sizes[name].le(reading.gradient) for reading in readings[name])]
    d.stated = regimes.added_to(d.stated)     # every parameter a reading sizes rests on its regimes
    d.param_stated = regimes.merged(d.param_stated)
    for name, size in sizes.items():
        if size is not None:
            d.params[name].eps_gradient = size
            d.params[name].eps_failures = _union(mandatory.get(name, ()), support.get(name, ()))
            premises = tuple(p for at in (d, other) if name in at.params for p, bound in at.params[name].eps_support
                             if bound is None or above_somewhere(size, bound))
            if premises:
                premises = beside(premises)
                d.stated = tuple(dict.fromkeys(d.stated + premises))
                d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + premises))
            if crossed := other.crossovers.get(("param", name)):     # the other reading's gradient rule's own
                d.crossovers["param", name] = _union(d.crossovers.get(("param", name), ()), crossed)
                d.stated = tuple(dict.fromkeys(d.stated + crossover.stated(crossed)))
                d.conventions = tuple(dict.fromkeys(d.conventions + crossover.conventions(crossed)))
    found = [name for name, size in sizes.items() if size is None or name in loose]
    if not found and not uniform:
        return finish(found)
    try:        # a step its eps still damps changes the others' gradients: read them in the damped recurrence
        run = orders(d, optimizer)
    except DerivationError:
        return finish(names)
    if not run.bracketed:
        return finish(names)
    # Epsilon sizing reads both trajectories. Keep only witnesses valid in every bracket.
    uniform &= run.uniform_consumers & run.lower.uniform_consumers
    return finish(found + [name for name in names if name not in found and (
        any(step[name] is not None and not d.params[name].eps_gradient.le(step[name])
            for step in (*run.grad, *run.lower.grad))
        or run.bounded_only("grad", name) or run.lower.bounded_only("grad", name))], uniform)


def _at_other_scale(d: Derivation) -> Derivation | DerivationError:
    """``d`` evaluated at its other gradient scale (unsettled kept), or why not."""
    try:
        return evaluate_resolved(d.graph, d.scales, replace(d.assumptions, gradient_scale=_other_scale(d)),
                                 d.evaluated_factors, unsettled=True)
    except DerivationError as error:
        return error


def seed_read_params(graph: Graph) -> set[str]:
    """The parameters whose backward reads a seed (`_backward_sweep`: Theta(1) per entry before the declared reduction)
    as a reading, not attained by its law (`UNIT_LOSS_GRADIENT`): the loss's input scales, or its law's derivative may
    vanish at init (`objectives.seed_attained`)."""
    return upstream_params([t for t in graph.loss_inputs
                            if any(dim.size.powers for dim in t.dims) or not seed_attained(graph, t)])


def unattained_readings(d: Derivation, other: Derivation | DerivationError | None) -> set[str]:
    """The parameters some gradient reading of which is only an upper bound: no attained path at init
    (`unattained_gradients`), or one below an unattained path's order at either evaluated scale
    (`Derivation.unattained_grads`: ``d``'s and ``other``'s), or a seed read, not attained by its law
    (`seed_read_params`)."""
    from .provenance import zero_params, zero_set     # cycle: provenance imports solve
    init = replace(d.assumptions, gradient_scale=GradientScale.INIT)
    found = set(unattained_gradients(d.graph, init, set(zero_params(d.graph, zero_set(d))))[0])
    for e in (d, other):
        if isinstance(e, Derivation):
            found |= e.unattained_grads[0]
    return found | seed_read_params(d.graph)


def reading_attained(name: str, unattained: set[str]) -> Passed:
    """Whether ``name``'s gradient readings are certified attained, not in ``unattained`` (`unattained_readings`): an
    eps sized at their smallest damps none of them (a refereed theorem on paper, not formalised)."""
    return name not in unattained


def _state_eps_damped(d: Derivation, damped: list[str]) -> None:
    """States `EPS_DAMPED_ONSET` on ``damped`` (`size_eps`): wherever no exact order is certified, every reading
    attained (not `EpsReading.upper`: a refereed theorem on paper) and none below the size."""
    for name in damped:
        d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + (EPS_DAMPED_ONSET,)))


def _size_all_eps(d: Derivation, optimizer) -> None:
    from .provenance import scoped, zero_set     # cycle: provenance imports solve
    names = eps_params(d, optimizer)
    with scoped(zero_set(d)):       # its own zero set, not an enclosing scope's (`parameterize` inside another)
        other = _at_other_scale(d) if names else None
        damped = size_eps(d, optimizer, names, other)
        # Discard only stale onsets. Re-established ones keep their place among the premises.
        d.param_stated = {n: items if n in damped else tuple(s for s in items if s is not EPS_DAMPED_ONSET)
                          for n, items in d.param_stated.items()}
        _state_eps_damped(d, damped)


def eps_sized_for(d: Derivation, optimizer) -> Derivation:
    """``d`` with its eps sized for ``optimizer`` (`size_eps`): ``d`` where they are, else a copy sized from its
    gradients, with no size, damped onset or unsettled reason of another optimizer's eps or steps kept
    (`Derivation.eps_unsettled`), and its steps checked in ``optimizer``'s damped recurrence where it is settled
    (`_steps_hold`)."""
    if d.eps_sized == optimizer:
        return d
    out = copy.copy(d)
    out.params = {name: replace(r, eps_gradient=None, eps_failures=()) for name, r in d.params.items()}
    out.param_stated = d.param_stated.copy()
    out.unsettled = tuple(u for u in d.unsettled if u not in d.eps_unsettled)
    out.issues = [i for i in d.issues if not (isinstance(i, str) and i in d.eps_unsettled)]
    out.eps_unsettled = ()
    _size_all_eps(out, optimizer)
    if not out.unsettled:
        _steps_hold(out, optimizer)
    if added := frozenset(s.name for s in out.stated) - {s.name for s in d.stated}:
        _decide_product_scales(out, added)
    return out


OPTIMIZER_READS = ("structures", "update_ranks", "fraction_steps", "weight_reads")   # `_for`'s entries the rules read


def structure_mismatch(d: Derivation, optimizer) -> str | None:
    """Why ``optimizer`` reads the trained parameters' updates (`_for`: `OPTIMIZER_READS`) otherwise than the one ``d``
    was derived for (`Derivation.eps_sized`; a frozen one's pretraining copy is its pretraining optimizer's); None
    where ``d`` records none (`derive` without an optimizer) or the reads agree. Both read fresh, so assumptions
    overridden on ``d`` (an ablation) are not a mismatch."""
    if d.eps_sized is None:
        return None
    trained = {name for name, p in d.graph.params.items() if p.trainable}

    def reads(assumptions: Assumptions, field: str) -> frozenset:
        return frozenset(item for item in getattr(assumptions, field) or ()
                         if (item[0] if isinstance(item, tuple) else item) in trained)
    asked, recorded = (_for(d.graph, read, d.assumptions) for read in (optimizer, d.eps_sized))
    changed = [field for field in OPTIMIZER_READS if reads(asked, field) != reads(recorded, field)]
    if not changed:
        return None
    return (f"the derivation was derived for {d.eps_sized.name}, which reads its {', '.join(changed)} otherwise than "
            f"{optimizer.name}")


def eps_mismatch(d: Derivation, optimizer) -> str | None:
    """Why ``d``'s eps, sized for another optimizer (`Derivation.eps_sized`), are not ``optimizer``'s: they differ from
    its sizing of the same gradients (`eps_sized_for`). None where none is sized: `parameterize` sizes them."""
    if d.eps_sized is None or d.eps_sized == optimizer:
        return None
    fresh, names = eps_sized_for(d, optimizer), eps_params(d, optimizer)
    differ = [name for name in sorted(names) if d.params[name].eps_gradient != fresh.params[name].eps_gradient]
    held, found = ({name for name in names if EPS_DAMPED_ONSET in x.param_stated.get(name, ())} for x in (d, fresh))
    if found == held and not differ:
        return None
    return (f"its eps are sized for {d.eps_sized.name}, not {optimizer.name}"
            + (f": {', '.join(differ)} sized otherwise" if differ else "")
            + (f"; eps-damped onsets {sorted(found)} vs {sorted(held)}" if found != held else ""))


def peak_sized_step(name: str, r: ParamResult, degree: Fraction) -> NotMaximal | None:
    """A step of gradient ``degree`` sized at its run's peak (`ParamResult.grad_peak`) above its training-scale
    gradient on some ray is below its derived update in training; None where the peak is not above it."""
    if not above_somewhere(r.grad_peak, r.grad):
        return None
    return NotMaximal(f"{name}'s step, linear in its gradient, is sized at its run's peak gradient {r.grad_peak} "
                      f"(`onset.peak_gradients`), above its training-scale one {r.grad}: in training it is below its "
                      f"derived update by ({r.grad} / {r.grad_peak})^{degree} on the rays where that ratio is below 1",
                      (name,), "a step not linear in the gradient (normalised), which one gradient scale sizes")


def _peak_onset(run, name: str, peak: Scale, degree: Fraction) -> tuple[Decision, str]:
    """``name``'s `PEAK_STEP_ONSET` record off onset's undamped recurrence ``run`` (`Orders.bracketed`: `peak_gradients`
    refuses another): each step's shortfall (G_k / P)^e, exact at step 1, bounded by the smaller bracket
    (`Orders.lower`, aligned) after, and the step it attains P from."""
    # the smaller bracket: behind a normaliser the unaligned one may be the larger (its gradient falls as it grows)
    pairs = ((run.lower.at("grad", name, k), run.at("grad", name, k))
             for k in range(1, max(len(run.grad), len(run.lower.grad)) + 1))
    lows = [low if up is None or low is None else low.min(up) for low, up in pairs]
    short = [(k, low) for k, low in enumerate(lows, 1) if low is not None and low != peak]
    if not short:
        return Decision.DERIVED, f"{name}: no step's gradient below its peak {peak}"
    steps = "; ".join(f"step {k} by {'exactly' if k == 1 else 'at most'} ({low} / {peak})^{degree}" for k, low in short)
    aligned = run.first("update", name)
    if run.bounded_only("update", name) or run.lower.bounded_only("update", name):
        attained = "attainment not shown (upper readings, `onset.Orders.upper`)"
    elif lows[-1] == peak:
        attained = f"attained from step {short[-1][0] + 1}"
    elif aligned is None:
        attained = "attained at no fixed step"
    else:
        attained = f"attained from step {aligned} on the training-built alignment only"
    return Decision.BOUNDED, f"{name}: short {steps}; {attained}"


def _steps_hold(d: Derivation, optimizer) -> None:
    """Unsettled where a step over-steps its steady update in the executed (damped) recurrence: no stable lr (a
    peak-sized step's peak is read off the undamped one, a falling step's cap off its eps, `TimeStep.lean` `stepOrder`); another
    refusal of it is stated (`onset.alignment_params`)."""
    from .onset import Overstep, orders     # cycle: onset imports solve
    try:
        orders(d, optimizer)
    except Overstep as error:
        why = f"a step over-steps in the damped recurrence: {error}"
        d.unsettled += (why,)
        d.eps_unsettled += (why,)
        d.issues = [*d.issues, why]     # a copy's own (`eps_sized_for`)
    except DerivationError:
        pass


def _premised_gradients(d: Derivation, names) -> set[str]:
    """The parameters whose gradient readings may be wrong: resting on a premise, or through an op not linear in its
    input (`nonlinear_gradients`). The terms' moments (`SUM_TERM_MOMENTS`) are not counted: every scale reading of a
    sum rests on them and they are stated on the coefficient, so a comparison of readings decided under them holds
    under the coefficient's own premises."""
    graph = d.graph
    # The peak and onset use both brackets, not just the final gradient at either scale.
    joins = _state_consumer_sums(d, names=names, recurrence=True)
    return joins | {name for name, stated in gradient_premises(graph, d.assumptions, d.scales,
                                                                 solve_axes=d.solve_axes).items()
                    if set(stated) - {SUM_TERM_MOMENTS}} | nonlinear_gradients(graph, d.assumptions, d.scales)


def _peak_sized_steps(d: Derivation, optimizer) -> None:
    """Sizes each gradient-linear step at its run's peak (`onset.peak_gradients`): a `NotMaximal` gap where the peak is
    above the training-scale gradient, `SGD_PEAK` stated there and where the readings rest on a premise, and each
    step's shortfall before it is attained (`_peak_onset`). Where the recurrence refuses, unsettled (no rule)."""
    from .onset import orders, peak_gradients     # cycle: onset imports solve
    graph = d.graph
    try:
        peaks = peak_gradients(d, optimizer)
    except DerivationError as error:
        why = f"the onset recurrence the steps are sized by was refused: {error}"
        d.unsettled += (why,)
        d.issues.append(why)
        return
    run = orders(d, optimizer, damping=False, peak=peaks)
    d.param_stated = backward_regimes_at(graph, d.assumptions, d.scales, GradientScale.INIT,
                                         peaks, solve_axes=d.solve_axes).merged(d.param_stated)
    premised = _premised_gradients(d, peaks)
    for name, peak in peaks.items():
        r = d.params[name]
        r.grad_peak = peak
        degree = optimizer.noise_powers(r.param, r.geometry)[0]
        if (gap := peak_sized_step(name, r, degree)) is not None:
            d.issues.append(gap)
        below = (SGD_PEAK,) if gap is not None or name in premised else ()
        if name not in premised:        # the readings compared rest on their path's premises: none decided there
            decide(d, PEAK_STEP_ONSET, *_peak_onset(run, name, peak, degree))
        if not below:
            decide(d, SGD_PEAK, Decision.DERIVED, f"{name}: its peak is its training-scale gradient on every ray")
        d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + below))


def derive_uncertified(graph: Graph, optimizer, assumptions: Assumptions, init_independent_of: tuple[str, ...],
                init: dict[str, Mono | str] | None) -> Derivation:
    if refused := _excluded_derivation(graph, assumptions):
        return refused
    stepped = unstepped_graph(graph, init)              # `_for`'s entries name only what the derivation steps
    d = _derive_stepped(graph, stepped, _for(stepped[0], optimizer, assumptions), init_independent_of, init, optimizer)
    if d.outside_domain is not None:
        return d
    return _finished_for(d, optimizer, assumptions.grown_starts is not None)


def _finished_for(d: Derivation, optimizer, starts_given: bool) -> Derivation:
    """``d`` (solved or evaluated under `_for`'s assumptions) finished as ``optimizer``'s: its per-optimizer premises,
    eps sizes, steps' onset, capture certificates and contract (`Derivation.contract`); ``starts_given``: the caller
    gave `Assumptions.grown_starts`."""
    from .provenance import zero_set     # cycle: provenance imports solve
    graph = d.graph                     # without the parameters it does not step (`unstepped_graph`)
    geometry = param_geometry(graph)
    decided = _concat_consumers(d, optimizer, geometry)
    _descriptor_operators(d, optimizer, geometry)
    readings = _use_crossovers(d, optimizer, geometry)
    _export_premises(d, d.gradient_sized, decided)
    _tied_updates(d)                    # the export re-reads the tied rows' logs: a decided bound, never stated
    d.issues.extend(manifold_issues(graph, optimizer, geometry))
    d.issues.extend(overdrive_issues(d, optimizer))
    _state_one_sided_gradients(d, optimizer, geometry)
    _state_upstream_premises(d, optimizer)
    _state_invariance_premises(d)
    _state_read_premises(d)
    _earliest_layer_premises(d)
    switched_off = () if starts_given else _grown_starts(graph, d)
    if switched_off and not d.assumptions.grown_starts:
        d.stated += (_grown_starts_off(switched_off),)
    # the run's other gradient scale, read once: by the damped steps and by those sized at the init-scale gradient
    training = d.assumptions.gradient_scale == GradientScale.TRAINING
    other_scale = GradientScale.INIT if training else GradientScale.TRAINING
    grows = steps_grow_with_gradient(graph, optimizer, geometry)
    damped = eps_params(d, optimizer)
    other = None
    if damped or grows and not training:
        try:
            other = evaluate_resolved(graph, d.scales, replace(d.assumptions, gradient_scale=other_scale),
                                      d.evaluated_factors, unsettled=True)
        except DerivationError as error:
            other = error
    if training and grows:
        _peak_sized_steps(d, optimizer)
    elif grows:
        # the steps are sized at the init-scale gradient: where training grows it (or the reading is not settled) the
        # same lr over-steps by their ratio
        if isinstance(other, DerivationError):
            raise other
        trained = other
        peaked = [name for name, r in d.params.items()
                  if r.mu is not None and r.grad is not None and optimizer.sized_by_peak(r.param, r.geometry)]
        _state_consumer_sums(trained, report=d, names=peaked)
        d.param_stated = backward_regimes_at(graph, d.assumptions, d.scales, GradientScale.TRAINING,
                                             peaked, solve_axes=d.solve_axes).merged(d.param_stated)
        premised = _premised_gradients(d, peaked)
        for name, r in d.params.items():
            if r.mu is None or r.grad is None or not optimizer.sized_by_peak(r.param, r.geometry):
                continue
            support = {}
            alternate = parameter_read(support, trained, name)
            if name in support:
                d.issues.extend(NotDerived(v.issue, (name,)) for v in support[name])
                continue
            grown = alternate.grad if alternate is not None else None
            stated = not trained.settled or grown is None or above_somewhere(grown, r.grad) or name in premised
            if stated:
                d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + (INIT_SIZED_STEP,)))
            if trained.settled and grown is not None and above_somewhere(r.grad, grown):      # under-steps in training
                degree = optimizer.noise_powers(r.param, r.geometry)[0]
                d.issues.append(NotMaximal(
                    f"{name}'s step, linear in its gradient, is sized at its init-scale gradient {r.grad}, above its "
                    f"training-scale one {grown}: in training it is below its derived update by ({grown} / "
                    f"{r.grad})^{degree} on the rays where that ratio is below 1", (name,),
                    "a step not linear in the gradient (normalised), or sized at the training-scale gradient"))
                if not stated:
                    decide(d, INIT_SIZED_STEP, Decision.BOUNDED, f"{name}: below its update in training (NotMaximal)")
            elif not stated:
                decide(d, INIT_SIZED_STEP, Decision.DERIVED, f"{name}: its two gradients agree on every ray")
    _state_eps_damped(d, size_eps(d, optimizer, damped, other))
    if not d.unsettled:
        _steps_hold(d, optimizer)
    from .onset import alignment_params, gradient_rests, interval_params, onset, zero_gradient_steps
    zero = [name for name, value in zero_set(d).items() if value == "zero" and name in graph.params]
    on = onset(graph, zero, stepping=zero_gradient_steps(graph, optimizer, geometry))
    # an exact-zero gradient a normaliser reads (`ZERO_PRODUCTS`), whether or not coupled decay moves the parameter
    updates, cancels = on.update, on.block_null
    # a residue ~u acts only through an update not linear in the gradient (`Optimizer.gradient_linear`); SGD moves it ~u lr
    # the steps before a zero-init's dependents first move (`updates[name] > 1`) are the exact-zero claim; a stopped
    # onset is `DegenerateInit`, raised above
    # One shared motion fixed point gates the whole derivation; its premises qualify every trained rule.
    by_param = {name: optimizer.assumptions_for(p, geometry[name]) + on.copy_release + on.stated
                + ((EXACT_CANCELLATION,) if name in cancels and not optimizer.gradient_linear(p, geometry[name]) else ())
                + ((ZERO_PRODUCTS,) if updates[name] is not None and updates[name] > 1 else ())
                for name, p in graph.params.items() if p.trainable}
    for name, assumptions in _primitive_param_stated(graph).items():
        if name in by_param:
            by_param[name] = tuple(dict.fromkeys(by_param[name] + assumptions))
    for name in by_param:           # the dense-support premise of the batch law and range rows (`support_premises`)
        by_param[name] = tuple(dict.fromkeys(by_param[name] + support_premises(geometry[name])))
    for name in seed_read_params(graph):
        if name in by_param:
            by_param[name] = tuple(dict.fromkeys(by_param[name] + (UNIT_LOSS_GRADIENT,)))
    for name, assumptions in (*_broadcast_param_stated(graph, d.assumptions).items(),
                              *_tied_sources_stated(graph, d, optimizer, geometry).items(),
                              *_copy_param_stated(d).items(),
                              *_coherent_copies_param_stated(graph, d.assumptions).items(),
                              *kernel_regularity.stated(graph, d, optimizer, geometry).items()):
        if name in by_param:
            by_param[name] = tuple(dict.fromkeys(by_param[name] + assumptions))
    for name, regimes in d.param_stated.items():            # its gradient's readings and held rules (`derive`)
        by_param[name] = tuple(dict.fromkeys(by_param.get(name, ()) + regimes))
    for name, stated in readings.items():
        by_param[name] = tuple(dict.fromkeys(by_param[name] + stated))
    facts = measurable.analyse(graph)
    for op in graph.ops:                    # a parameter rests on the conditions of the ops reading it
        if op.param is not None and op.param.name in by_param:
            by_param[op.param.name] = tuple(dict.fromkeys(
                by_param[op.param.name] + tuple(s for s in measurable.stated(op, facts, d.assumptions)
                                               if (op.output.name, s.name) not in d.refuted_premises)
                + support_stated(op)))
    for name, stated in by_param.items():      # an eps sized below the trained gradient: its share falls in training
        if kernel_regularity.eps_vanishes(d.params.get(name)):
            by_param[name] = stated + (EPS_BELOW_TRAINED_GRADIENT,)
    aligned, attainment = alignment_params(d, optimizer)
    for name in aligned & by_param.keys():      # attained from onset's fixed point on it only, or at no derived step
        by_param[name] = tuple(dict.fromkeys(by_param[name] + (attainment,)))
    for name, stated in interval_params(d, optimizer).items():      # its interval reads' premises (`onset.orders`)
        if name in by_param:
            by_param[name] = tuple(dict.fromkeys(by_param[name] + stated))
    # the derivation's gradient orders (`ParamResult.grad`, `Derivation.grad`) are read beside its rules
    gradients = gradient_rests(d, optimizer)
    read_gradients = (gradients.stated,) if gradients.params or gradients.tensors else ()
    from .calculus import ORTHOGONAL_INPUT_CAPTURE
    from .capture import certificates, param_input_laws, require_input_laws
    laws = param_input_laws(d, updates)
    require_input_laws(d, optimizer, laws)
    d.capture = certificates(d, optimizer, ORTHOGONAL_INPUT_CAPTURE, updates, laws)
    _deduplicate(d, by_param)
    capture_stated = tuple(s for c in d.capture.values() for s in c.stated)
    used = tuple(s for assumptions in by_param.values() for s in assumptions if s.name not in HELD_KINDS)
    from .provenance import coherent_readouts     # cycle: provenance imports solve
    readouts = readout_coherence(coherent_readouts(d, optimizer))
    d.stated = tuple(dict.fromkeys(d.stated + used + read_gradients + capture_stated + readouts))
    d.param_stated = by_param
    _state_ray_limits(d)
    d.rises = _rises(graph, d, optimizer, geometry)
    _decide_product_scales(d)
    d.contract = {name: update_contract(optimizer, r.param, r.geometry) for name, r in d.params.items()
                  if r.mu is not None}
    return d


def _deduplicate(d: Derivation, by_param: dict[str, tuple[Stated, ...]]) -> None:
    """Drop, per parameter, a stated assumption or capture premise that one of its stated assumptions provably implies
    (`calculus.deduplicated`; the parent is in what its rule rests on, `Rule.assumes`), recording each drop in
    `Derivation.deduplicated`."""
    from .calculus import deduplicated
    for name, stated in by_param.items():
        capture = d.capture.get(name)
        records = tuple(r for r in deduplicated(stated + (capture.stated if capture is not None else ()))
                        if r.parent in stated)
        if not records:
            continue
        d.deduplicated[name] = records
        dropped = {record.child for record in records}
        by_param[name] = tuple(s for s in stated if s not in dropped)
        if capture is not None:
            d.capture[name] = replace(capture, deduplicated=tuple(s for s in capture.stated if s in dropped))


def _decide_product_scales(d: Derivation, added: frozenset[str] | None = None) -> None:
    """The product scale certificates' records (`backward_scale.records`), an undecided one only where its regime is
    stated; ``added``: the regimes stated since they were recorded (`eps_sized_for`), whose undecided ones alone are
    added."""
    from .provenance import scoped, zero_set     # cycle: provenance imports solve
    stated = {s.name for s in d.stated}
    with scoped(zero_set(d)):       # the derive's own zero set, as `_gradient_flow` read it
        found, premises = backward_scale.records(d.graph, d.assumptions, d.scales, solve_axes=d.solve_axes)
    if premises and added is None:
        d.stated = tuple(dict.fromkeys((*d.stated, *(s for ps in premises.values() for s in ps))))
        d.op_stated = {**d.op_stated, **{use: tuple(dict.fromkeys(d.op_stated.get(use, ()) + ps))
                                         for use, ps in premises.items()}}
    undecided = [o for o in found if o.outcome is Decision.UNDECIDED]
    d.decided += (tuple(o for o in undecided if o.name in added) if added is not None
                  else tuple(o for o in found if o.outcome is not Decision.UNDECIDED or o.name in stated))


def _descriptor_operators(d: Derivation, optimizer, geometry) -> None:
    """The descriptor's evidence on its grown maps (`_grown_maps`), whose readings cover the transform's step only.
    Flat readings below the Frobenius ceiling (`_at_ceiling`) retain rank and spectrum premises unless a primitive's
    history-wide operator bound alone proves the tested gain; entry exponents do not certify the executed history.
    Each use's reading is a premise of its parameter (`param_stated`, so `Rule.assumes`). The executed step's other
    parts are stated: decoupled decay wherever the engine derives one (`Assignment.weight_decay`: no fixed radius),
    sized by the init (lr wd = Theta(1)), not the update, so no update ceiling bounds it; a constraint's retraction unless the Frobenius ceiling
    (claims.NORMALIZED_UPDATE_OPERATOR) bounds a raw step and the constraint's retraction is nonexpansive
    (`Constraint.nonexpansive_retraction`). Normalised and tangent steps are not the transform's own step."""
    from .primitives.linear import read_fans
    bounded = set()
    for op in d.graph.ops:
        if (reading := d.grown_operators.get(op.output.name)) is None:     # not a grown map, or refuted
            continue
        p = op.param
        transform, manifold = optimizer.transform_for(p, geometry[p.name]), optimizer.manifold_for(p, geometry[p.name])
        (fi, fo), how = read_fans(op), rules.param_structure(op, d.assumptions)
        rank = rules.update_rank(op, d.assumptions)
        gain = mono_max(rules.update_gains(fi, fo, how, positions=fi, rank=rank))
        raw = manifold is None or manifold.step == ManifoldStep.RAW
        if how == transform.structure == Structure.FLAT and not _at_ceiling(fi, fo, how, rank):
            spectrum = tuple(s for s in transform.assumes if s.gradient_rank)     # what its entry rule rests on
            bound = transform.operator_bound(fi, fo)
            # The bound covers the transform at the stored entry rule's lr, not a manifold's normalized step.
            same_fans = fi == geometry[p.name].read_fan_in and fo == p.fan_out
            certified = (bound is not None and same_fans and raw
                         and (bound - transform.entry(ONE, fi, fo)).le(gain))
            reading = () if certified else tuple(dict.fromkeys(reading + spectrum))
            d.grown_operators[op.output.name] = reading
            bounded |= {op.output.name} if certified else set()
        bounded_retraction = manifold is not None and raw and manifold.nonexpansive_retraction and fi.le(gain)
        if bounded_retraction:
            decide(d, RETRACTED_UPDATE_OPERATOR, Decision.DERIVED, f"{op.output.name}: a raw step under the Frobenius "
                   f"ceiling, retracted nonexpansively ({manifold.constraint}: ||P(x) - W||_F <= ||x - W||_F)")
        parts = ((RETRACTED_UPDATE_OPERATOR,) if manifold is not None and not bounded_retraction else ()) + (
            (DECAYED_UPDATE_OPERATOR,) if manifold is None or not manifold.fixed_radius else ())
        d.param_stated[p.name] = tuple(dict.fromkeys(d.param_stated.get(p.name, ()) + reading + parts))
    _decide_grown_operators(d, bounded)


def _decide_grown_operators(d: Derivation, bounded: set[str]) -> None:
    """Record each grown map whose reading (`Derivation.grown_operators`) is decided, not stated: () derived, by a
    history-wide operator bound (``bounded`` uses, `Transform.operator_bound`) or by its tested gain reaching the
    Frobenius ceiling fan_in (claims.NORMALIZED_UPDATE_OPERATOR); None failed (its issue, `_grown_operator_issues`)."""
    for use, reading in d.grown_operators.items():
        if reading is None:
            decide(d, GROWN_UPDATE_OPERATOR, Decision.FAILED, f"{use}: its RMS operator norm outgrows its tested gain "
                   "(claims.NORMALIZED_UPDATE_OPERATOR's floor)")
        elif not reading:
            decide(d, GROWN_UPDATE_OPERATOR, Decision.DERIVED, f"{use}: " + (
                "its transform's history-wide operator bound is within its tested gain" if use in bounded else
                "its tested gain reaches the Frobenius ceiling fan_in (claims.NORMALIZED_UPDATE_OPERATOR)"))


def decide(d: Derivation, obligation: Stated | Decided, outcome: Decision, reason: str) -> None:
    """Record ``obligation`` decided with ``outcome`` (`Derivation.decided`) at every op, joining the reasons of one
    outcome."""
    ray = obligation.ray if isinstance(obligation, Decided) else None
    same = [o for o in d.decided if o.name == obligation.name and o.outcome is outcome and o.ray == ray]
    rest = tuple(o for o in d.decided if o not in same)
    d.decided = rest + (Decided(obligation.name, outcome, "; ".join([o.reason for o in same] + [reason]), ray),)


def _auxiliary_loss_premises(d: Derivation) -> None:
    """Check the visible keys of non-returned loss inputs."""
    for t in d.graph.loss_inputs:
        if t in d.graph.return_inputs:
            continue
        count, keys = loss_key_count(t)
        if isinstance(count, Dim):
            count = count.extent
        if count == 1:
            decide(d, AUXILIARY_SELECTOR_OBJECTIVE, Decision.FAILED,
                   f"{t.name}: a visible key count capped at one gives zero gradient on nonempty rows under the "
                   "cross-entropy reading")
        elif not keys:
            decide(d, AUXILIARY_SELECTOR_OBJECTIVE, Decision.FAILED, f"{t.name}: visible key count not derived")
        elif any(not k.le(ONE) for k in keys):
            decide(d, AUXILIARY_SELECTOR_OBJECTIVE, Decision.FAILED,
                   f"{t.name}: under the cross-entropy reading with spread weights and targets, the unit seed fails "
                   f"when visible key count {mono_max(keys)} grows. Softmax and mean-target entries scale as 1/keys "
                   "and the sampled gradient has RMS 1/sqrt(keys)")
        else:
            premise = (AUXILIARY_SELECTOR_OBJECTIVE,)
            d.stated = _union(d.stated, premise)
            for name in gradient_sources(d.graph, [t]):
                d.param_stated[name] = _union(d.param_stated.get(name, ()), premise)


def _tied_updates(d: Derivation) -> None:
    """Each rule run that read a tied update (`copies.trained_terms`, logging `COPY_TIE_PAIRING`): its copies' update
    difference, an exact zero, read at the whole update. A sound bound: decided BOUNDED, reported `NotMaximal` for the
    op's parameter, never stated."""
    tied = dict.fromkeys(op.param.name for op in d.graph.ops
                         if COPY_TIE_PAIRING in d.row_regimes.get(("delta", op.output.name), ()))
    d.stated = tuple(s for s in d.stated if s is not COPY_TIE_PAIRING)
    d.param_stated = {name: tuple(s for s in items if s is not COPY_TIE_PAIRING)
                      for name, items in d.param_stated.items()}
    if not tied or any(o.name == COPY_TIE_PAIRING.name for o in d.decided):    # decided where `derive` evaluates
        return
    for name in tied:
        decide(d, COPY_TIE_PAIRING, Decision.BOUNDED, f"{name}: its copies' update difference read at its whole update "
                                                      "(`copies.trained_terms`, NotMaximal)")
        d.issues.append(NotMaximal(
            f"{name}: its copies are an exact tie (`copies.ties`), so its update is identical across them; the copy "
            "pass reads their difference at the whole update, an upper bound on that zero: a row it tightens holds "
            "its rule below what it could be", (name,), "a derived pairing of a tied update with its operands' copy "
            "deviations (`Core/Ties.lean`: not formalised)"))


def refute_premise(op: Op, d: Derivation, premise: Stated, failure: tuple[str, str | None]):
    """Withhold product coefficients reading a premise with a counterexample on its recorded ray."""
    return _refute_sites([op], d, premise, failure)


def _refute_sites(ops, d, premise, failure, *, unresolved=False):
    """Union the initial rows of one refutation before taking its dependency closure."""
    own = {}
    sites = {op.output.name: op for op in ops}
    for name, op in sites.items():
        own.update({(row, name): (premise,) for row in ("forward", "delta")})
        cuts, param_cut = backward_cuts(op)
        own.update({("grad", t.name): (premise,) for t, cut in zip(op.inputs, cuts) if not cut})
        if op.param is not None and not param_cut:
            own["param", op.param.name] = (premise,)
    trainable = {p for p, r in d.params.items() if r.param.trainable}
    inert = frozenset(o.output.name for o in d.graph.ops if o.output.name not in sites and o.param is None
                      and primitives.of(o).forward_zero(o, [False] * len(o.inputs), False))
    closure = rests_on(d.graph, own, replace(d.assumptions, gradient_scale=GradientScale.TRAINING), trainable,
                       inert=inert, structural_vjp=True)
    # a frozen parameter's coefficients are its init and multiplier: withheld where one of its uses' forward rests on it
    frozen = {o.param.name for o in d.graph.ops if o.param is not None and o.param.name not in trainable
              and ("forward", o.output.name) in closure}
    params = tuple(sorted({p for p in trainable if ("param", p) in closure} | (frozen & d.params.keys())))
    why, ray = failure
    where = f" on ray {ray}" if ray else ""
    reason = f"{', '.join(sites)}: {why}{where}"
    status = "unresolved" if unresolved else "refuted"
    return (Decided(premise.name, Decision.UNDECIDED if unresolved else Decision.FAILED, reason, ray),
            NotDerived(f"{reason} ({status} premise: {premise.name})", params))


def _cancelled_sums(d: Derivation) -> None:
    """Decide NONCANCELLING failed at each op its graph makes identically zero (`Correlated.cancels`), withholding the
    coefficients that read it."""
    failed = signed_reads.zero_values(d.graph)
    records, _ = correlated_operands(d.graph)
    limited = {c.op for c in records if c.incomplete} - failed
    if limited:
        limited.intersection_update(op.output.name for op in signed_reads.executed_upstream(d.graph, d.graph.loss_inputs))
    # Propagate each reason once, never equating an oversized form to zero.
    for sites, reason, unresolved in (
            (failed, "a fixed linear combination whose coefficients cancel: identically zero", False),
            (limited, "nominal affine cancellation not verified for all execution gains and domains, "
                      "or expansion budget exceeded", True)):
        if not sites:
            continue
        roots = [op for op in d.graph.ops if op.output.name in sites]
        decided, refusal = _refute_sites(roots, d, NONCANCELLING, (reason, None), unresolved=unresolved)
        decide(d, decided, decided.outcome, decided.reason)
        d.issues.append(refusal)


def _post_solve_premises(d: Derivation) -> None:
    readers = defaultdict(list)
    for op in d.graph.ops:
        for t in dict.fromkeys(op.inputs):
            readers[t].append(op)
    refuted = set()
    for op in d.graph.ops:
        found = primitives.of(op).post_solve_premises(op, d, readers)
        refused = any(isinstance(item, NotDerived) for item in found)
        for premise in found:
            if isinstance(premise, NotDerived):
                d.issues.append(premise)
            elif isinstance(premise, Decided):
                decide(d, premise, premise.outcome, premise.reason)
                if refused and premise.outcome is Decision.FAILED:
                    refuted.add((op.output.name, premise.name))
            elif premise not in d.stated:
                d.stated += (premise,)
    if refuted:
        d.refuted_premises = frozenset(refuted)
        still_open = {s.name for op in d.graph.ops for s in primitives.of(op).stated(op, d.assumptions)
                      if (op.output.name, s.name) not in refuted}
        withheld = {name for _, name in refuted} - still_open
        d.stated = tuple(s for s in d.stated if s.name not in withheld)
        d.param_stated = {p: tuple(s for s in stated if s.name not in withheld)
                          for p, stated in d.param_stated.items()}
        d.op_stated = {use: tuple(s for s in stated if (use, s.name) not in refuted)
                       for use, stated in d.op_stated.items()}


def _concat_built(d: Derivation, optimizer, geometry, op: Op) -> list | None:
    """Each part's training gradient slice as ``op``'s readers build it: the largest of their grown parts, alike
    (column response 0) or at G_r + x_i - x_cat (1), and their init parts, alike. None (undecided) unless every reader
    is a trainable matrix use contracting the joined axis, of declared response (a response-1 one used once), with no
    parameter after them and contributions reaching G: else other ops, uses or deeper updates shape the slices."""
    graph = d.graph
    readers = [r for r in graph.ops if op.output in r.inputs]
    if (op.output in graph.loss_inputs or not contracts_joined_axis(op, readers)
            or not all(r.param is not None and r.param.is_matrix and r.param.trainable and r.param.name in d.params
                       and d.params[r.param.name].mu is not None and d.grad[r.output.name] is not None
                       for r in readers)):
        return None
    responses = [optimizer.column_response(r.param, geometry[r.param.name]) for r in readers]
    if any(c is None or c == 1 and sum(u.param is not None and u.param.name == r.param.name for u in graph.ops) > 1
           for r, c in zip(readers, responses)):
        return None
    reached = {r.output for r in readers}
    for later in graph.ops:
        if reached.intersection(later.inputs):
            if later.param is not None:
                return None
            reached.add(later.output)

    def contribution(r: Op, scales: ParamScales):
        factor = _use_factor(r, d.evaluated_factors) if r.has_factor else None
        return rules.backward(r, [d.trained(t.name) for t in r.inputs], d.grad[r.output.name], scales, factor,
                              d.assumptions)[r.inputs.index(op.output)]

    alike, proportional = [], []
    for r, c in zip(readers, responses):
        s = d.scales[r.param.name]
        alike.append(contribution(r, ParamScales(s.sigma, None, None) if c == 1 else s))
        if c == 1:
            proportional.append(contribution(r, ParamScales(None, s.mu, s.grown)))
    alike = [a for a in alike if a is not None]
    proportional = [p for p in proportional if p is not None]
    g = d.grad[op.output.name]
    if not g.le(mono_max(alike + proportional)):
        return None
    x_cat = d.trained(op.output.name)
    return [mono_max(alike + [p + d.trained(t.name) - x_cat for p in proportional]) for t in op.inputs]


def _state_upstream_premises(d: Derivation, optimizer) -> None:
    """State each op's `Primitive.upstream_stated` premises, at any gradient scale, on the trainable parameters
    upstream of it, and record its decided obligations and its refusals (with or without a parameter upstream: a
    refusal names the parameters it concerns)."""
    for op in d.graph.ops:
        names = upstream_params(list(primitives.of(op).premise_reach(op, d.graph))) & d.params.keys()
        for premise in primitives.of(op).upstream_stated(op, d, optimizer):
            if isinstance(premise, NotDerived):
                d.issues.append(premise)
                continue
            if not names:
                continue
            if isinstance(premise, Decided):
                decide(d, premise, premise.outcome, premise.reason)
                continue
            d.stated = tuple(dict.fromkeys(d.stated + (premise,)))
            for name in names:
                d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + (premise,)))


def _state_invariance_premises(d: Derivation) -> None:
    """State what the invariances the derivation reads rest on (`onset.Invariances`: a floored norm read as a scale
    symmetry), on the stepped parameters whose gradient they cut a part of: those upstream of a tensor the loss ignores
    (`onset.loss_ignored`) or of a depth-stack read `profiled_reads` leaves out, and one with a use the loss ignores
    (`Invariances.null_uses`)."""
    from .onset import invariances, loss_ignored, loss_scale_invariant      # cycle: onset imports solve
    found = invariances(d.graph)
    read = loss_ignored(d.graph) | (stack_reads(d.graph) & loss_scale_invariant(d.graph))
    seen = defaultdict(set)
    for op in d.graph.ops:
        cut = defaultdict(dict)
        if op.output.name in read:
            for premise in found.relies[op.output.name]:
                for source in upstream_ops([op.output], seen=seen[premise]):
                    if source.param is not None:
                        cut[source.param.name][premise] = None
        elif op.output.name in found.null_uses:
            cut = {op.param.name: found.reliance[op.param.name]}
        for name, premises in cut.items():
            if name in d.params and premises:
                d.stated = tuple(dict.fromkeys((*d.stated, *premises)))
                d.param_stated[name] = tuple(dict.fromkeys((*d.param_stated.get(name, ()), *premises)))


def _concat_consumers(d: Derivation, optimizer, geometry) -> frozenset:
    """Decide each feature concat's training backward reading against the slices its readers build (`_concat_built`):
    a part read above its built slice on some ray is a `NotMaximal` issue on the parameters upstream of it (their
    gradients over-read). Any concat undecided keeps `INPUT_PROPORTIONAL_UPDATE` stated and reports no gap. Returns the
    (id(op), premise) pairs decided, for `_export_premises`."""
    graph = d.graph
    concats = [op for op in graph.ops if INPUT_PROPORTIONAL_UPDATE in primitives.of(op).stated(op, d.assumptions)]
    undecided, decisions, decided = False, [], set()
    for op in concats:
        g = d.grad[op.output.name]
        built = None if g is None else _concat_built(d, optimizer, geometry, op)
        undecided |= built is None and g is not None
        if built is None:
            continue
        decided.add((id(op), INPUT_PROPORTIONAL_UPDATE))
        decisions.append((Decision.DERIVED, f"{op.output.name}: each part's slice as its readers build it"))
        xs = [d.trained(t.name) for t in op.inputs]
        for t, read, slice_ in zip(op.inputs, rules.backward(op, xs, g, None, None, d.assumptions), built):
            if read is None or not above_somewhere(read, slice_):
                continue
            params = tuple(sorted(name for name in upstream_params([t]) if name in d.params))
            d.issues.append(NotMaximal(
                f"the feature concat {op.output.name} reads its part {t.name}'s training gradient slice at {read}, "
                f"above the {slice_} its readers build (their updates' columns alike or proportional to the parts', "
                "their init parts alike): the gradients upstream of that part are over-read by up to "
                f"{read - slice_}, their eps above and gradient-linear lrs below what they could be", params,
                f"readers of {op.output.name} building that part's slice at the whole gradient"))
            decisions.append((Decision.BOUNDED, f"{op.output.name}: {t.name}'s slice read above its built one "
                                                "(NotMaximal)"))
    if concats and not undecided:
        d.stated = tuple(s for s in d.stated if s is not INPUT_PROPORTIONAL_UPDATE)
        for outcome, reason in decisions:
            decide(d, INPUT_PROPORTIONAL_UPDATE, outcome, reason)
    return frozenset(decided)


def _gradient_sized(d: Derivation, optimizer, geometry, name: str) -> bool:
    """Whether a coefficient of ``name``'s step is read from its gradient's scale (`gradient_coefficients`); also where
    that reading is not derived on this graph (it differs by scaling ray): its change rows then rest on its
    gradient's."""
    try:
        return bool(gradient_coefficients(d, optimizer, geometry, name))
    except DerivationError:
        return True


def gradient_coefficients(d: Derivation, optimizer, geometry, name: str) -> tuple[str, ...]:
    """The coefficients of parameter ``name``'s rule read from its gradient's scale: the lr of a step that scales with
    the gradient, the weight decay derived from that lr or coupled to the gradient (L2,
    `Optimizer.gradient_coupled_l2_for`), and epsilon (none for a frozen or untrained one)."""
    p, r = d.graph.params[name], d.params.get(name)
    if r is None or r.mu is None:       # frozen or untrained (`onset.untrained`): no step reads the gradient
        return ()
    lr = not optimizer.transform_for(p, geometry[name]).gradient_free_step
    decay = (lr and optimizer.weight_decay(r, ONE) is not None) or optimizer.gradient_coupled_l2_for(p, geometry[name])
    return (("lr",) if lr else ()) + (("weight_decay",) if decay else ()) + (
        ("eps",) if optimizer.has_eps(p, geometry[name]) else ())


def _state_one_sided_gradients(d: Derivation, optimizer, geometry) -> None:
    """State, per trainable parameter whose gradient is only an upper bound, the coefficients read from it: the lr of a
    step that scales with the gradient, the weight decay derived from that lr, and epsilon."""
    weak = [name for _, name in quantity_types(d, ("param",))]      # by order (`_attained_by_order`)
    readers = {name: found for name in weak if (found := gradient_coefficients(d, optimizer, geometry, name))}
    if not readers:
        return
    stated = one_sided_gradient_coefficients(readers)
    d.stated += (stated,)
    for name in readers:
        d.param_stated[name] = d.param_stated.get(name, ()) + (stated,)


def _consumer_rows(op, xs, g, p, factor, a, unattained, cut, attained):
    """The actual upper contributions and each witnessed part of this backward reading."""
    def run():
        return {i: [] if gx is None else [gx] for i, gx in enumerate(rules.backward(op, xs, g, p, factor, a))}
    typed = typed_run(unattained, op, "backward", run) if attained else None
    upper = run() if typed is None else typed.hi
    for i, t in enumerate(op.inputs):
        if upper.get(i):
            lo = typed.lo.get(i) if typed is not None and (id(op), i) not in cut else None
            yield t, upper[i][0], mono_max(lo) if lo else None


def _dominant_consumer(axes, parts) -> bool:
    # A winner excludes every other candidate (each lower is bounded by its own upper).
    # Keep one possible winner, then check it against the entire fanout.
    candidate = None
    for i, (_, v, lo) in enumerate(parts):
        if candidate is None or not _strictly_below(v, parts[candidate][2]):
            candidate = i if lo is not None else None
    if candidate is None:
        return False
    others = [v for j, (_, v, _) in enumerate(parts) if j != candidate]
    return consumer_dominates(axes, parts[candidate][2], others)


def _step_consumers(remaining, d, ctx, acts, scales, grad, adjusted):
    """Intersect the strict witnesses over the states actually read. No slice or layer extrapolation."""
    graph, a = d.graph, ctx.assumptions
    if ctx.unsettled or any(s.sigma is None for s in scales.values()):
        remaining.clear()  # do not transfer attainment through dormant paths
        return
    paths = unattained_paths(graph, a, set())
    unattained = _unattained(graph, set(), a)
    # A term passing through an adjusted row or any upper-only edge is not a lower witness here.
    uncertain = {t for op in graph.ops for i, t in enumerate(op.inputs) if (id(op), i) in paths.edges}
    uncertain.update(graph.tensors[t] for t in adjusted)
    unsafe = {op.output for op in signed_reads.executed_upstream(graph, uncertain)} | paths.tensors
    found = defaultdict(list)
    for op in graph.ops:
        if grad[op.output] is None or not any(t.name in remaining for t in op.inputs):
            continue
        p = scales[op.param.name] if op.param else None
        factor = ctx.factor(op) if op.has_factor else None
        for t, gx, lo in _consumer_rows(op, [acts[x] for x in op.inputs], grad[op.output], p, factor,
                                        a, unattained, paths.edges, op.output not in unsafe):
            if t.name in remaining and t.name not in adjusted:
                found[t.name].append((op, gx, lo))
    axes = graph.scaling_axes | (d.source.scaling_axes if d.source is not None else set())
    remaining.intersection_update(t for t, parts in found.items() if _dominant_consumer(axes, parts))


def _state_consumer_sums(d: Derivation, *, report: Derivation | None = None, names=None,
                         recurrence=False, uniform=frozenset()) -> set[str]:
    """State `consumer_sum_noncancellation` on the parameters upstream of each tensor whose gradient sums several
    contributions (`_backward_sweep` reads their largest) where no witness shows the sum attained: one contribution's
    witnessed part (`bound_types.typed_run`, on an attained edge of an attained gradient) strictly above the others on
    every graph axis (`consumer_dominates`, `noncancel_strict_dominance`). Keep the init independence
    charge, but a fresh parameter alone proves neither an odd pullback nor conditioning on the other parts.
    For the recurrence, any structurally live contribution might be needed in an intermediate bracket:
    never discharge its sum by a steady-state comparison. Return the owners so conditioned."""
    target = d if report is None else report
    owners = d.params.keys() if names is None else d.params.keys() & set(names)
    if not owners:
        return set()
    graph, a = d.graph, d.assumptions
    seeds = set(graph.loss_inputs)
    counts = Counter(t for op in graph.ops for t in op.inputs)
    counts.update(seeds)
    eligible = {t for t, n in counts.items() if n > 1 and t.name not in uniform}
    if not eligible:
        return set()
    dead = signed_reads.cancelled(graph).tensors
    eligible -= dead
    parameterized = set()  # only presence forward; charge all joins of a premise in one reverse walk
    for op in graph.ops:
        if (op.stream_role is not None or op.param is not None and op.param.name in owners
                or any(t in parameterized for t in op.inputs)):
            parameterized.add(op.output)
    eligible &= parameterized
    if not eligible:
        return set()
    if not recurrence:
        init = a.gradient_scale == GradientScale.INIT
        scale = (lambda t: d.forward[t.name]) if init else (lambda t: d.trained(t.name))
        axes = graph.scaling_axes | (target.source.scaling_axes if target.source is not None else set())
        zero = {name for name in graph.params if _zero_init(d.scales.get(name))}
        unattained, cut = _unattained(graph, zero, a), unattained_paths(graph, a, zero).edges
    found: dict[Tensor, list[tuple[Op, Mono | None, Mono | None]]] = {}
    reached = signed_reads.executed_upstream(graph, graph.loss_inputs) if recurrence else None
    for op in graph.ops:
        if not any(t in eligible for t in op.inputs):
            continue
        if recurrence:
            if op in reached and op.output not in dead:
                for t, stopped in zip(op.inputs, backward_cuts(op)[0]):
                    if not stopped and t in eligible:
                        found.setdefault(t, []).append((op, None, None))
            continue
        g = d.grad.get(op.output.name)
        if g is None:
            continue
        p = d.scales.get(op.param.name) if op.param is not None else None
        factor = (op.factor if op.factor is not None else d.evaluated_factors[op.output.name]) if op.has_factor else None
        xs = [scale(t) for t in op.inputs]

        for t, gx, lo in _consumer_rows(op, xs, g, p, factor, a, unattained, cut,
                                        op.output.name not in d.unattained_grads[1]):
            if t in eligible:
                found.setdefault(t, []).append((op, gx, lo))

    def witness(parts) -> str | None:
        """Only dominance discharges the sum. Freshness still incurs the backward-independence premise."""
        if _dominant_consumer(axes, parts):
            return "dominance"
        if not init:
            return None
        structure = unattained.structure()
        fresh = [op.param.name for op, _, _ in parts
                 if op.param is not None and op.param.name in structure.flip_sources(op)]
        return "fresh" if len(fresh) >= len(parts) - 1 and len(set(fresh)) == len(fresh) else None

    def charge(stated: Stated, tensors) -> set[str]:
        sources = signed_reads.executed_upstream(graph, (graph.tensors[t] for t in tensors))
        charged = {op.param.name for op in sources if op.param is not None} & owners
        if not charged:
            return set()
        # Share even the object identity across scale evaluations: comparing the same
        # site tuple separately at each owner is quadratic.
        stated = next((s for s in target.stated if s == stated), stated)
        if stated not in target.stated:
            target.stated += (stated,)
        for name in sorted(charged):
            held = target.param_stated.get(name, ())
            if all(item is not stated for item in held):
                target.param_stated[name] = (*held, stated)
        return charged
    steady = not recurrence and not d.unsettled and d.adjusted_consumers is not None
    # A direct loss seed has no lower witness here, and is a competitor even
    # when only one further consumer reads the boundary.
    how = {t.name: (witness(parts) if steady and t not in seeds and t.name not in d.adjusted_consumers else None)
           for t, parts in found.items() if len(parts) > 1 or t in seeds}
    if not recurrence and report is None:
        d.strict_consumers = frozenset(t for t, w in how.items() if w == "dominance")
    if fresh := [t for t, w in how.items() if w == "fresh"]:
        charge(RANDOM_BACKWARD_INDEPENDENCE, fresh)
    if open_sums := [t for t, w in how.items() if w != "dominance"]:
        def counted(name):
            parts = found[graph.tensors[name]]
            consumers = len({id(op) for op, _, _ in parts})
            seed = "a loss seed, " if graph.tensors[name] in seeds else ""
            return name, seed + f"{consumers} consumers" + ("" if consumers == len(parts) else f", {len(parts)} uses")
        return charge(consumer_sum_noncancellation([counted(name) for name in open_sums]), open_sums)
    return set()


@dataclass(frozen=True, eq=False)
class _Degrees:
    """A tensor's trained updates' degrees in the gradient, from each upstream parameter's."""
    by_param: dict[str, frozenset[int]]

    def __call__(self, t: Tensor) -> frozenset[int]:
        return frozenset().union(*(self.by_param[name] for name in upstream_params([t]) if name in self.by_param))


def _rises(graph: Graph, d: Derivation, optimizer, geometry) -> tuple[Rise, ...]:
    """The finite-size factors (`Stated.rise`) each op's rules and its parameter's capture certificate state, with the
    trained updates' degrees in the gradient."""
    degrees = _Degrees({name: frozenset(grade.gradient for grade in optimizer.records_for(p, geometry[name])[0].grades)
                        for name, p in graph.params.items() if p.trainable})
    found, facts = [], measurable.analyse(graph)
    for op in graph.ops:
        capture = d.capture.get(op.param.name) if op.param is not None else None
        stated = measurable.stated(op, facts, d.assumptions) + (capture.stated if capture is not None else ())
        found += [Rise(s, op, degrees) for s in dict.fromkeys(stated) if s.rise is not None]
    return tuple(found)


def _use_crossovers(d: Derivation, optimizer, geometry) -> dict[str, tuple[Stated, ...]]:
    """Record in ``d`` the crossovers at each trained parameter use's change row, closed like the rules'
    (`rests_on`): its rank reading's (`Optimizer.rank_reading`), its rank floors' (`_rank_floor_crossovers`) and a
    routed member's selection's (`selection_crossovers`); and the floored divisors' (`_eps_crossovers`) re-closed
    through the steps sized by a gradient (`gradient_coefficients`: an lr, weight decay or eps read from its scale),
    whose change rows read their parameter's row. An eps read there is sized for the derived gradient: where past the
    divisor's crossover it starts to damp is not derived, so the row rests on the crossover itself. Returns what each
    parameter's rank reading rests on (`derive_uncertified` states it)."""
    readings = {name: reading for name, p in d.graph.params.items()
                if p.trainable and (reading := optimizer.rank_reading(p, geometry[name])) is not None}
    own: dict[tuple[str, str], tuple] = {}
    for op in d.graph.ops:
        if op.param is not None and op.param.trainable:
            reading = readings.get(op.param.name)
            rank = () if reading is None else reading.crossovers_at(op.output.name)
            if found := rank + step_crossovers(d, optimizer, geometry, op):
                own["delta", op.output.name] = _union(own.get(("delta", op.output.name), ()), found)
    for key, found in rests_on(d.graph, own, d.assumptions).items():
        if key[0] in ("forward", "delta"):
            d.crossovers[key] = _union(d.crossovers.get(key, ()), found)
    floored = {key: kept for key, found in d.crossovers.items()
               if (kept := tuple(c for c in found if c.claim == crossover.FLOORED_DIVISOR))}
    d.gradient_sized = frozenset(name for name, p in d.graph.params.items()
                                 if p.trainable and _gradient_sized(d, optimizer, geometry, name))
    for key, found in rests_on(d.graph, floored, d.assumptions, d.gradient_sized).items():
        d.crossovers[key] = _union(d.crossovers.get(key, ()), found)
    return {name: reading.stated for name, reading in readings.items()}


def step_crossovers(d: Derivation, optimizer, geometry, op: Op) -> tuple[Crossover, ...]:
    """The crossovers of a parameter use's step beside its rank reading's: its rank floors' (`_rank_floor_crossovers`)
    and a routed member's selection's (`selection_crossovers`) and sign coherence's (`coherence_crossovers`)."""
    return (_rank_floor_crossovers(d, optimizer, geometry, op) + selection_crossovers(op, d.graph)
            + coherence_crossovers(op, d.graph, rules.param_structure(op, d.assumptions)))


def _rank_floor_crossovers(d: Derivation, optimizer, geometry, op: Op) -> tuple[Crossover, ...]:
    """Per premise of op's parameter's flat step with a rank floor (`Stated.rank_floor`: eps / ||G|| >~ C u r), the
    derived step holding only below the ratio along each axis where the counted rank r grows, undetermined (C is
    numerical, the eps base a tuned constant). eps / ||G|| has exponent 0: its eps tracks the gradient's singular
    value (`Transform.eps`). A rank-one step's r is fixed. r is the whole gradient's, over the parameter's read fans: a
    lookup use reads one column (fan-in 0) of a gradient of rank min(R, rows read, fan-out), R a declared cap."""
    if rules.param_structure(op, d.assumptions) != Structure.FLAT:
        return ()
    p, g = op.param, geometry[op.param.name]
    floors = [s for s in optimizer.transform_for(p, g).assumes if s.rank_floor]
    r = counted_rank(dict(d.assumptions.update_ranks).get(p.name), g.read_fan_in, g.fan_out)
    return tuple(Crossover(op.output.name, "delta", axis, floor.name, "identity", Fraction(0), r.get(axis), (), None,
                           1, None, (), False, (floor,), holds="below")
                 for floor in floors for axis in sorted(r.axes) if r.get(axis) > 0)


def _primitive_param_stated(graph: Graph) -> dict[str, tuple[Stated, ...]]:
    """Primitive assumptions attached to parameters in the repeated block containing that primitive."""
    from .roles import blocks
    result: dict[str, tuple[Stated, ...]] = {}
    for block in blocks(graph).values():
        assumptions = tuple(dict.fromkeys(
            assumption for op in block.ops for assumption in primitives.of(op).param_stated(op)))
        if not assumptions:
            continue
        names = dict.fromkeys(op.param.name for op in block.ops if op.param is not None)
        for name in names:
            result[name] = tuple(dict.fromkeys(result.get(name, ()) + assumptions))
    return result


BROADCAST_MEAN_PREFIX = "broadcast gradient mean at "
# a training-built mean read at its largest order, not derived: below it, the coefficients read off the gradient are off
UPPER_BOUND_MEAN = ("; the parameter's gradient is read at its largest order, an upper bound: where the mean is "
                    "smaller, a gradient-scaled lr is too small and eps larger than the gradient it tracks")


def _use_counts(op, graph: Graph) -> tuple[Mono | Envelope, ...]:
    """The counts a parameter's gradient sums over across its uses: the op's hard uses per example (`sequence_uses`)
    and the P_eff its primitive gives its weight gradient (`use_positions`: `Primitive.gradient_positions`, which
    `weight_gradient` reads, else the stated output P_eff). Not `weight_gradient`'s ``within`` terms (a depth read's
    sources): they are summed inside one use, aligned under `TRAINED_GAIN_READING`, not across uses; its ``share`` and
    routed fractions only shrink the count."""
    return sequence_uses(op), use_positions(op, graph)


def _grows_per_example(scale) -> bool:
    """Whether a count grows without its batch factor (`graph.batch_factor`; any term of an envelope)."""
    monos = [scale] if is_mono(scale) else [m for group in scale.groups for m in group]
    return any(power > 0 for m in monos for _, power in (m - batch_factor(m, None, "a use count")).powers)


def _lead_scales(graph: Graph) -> dict[str, tuple[Mono, ...] | None]:
    """Count only certified physical layouts, including feature placement. Missing layouts and inferred axes keep
    the premise; neither input counts nor pair counts certify an unrecorded output's feature placement."""
    scales = {}
    analysis = CountAnalysis(graph.counts)
    for t in graph.tensors.values():
        entries = layout_lead(t)
        scales[t.name] = None if entries is None else count_scale(graph.counts, entries, analysis)
    return scales


def _use_sum_stated(graph: Graph, d: Derivation) -> dict[str, tuple[Stated, ...]]:
    """`USE_SUM_NONCANCELLATION` and its remainder on each trained parameter one use of which sums its gradient over a
    count per example not known to stay fixed: its inputs' or output's positions (`_lead_scales`) or its weight
    gradient's own counts (`_use_counts`: broadcast copies, uses, P_eff). An unknown count states it (a premise stated,
    never dropped)."""
    result: dict[str, tuple[Stated, ...]] = {}
    leads = _lead_scales(graph)
    for op in graph.ops:
        if (op.param is None or not op.param.trainable or op.attrs.get("parameter_detached")
                or d.grad.get(op.output.name) is None):
            continue
        scales = [leads[t.name] for t in (*op.inputs, op.output)]
        if any(scale_grows(scale) for scale in scales) or any(_grows_per_example(c) for c in _use_counts(op, graph)):
            result[op.param.name] = beside((USE_SUM_NONCANCELLATION,))
    return result


def mean_shares(graph: Graph) -> dict[str, Mono | None]:
    """Each parameter use's (by output) positions per example over its loss's (`counts.position_counts`). Each loss
    input is its own mean over its positions (its seed, `_backward`), so the step's gradient is the mean over the
    use's positions (`rules.param_activation`) times this, e.g. r before an r-fold pool. None (`USE_POSITIONS`) where
    not derived: a count not derived; losses it reaches at different counts (the share then differs by path); a
    pairwise use (N_q N_k entries, not its queries' count); a use at a count an op keeping positions broadcasts over
    another (its per-use gradient is then per broadcast position). Once per derivation
    (`rule_memo.once`)."""
    return rule_memo.once(("mean shares", graph), graph, lambda: _mean_shares(graph))


def _mean_shares(graph: Graph) -> dict[str, Mono | None]:
    counts = position_counts(graph)
    # counts an op keeping its inputs' positions broadcasts over another: a use there is per broadcast position
    broadcast = {c for op in graph.ops if index_maps.position_map(op).keeps
                 and len(ins := {counts[x.name] for x in op.inputs}) > 1 for c in ins if c != counts[op.output.name]}
    upstream = {t: {o.output for o in Graph.upstream_ops((t,))} for t in graph.loss_inputs}
    shares = {}
    for op in graph.ops:
        if op.param is None:
            continue
        losses = {absolute(counts[t.name]) for t in graph.loss_inputs if op.output in upstream[t]}
        use = counts[op.output.name]
        known = (len(losses) == 1 and None not in losses and use is not None
                 and not pairwise_contractions(op.output) and use not in broadcast)
        loss, use = (losses.pop(), absolute(use)) if known else (None, None)
        shares[op.output.name] = use.scale - loss.scale if known and use.source == loss.source else None
    return shares


def _use_positions_stated(graph: Graph, d: Derivation) -> dict[str, tuple[Stated, ...]]:
    """`USE_POSITIONS` on each parameter with a use reached by a gradient whose `mean_shares` is not derived;
    `USE_EFFECTIVE_POSITIONS` on one whose use's P_eff is not derived (`primitives.base.positions_stated`)."""
    shares, found = mean_shares(graph), {}
    for op in graph.ops:
        if op.param is None or not op.param.trainable or d.grad.get(op.output.name) is None:
            continue
        stated = ((USE_POSITIONS,) if shares[op.output.name] is None else ()) + (
            (USE_EFFECTIVE_POSITIONS,) if positions_stated(op, graph) else ())
        if stated:
            found[op.param.name] = tuple(dict.fromkeys(found.get(op.param.name, ()) + stated))
    return found


def _broadcast_param_stated(graph: Graph, assumptions: Assumptions) -> dict[str, tuple[Stated, ...]]:
    """Data statistics read by broadcast parameter sums, grouped by parameter."""
    means = dict(assumptions.broadcast_means or ())
    result: dict[str, tuple[Stated, ...]] = {}
    for op in graph.ops:
        mean = means.get(op.output.name)
        if (not op.has_copies or mean is None or mean.statistic is None
                or (mean.training_only and assumptions.gradient_scale == GradientScale.INIT)):
            continue
        built = mean.bound and mean.exponent is not None
        value = ("exactly zero" if mean.exponent is None else f"at most O({mean.exponent})" if built
                 else f"Theta({mean.exponent})")
        stated = Stated(f"{BROADCAST_MEAN_PREFIX}{op.output.name}",
                        f"{mean.statistic} is {value}; this loss/data statistic is not forced by graph "
                        f"structure{UPPER_BOUND_MEAN if built else ''}")
        result[op.param.name] = tuple(dict.fromkeys(result.get(op.param.name, ()) + (stated,)))
    return result


def _for(graph: Graph, optimizer, assumptions: Assumptions) -> Assumptions:
    """The assumptions with ``optimizer``'s matrix-update structure and the transform descriptor it is decided from, its
    rescaled steps and its steps reading a weight other than through products, per parameter (by its geometry). If
    any trained step grows with the gradient (SGD), no stream is read at its start's change (`_grown_starts_off`)."""
    geometry = param_geometry(graph)
    structures = tuple((name, optimizer.structure_for(p, geometry[name])) for name, p in graph.params.items())
    transforms = tuple((name, optimizer.transform_for(p, geometry[name]).descriptor)
                       for name, p in graph.params.items())
    ranks = tuple((name, rank) for name, p in graph.params.items()
                  if (rank := optimizer.rank_for(p, geometry[name])) is not None)
    fractions = tuple(name for name, p in graph.params.items()
                      if p.trainable and rescaled(optimizer.records_for(p, geometry[name])[0]))
    reads = tuple((name, why) for name, p in graph.params.items()
                  if p.trainable and (why := backward_scale.weight_read(optimizer, p, geometry[name])) is not None)
    starts = assumptions.grown_starts
    if starts is None and steps_grow_with_gradient(graph, optimizer, geometry):
        starts = ()
    return replace(assumptions, structures=structures, transforms=transforms, update_ranks=ranks,
                   fraction_steps=fractions, grown_starts=starts, weight_reads=reads)


def steps_grow_with_gradient(graph: Graph, optimizer, geometry=None) -> bool:
    """Whether a trained parameter's step grows with its gradient (`Optimizer.sized_by_peak`)."""
    geometry = geometry or param_geometry(graph)
    return any(optimizer.sized_by_peak(p, geometry[name]) for name, p in graph.params.items() if p.trainable)


@_warning_without_core
@structural.scope()
def derive(graph: Graph, assumptions: Assumptions = Assumptions(),
           init_independent_of: tuple[str, ...] = (),
           init: dict[str, Mono | str] | None = None, optimizer=None) -> Derivation:
    """Derive the maximal stable parameterization, reporting unsupported or undetermined quantities instead of fitting
    them. ``optimizer``: the step a sliced parameter's row slices take (`parts.row_block_steps`) and the eps sizes
    (`size_eps`); None: neither derived, and `parameterize` refuses an optimizer whose row-block step would change
    them and sizes the eps for its own. An unsettled result (`Derivation.unsettled`) is a diagnostic: its raw ``params``
    / ``factors`` are not usable coefficients (`parameterize` / `export_rules` refuse it)."""
    from .provenance import memoized     # cycle: provenance imports solve
    if refused := _excluded_derivation(graph, assumptions):
        return refused
    stepped = unstepped_graph(graph, init)
    # one memo for the solve and the steps after it, at its own zero set (not an enclosing derive's: a pretraining
    # solve's)
    with claims_computed() as read, memoized(_stepped_init(graph, stepped, init)):
        d = _derive_stepped(graph, stepped, assumptions, init_independent_of, init, optimizer)
        if d.outside_domain is not None:
            return d
        # no descriptor reads the grown maps here (`_descriptor_operators`): their readings are stated or decided as read
        d.stated = tuple(dict.fromkeys(d.stated + tuple(s for reading in d.grown_operators.values()
                                                        for s in reading or ())))
        _decide_grown_operators(d, set())
        # the premises its rows rest on, every step read as sized from its gradient: `parameterize` may take another
        # optimizer (over-inclusive)
        _export_premises(d, frozenset(name for name, p in d.graph.params.items() if p.trainable))
        if optimizer is not None:       # after the export, as `eps_sized_for` sizes a derivation made without it
            _size_all_eps(d, optimizer)
        _decide_product_scales(d)
        _state_ray_limits(d)
    d.claims_read = frozenset(read)
    return d


def _stepped_init(full: Graph, stepped: tuple, init: dict[str, Mono | str] | None) -> dict:
    """``init`` without the parameters `unstepped_graph` cut from ``full``."""
    graph, unreached, invariant = stepped
    return {name: value for name, value in (init or {}).items()
            if name in graph.params or not (name in full.params and name in unreached or name in invariant)}


def _derive_stepped(full: Graph, stepped: tuple, assumptions: Assumptions, init_independent_of: tuple[str, ...],
                    init: dict[str, Mono | str] | None, optimizer) -> Derivation:
    """`derive` on ``full`` given its `unstepped_graph` ``stepped``."""
    from .provenance import scoped     # cycle: provenance imports solve
    graph, unreached, invariant = stepped
    if any("" in scale.axes for scale in (init or {}).values() if is_mono(scale) or is_envelope(scale)):
        raise DerivationError("scaling axis names must be nonempty for verified comparisons")
    limits = _union(_growth_limits(full), _growth_limits(graph))
    if refused := _excluded_derivation(full, assumptions, limits):
        return refused
    unstepped = dict.fromkeys((n for n in full.params if n in unreached), (UNREACHED_PARAMETER,)) | invariant
    with scoped(dict(init or {})):        # the user's graph, at its zero set
        assumptions, pruned = _without_pruned(full, graph, assumptions)
    init = _stepped_init(full, stepped, init)
    with _certifying(), scoped(init):     # every step reading the zero set: its own (`provenance.zero_set`)
        from .onset import zero_gradient_steps
        stepping = zero_gradient_steps(graph, optimizer, param_geometry(graph)) if optimizer is not None else ()
        derivation = _derive(graph, assumptions, init_independent_of, init, limits=limits, stepping=stepping)
        derivation.source, derivation.unreached, derivation.unstepped = full, unreached, unstepped
        for name in (n for n, why in invariant.items() if not why):     # cut by the structure alone: nothing stated
            decide(derivation, GRADIENT_CUT_PARAMETER, Decision.DERIVED,
                   f"{name}: every gradient path is cut by the graph's structure (`onset.gradient_cut`)")
        steps = _row_steps(derivation, optimizer)
        _report_balls(graph, derivation)
        _returned_premises(graph, derivation, steps)
        _post_solve_premises(derivation)
        _cancelled_sums(derivation)
        _tied_updates(derivation)
        certificates = derivation.certificates
        derivation.certification = (
            f"solves={len(certificates)}",
            f"stages={sum(len(c.steps) for c in certificates if isinstance(c, SolveCertificate))}",
            f"searches={sum(isinstance(c, SearchCertificate) for c in certificates)}",
            f"weighted={sum(bool(c.weights) for c in certificates)}",
        )
        derivation.issues[:0] = [f"parameter {name} does not reach the loss"
                                 for name in unstepped if name in unreached] + pruned
    return _disclosed(derivation)


def _disclosed(derivation):
    """The same fallback disclosure for a derived point and a direct evaluation."""
    if not core_available():
        derivation.stated = _union(derivation.stated, (UNAVAILABLE,))
        if derivation.assumptions.desiderata and derivation.outside_domain is None:
            # There is no verified comparison identifying a smaller affected set.
            # Qualify the entire stability-only vector, including free multipliers.
            owners = (derivation.source or derivation.graph).params
            for name in (*owners, *derivation.factors):
                derivation.param_stated[name] = _union(derivation.param_stated.get(name, ()), (UNAVAILABLE,))
    return derivation


def _row_steps(d: Derivation, optimizer) -> parts.RowBlockSteps:
    """``d``'s sliced parameters' row-block steps under ``optimizer`` (none without one, `Derivation.row_steps`), their
    issues, premises and eps sizes recorded, and its sampled verdicts' owners (`_sampled_readers`)."""
    slices = parts.slices_of(d.graph)
    steps = parts.RowBlockSteps() if optimizer is None else parts.row_block_steps(d, optimizer, slices)
    d.row_steps = None if optimizer is None else (optimizer, steps)
    below, unchecked = parts.check(d, slices, steps.shifts)
    d.issues.extend(below + steps.issues)
    d.stated += unchecked + steps.stated
    for name, gradient in steps.eps_gradients.items():
        d.params[name].eps_gradient = gradient
    d.coupled = _sampled_readers(d, optimizer, slices, steps)
    return steps


def _returned_premises(graph: Graph, d: Derivation, steps: parts.RowBlockSteps) -> None:
    """What ``d``'s returned rules rest on by parameter: their backward regimes, ``steps``' and the uses' premises, the
    held and joint-ray statements (`_held_stated`), and the auxiliary losses'."""
    regimes = backward_regimes(graph, d.assumptions, d.scales, solve_axes=d.solve_axes)
    solved = d.param_stated          # in graph order, not the order the solve first stated a parameter
    d.param_stated = {name: regimes.get(name, ()) + solved.get(name, ())
                      for name in dict.fromkeys([*graph.params, *regimes, *solved]) if name in regimes or name in solved}
    for name, items in (*steps.param_stated.items(), *_use_sum_stated(graph, d).items(),
                        *_use_positions_stated(graph, d).items()):
        d.param_stated[name] = d.param_stated.get(name, ()) + items   # row blocks', uses'
    _held_outcome(graph, d)
    held, by_param, crossed_issues = _held_stated(graph, d)
    d.issues.extend(crossed_issues)
    for issue in crossed_issues:        # held below the joint bound (NotMaximal), else refused (NotDerived)
        bounded = isinstance(issue, NotMaximal)
        decide(d, CROSSED_FAN_INITS, Decision.BOUNDED if bounded else Decision.FAILED,
               f"{issue.params[0]}: {'below its joint stable bound (NotMaximal)' if bounded else 'not derived'}")
    d.stated = tuple(dict.fromkeys(d.stated + held + tuple(s for regimes in d.param_stated.values() for s in regimes)))
    for name, items in by_param.items():      # each rule rests on the statement about itself
        d.param_stated[name] = d.param_stated.get(name, ()) + items
    _auxiliary_loss_premises(d)


@contextmanager
def _certifying():
    """The context a derivation records and checks its certificates in (`derive`): fresh solve memo, certificate,
    search and gradient-evaluator lists."""
    tokens = [(var, var.set(value)) for var, value in ((_solve_memo, {}), (_solve_certificates, []),
              (_branch_requests, []), (_gradient_evaluators, {}))]
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


@contextmanager
def _certified_searches(requests):
    """Build and verify each requested search once, keeping its evaluator until the returned rules are checked."""
    evaluators = _gradient_evaluators.get()
    # A replay holds the request and its sampler, while every search certificate is built anew.
    token = None if evaluators is None else _gradient_evaluators.set(ChainMap({}, evaluators))
    try:
        yield tuple(_certify_branches(*r) for r in {id(r): r for r in requests}.values())
    finally:
        if token is not None:
            _gradient_evaluators.reset(token)


def _verify_sampled_rules(derivation: Derivation, certificates: tuple) -> None:
    """Authenticate each sampled rule (`Derivation.coupled`) at every certified solve (or search over the stability
    case splits) that maximised its variable: on the samples, not on every ray."""
    for label in derivation.coupled:
        rule = _returned(derivation, label)
        covering = [c for c in certificates if label in c.names and c.names.index(label) in _maximised(c)]
        if not covering:
            raise CertificateValidationError(f"sampled rule {label}: no certified sample covers the returned rule")
        for c in covering:
            if rule.at(c.weights) != c.point[c.names.index(label)]:
                raise CertificateValidationError(f"[{c.label}] sampled rule {label}: rendered {rule.at(c.weights)}, "
                                                 f"certified {c.point[c.names.index(label)]}")


def _verify_gradients(derivation: Derivation, certificates: tuple) -> None:
    """Authenticate each returned gradient at every certified ray solve whose point the returned rules reproduce,
    against that solve's recorded gradient evaluation (itself re-run on the certified point)."""
    evaluators = _gradient_evaluators.get() or {}
    labels_to_check = list(derivation.coupled)
    covering = {label: [c for c in certificates if label in c.names and c.names.index(label) in _maximised(c)]
                for label in labels_to_check}
    for label in labels_to_check:
        if not covering[label]:
            raise CertificateValidationError(f"sampled rule {label}: no certified gradient sample covers it")
    for c in {id(c): c for found in covering.values() for c in found}.values():
        if not _reproduces(derivation, c):
            labels = ", ".join(label for label in labels_to_check if label in c.names
                               and c.names.index(label) in _maximised(c))
            raise CertificateValidationError(f"[{c.label}] sampled rule {labels}: certified ray does not reproduce "
                                             "the full returned rule vector")
        evaluator = evaluators[id(c)][1] if id(c) in evaluators else None
        for label in (f"grad[{name}]" for name in derivation.params):
            if evaluator is None or label not in c.samples or label not in c.sample_inputs:
                raise CertificateValidationError(
                    f"[{c.label}] gradient evaluation {label}: sample or evaluator is missing")
            certified = c.samples[label]
            if c.sample_inputs.get(label) != dict(enumerate(c.point)):
                raise CertificateValidationError(f"[{c.label}] gradient evaluation {label}: inputs differ from the "
                                                 "certified primal")
            if evaluator(label, c.point) != certified:
                raise CertificateValidationError(f"[{c.label}] gradient evaluation {label}: sample is not certified "
                                                 "by its inputs")
            value = _at(_returned(derivation, label), c.weights)
            if value != certified:
                raise CertificateValidationError(f"[{c.label}] returned gradient {label}: {value}, certified {certified}")


def _maximised(c) -> list[int]:
    """The variables a certificate maximises: a solve's order, a search's objectives (none if it returned nothing)."""
    if isinstance(c, SearchCertificate):
        return c.objectives if c.result is not None else []
    return c.order


def _reproduces(derivation: Derivation, c) -> bool:
    """Whether every returned rule variable takes the certified point's value along its ray."""
    return bool(c.point) and all(_at(_returned(derivation, c.names[i]), c.weights) == c.point[i]
                                 for i in range(len(c.names)) if c.names[i].startswith(("sigma[", "mu[", "alpha[")))


def _at(rule, weights) -> Fraction:
    return Fraction(0) if rule is None else rule.at(weights)


def _returned(derivation: Derivation, label: str):
    """The returned rule or gradient a certificate variable or sample names, e.g. "mu[W]" (None: none returned)."""
    kind, name = label[:-1].split("[", 1)
    if kind == "grad":
        return derivation.params[name].grad if name in derivation.params else None
    return _rule(derivation, Var(kind, name))


def _rule(derivation: Derivation, v: Var):
    """The rule ``derivation`` returns for ``v`` (a sigma, mu or alpha; None: none returned)."""
    if v.kind == "alpha":
        return derivation.factors.get(v.owner)
    return getattr(derivation.params[v.owner], v.kind) if v.owner in derivation.params else None


@dataclass
class _ShareStep:
    """Keep the uncoupled solve's scales, inputs and diagnostics read or updated by the share iteration."""

    graph: Graph
    assumptions: Assumptions
    scales: dict[str, ParamScales]
    evaluated_factors: dict[str, Mono]
    violations: tuple[Violation, ...]
    held_inits: tuple[str, ...]
    floated_inits: tuple[str, ...]
    settled: bool
    issues: list[str]
    joint_optimality_unchecked: list[Verdict]
    capped_shares: dict[str, str]
    built_changes: dict[str, Scale | None]
    under_read: dict[str, Verdict]

    @classmethod
    def from_derivation(cls, d: Derivation) -> _ShareStep:
        return cls(**{f.name: getattr(d, f.name) for f in fields(cls)})


def _refresh(graph: Graph) -> None:
    """The op attributes the derive reads, from the whole graph (`refresh_routed_support`, `absorption.refresh`,
    `refresh_use_attrs`)."""
    refresh_routed_support(graph)
    absorption.refresh(graph)
    refresh_use_attrs(graph)      # last: `absorption.refresh` refuses writes once its copy sums have read the graph


def _derive(graph: Graph, assumptions: Assumptions, init_independent_of: tuple[str, ...],
            init: dict[str, Mono | str] | None, start: Propagation | None = None, *, limits=(), stepping=()) -> Derivation:
    """`_derive_with` with `Assumptions.propagation` derived when it is None: each derivation fixes the shares the next one
    is solved with (`_derived_propagation`, from ``start``). ``graph`` is refreshed (`unstepped_graph`)."""
    _check_admitted(graph, frozenset(name for name, value in (init or {}).items() if value == "zero"))
    _check_broadcast_means(graph, assumptions)
    assumptions = resolve_assumptions(graph, assumptions)
    # the frozen weights' pretraining derivations, which no share changes: derived once, by their own `derive` (which
    # holds their own inits if it must), so the held retry below reuses them
    pretrained = {}

    cheap: dict[Propagation, _ShareStep] = {}     # the step without couplings floats no init: both attempts share it

    def step(a: Assumptions) -> _ShareStep:
        if a.propagation not in cheap:
            # The final pass reads only the uncoupled result's propagation, even after a restart.
            cheap[a.propagation] = _ShareStep.from_derivation(
                _derive_with(graph, a, init_independent_of, init, assumptions, pretrained, False, stepping=stepping))
        return cheap[a.propagation]

    def implied(d: Derivation | _ShareStep) -> Propagation:      # the held retry revisits the cheap steps
        return rule_memo.once(("implied propagation", id(d)), d, lambda: derive_propagation(d))

    def held(hold_inits: bool) -> Derivation:
        return _derived_propagation(
            assumptions, step, start,
            final=lambda a: _derive_with(graph, a, init_independent_of, init, assumptions, pretrained, True,
                                         hold_inits, limits=limits, stepping=stepping),
            floated=None if hold_inits else lambda d: d.floated_inits, implied=implied)
    with rule_memo.scope(), built_ceilings():         # one memo and one record of refused budgets for both attempts
        _check_gradient_free_rays(graph)
        try:
            return held(False)
        except _UnverifiedInits as error:
            derivation = held(True)
            crossed = _crossed_fans(graph)
            axes = {a for gaps in crossed.values() for gap in gaps for a in gap.axes}
            derivation.joint_optimality_unchecked.append(Verdict(
                Checked.HELD, tuple(name for name, gaps in crossed.items() if _crosses(gaps, axes)),
                f"every crossed fan's init: held, as the coupled derivation {error}"))
            return derivation


def _unverified_comparisons(d: Derivation) -> bool:
    """Skipping the witness search cannot certify maximality under its comparisons."""
    return bool(d.assumptions.desiderata) and (not core_available() or any(
        o.ray is not None and o.outcome is Decision.UNDECIDED for o in d.decided))


def _held_outcome(graph: Graph, d: Derivation) -> None:
    """`Derivation.held_maximal` where the floated inits (`HeldCheck`) take every rule ``d`` returns (of the pretrained
    inits, only the given ones); a `NotMaximal` gap only where holding them reproduces the returned rules and no reads
    are left. Neither unless the check proves something and floats every held init."""
    check = d.held_check
    if check is None or check.floated is None or _unverified_comparisons(d):
        return

    def moved(rules: dict[str, Envelope | Mono]) -> dict[str, Envelope | Mono]:
        return {label: rule for label, rule in rules.items()
                if (returned := _returned(d, label)) is None or not same(rule, returned)}

    if (check.unchecked or (check.reads and not check.reads_certified)
            or not all(f"sigma[{name}]" in check.floated for name in check.inits)):
        return
    gap = moved(check.floated)
    if not gap:
        given = d.derived_with[1]
        d.held_maximal = tuple(name for name in d.held_inits if name not in d.pretraining or name in given)
    elif check.held is not None and not check.reads and not moved(check.held):
        owners = {_rule_param(graph, Var(*label[:-1].split("[", 1))) for label in gap}
        d.issues.append(NotMaximal(
            f"the inits {', '.join(check.inits)} held on the joint rays of ({', '.join(check.axes)}): floated in the "
            "joint-ray rows (pins and constants as there, no enforced desiderata), their certified lexicographic "
            "maximum over the whole cone moves "
            + "; ".join(f"{label} to {rule} (returned {_returned(d, label)})" for label, rule in gap.items()),
            tuple(sorted(owners & set(d.params))),
            f"the inits {', '.join(check.inits)} solved on the joint rays (floated, as the atlas floats them)"))


def _held_stated(graph: Graph, d: Derivation) -> tuple[tuple[Stated, ...], dict[str, tuple[Stated, ...]],
                                                       list[NotMaximal | NotDerived]]:
    """Every rule ``d`` returns where several axes grow together and does not certify on the cone, stated with the
    coefficients it applies to (also by parameter or factor, for `parameterization.coefficient_premises`): its
    `Verdict`s (sampled coupled rules, per-axis products kept, built shares bounded, inits held among them) and the
    other solved inits held (`Derivation.held_inits`); and the crossed fans' inits held (`Checked.HELD`), stable but
    below their joint stable bound, as `NotMaximal` issues (`_crossed_init_held`)."""
    notes: dict[Checked, dict[str, list[str]]] = {kind: {} for kind in (Checked.HELD, Checked.KEPT, Checked.SAMPLED,
                                                                         Checked.BOUNDED)}
    for verdict in (*d.joint_optimality_unchecked, *d.coupled.values()):
        if verdict.kind in notes:
            for name in (*d.params, *d.factors) if verdict.owners is None else verdict.owners:
                notes[verdict.kind].setdefault(name, []).append(verdict.reason)
    stated, by_param = [], {}

    def reasons(by_name: dict[str, list[str]]) -> tuple[str, ...]:
        return tuple(f"{name}: {', '.join(dict.fromkeys(why))}" for name, why in sorted(by_name.items()))

    def joint(kind: Checked, by_name: dict[str, list[str]]) -> Stated:
        return joint_rule(kind, sorted(by_name), reasons(by_name))

    def add(listing: Stated, each, names) -> None:
        """``listing`` in the derivation's statements; each parameter's rule rests on ``each(name)``, about itself."""
        stated.append(listing)
        for param in names:
            by_param[param] = by_param.get(param, ()) + (each(param),)

    def state(kind: Checked) -> None:
        if notes[kind]:
            add(joint(kind, notes[kind]), lambda name: joint(kind, {name: notes[kind][name]}), notes[kind])

    crossed = _crossed_fans(graph)
    issues = [_crossed_init_held(graph, d.evaluated_factors, name, d.params[name].sigma, reasons({name: why})[0],
                                 _entered_violations(graph, d, name))
              for name, why in sorted(notes[Checked.HELD].items()) if name in crossed]
    for name, why in notes[Checked.HELD].items():       # a held init is a per-axis product too
        notes[Checked.KEPT].setdefault(name, []).extend(why)
    held = [name for name in d.held_inits if name not in notes[Checked.HELD] and name not in d.held_maximal]
    proved = [name for name in d.held_maximal if name not in notes[Checked.HELD]]
    if proved:          # the same names the statement would carry
        decide(d, _held_inits(proved), Decision.DERIVED,
               f"{', '.join(proved)}: floated over the cone of ({', '.join(d.held_check.axes)}), the certified atlas "
               "returns every rule (`solve._float_held`)")
    if held:
        add(_held_inits(held), lambda name: _held_inits((name,)), held)
    state(Checked.KEPT)
    state(Checked.SAMPLED)
    state(Checked.BOUNDED)
    return tuple(stated), by_param, issues


def _held_inits(names) -> Stated:
    """The solved inits ``names`` held on the joint rays (`Derivation.held_inits`)."""
    return Stated(HELD_INITS, "Where several axes grow together each init keeps the product of its per-axis rules: "
                  "stable, but its joint maximality is not checked (the joint rays' learning rates and multipliers are "
                  "solved at those inits).", at=tuple(names))


def _crossed_init_held(graph: Graph, factors: dict[str, Mono], name: str, sigma: Mono | Envelope, why: str,
                       failing: list[Violation]) -> NotMaximal | NotDerived:
    """A crossed fan's init held at the product of its per-axis rules: each axis's exponent is at most the per-axis
    minimum of its uses' stable bounds on the stored init, min(fan_in^-1/2, fan_out^1/2 / fan_in) over the use's
    multiplier (its fixed ``factor`` or derived one in ``factors``), and a sum of per-axis minima is at most the minimum
    of the sums, so the product is below that joint bound. Its other rows are not read here: the derivation's exact
    evaluation at its returned rules checks them on every ray, and ``failing`` are the failed ones it enters
    (`_entered_violations`). Not derived where the held init exceeds its bound or ``failing`` is not empty."""
    bounds = [(-fan_in / 2).min(fan_out / 2 - fan_in) - _use_factor(op, factors) for op in graph.ops
              if op.param is not None and op.param.name == name and use_norm(op).kind == "spectral"
              for fan_in, fan_out in (_built_fans(op),)]
    assert bounds, f"{name} is a crossed fan with no spectral use"
    bound = mono_min(bounds)
    held = f"{name}'s init is held at {sigma}, the product of its per-axis rules ({why})"
    if not sigma.le(bound):
        return NotDerived(f"coefficients not derived: {held}, which exceeds the largest stable init of its uses {bound} "
                          "on some ray", (name,))
    if failing:
        return NotDerived(f"coefficients not derived: {held}; the returned rules fail requirements it enters: "
                          + "; ".join(v.issue for v in failing), (name,))
    return NotMaximal(f"{held}: below the largest init its uses' fans keep stable, {bound} (`solve._crossed_fans`), by "
                      f"at most {bound - sigma} on the rays where its fans grow on different axes together; another "
                      "binding row can hold its joint maximal init lower, which is not derived", (name,),
                      f"uses of {name} whose fans grow on the same axes, or an init solved on the joint rays")


def _entered_violations(graph: Graph, d: Derivation, name: str) -> list[Violation]:
    """The failed requirements at ``d``'s returned rules (`Derivation.violations`) on rows that read ``name``'s init:
    its uses' forward and change rows and every row `rests_on` closes over them."""
    uses = {op.output.name for op in graph.ops if op.param is not None and op.param.name == name}
    reads = set(rests_on(graph, {(quantity, out): (name,) for out in uses for quantity in ("forward", "delta")},
                         d.assumptions))
    # a stream's O(1) change check is on the stream's name; `rests_on` keys its members
    reads |= {("delta", graph.stream_of(op.output).name) for op in graph.ops
              if _in_stream(op) and ("delta", op.output.name) in reads}
    return [v for v in d.violations if v.dependency() in reads]


def _use_factor(op: Op, factors: dict[str, Mono]) -> Mono:
    """The multiplier ``op`` applies its parameter at: its fixed ``factor``, its derived one in ``factors``, or 1."""
    if not op.has_factor:
        return ONE
    return op.factor if op.factor is not None else factors[op.output.name]


class _UnverifiedInits(DerivationError):
    """A derivation with crossed fans' inits solved on joint rays (`_crossed_fans`) whose certificates do not verify:
    `_derive` derives again with them held (envelope-valued shares need not commute with the projection to a ray)."""


def _derive_with(graph: Graph, assumptions: Assumptions, init_independent_of: tuple[str, ...],
                 init: dict[str, Mono | str] | None, given: Assumptions, pretrained: dict,
                 couplings: bool = True, hold_inits: bool = False, *, limits=(), stepping=()) -> Derivation:
    """``given``: the assumptions as the caller gave them (its propagation None to derive), which the pretraining
    derivations of frozen weights start from (kept in ``pretrained`` across calls). ``couplings``: also look for
    coupled rules (`_couplings`)."""
    if not graph.loss_inputs:
        raise DerivationError("graph has no loss; call graph.loss(logits)")
    derived_with = (tuple(init_independent_of), dict(init or {}))
    assumptions = resolve_assumptions(graph, assumptions)
    # Some constraints need *exact* forward scales of other tensors, not the LP's upper
    # bounds: a norm passes on its input's relative change, and "exactly unit scale" is a
    # lower bound. Solve with unit scales assumed, then re-solve with the scales found,
    # until they stop changing.
    init = dict(init or {})
    unknown = set(init) - set(graph.params)
    if unknown:
        raise DerivationError(f"init given for unknown parameters: {sorted(unknown)}")
    # the solver's zero init scales (a pretrained one's grown part is its init: `build`)
    zero = {name for name, p in graph.params.items() if p.zero_init or init.get(name) == "zero"}
    pinned = graph.fixed_inits
    if pinned & zero:
        raise DerivationError(f"{sorted(pinned & zero)}: read through a value-changing map, nonzero at its fixed "
                              "constant, so its effective init cannot be zero")
    rescaled = sorted(name for name in pinned if init.get(name, ONE) != ONE)
    if rescaled:
        raise DerivationError(f"init given for parameters whose init is a fixed constant: {rescaled}")
    _check_frozen(graph, zero)
    _check_averages(graph, assumptions)
    _check_undecided(graph, assumptions)
    _check_copy_sums(graph, assumptions)
    from .onset import onset                  # (imports solve) structural zeros: an exact zero-init saddle
    on = onset(graph, zero, stepping=stepping)     # raises DegenerateInit, a DerivationError
    if not pretrained:
        pretrained["factors"], pretrained["trained_with"] = {}, {}
        pretrained["pretraining"] = _pretraining(graph, given, init_independent_of, init, pretrained["factors"],
                                                 pretrained["trained_with"])
    pretraining, pinned_factors, trained_with = (pretrained[k] for k in ("pretraining", "factors", "trained_with"))
    if trained_with:       # a pretrained weight's grown part acts with the structure of the update that grew it
        structures = {**dict(assumptions.structures), **{name: how for name, (how, _, _) in trained_with.items()}}
        transforms, ranks = dict(assumptions.transforms), dict(assumptions.update_ranks)
        for name, (_, rank, descriptor) in trained_with.items():
            for table, value in ((ranks, rank), (transforms, descriptor)):
                if value is None:
                    table.pop(name, None)
                else:
                    table[name] = value
        assumptions = replace(assumptions, structures=tuple(structures.items()), transforms=tuple(transforms.items()),
                              update_ranks=tuple(ranks.items()))
    # the pretraining derivation pins them too (same graph, trained), so a disagreement is an engine error
    pretrained_off = sorted(name for name in pinned if pretraining.get(name, (ONE,))[0] not in (None, ONE))
    if pretrained_off:
        raise DerivationError(f"{pretrained_off}: pretrained at an init other than their fixed constant")
    fixed = {name: sigma for name, (sigma, _) in pretraining.items() if sigma is not None}
    fixed.update({name: m for name, m in init.items() if is_mono(m)})
    fixed.update(dict.fromkeys(pinned, ONE))
    grown = {name: g for name, (_, g) in pretraining.items()}
    known: dict[str, Mono] = {}
    streams = frozenset(op.output.name for op in graph.ops if op.stream_role == "start")
    derive_starts = assumptions.grown_starts is None
    if derive_starts:
        assumptions = replace(assumptions, grown_starts=())
    # derived from rules at the held inits, these would move with floated ones (the op order only places the stream
    # changes, pinned on joint rays; pretrained multipliers are pins, facts of the network as given inits are)
    unproved = "; ".join(why for why, applies in (
        ("the built shares are derived at the held inits (`Assumptions.propagation`)", given.propagation is None),
        ("the streams outgrowing their start's init are derived at the held inits", derive_starts and streams))
        if applies)
    for _ in range(MAX_FIXED_POINT_ITERATIONS):
        with _recording_solves():
            derivation = _solve(graph, assumptions, init_independent_of, known, zero, fixed, grown, streams,
                                pinned_factors=pinned_factors, hold_inits=hold_inits, every_level=False)
        starts = _grown_starts(graph, derivation) if derive_starts else assumptions.grown_starts
        if starts != assumptions.grown_starts:      # read at the start's change from the next solve on
            assumptions = replace(assumptions, grown_starts=starts)
        elif _known(graph, derivation) == known:
            with _recording_solves():
                if streams and _same_scales(derivation, _solve(graph, assumptions, init_independent_of, known, zero,
                                                               fixed, grown, frozenset(), pinned_factors=pinned_factors,
                                                               hold_inits=hold_inits, every_level=False)):
                    streams = frozenset()     # op order already attains every stream's maximal change: same optimum
            # the coupled rules may move a stream's start: its trained reads are re-read from them until they settle
            exchanged = sum(map(len, _exchanged_levels().values()))
            for _ in range(MAX_FIXED_POINT_ITERATIONS):
                builds = []
                with _recording_solves() as since:
                    derivation = _solve(graph, assumptions, init_independent_of, known, zero, fixed, grown, streams,
                                        couplings=couplings, pinned_factors=pinned_factors, hold_inits=hold_inits,
                                        every_level=couplings, unproved=unproved, builds=builds, limits=limits)
                    certifying = couplings and since.lists[0] is not None
                    certificates, requests = since.made() if certifying else ([], [])
                with _certified_searches(requests) as searches:
                    faces = derivation.face_readings
                    made = tuple(c for c in (*{id(c): c for c in certificates}.values(), *searches)
                                 if derivation.ray_refusal(c.weights) is None
                                 and (faces is None or not faces.needs_reading(c.weights)))
                    try:
                        _verify_sampled_rules(derivation, made)
                        coupled_inits = any(f"sigma[{name}]" in derivation.coupled for name in derivation.floated_inits)
                        derivation = _at_returned_rules(graph, derivation, refuse=coupled_inits and not hold_inits)
                        _verify_gradients(derivation, made)
                    except CertificateValidationError as error:
                        if hold_inits or not derivation.floated_inits:
                            raise
                        raise _UnverifiedInits(f"does not reproduce its certificates ({error})") from error
                reads = _trained_stream_reads(graph, derivation)
                if all(known.get(owner) == value for owner, value in reads.items()):
                    break
                known = {**known, **reads}
            else:
                raise DerivationError(f"trained stream reads did not settle under the coupled rules: {reads}")
            if sum(map(len, _exchanged_levels().values())) > exchanged:
                read = _built(graph, assumptions, known, zero, grown).known_read
                moved = _known(graph, derivation)
                if any(moved.get(name) != known.get(name) for name in read):
                    known = moved       # the forward scales settle again with the exchange fixed
                    continue
            if derive_starts and _grown_starts(graph, derivation) != assumptions.grown_starts:
                raise DerivationError(f"the coupled rules change which streams outgrow their start's init: "
                                      f"{assumptions.grown_starts} -> {_grown_starts(graph, derivation)}")
            if certifying:
                # kept: those that certify a returned value (each axis, and each ray whose point the returned rules take)
                derivation.certificates = tuple(c for c in made if len(c.weights) == 1 or _reproduces(derivation, c))
            derivation.pretraining = pretraining
            derivation.derived_with = derived_with
            derivation.given_inits = fixed
            derivation.issues.extend(_unresolved_meetings(derivation))
            if couplings and derivation.settled:   # a cheap or unsettled iterate carries no verdicts
                _read_premises(graph, derivation, assumptions)
                derivation.stated += on.stated
                if on.stated:
                    for p in derivation.stepped:
                        derivation.param_stated[p] = _union(derivation.param_stated.get(p, ()), on.stated)
                _check_previous_solve(graph, assumptions, known, zero, grown, derivation, builds[0])
            derivation.issues.extend(derivation.degenerate_issues())
            return derivation
        known = _known(graph, derivation)
    raise DerivationError(f"forward scales did not settle between solves; last state: {derivation.forward}; "
                          f"last issues: {derivation.issues}")


MAX_FIXED_POINT_ITERATIONS = 10


def _check_previous_solve(graph: Graph, assumptions: Assumptions, known: dict[str, Mono], zero: set[str],
                          grown: dict[str, Mono], d: Derivation, built: Build) -> None:
    """Stated unless `frozen_reads.greatest` certifies the reads the final solve (``built``) took from the previous one.
    Certified, they certify `HeldCheck.reads` too: a row only tightens as a read falls to the returned point's 1.
    Enforced, abandoned or open searches leave the held reads stated: a lower read may enable a witness."""
    from . import frozen_reads           # cycle: frozen_reads imports solve
    if not built.frozen_reads:
        return
    off = frozen_reads.mismatched(built.known_read, known, _known(graph, d))
    system = (not off and not d.enforced and not d.coupled_unmet and not d.open_rays
              and not _unverified_comparisons(d)
              and frozen_reads.greatest(graph, assumptions, known, zero, grown, built, d.desiderata_conflicts,
                                        frozenset(d.given_inits)))
    fixed_point = previous_solve_fixed_point(*(sorted(v.owner for v in built.frozen_reads if v.kind == kind)
                                               for kind in ("F", "T")), off)
    if system:
        if (log := _logged_solve()) is not None and (made := log.of(d)) is not None:
            made.fixed_point = (system, built)
        if d.held_check is not None:
            assert set(d.held_check.reads) == built.known_read      # read off this same build
            d.held_check = replace(d.held_check, reads_certified=True)
        decide(d, fixed_point, Decision.DERIVED, f"reads {', '.join(sorted(built.known_read))}: no self-consistent "
               "point is lexicographically greater (`frozen_reads.greatest`; Lean `fixed_point_certificate`)")
        return
    d.stated += (fixed_point,)
    for name in sorted(built.frozen_params):
        d.param_stated[name] = d.param_stated.get(name, ()) + (fixed_point,)


def _at_returned_rules(graph: Graph, d: Derivation, refuse: bool = False) -> Derivation:
    """``d`` with every evaluated quantity (scales, gradients, issues) and every joint ray's binding record
    (`_adopted_bound`) taken exactly at the rules it returns. Its solves evaluated the product of the per-axis
    solutions; the sampled rules (`_couplings`) are returned only if the exact evaluation at them has no issue the
    product's lacks, else the product is kept (`joint_optimality_unchecked`), or, with ``refuse``, the rules are
    refused (`_UnverifiedInits`: a crossed fan's coupled init is not returned)."""
    if d.coupled:
        _evaluate_returned(graph, d, refuse)
    _state_bound(graph, d, _adopted_bound(d))
    d.ray_binding = []
    return d


def _evaluate_returned(graph: Graph, d: Derivation, refuse: bool) -> None:
    """`_at_returned_rules`' evaluation of ``d`` (with coupled rules), in place."""
    scales = {name: _returned_scales(s, d.params[name].sigma, d.params[name].mu) for name, s in d.scales.items()}
    try:
        returned = _evaluated(graph, scales, d.assumptions, dict(d.factors), unsettled=True)
        failed = list(returned.unsettled) + [
            i for i in returned.issues if i not in d.issues and i not in returned.unsettled]
    except ScaleTooComplex as error:    # the engine's limit: a failed evaluation, as an unsettled one is
        failed = [f"outgrew the scale cap ({error})"]
    if failed and refuse:
        raise _UnverifiedInits(f"fails its evaluation at the returned rules ({failed[0]})")
    if failed:
        for label in d.coupled:
            kind, name = label[:-1].split("[", 1)
            product = d.evaluated_factors[name] if kind == "alpha" else getattr(d.scales[name], kind)
            returned_rule = _returned(d, label)
            if product is None or returned_rule is None or not product.le(returned_rule):
                raise DerivationError(
                    f"{label}: cannot keep the per-axis product after coupled-rule evaluation failed")
        for name, r in d.params.items():
            r.sigma, r.mu = d.scales[name].sigma, d.scales[name].mu
        d.factors = dict(d.evaluated_factors)
        d.joint_optimality_unchecked += [
            Verdict(Checked.KEPT, verdict.owners, f"{label}: coupled-rule evaluation failed ({failed[0]}); the "
                                                  "per-axis product is provably no larger than the returned rule on "
                                                  "the whole cone") for label, verdict in d.coupled.items()]
        d.coupled = {}
        d.ray_binding = []      # the joint solutions are discarded, including their diagnostics
        d.open_rays, conflicts, unmet = d.axis_reports
        d.desiderata_conflicts, d.coupled_unmet = dict(conflicts), dict(unmet)
        return
    for name in ("params", "forward", "delta", "own", "attained_delta", "unattained_delta", "attained_own", "grad",
                 "gradient_uses", "unattained_grads", "unattained_cuts", "adjusted_consumers",
                 "noise", "issues", "unsound", "violations", "crossovers", "scales", "evaluated_factors"):
        setattr(d, name, getattr(returned, name))
    found = [c for cs in returned.crossovers.values() for c in cs]
    d.stated += tuple(s for s in crossover.stated(found) if s not in d.stated)
    d.conventions = tuple(dict.fromkeys(d.conventions + crossover.conventions(found)))


def _returned_scales(s: ParamScales, sigma, mu) -> ParamScales:
    """A parameter's scales ``s`` at the init ``sigma`` and update ``mu`` a derivation returns."""
    return replace(s, sigma=sigma) if s.mu is None else replace(s, sigma=sigma, mu=mu, grown=mu)


MAX_SAMPLED_PROBES = 64     # joint points `_sampled_readers` evaluates (2^sampled rules); beyond: every rule reads each


def _sampled_readers(d: Derivation, optimizer, slices, steps) -> dict[str, Verdict]:
    """``d``'s sampled verdicts, each owned by every rule whose init, update, read gradients or row-block step moves when
    that rule moves between its sampled value and its per-axis product at some choice of the other sampled rules' (so a
    reader masked by another sampled rule's redundant path is found where both move); by every rule, saying why, where
    such a point is not evaluated or settled, or the points exceed `MAX_SAMPLED_PROBES`."""
    sampled = [label for label, verdict in d.coupled.items() if verdict.kind is Checked.SAMPLED]
    verdicts = dict(d.coupled)
    if not sampled:
        return verdicts
    if 2 ** len(sampled) > MAX_SAMPLED_PROBES:
        why = (f"its {len(sampled)} sampled rules' {2 ** len(sampled)} joint points exceed the {MAX_SAMPLED_PROBES} "
               "evaluated")
        return verdicts | {label: _read_by_every_rule(verdicts[label], why) for label in sampled}
    # its other-scale evaluations state no backward regimes: they decide which rules own a verdict, and produce no rule
    # the run's peak is read only where it sizes a step (`derive_uncertified`'s `_peak_sized_steps`)
    peaked = optimizer is not None and d.assumptions.gradient_scale == GradientScale.TRAINING and any(
        r.mu is not None and optimizer.sized_by_peak(r.param, r.geometry) for r in d.params.values())
    # the eps sizes (`eps_readings`) read the other gradient scale too
    damped = [] if optimizer is None else eps_params(d, optimizer)
    at_other = replace(d.assumptions, gradient_scale=_other_scale(d))
    from .onset import peak_gradients     # cycle: onset imports solve

    def read(moved: frozenset[str]) -> dict[str, tuple] | DerivationError:
        """Each rule's readings with the ``moved`` sampled rules at their per-axis products, the rest as returned."""
        if not moved and not d.settled:
            return Unsettled(d.unsettled)
        scales, factors = dict(d.scales), dict(d.evaluated_factors)
        for label in moved:
            v = verdicts[label].rule
            rule = _rule(d, v)
            product = Mono.from_dict({axis: rule.get(axis) for axis in d.graph.scaling_axes})
            if v.kind == "alpha":
                factors[v.owner] = product
            else:
                s = scales[v.owner]
                scales[v.owner] = _returned_scales(s, *((product, s.mu) if v.kind == "sigma" else (s.sigma, product)))
        try:      # settled evaluations only: an unsettled one's last iterate is a diagnostic, not a reading
            e = _evaluated(d.graph, scales, d.assumptions, factors) if moved else d
            row_steps = parts.row_block_steps(e, optimizer, slices) if moved and optimizer is not None else steps
            for name, gradient in (row_steps.eps_gradients.items() if moved else ()):     # as `_derive_stepped`'s
                e.params[name].eps_gradient = gradient
            other = None
            if damped:
                try:
                    other = _evaluated(d.graph, e.scales, at_other, e.evaluated_factors, unsettled=True)
                except DerivationError as error:
                    other = error
            peaks = peak_gradients(e, optimizer) if peaked else {}
            read_eps = (eps_readings(e, optimizer, eps_params(e, optimizer), other, at_other.gradient_scale)
                        if damped else None)
            sizes = {} if read_eps is None else read_eps[0]
        except DerivationError as error:
            return error
        # the eps each rule renders there: its size, else (unsized, `size_eps`) the gradient it was at
        return {name: (r.sigma, r.mu, r.grad, peaks.get(name),
                       row_steps.shifts.get(name), sizes.get(name) or r.eps_gradient or r.grad)
                for name, r in e.params.items()}

    points = [frozenset(label for label, on in zip(sampled, corner) if on)
              for corner in itertools.product((False, True), repeat=len(sampled))]
    readings = {moved: read(moved) for moved in points}
    for label in sampled:
        found, failed = [], None
        for moved in points:
            if label in moved:
                continue
            here, there = readings[moved], readings[moved | {label}]
            failed = next((r for r in (here, there) if isinstance(r, DerivationError)), None)
            if failed is not None:
                break
            found += [name for name, values in here.items() if there.get(name) != values]
        verdict = verdicts[label]
        verdicts[label] = (_read_by_every_rule(verdict, f"a point at its sampled or per-axis-product value "
                                                        f"is not evaluated ({failed})") if failed is not None
                           else replace(verdict, owners=tuple(dict.fromkeys(verdict.owners + tuple(found)))))
    return verdicts


def _read_by_every_rule(verdict: Verdict, why: str) -> Verdict:
    """``verdict`` owned by every rule, as which rules read it is not decided (``why``)."""
    return replace(verdict, owners=None, reason=f"{verdict.reason}; every rule reads it: {why}")


def _adopted_bound(d: Derivation) -> dict[str, dict[str, frozenset[Var]]]:
    """``d``'s joint rays' binding records (`Derivation.ray_binding`) on the rules it returns that take their enforced
    solution's value on the ray."""
    adopted: dict[str, dict[str, frozenset[Var]]] = {}
    for label, rates, solution, found in d.ray_binding:
        # both checks: a fallen-back product can meet an enforced value (`_couplings` drops those), a fit can miss a ray
        for family, moved in found.items():
            kept = frozenset(v for v in moved if (rule := _rule(d, v)) is not None
                             and rule.at(rates) == solution[v])
            if kept:
                by_family = adopted.setdefault(label, {})
                by_family[family] = by_family.get(family, frozenset()) | kept
    return adopted


def _check_gradient_free_rays(graph: Graph) -> None:
    """Refuse parameters, frozen or not, with an identically zero gradient (`onset.gradient_free`) where one axis grows
    alone but not on the whole graph: their gradient, and a trainable one's rule, is not one power law (e.g. a
    renormalised route at reference k = 1 whose k grows on other axes only). A check of the graph's ignored-tensor
    structure, not of training: refusing a frozen parameter there is intended."""
    from .onset import gradient_free, loss_ignored        # cycle: onset imports solve
    full, ignored = gradient_free(graph), loss_ignored(graph)
    for axis in sorted(graph.scaling_axes):
        along = along_graph(graph, {axis: Fraction(1)})
        mixed = gradient_free(along) - full
        if mixed:
            newly = loss_ignored(along) - ignored
            ops = sorted({op.output.name for op in along.ops
                          if op.output.name not in newly and any(t.name in newly for t in op.inputs)})
            raise DerivationError(f"parameters {sorted(mixed)} get an identically zero gradient where only {axis} "
                                  f"grows (the loss ignores {sorted(newly)} through {ops} there), but not on the whole "
                                  "graph: no single power law; change the reference sizes (e.g. a route's reference k)")


def _same_scales(a: Derivation, b: Derivation) -> bool:
    return a.factors == b.factors and all((r.sigma, r.mu) == (b.params[k].sigma, b.params[k].mu)
                                          for k, r in a.params.items())


def unstepped_graph(graph: Graph, init: dict | None
                    ) -> tuple[Graph, frozenset[str], dict[str, tuple[Stated, ...]]]:
    """The graph a derivation steps, the parameters no loss reaches (`UNREACHED_PARAMETER`), and the trainable ones
    with an identically zero gradient it does not step (`onset.untrained`), each with why: nothing where the graph's
    structure cuts every path (`onset.gradient_cut`: zero in any arithmetic); the loss's invariance and the
    assumptions it rests on (`LOSS_INVARIANT_PARAMETER`, `onset.invariant_reliance`); else a path through a use or
    tensor the loss is invariant to, every other cut (`GRADIENT_CUT_PARAMETER`, and what that invariance rests on). A
    frozen one zero at init stays zero, so the identity ops adding it (`Rescaling.param_summand`) are dropped; one no
    op's output depends on (`_forward_free`) is kept, frozen at zero. The graph is refreshed at ``init``
    (`_refreshed`), on a copy where it would be ``graph`` itself: a derive leaves its argument as it found it."""
    from .onset import (eps_dominated, gradient_cut, invariances, invariant_reliance, onset, untrained,
                        zero_params)        # cycle: onset imports solve
    given, graph = graph, graph.reaching()
    unreached = frozenset(given.params.keys() - graph.params.keys())
    zero = [name for name, value in (init or {}).items() if value == "zero" and name in graph.params]
    ignored = sorted(untrained(graph, zero))
    if not ignored:
        return _refreshed(copy.deepcopy(graph) if graph is given else graph, init), unreached, {}
    reliance = invariant_reliance(graph, zero=zero)
    zeros = zero_params(graph, zero)
    g = copy.deepcopy(graph)
    by_param = _by_parameter(g)
    dropped = set()
    for name in ignored:
        if name not in zeros or _forward_free(g, by_param[name]):
            g.params[name].trainable = False
            continue
        for op in by_param[name]:
            if len(op.inputs) != 1 or op.inputs[0].dims != op.output.dims \
                    or not primitives.of(op).rescaling(op).param_summand:
                onset(graph, zero)      # an exact degeneracy at init it causes (a zero ranking) is the reason, if any
                raise DerivationError(f"{name}: zero at init with an identically zero gradient, but {op.kind} "
                                      f"{op.output.name!r} is not the identity at a zero parameter")
            dropped.add(op)
        del g.params[name]
    if dropped:
        _bypass(g, dropped)
    cut, through = gradient_cut(graph), invariances(graph, dominated=eps_dominated(graph, zero)).reliance
    return _refreshed(g, init), unreached, {
        name: () if name in cut else (LOSS_INVARIANT_PARAMETER, *reliance[name])
        if name in reliance else (GRADIENT_CUT_PARAMETER, *through.get(name, ())) for name in ignored}


def refreshed(graph: Graph, init: dict | None = None) -> Graph:
    """A copy of ``graph`` holding the op attributes a derive reads (`_refresh`) at ``init``: a derive leaves the
    caller's graph with its build-time ones, so a reader outside a derive reads them here."""
    return _refreshed(copy.deepcopy(graph), init)


def _refreshed(graph: Graph, init: dict | None) -> Graph:
    """``graph`` refreshed (`_refresh`) at ``init``, before any memo of the enclosing scope reads it
    (`provenance.refreshing`)."""
    from .provenance import scoped      # cycle: provenance imports solve
    with scoped(dict(init or {})):
        _refresh(graph)
    return graph


def _by_parameter(graph: Graph) -> dict[str, list[Op]]:
    uses = defaultdict(list)
    for op in graph.ops:
        if op.param is not None:
            uses[op.param.name].append(op)
    return uses


def _forward_free(graph: Graph, uses: list[Op]) -> bool:
    """Every use is flat in the parameter at all inputs."""
    return all(primitives.of(op).flat_at(op, [None] * len(op.inputs), graph)[1] for op in uses)


def _bypass(g: Graph, dropped: set[Op]) -> None:
    """Resolve each identity to its first surviving ancestor in topological order."""
    redirects = {}
    kept = []
    for op in g.ops:
        op.inputs = tuple(redirects.get(t, t) for t in op.inputs)
        if op not in dropped:
            kept.append(op)
            continue
        x, = op.inputs
        y = op.output
        redirects[y] = x
        if y in g.objectives:
            if x in g.objectives:
                raise DerivationError(f"{y.name}: bypassing it makes {x.name} two loss boundaries")
            g.objectives[x] = g.objectives.pop(y)
        del g.tensors[y.name]
        g.base_uses.pop(y.name, None)
    g.ops = kept
    g.loss_inputs = [redirects.get(t, t) for t in g.loss_inputs]
    g.return_inputs = [redirects.get(t, t) for t in g.return_inputs]
    g.unit_tensors = list(dict.fromkeys(redirects.get(t, t) for t in g.unit_tensors))


def _check_frozen(graph: Graph, zero) -> None:
    """A frozen zero-initialised parameter is identically zero (unless pretrained): nothing can be derived for it,
    unless no output depends on it (`_forward_free`)."""
    by_param = _by_parameter(graph)
    dead = sorted(name for name in zero if not graph.params[name].trainable and not graph.params[name].pretrained
                  and not _forward_free(graph, by_param[name]))
    if dead:
        raise DerivationError(f"frozen parameters {dead} are zero-initialised, hence identically zero; "
                              "remove them from the graph (a zero bias) or give them a nonzero init")


def _scales(p: Param, sigma, mu, grown=None) -> ParamScales:
    """A parameter's scales: a trained one grows by its update (by ``grown`` where it takes no step, ``mu`` None: a
    first-step reading's later starter), frozen ones have no update and a grown part only if pretrained."""
    if p.trainable:
        return ParamScales(sigma, mu, grown if mu is None else mu)
    return ParamScales(sigma, None, grown if p.pretrained else None)


def _pretraining(graph: Graph, assumptions: Assumptions, init_independent_of, init,
                 factors: dict[str, Mono] | None = None, updates: dict[str, tuple] | None = None) -> dict[str, tuple]:
    """(sigma, grown) of every pretrained parameter (`Graph.freeze(pretrained=...)`): its init and update scales when
    trained, derived on a copy of the graph in which it is trainable (under the optimizer it was trained with, if one
    is declared), every other parameter as declared. The grown part is one update's scale, as for a trained parameter
    (`ParamScales`): training lasts O(1) steps on the derivation's axes.

    ``factors``: filled with the derived value of every pretrained free multiplier (``Graph.freeze`` of its output
    tensor), from the same derivation as the parameters frozen alongside it. ``updates``: filled with the (matrix-update
    structure, rank cap, transform descriptor) each pretrained parameter was trained under, which is the structure its
    grown part acts with."""
    groups: dict[int, tuple[list[str], list[str]]] = {}
    for name, p in graph.params.items():
        if not p.trainable and p.pretrained:
            groups.setdefault(id(p.pretrained), ([], []))[0].append(name)
    for op in graph.free_scales:
        if op.attrs.get("pretrained"):
            groups.setdefault(id(op.attrs["pretrained"]), ([], []))[1].append(op.output.name)
    result = {}
    for names, multipliers in groups.values():
        pre = copy.deepcopy(graph)
        how = pre.params[names[0]].pretrained if names else next(
            op.attrs["pretrained"] for op in pre.free_scales if op.output.name == multipliers[0])
        for name in names:
            pre.params[name].trainable, pre.params[name].pretrained = True, None
        for op in pre.free_scales:
            if op.output.name in multipliers:
                del op.attrs["pretrained"]
        own = {name: m for name, m in init.items() if name in names}     # the other parameters' inits are not its
        if how is not True:
            _refreshed(pre, own)        # `_for` reads it as trained, before `derive` refreshes it
        d = derive(pre, assumptions if how is True else _for(pre, how, assumptions), init_independent_of, own)
        for name in names:
            if name in d.unstepped:
                why = "; ".join(s.name for s in d.unstepped[name]) or "its gradient is cut by the graph's structure"
                raise DerivationError(f"pretrained {name}: trainable but unstepped ({why}): pretraining never "
                                      "trained it; freeze it without pretrained=")
            r = d.params[name]
            if not is_mono(r.mu) or not (r.sigma is None or is_mono(r.sigma)):
                raise DerivationError(f"pretrained {name}: its trained scales ({r.sigma}, {r.mu}) are not single power "
                                      "laws (coupled axes); not supported")
            result[name] = (r.sigma, r.mu)
            if updates is not None:
                updates[name] = (dict(d.assumptions.structures).get(name, d.assumptions.update_alignment),
                                 dict(d.assumptions.update_ranks).get(name), dict(d.assumptions.transforms).get(name))
        for name in multipliers:
            if not is_mono(d.factors[name]):
                raise DerivationError(f"pretrained multiplier {name}: its derived value {d.factors[name]} is not a "
                                      "single power law (coupled axes); not supported")
            if factors is not None:
                factors[name] = d.factors[name]
    return result


def _check_admitted(graph: Graph, zero: frozenset[str]) -> None:
    """Refuse a stream map not admitted where it sits (`roles.map_refusal`)."""
    from .roles import map_refusal
    for op in graph.ops:
        if why := map_refusal(graph, op, zero):
            raise DerivationError(f"{op.output.name}: {why}")


def _check_broadcast_means(graph: Graph, assumptions: Assumptions) -> None:
    """Reject a supplied mean on a use without copies (the user's graph only: a resolved default, or a ray's carried
    one, `BroadcastMean.carried`, re-enters)."""
    inferred = dict(broadcast_parameter_means(graph))
    supplied = dict(assumptions.broadcast_means or ())
    for op in graph.ops:
        name = op.output.name
        if (name in supplied and name in inferred and not op.has_copies and supplied[name] != inferred[name]
                and not supplied[name].carried):
            raise ValueError(f"broadcast_means at {name}: the use has no broadcast copies, so there is "
                             "no sum for a mean to enter")


def _check_assumed_names(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses assumptions naming an op the graph does not have."""
    unknown = sorted({name for name, _ in assumptions.across_overlaps or ()} - set(score_readers(graph)))
    if unknown:
        raise DerivationError("across_overlaps names no average of this graph reading its score-value covariance "
                              f"(`RuleSet.reads_logits`): {unknown}")
    unknown_means = sorted(dict(assumptions.broadcast_means or ()).keys()
                           - dict(broadcast_parameter_means(graph)).keys())
    if unknown_means:
        raise DerivationError(f"broadcast_means names no broadcast parameter use: {unknown_means}")


def _without_pruned(source: Graph, graph: Graph, assumptions: Assumptions) -> tuple[Assumptions, list[str]]:
    """``assumptions`` as the user's ``source`` graph validates them, less the entries naming what `unstepped_graph`
    dropped (no rule reads them): every name-carrying field (`assumptions.name_fields`); and an issue
    for each entry dropped."""
    _check_assumed_names(source, assumptions)
    _check_coherent_tensors(source, assumptions)
    gone_of = {"tensor": source.tensors.keys() - graph.tensors.keys(),
               "param": source.params.keys() - graph.params.keys()}
    kept = {t.source for t in graph.tensors.values()}
    reached = source.reaching()
    issues = []
    for named in name_fields():
        value = held(assumptions, named.path)
        if value is None:
            continue
        dropped = [named.kind == "random" and e[0].source not in kept or entry_name(e) in gone_of.get(named.kind, ())
                   for e in value]
        if not any(dropped):
            continue
        assumptions = with_held(assumptions, named.path, tuple(e for e, gone in zip(value, dropped) if not gone))
        gone = [e for e, gone in zip(value, dropped) if gone]
        for entry in gone:
            name = entry_name(entry)
            why = ("no loss reaches" if name not in reached.tensors.keys() | reached.params.keys() else
                   "is unstepped" if name in source.params else "only an unstepped parameter's dropped op outputs")
            issues.append(f"assumption {'.'.join(named.path)} names {name}, which {why}; dropped")
    return assumptions, issues


def resolve_assumptions(graph: Graph, assumptions: Assumptions) -> Assumptions:
    """`_fill_derived` in one provenance scope (outside a derive: the graph's declared zero set), so its reads share one
    `init_provenance` per graph."""
    with _scoped({}):
        return _fill_derived(graph, assumptions)


def _fill_derived(graph: Graph, assumptions: Assumptions) -> Assumptions:
    """Fill in the assumptions derived from the graph's structure (used by `derive` and `evaluate` alike):
    ``init_coherent`` None -> the sums coherent at init and the dims they are coherent along, and the averaged counts
    of the averages over a growing count whose operands meet (`provenance.coherent_reads`; `_check_averages` refuses
    a given tuple leaving one of those out);
    ``depth_tied`` None -> the stream updates whose L writes are the same vector (`roles.depth_tied_residuals`);
    ``copy_common`` None -> the sums over copies whose gradients have a common part
    (`provenance.copy_common`)."""

    from . import roles
    decay = assumptions.sinkhorn_defect_decay
    if decay.powers:
        if decay.axes - graph.scaling_axes:
            raise DerivationError(f"sinkhorn_defect_decay {decay} names {sorted(decay.axes - graph.scaling_axes)}, "
                                  f"not a scaling axis of the graph ({sorted(graph.scaling_axes)})")
        from .defn import alternating
        if not any((projection := alternating.read(primitives.of(op), op)) and not projection.fixed
                   for op in graph.ops):
            raise DerivationError(f"sinkhorn_defect_decay {decay} is declared but the graph has no Sinkhorn with eps > 0")
    if assumptions.depth_tied is None:
        assumptions = replace(assumptions, depth_tied=tuple(roles.depth_tied_residuals(graph)))
    if assumptions.copy_common is None:
        assumptions = replace(assumptions, copy_common=tuple(copy_common(graph)))
    if assumptions.init_coherent is None:
        assumptions = replace(assumptions, init_coherent=coherent_reads(graph))
    else:
        _check_coherent_tensors(graph, assumptions)
    # canonical once here, so rules read the entries without the layout their aliases are found from
    assumptions = replace(assumptions, init_coherent=tuple(
        (output, rules.canonical_coherence_dims(output.producer, dims)) for output, dims in assumptions.init_coherent))
    _check_assumed_names(graph, assumptions)
    _check_sign_positions(graph, assumptions)
    coherent = set(rules.coherent_average_names(assumptions))
    decided = core_overlaps(graph) if None in (assumptions.mean_collisions, assumptions.hidden_diagonals) else {}
    if not core_available() and (readers := score_readers(graph)) and None in (
            assumptions.mean_collisions, assumptions.across_overlaps):
        raise DerivationError(f"{UNAVAILABLE.name}: the score-value overlap of {list(readers)} and its lookup's "
                              "collision floor are decided in the core; supply across_overlaps and mean_collisions")
    if assumptions.mean_collisions is None:
        assumptions = replace(assumptions, mean_collisions=tuple(
            sorted((name, floor) for name, (_, floor) in decided.items() if floor is not None)))
    if assumptions.hidden_diagonals is None:
        from .primitives.keymask import derived_diagonals
        assumptions = replace(assumptions, hidden_diagonals=derived_diagonals(graph, decided))
    if assumptions.across_overlaps is None:
        derived = tuple(entry for entry in across_overlaps(graph) if entry[0] in coherent)
        assumptions = replace(assumptions, across_overlaps=derived)
    elif ignored := sorted({name for name, _ in assumptions.across_overlaps} - coherent):
        raise DerivationError("across_overlaps names averages not read coherent along their averaged count "
                              f"(`init_coherent`): {ignored}")
    else:
        for name, _ in assumptions.across_overlaps:
            rules.require_logits(graph.tensors[name].producer)
    inferred_means = dict(broadcast_parameter_means(graph))
    supplied_means = dict(assumptions.broadcast_means or ())
    for name, mean in supplied_means.items():
        inferred = inferred_means[name]
        if mean != inferred and not mean.carried:          # (a resolved default, or a ray's carried one, re-enters)
            if mean.statistic is None:
                default = f"user-supplied broadcast mean at {name}"
                mean = replace(mean, statistic=default if mean.exponent is None else inferred.statistic or default)
            mean = replace(mean, training_only=False, bound=False)
        inferred_means[name] = mean
    means = tuple(sorted(inferred_means.items()))     # as `Assumptions` keeps them
    if means != assumptions.broadcast_means:          # resolved assumptions come back as the same object (`rule_memo`)
        assumptions = replace(assumptions, broadcast_means=means)
    return assumptions


def _check_coherent_tensors(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses a supplied ``init_coherent`` naming a tensor the graph does not have, dims its producer neither sums nor
    averages over (`rules.coherence_dims`, or its sum over copies, `provenance.CopySum.over`; `rules.coherent_size`
    trusts the names) or more often than it does, or only part of the dims of a sum over copies."""
    outputs = {tensor.source for tensor in graph.tensors.values()}
    copies = {c.site: Counter(d.name for d in c.over) for c in copy_sums(graph)
              if sum_kind(graph, c) == "expand"}      # a parameter use's: its broadcast mean
    for output, dims in assumptions.init_coherent or ():
        if not isinstance(output, Tensor) or output.source not in outputs:
            name = getattr(output, "name", repr(output))
            raise DerivationError(f"init_coherent {name!r}: tensor does not belong to this graph")
        if output.producer is None:
            raise DerivationError(f"init_coherent {output.name!r}: a graph input, no sum")
        op = output.producer
        allowed = rules.coherence_dims(op)
        own = copies.get(output.name, Counter())
        aliases = rules.coherence_aliases(op)
        named = Counter(d.name for d in allowed if d.name not in aliases) + own
        canonical = tuple(aliases.get(name, name) for name in dims)
        if Counter(canonical) - named:
            raise DerivationError(f"init_coherent {output.name!r}: {sorted(dims)} name dims it does not sum or "
                                  f"average over, or more often than it does ({sorted(named.elements())})")
        if own & Counter(dims) and own - Counter(dims):
            raise DerivationError(f"init_coherent {output.name!r}: its sum over copies is read coherent as one, along "
                                  f"every dim it sums over ({sorted(own.elements())}), not along {list(dims)} alone")


def along_graph(graph: Graph, rates: dict[str, Fraction]) -> Graph:
    """`Graph.along`, one copy per graph and rates within a `rule_memo` scope (the memo keys on the copy's ops)."""
    return rule_memo.once(("along", graph, tuple(sorted(rates.items()))), graph, lambda: graph.along(rates))


def _sum_ray_limits(x: Tensor, length: Mono, out: str, what: str, kind: str, *,
                    builder: bool = False) -> Iterator[tuple[RayLimit, Op, ForwardSum | StreamHorizon | None]]:
    """The limit for each upstream sum; construction also checks along shrinking count axes."""
    if length.le(ONE):
        return
    if builder:
        length = Mono(tuple((axis, abs(rate)) for axis, rate in length.powers))
    for op, source, growth in sum_growth_limits(x, length):
        if growth.le(ONE):
            continue
        why = (f"{op.kind} {op.output.name} computes {x.name} without declared forward sums" if source is None
               else f"so does a sum computing {x.name} ({op.kind} {op.output.name}'s {source.what})")
        yield RayLimit(out, growth, f"{kind} {out}: its {what} count grows and {why}"), op, source


def _growth_limits(graph: Graph) -> tuple[RayLimit, ...]:
    """Graph-wide ray restrictions from the primitives that require fixed upstream sums."""
    def limits() -> tuple[RayLimit, ...]:
        found = []
        for op in graph.ops:
            try:
                sums = primitives.of(op).forward_sums(op)
            except UndeclaredSums:
                continue
            unknown = ()
            if not core_available():
                from .defn import contractions, term
                defn = term_for(primitives.of(op), op)
                # No normaliser proof: an exponential may require fixed sums on any of its inputs.
                if defn is not None and contractions.has_exponential(term.walk(defn.out)):
                    unknown = op.inputs
            for count in sums:
                logits = unknown if count.axes else ()
                if count.fixed_sums_of is not None:
                    logits = (count.fixed_sums_of,)
                for x in logits:
                    found.extend(limit for limit, _, _ in _sum_ray_limits(
                        x, count.length, op.output.name, count.what, op.kind))
        unique = {(limit.output, limit.growth): limit for limit in reversed(found)}
        return tuple(reversed(unique.values()))
    return rule_memo.once(("growth limits", graph), graph, limits)


def _monomial_groups(scale: Scale) -> tuple[tuple[Mono, ...], ...]:
    return scale.groups if is_envelope(scale) else ((scale,),)


def check_ray_domain(limits: tuple[RayLimit, ...], rates: Mapping[str, Fraction], *,
                     build: bool = False) -> tuple[RayLimit, ...]:
    """The restrictions violated along a direction; for a build, rates are ratios read in log coordinates."""
    if not build:
        return tuple(limit for limit in limits if limit.growth.at(rates) > 0)

    def grows(m: Mono) -> bool:
        terms = [(Fraction(rates[a]), power) for a, power in m.powers if a in rates and rates[a] != 1]
        return bool(terms) and sign_of_product(terms) > 0

    return tuple(limit for limit in limits if any(all(grows(m) for m in g) for g in _monomial_groups(limit.growth)))


def require_ray_domain(limits: tuple[RayLimit, ...], ratios: Mapping[str, float],
                       refused: Undetermined | None = None) -> None:
    """Refuse applying the engine's rules at a build outside their joint-ray domain."""
    if refused is not None:
        raise DerivationError(str(refused))
    if outside := check_ray_domain(limits, ratios, build=True):
        raise DerivationError(f"outside the rule domain at ratios {dict(ratios)}: "
                              + "; ".join(limit.reason for limit in outside))


EXCLUDED_RULE_DIRECTIONS = "excluded rule directions"


def _domain_refusal(limits, rates) -> Undetermined | None:
    from .sde import Undetermined
    if found := check_ray_domain(limits, rates):
        return Undetermined(f"outside the rule domain along {ray_label(rates)}: "
                            + "; ".join(limit.reason for limit in found))
    return None


def excluded_axis(graph: Graph, limits: tuple[RayLimit, ...] | None = None) -> Undetermined | None:
    """A graph with an excluded individual axis (possibly after projection) has no derived rules."""
    limits = _growth_limits(graph) if limits is None else limits
    if limits:
        for axis in sorted(graph.scaling_axes):
            if refusal := _domain_refusal(limits, {axis: Fraction(1)}):
                return refusal
    return None


def _excluded_derivation(graph, assumptions, limits=None) -> Derivation | None:
    if "" in graph.scaling_axes:
        raise DerivationError("scaling axis names must be nonempty for verified comparisons")
    limits = _growth_limits(graph) if limits is None else limits
    if refusal := excluded_axis(graph, limits):
        d = Derivation(graph, assumptions, {}, {}, {}, {}, {}, ray_limits=limits, outside_domain=refusal,
                       source=graph, issues=[refusal.reason],
                       factors={op.output.name: refusal for op in graph.free_scales})
        _state_ray_limits(d)
        return _disclosed(d)
    return None


def _state_ray_limits(d: Derivation) -> None:
    if d.ray_limits:
        stated = tuple(Stated(EXCLUDED_RULE_DIRECTIONS, f"undetermined wherever {limit.growth} grows: {limit.reason}")
                       for limit in d.ray_limits)
        d.stated = _union(d.stated, stated)
        for name in (*d.source.params, *d.factors):
            d.param_stated[name] = _union(d.param_stated.get(name, ()), stated)


def _along_assumptions(assumptions: Assumptions, rates: dict[str, Fraction],
                       graph: Graph, projected: Graph) -> Assumptions:
    """The derivation's resolved assumptions along a sampled direction, so the ray re-runs the derivation (`_reach`):
    exponents mapped as `Graph.along` maps the graph's scales; each broadcast mean carried (`BroadcastMean.carried`:
    the derivation's rule reads it, `rulelang.broadcast_pick`); the entries naming a sum over copies the projection no
    longer forms mapped onto it (`_along_coherent`)."""
    prop = assumptions.propagation
    if prop is not None:
        def along(m):
            return None if m is None else along_scale(m, rates)
        prop = Propagation(tuple((use, along(m)) for use, m in prop.shares), along(prop.default))
    coherent = assumptions.init_coherent
    if coherent is not None:
        outputs = {t.source: projected.tensors[name] for name, t in graph.tensors.items()}
        missing = [getattr(t, "name", repr(t)) for t, _ in coherent
                   if not isinstance(t, Tensor) or t.source not in outputs]
        if missing:
            raise DerivationError(f"init_coherent {missing[0]!r}: tensor does not belong to the projected graph")
        copies = [{c.site: tuple(d.name for d in c.over) for c in copy_sums(g)} for g in (graph, projected)]
        coherent = tuple((outputs[t.source], kept) for t, dims in coherent
                         if (kept := _along_coherent(t.name, dims, *copies)))
    means = assumptions.broadcast_means
    if means is not None:
        means = tuple((name, replace(m, carried=True, exponent=None if m.exponent is None else along_scale(
            m.exponent, rates))) for name, m in means)
    return replace(assumptions, propagation=prop, init_coherent=coherent,
                   update_ranks=tuple((name, ExactRank(along_scale(m.r, rates)) if isinstance(m, ExactRank)
                                      else along_scale(m, rates)) for name, m in assumptions.update_ranks),
                   sinkhorn_defect_decay=along_scale(assumptions.sinkhorn_defect_decay, rates),
                   across_overlaps=None if assumptions.across_overlaps is None else tuple(
                       (name, along_scale(m, rates)) for name, m in assumptions.across_overlaps),
                   mean_collisions=None if assumptions.mean_collisions is None else tuple(
                       (name, along_scale(m, rates)) for name, m in assumptions.mean_collisions),
                   hidden_diagonals=None if assumptions.hidden_diagonals is None else tuple(
                       (name, along_scale(m, rates)) for name, m in assumptions.hidden_diagonals),
                   broadcast_means=means)


def _along_coherent(name: str, dims: tuple[str, ...], source: dict, copies: dict) -> tuple[str, ...]:
    """An ``init_coherent`` entry of tensor ``name`` on the projection: its dims, its sum over copies
    (``source``: their dims by site) where it names all of it replaced by that sum as the projection forms it
    (``copies``; none where `provenance.copy_sums` has none there; one named in part is kept, and refused there where
    the projection forms no such sum). Its summed dims are structural: the same there."""
    named, own = Counter(dims), Counter(source.get(name, ()))
    summed = own if own and not own - named else Counter()
    return tuple((named - summed).elements()) + (copies.get(name, ()) if summed else ())


def _solve(graph: Graph, assumptions: Assumptions, init_independent_of, known, zero, fixed, grown, streams,
           couplings: bool = False, pinned_factors: dict[str, Mono] | None = None, hold_inits: bool = False,
           every_level: bool = True, unproved: str = "", builds: list | None = None, *, limits=()) -> Derivation:
    """`_solve_rows`; where a `solve_log` is live and it looks for couplings, logged with the axis solves it makes."""
    log = _logged_solve()
    if log is None:
        return _solve_rows(graph, assumptions, init_independent_of, known, zero, fixed, grown, streams, couplings,
                           pinned_factors, hold_inits, every_level, unproved, builds, limits=limits)
    outer, log.running = log.running, LoggedSolve() if couplings else None
    try:
        derivation = _solve_rows(graph, assumptions, init_independent_of, known, zero, fixed, grown, streams, couplings,
                                 pinned_factors, hold_inits, every_level, unproved, builds, limits=limits)
    finally:
        made, log.running = log.running, outer
    if made is not None:
        made.derivation = derivation
        log.solves.append(made)
    return derivation


def _given_pins(graph: Graph, axis: str, variables, independent, initial) -> dict[Var, Fraction]:
    """Single-axis inputs only. A parameter acting as a multiplier stays free under init independence."""
    steps = {op.param.name for op in graph.ops
             if op.param is not None and primitives.of(op).param_is_multiplier(op)}
    pinned = {v: Fraction(0) for v in variables if v.kind == "sigma" and axis in independent
              and v.owner not in steps and not graph.params[v.owner].pretrained}
    pinned.update({Var("sigma", n): m.get(axis) for n, m in initial.items()
                   if is_mono(m) and not graph.params[n].pretrained})
    pinned.update({Var("sigma", n): Fraction(0) for n in graph.fixed_inits if not graph.params[n].pretrained})
    for op in graph.free_scales:
        if op.free_axes is not None and axis not in op.free_axes and not op.attrs.get("pretrained"):
            pinned[Var("alpha", op.output.name)] = Fraction(0)
    return pinned


def _ray_evaluator(d, weights):
    """Project the graph, assumptions and member structure together, then replay a rule solution.
    Shared by joint member readings and the uniqueness audit."""
    graph = d.graph.along(weights)
    d._structure()
    reads = _project_reads(d.reads, weights)
    assumptions = _along_assumptions(d.assumptions, weights, d.graph, graph)

    def evaluate(solution: dict[Var, Fraction]):
        return _replay_rules(d, graph, assumptions, reads, lambda v: Mono.from_dict({"t": solution[v]}),
                             lambda value: along_scale(value, weights))

    return graph, assumptions, evaluate


def _replay_rules(d, graph, assumptions, reads, rule, project):
    """Replay either a projected point or the envelope vector proposing its directions."""
    solved = {}
    for name, p in graph.params.items():
        sigma = None if d.params[name].sigma is None else rule(Var("sigma", name))
        grown = d.scales[name].grown if p.pretrained else None
        solved[name] = _scales(p, sigma, rule(Var("mu", name)) if p.trainable else None,
                               None if grown is None else project(grown))
    factors = {op.output.name: rule(Var("alpha", op.output.name)) for op in graph.free_scales}
    with provenance.scoped(provenance.zero_set(d)):
        point = _evaluated(graph, solved, assumptions, factors)
    point.reads, point.exempt, point.attained_compared = reads, d.exempt, d.attained_compared
    return point, solved, factors


def _project_reads(reads, rates):
    """The graph and scales live on t. A gain in the original coordinates would disappear there."""
    return tuple(replace(r, gain=along_scale(r.gain, rates)) if r.gain.axes else r for r in reads)


def _solve_rows(graph: Graph, assumptions: Assumptions, init_independent_of, known, zero, fixed, grown, streams,
                couplings: bool = False, pinned_factors: dict[str, Mono] | None = None, hold_inits: bool = False,
                every_level: bool = True, unproved: str = "", builds: list | None = None, *, limits=()) -> Derivation:
    """``every_level`` False: `_order_choices` checks only the depths it fixed an exchange at earlier in this `derive`
    call (`_exchanged_levels`); `_derive_with`'s final coupled solves check every one (an exact exchange moves no
    stream, so the propagation steps before them need not). ``unproved``: why the held inits floated would prove
    nothing (`HeldCheck.unchecked`). ``builds`` gets the build solved."""
    structure = _init_structure(graph, zero, assumptions)
    built = _built(graph, assumptions, known, zero, grown, structure=structure)
    if builds is not None:
        builds.append(built)
    rows, stability = built.rows, built.stability
    reads, divided, imposed = built.reads, built.divided, built.imposed
    forward_attainment = built.forward_attainment
    variables = sorted({v for expr in [*(e for e, _ in rows), *(a for d in stability for a in d.alternatives)]
                        for v, _ in expr.coeffs}, key=lambda v: (v.kind, v.owner))
    segments = _objective_segments(graph, zero, streams)
    order = [v for _, segment in segments for v in segment]
    ordered = list(order)
    axes = sorted({ax for expr, _ in rows for ax in expr.const.axes})

    values: dict[Var, dict[str, Fraction]] = {v: {} for v in order}
    alpha_axes = {Var("alpha", op.output.name): op.free_axes for op in graph.free_scales}
    attained: dict[Var, dict[str, Fraction]] = {}     # stream changes lowered to what the stream's updates attain

    crossed = _crossed_fans(graph)
    sizes = [dim.size for dim in graph.dims.values()]

    def floating(axis: dict[str, Fraction]) -> set[str]:
        """The inits solved, not held at their per-axis products, on rays along ``axis`` (none given or
        init-independent): crossed fans', and every one where a dim grows along one axis and shrinks along another
        (head_dim = width / heads): its reads switch pieces between the axes, so no rule is a per-axis product."""
        if set(axis) & set(init_independent_of):
            return set()
        return {name for name in graph.params if name not in fixed
                and (_crosses(sizes, axis) or name in crossed and _crosses(crossed[name], axis))}

    def pins(axis: str | dict[str, Fraction], hold: bool = False) -> dict[Var, Fraction]:
        if not isinstance(axis, str):
            # several axes together: stream changes, inits and multipliers restricted to some of the axes keep their
            # per-axis solutions, but for the floated inits (read over every axis named, so a component's rays share
            # one support)
            free = set() if hold else floating(axis)
            pinned = {v: sum(w * values[v].get(a, Fraction(0)) for a, w in axis.items()) for v in order
                      if v.kind in ("S", "Sprop") or (v.kind == "sigma" and v.owner not in free)
                      or (v.kind == "alpha" and alpha_axes[v] is not None and not set(axis) <= set(alpha_axes[v]))}
            pinned.update({Var("alpha", name): m.at(axis)
                           for name, m in (pinned_factors or {}).items()})
            return pinned
        pinned = {Var("sigma", n): m.get(axis) for n, m in fixed.items() if graph.params[n].pretrained}
        pinned.update(_given_pins(graph, axis, order, init_independent_of, fixed))
        pinned.update({Var("alpha", name): m.get(axis) for name, m in (pinned_factors or {}).items()})   # pretrained
        pinned.update({v: x[axis] for v, x in attained.items() if axis in x})
        return pinned

    def evaluate_at(solution: dict[Var, dict[str, Fraction]], rates: dict[str, Fraction] | None = None,
                    unsettled: bool = False) -> Derivation:
        """Evaluate a solution (refused unsettled unless ``unsettled``, `_settled`); along a sampled direction
        (``rates``) the graph and the exponent-valued assumptions are both mapped to its single axis."""
        g = graph if rates is None else along_graph(graph, rates)
        a = assumptions if rates is None else _along_assumptions(assumptions, rates, graph, g)
        solved = {}
        for name, p in g.params.items():
            mu = Mono.from_dict(solution[Var("mu", name)]) if p.trainable else None
            part = grown.get(name) if rates is None or name not in grown else along_scale(grown[name], rates)
            solved[name] = _scales(p, None if name in zero else Mono.from_dict(solution[Var("sigma", name)]), mu, part)
        factors = {op.output.name: Mono.from_dict(solution[Var("alpha", op.output.name)]) for op in g.free_scales}
        point = _evaluated(g, solved, a, factors, unsettled)
        if rates is not None:
            point.reads = _project_reads(reads, rates)
        return point

    def structured(d: Derivation) -> Derivation:
        """``d`` with the reads and the non-lazy rows' structure (the desiderata build's) its checks read."""
        if d.reads is None:
            d.reads = reads
        d.exempt, d.attained_compared = desiderata_build().exempt, desiderata_build().attained_compared
        return d

    def violated(d: Derivation, weights: dict[str, Fraction]) -> tuple[str, ...]:
        return _violates(structured(d), assumptions, weights, True)

    # The order maximum already maximizes every relaxation containing it. A shortage of
    # witnesses there does not authorize an enforcement solve, even if it would succeed.
    mode = {axis: "order" for axis in axes}      # "order" -> "enforced" -> "rejected"
    final: list[Build] = []      # the desiderata build: made by the first desiderata solve, else for the report

    def mandatory(axis) -> tuple[Desideratum, ...]:
        along = {axis} if isinstance(axis, str) else set(axis)
        return tuple(item for item_axes, item in imposed if along & set(item_axes))

    def desiderata_build() -> Build:
        if not final:
            final.append(_built(graph, assumptions, known, zero, grown, True, structure))
        return final[0]

    def enforced() -> tuple[Desideratum, ...]:
        """The desiderata with the case splits that make them exact (`_term_splits`; those the build holds are in its
        rows and stability): what a desiderata solve asks."""
        return desiderata_build().desiderata + desiderata_build().splits

    def needs_enforcement(point, weights):
        return bool(_violates(point, assumptions, weights))

    def necessary_maximum(axis, pinned, candidate):
        """A witness-restricted point may replace an upper failure only if its objectives
        also maximize the necessary system. Never use that system to select the point."""
        build = desiderata_build()
        if not any(item.possible for item in build.pruning.before):
            return True
        outer = stability + mandatory(axis) + build.necessary
        try:
            # Verify the auxiliary maximum separately. It is not a returned solve or a
            # certificate that its upper-only alternatives attain anything.
            with _certifying():
                best = _solve_axis_unlogged(rows, variables, order, axis, pinned, outer)
                with _certified_searches(_branch_requests.get()):
                    return all(candidate[v] == best[v] for v in order)
        except (Infeasible, CaseSplitLimitError, Unbounded):
            return False

    def failure(error: Infeasible | tuple, axis, pinned, point, candidate=None,
                repinned=False) -> DesiderataConflict | str | None:
        """Failure of the witness search (infeasible or failed exact check). Only the necessary system can refute."""
        weights = {axis if isinstance(axis, str) else "t": Fraction(1)}
        if not _violates(point, assumptions, weights):
            return None     # the order point itself meets every upper bound; state its open members
        if not isinstance(error, Infeasible):
            if missed := _violates(candidate, assumptions, weights):
                return _still_violates(missed)
            return f"order solution kept: no witness for {', '.join(error)} at the enforced point{NOT_SHOWN}"
        requested = stability + mandatory(axis) + enforced()
        core = error.conflict
        if repinned or any(d.possible for d in (requested if core is None else core.desiderata)):
            requested = stability + mandatory(axis) + desiderata_build().necessary
            since_check = _Since()
            try:
                _solve_axis_unlogged(rows, variables, [], axis, pinned, requested)
            except Infeasible as refuted:
                error = refuted
            except CaseSplitLimitError as limit:
                return f"order solution kept: {limit}{NOT_SHOWN}"
            else:
                since_check.keep((lambda c: False, lambda r: False))
                return f"order solution kept: witness search failed but the necessary system is feasible{NOT_SHOWN}"
        result = _conflict(error, _frozen_note(error, requested, tuple(item for item in requested if item.frozen)))
        used = requested if result.conflict is None else result.conflict.desiderata
        return replace(result, conditional=any(item.family == "necessary" for item in used))

    opened: set[str] = set()
    abandoned: dict[str, str] = {}
    conflicts: dict[str, DesiderataConflict] = {}
    # A stream's pins can change between the order point, the trial, and the final order point.
    # Classify failed trials only against the last one and its actual pins.
    failures: dict[str, tuple[dict, Infeasible | tuple, Derivation | None]] = {}
    order_points: dict[str, tuple[dict, tuple, dict]] = {}
    # axis -> by desideratum, the rule variables an order-choice probe on it moved by meeting it (`probe`)
    probe_bound: dict[str, dict[str, set[Var]]] = {}

    def requested(axis) -> tuple[Desideratum, ...]:
        return stability + mandatory(axis) + (enforced() if mode[axis] == "enforced" else ())

    def attempt(axis) -> dict[Var, Fraction]:
        try:
            return _solve_axis(rows, variables, order, axis, pins(axis), requested(axis))
        except CertificateValidationError:
            raise
        except (CaseSplitLimitError, Infeasible, Unbounded) as error:
            if mode[axis] != "enforced":
                required = mandatory(axis)
                if required:
                    why = next(item.why for item in required)
                    raise DerivationError(f"{why}: imposed scale cannot be honoured ({_reason(error)})") from error
                raise
            mode[axis] = "rejected"
            if isinstance(error, (CaseSplitLimitError, Unbounded)):
                abandoned[axis] = f"order solution kept: {error}{NOT_SHOWN}"
            else:
                failures[axis] = (pins(axis), error, None)
            return _solve_axis(rows, variables, order, axis, pins(axis), stability + mandatory(axis))

    # a stream's maximised change (`_objective_order`) is an upper bound its own update terms need not attain (e.g.
    # nothing in its blocks is trained): lower it to the attained change, or stop maximising it if it has none
    def settle() -> Derivation:
        for _ in range(MAX_FIXED_POINT_ITERATIONS):
            derivation = solved()
            if derivation is not None:
                return derivation
        state = {str(v): dict(values[v]) for v in order if v.kind == "S"}
        raise DerivationError(f"stream changes did not settle at their attained values; last state: {state}")

    def solved() -> Derivation | None:
        """One round: each axis solved and the derivation evaluated; None if a desideratum or stream change moved."""
        for axis in axes:
            for v, x in attempt(axis).items():
                values[v][axis] = x
        derivation = evaluate_at(values, unsettled=True)
        if not derivation.settled:      # returned with `unsettled`; no desideratum or stream pin is read off it
            return derivation
        lowered = False
        for axis in axes:
            if mode[axis] == "rejected":
                continue
            weights = {axis: Fraction(1)}
            label = ray_label(weights)
            opened.discard(label)
            failing = violated(derivation, weights)
            if mode[axis] == "order" and failing and not needs_enforcement(derivation, weights):
                opened.add(label)
                continue
            if failing:
                if mode[axis] == "enforced":
                    failures[axis] = (pins(axis), failing, derivation)
                else:           # the order's point, which the desiderata's bind is read against (`bound_on`)
                    order_points[axis] = (pins(axis), tuple(order),
                                          {v: values[v][axis] for v in order if v.kind in RULE_KINDS})
                mode[axis] = "enforced" if mode[axis] == "order" else "rejected"
                lowered = True
            elif mode[axis] == "enforced" and not necessary_maximum(
                    axis, pins(axis), {v: values[v][axis] for v in order}):
                mode[axis] = "rejected"
                abandoned[axis] = _UNCHECKED_MAXIMUM
                lowered = True
        for v in [v for v in order if v.kind in ("S", "Sprop")]:
            channel = Channel.PROP if v.kind == "Sprop" else Channel.PROP_GROWN
            change = derivation.streams.get(v.owner, {}).get(channel)
            if change is None:
                order.remove(v)
                lowered = True
                continue
            for axis in axes:
                if change.get(axis) < values[v][axis]:
                    attained.setdefault(v, {})[axis] = change.get(axis)
                    lowered = True
        return None if lowered else derivation

    def probe(objectives: list[Var], axis: str, held: dict[Var, Fraction], kept: bool = True) -> dict[Var, Fraction]:
        """With ``kept``, over the points meeting the desiderata as well (an order they exclude decides nothing). The
        solution meets them exactly, but their LP relaxation can be infeasible at the held values (a frozen read): then
        over the solution's own constraints, which can only report more choices, never miss one. A search out of
        budget or an unbounded maximum concludes nothing (`OrderUnchecked`). On an axis the final solve leaves at the
        order's point, the rules a kept probe puts elsewhere than the probe without each desideratum (`_bound_by`)
        are where it binds the order's choices (``probe_bound``)."""
        pinned = {**pins(axis), **held}
        objectives = [v for v in objectives if v not in pinned]
        if not objectives:
            return pinned
        with _probing():
            try:
                if (kept and core_available() and mode[axis] != "rejected" and ray_label({axis: Fraction(1)}) not in opened
                        and enforced()):
                    try:
                        point = _solve_axis(rows, variables, objectives, axis, pinned, requested(axis) + enforced())
                    except Infeasible:
                        pass
                    else:
                        if mode[axis] == "order" and _moved_rules(point, free := _probe(
                                rows, variables, objectives, axis, pinned, requested(axis))):
                            found = _bound_by(point, enforced(), lambda kept: free if not kept else _probe(
                                rows, variables, objectives, axis, pinned, requested(axis) + kept))
                            for family, moved in found.items():
                                probe_bound.setdefault(axis, {}).setdefault(family, set()).update(moved)
                        return point
                return _solve_axis(rows, variables, objectives, axis, pinned, requested(axis))
            except (CaseSplitLimitError, Unbounded) as error:
                raise OrderUnchecked(f"a probe on {axis}: {_reason(error)}") from error

    since = _Since()
    derivation = settle()
    levels = None if every_level else {key: set(groups) for key, groups in _exchanged_levels().items()}
    held = set(fixed) | set(zero)

    def bound_on(axis) -> dict[str, frozenset[Var]]:
        """`_bound_by` on an axis the desiderata were enforced on: against the order's point while its pins hold."""
        def without(kept):
            if not kept and order_points[axis][:2] == (pins(axis), tuple(order)):
                return order_points[axis][2]
            return _probe(rows, variables, order, axis, pins(axis), stability + mandatory(axis) + kept)
        return _bound_by({v: values[v][axis] for v in order if v.kind in RULE_KINDS}, enforced(), without)

    def respects(names: dict[str, str]) -> bool:
        return _respects(names, assumptions, {"init": fixed, "zero": dict.fromkeys(zero, True), "grown": grown,
                                              "factors": pinned_factors or {}})
    choices = _order_choices(graph, segments, order, axes, values, probe, respects, levels)

    def resolved(extra: list, what: str) -> Derivation:
        """Solved again with ``extra`` rows: the solves before are superseded."""
        nonlocal rows, values
        since.keep((lambda c: False, lambda r: False))
        extended = [*rows, *extra]
        if (log := _row_log.get()) is not None:
            log.extended(extended, rows)
        rows = extended
        order[:] = ordered
        values = {v: {} for v in order}
        attained.clear()
        mode.update(dict.fromkeys(axes, "order"))
        abandoned.clear()
        opened.clear()
        conflicts.clear()
        failures.clear()
        order_points.clear()
        probe_bound.clear()
        try:
            return settle()
        except (Infeasible, Unbounded) as error:
            raise DerivationError(f"{what} leaves no solution: {_reason(error)}") from error

    diagonal = dict.fromkeys(axes, Fraction(1))
    on_rays = set() if hold_inits or check_ray_domain(limits, diagonal) else floating(diagonal)
    if joint := sorted({v.owner for v in choices.moved} & on_rays):
        # the midpoint is a mean of per-axis exponents: an init solved on joint rays, and the lr sized at it, has none
        raise DerivationError(
            f"joint-ray midpoint not derived: {', '.join(joint)} trade exactly and are taken at the mean of their "
            f"per-axis rules, but along ({', '.join(axes)}) a size grows on one axis and shrinks on another, where "
            "their inits are no per-axis products; trace along axes whose sizes all grow")
    if choices.exchanges:
        before = {v: dict(values[v]) for v in order}
        derivation = resolved(choices.exchanges, f"fixing the exchanges at their midpoint ({choices.moved})")
        if not _is_exchange(graph, {v: values[v] for v in before}, before):
            # the midpoint is the mean of orders' maxima that `_order_choices` showed to be exact exchanges
            raise EngineBug(f"the exchanges' midpoint {choices.moved} is no exact rescaling of the order's point")
        moved = {v.owner: Mono.from_dict({axis: m.get(axis) - before[v][axis] for axis in axes})
                 for v, m in choices.moved.items()}
        if rescalings(graph).moves_stream(moved):
            # unreachable: a stream's block parameters have absolute targets, so two orders' maxima differ by no stream
            # factor; the stream order and grown starts were decided at the order's point
            raise EngineBug(f"the exchanges' midpoint {choices.moved} rescales a residual stream")
    if choices.symmetric and choices.exchanges:     # the groups' ranges over the orders, at the exchanges' point
        fresh = _order_choices(graph, segments, order, axes, values, probe, respects, levels)
        choices.symmetric, choices.symmetric_groups = fresh.symmetric, fresh.symmetric_groups
    if choices.symmetric:
        groups = "; ".join(", ".join(sorted(names)) for names, _ in choices.symmetric_groups)
        derivation = resolved(choices.symmetric, f"the symmetric point of {groups}")
        for names, spread in choices.symmetric_groups:
            given = []
            for name in sorted(names):
                scales = [f"{kind} {Mono.from_dict(values[v])} (over the orders {spread[v][0]} to {spread[v][1]})"
                          for kind, v in (("init", Var("sigma", name)), ("update", Var("mu", name))) if v in spread]
                given.append(f"{name}: {', '.join(scales)}")
            choices.state(Stated(SYMMETRIC_POINT, "An automorphism of the graph (and of what the derivation reads "
                                 "beside it) exchanges them, and no rescaling relates their orders' points; they take "
                                 "equal rules, the lexicographic maximum over the points it fixes.",
                                 at=tuple(sorted(names)), reasons=tuple(given)),
                          [name for name in names if name not in held])
    derivation.stated += tuple(choices.stated)
    derivation.exchanges = tuple(choices.exchanged)
    for name, items in choices.by_param.items():
        derivation.param_stated[name] = derivation.param_stated.get(name, ()) + items
    structured(derivation)
    unattained_divided = _unattained_divisors(derivation, divided, forward_attainment)
    derivation.refusal_only_attainment = built.refusal_only_attainment
    if unattained_divided:
        from .findings import nearest_params
        for t in graph.tensors:
            if t not in unattained_divided:
                continue
            statement = attained_divisors(t)
            derivation.stated += (statement,)
            for name in nearest_params(graph, t):
                derivation.param_stated[name] = derivation.param_stated.get(name, ()) + (statement,)
    derivation.stated += _buffers_attained(derivation, divided)
    derivation.stated += tuple(reading for reading in structure.charged() if reading not in derivation.stated)
    failed = tuple(Decided(premise.name, Decision.FAILED, "fails from the graph at " + ", ".join(
        op.output.name for op in ops) + ": the entries resting on it read unattained") for premise, ops in
        structure.refuted().items())
    derivation.decided += tuple(item for item in failed if item not in derivation.decided)
    derivation.proof_forms_capped = tuple(sorted(str(v) for v in built.capped))
    _state_bound(graph, derivation, {axis: bound_on(axis) for axis, how in mode.items() if how == "enforced"})
    _state_bound(graph, derivation, {axis: {family: frozenset(moved) for family, moved in found.items()}
                                     for axis, found in probe_bound.items()})
    if derivation.settled:
        for axis, (tried, error, candidate) in failures.items():
            pinned = pins(axis)
            result = failure(error, axis, pinned, derivation, candidate, tried != pinned)
            if isinstance(result, DesiderataConflict):
                conflicts[axis] = result
            elif result is None:
                opened.add(ray_label({axis: Fraction(1)}))
            else:
                abandoned[axis] = result
    derivation.coupled_unmet.update({ray_label({axis: Fraction(1)}): why for axis, why in abandoned.items()})
    derivation.open_rays = frozenset(opened)
    derivation.desiderata_conflicts.update({ray_label({axis: Fraction(1)}): why for axis, why in conflicts.items()})
    build = desiderata_build()
    derivation.desiderata_built, derivation.pruning = build.desiderata, build.pruning
    derivation.carried_reads, derivation.met = build.carried_reads, build.met
    derivation.solve_axes = frozenset(axes)
    if not couplings:
        return derivation
    derivation.ray_limits = limits
    _drop_superseded(since, variables, values)
    if not derivation.settled:      # no rule is sampled off its rows (it is refused)
        derivation.joint_optimality_unchecked.append(
            Verdict(Checked.KEPT, None, "every coupled rule: not sampled, the derivation did not settle"))
        return derivation
    evaluators = _gradient_evaluators.get()
    names = [str(v) for v in variables]
    for certificate in since.made()[0]:     # this solve's: an earlier or nested one's may have other variables
        if id(certificate) in evaluators or not certificate.point or list(certificate.names) != names:
            continue
        solution = {variable: certificate.point[i] for i, variable in enumerate(variables)}
        evaluated = evaluate_at({variable: {"t": value} for variable, value in solution.items()},
                                certificate.weights)
        _record_gradient_samples(certificate, *_gradient_sampler(
            graph, variables, evaluate_at, certificate.weights, solution, evaluated))
    for request in since.made()[1]:
        if len(request) != 7 or request[6] is None or list(request[1]) != list(variables):
            continue
        weights = ({request[3]: Fraction(1)} if isinstance(request[3], str) else request[3])
        solution = request[6]
        evaluated = evaluate_at({variable: {"t": value} for variable, value in solution.items()}, weights)
        request.append(_gradient_sampler(graph, variables, evaluate_at, weights, solution, evaluated))
    derivation.axis_reports = (derivation.open_rays, tuple(derivation.desiderata_conflicts.items()),
                               tuple(derivation.coupled_unmet.items()))
    envelopes, sampled, unchecked, floated, face_readings = _couplings(
        graph, rows, stability, mandatory, variables, order, axes, values, pins, evaluate_at,
        enforced if assumptions.desiderata else None, violated, unmet=derivation.coupled_unmet,
        conflicts=derivation.desiderata_conflicts, describe=failure, held=hold_inits, bound=derivation.ray_binding,
        limits=limits, opened=opened, needs_enforcement=needs_enforcement, necessary_maximum=necessary_maximum)
    derivation.open_rays = frozenset(opened)
    derivation.floated_inits = tuple(floated)
    derivation.face_readings = face_readings
    if len(axes) > 1 and not _excluded_cone(limits, axes):
        free = set() if hold_inits else floating(dict.fromkeys(axes, Fraction(1)))
        derivation.held_inits = tuple(sorted(v.owner for v in order if v.kind == "sigma" and v.owner not in crossed
                                             and v.owner not in free))
    for (kind, name), envelope in envelopes.items():
        if kind == "alpha":
            derivation.factors[name] = envelope
        elif name in derivation.params:
            setattr(derivation.params[name], kind, envelope)
    if derivation.held_inits:
        independent = sorted(set(axes) & set(init_independent_of))
        # an init fixed along an axis cannot float; an exchange's midpoint and the ``unproved`` constants, read at the
        # held point, do not move: no atlas then
        unpinnable = "; ".join(why for why, applies in (
            (f"the inits are independent of {', '.join(independent)}", independent),
            (f"an exchange fixes {', '.join(sorted(map(str, choices.moved)))} at its midpoint", choices.exchanges),
            (unproved, unproved)) if applies)
        check = _float_held(
            rows, stability + mandatory(axes), variables, order, axes, lambda w: pins(w, hold_inits),
            [name for name in derivation.held_inits if name not in fixed], set(fixed),
            lambda v: envelopes.get((v.kind, v.owner), Mono.from_dict(values[v])), unpinnable)
        derivation.held_check = replace(check, reads=tuple(sorted(built.known_read)))
    held = sorted(set(axes) & set(init_independent_of))
    unchecked += [Verdict(Checked.HELD, (name,), f"sigma[{name}]: a crossed fan's init, held on the rays along "
                                                  f"{', '.join(held)} (init_independent_of)")
                  for name, gaps in crossed.items()
                  if held and name not in fixed and ("sigma", name) not in envelopes
                  and _crosses(gaps, axes)]
    derivation.coupled, derivation.joint_optimality_unchecked = sampled, unchecked
    return derivation


def maxima_alone(d: Derivation, graph: Graph, assumptions: Assumptions, copies, tested: set[str],
                 moved: dict[str, Scale] | None = None) -> dict[tuple[Var, str], tuple[Fraction, Fraction | None]]:
    """Per (variable, axis) of the parameters ``tested`` of ``graph`` (a copy of ``d.graph`` whose names ``copies``,
    `parts.Copies`, maps from the originals): its value at ``d``'s rules (a copy's mu times its ``moved`` factor) and
    its maximum over stability and the imposed desiderata with every other sigma, mu and alpha at theirs (None:
    unbounded). A sigma ``d`` held (`Derivation.given_inits`, zero, ``init_independent_of``'s axes) is not tested.
    Its axis solves are logged (`_solve_axis`) as a running solve's, so none may be running."""
    if (log := _logged_solve()) is not None and log.running is not None:
        raise EngineBug("maxima_alone ran inside a logged coupled solve")
    origin = {c: name for name, cs in copies.params.items() for c in cs}
    init_independent_of, init = d.derived_with
    known = _known(d.graph, d)
    known.update({c: known[name] for name, cs in copies.tensors.items() if name in known for c in cs})
    grown = {name: scale for name, (_, scale) in d.pretraining.items()}
    grown.update({c: grown[name] for c, name in origin.items() if name in grown})
    zero = {name for name, p in graph.params.items() if p.zero_init or init.get(origin.get(name, name)) == "zero"}
    built = _built(graph, assumptions, known, zero, grown, structure=_init_structure(graph, zero, assumptions))
    exprs = [*(e for e, _ in built.rows), *(x for s in built.stability for x in s.alternatives)]
    variables = sorted({v for expr in exprs for v, _ in expr.coeffs}, key=lambda v: (v.kind, v.owner))
    order = [v for v in _objective_order(graph, zero) if v.kind in ("sigma", "mu", "alpha")]

    def value(v: Var, axis: str) -> Fraction:
        if v.kind == "alpha":
            return d.evaluated_factors[v.owner].get(axis)
        shift = (moved or {}).get(v.owner) if v.kind == "mu" else None
        return getattr(d.scales[origin.get(v.owner, v.owner)], v.kind).get(axis) + (shift.get(axis) if shift else 0)

    out = {}
    for axis in sorted({ax for expr, _ in built.rows for ax in expr.const.axes}):
        at = {v: value(v, axis) for v in order}
        required = built.stability + tuple(item for axes, item in built.imposed if axis in axes)
        for v in at:
            held = v.kind == "sigma" and (origin.get(v.owner, v.owner) in d.given_inits or v.owner in zero
                                          or axis in init_independent_of)
            if v.owner not in tested or held:
                continue
            try:
                alone = _solve_axis_unlogged(built.rows, variables, [v], axis, {u: x for u, x in at.items() if u != v},
                                              required)[v]
            except Unbounded:
                alone = None
            out[v, axis] = at[v], alone
    return out


def evaluated_copy(d: Derivation, graph: Graph, assumptions: Assumptions, copies,
                   gradient_scale: GradientScale | None = None) -> Derivation:
    """``d``'s point evaluated on ``graph`` (a copy of ``d.graph`` whose names ``copies``, `parts.Copies`, maps from the
    originals, each copy at its original's scales and multipliers), at ``gradient_scale`` if given."""
    def aliased(values: dict, of: dict[str, list[str]]) -> dict:
        return values | {c: values[name] for name, cs in of.items() if name in values for c in cs}

    if gradient_scale is not None:
        assumptions = replace(assumptions, gradient_scale=gradient_scale)
    from .provenance import zero_set     # cycle: provenance imports solve
    scales = {name: s for name, s in aliased(d.scales, copies.params).items() if name in graph.params}
    with _scoped(zero_set(d)):
        evaluated = _evaluated(graph, scales, assumptions, aliased(d.evaluated_factors, copies.tensors))
        evaluated.solve_axes = d.solve_axes
        return evaluated


PIECE_STEP = Fraction(1, 8)
PARAMETRIC_REGION_BUDGET = 256


def _crossed_fans(graph: Graph) -> dict[str, list[Mono]]:
    """fan_out / fan_in of each use that is a readout along one axis and an input layer along another, by parameter: its
    largest stable init min(fan_in^-1/2, fan_out^1/2 / fan_in) is no product of per-axis rules."""
    gaps: dict[str, list[Mono]] = {}
    for op in graph.ops:
        if op.param is None or op.param.zero_init:
            continue
        fan_in, fan_out = _built_fans(op)
        gap = fan_out - fan_in
        if use_norm(op).kind == "spectral" and any(p > 0 for _, p in gap.powers) and any(p < 0 for _, p in gap.powers):
            gaps.setdefault(op.param.name, []).append(gap)
    return gaps


def _built_fans(op: Op) -> tuple[Mono, Mono]:
    """A use's fans in its norm, the fan-out widened to the rows its init's action on a built change reads (a broadcast
    stack's, `ParameterUse.broadcast`), where `_crossed_fans`' bound fan_out^1/2 / fan_in comes from."""
    from .defn.structure import use
    from .primitives import of
    norm = use_norm(op)
    if not of(op).applies_matrix(op):
        return norm.fan_in, norm.fan_out
    return norm.fan_in, norm.fan_out + use(op).broadcast


def _crosses(gaps: list[Mono], axes) -> bool:
    """Whether a use's fan_out / fan_in (`_crossed_fans`) grows along one of ``axes`` and shrinks along another."""
    return any(any(gap.get(a) > 0 for a in axes) and any(gap.get(a) < 0 for a in axes) for gap in gaps)


def _rays(k: int, levels: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Directions (rates of growth of k axes), up to scale."""
    rays = set()
    for w in itertools.product(levels, repeat=k):
        if any(w):
            g = reduce(gcd, w)
            rays.add(tuple(x // g for x in w))
    return sorted(rays)


def _reason(error) -> str:
    return error.reason if isinstance(error, (Infeasible, Unbounded)) else str(error)


NOT_SHOWN = " (the desiderata are not shown unattainable)"


def _still_violates(failing: tuple[str, ...]) -> str:
    """Why an enforced solve (an axis or a coupled ray) fell back: its maximum (over a relaxation, `desiderata.enforce`)
    fails the exact check."""
    return f"order solution kept: the enforced solution still violates {', '.join(failing)}{NOT_SHOWN}"


def _bound_by(solution: dict[Var, Fraction], requested: tuple[Desideratum, ...], without) -> dict[str, frozenset[Var]]:
    """Where the desiderata ``requested`` bind a solve whose point is ``solution``: by desideratum, the rule variables
    (sigma, mu, alpha) the solve without its items puts elsewhere (``without(kept)``: that solve's point, None if it has
    none); the variables only the solve without all of them moves rest on every family. With no
    desideratum kept that solve is the order's, without the case splits that make them exact."""
    def moved(point) -> frozenset[Var]:
        return _moved_rules(solution, point)

    found = {}
    families = tuple(dict.fromkeys(item.family for item in requested if item.family in DESIDERATA))
    for family in families:
        # the stability splits stay while another family does: they move no rule off a point of the rows
        kept = tuple(item for item in requested if item.family != family)
        if by_family := moved(without(kept if any(item.family in DESIDERATA for item in kept) else ())):
            found[family] = by_family
    # a rule only the families together move (each alone redundant given the others) rests on every family; the
    # engine has two families today (`DESIDERATA`), so no further attribution among three is built
    if residue := moved(without(())) - frozenset().union(*found.values()):
        found = {family: found.get(family, frozenset()) | residue for family in families}
    return found


def _moved_rules(solution: dict[Var, Fraction], point: dict[Var, Fraction] | None) -> frozenset[Var]:
    """The rule variables (sigma, mu, alpha) of ``solution`` that ``point`` (None: no point) puts elsewhere."""
    return frozenset(v for v, x in solution.items() if v.kind in RULE_KINDS and (point is None or point.get(v) != x))


def _probe(rows, variables, order, axis, pinned, requested) -> dict[Var, Fraction] | None:
    """An uncertified solve (`_probing`); None where it has no point."""
    with _probing():
        try:
            return _solve_axis(rows, variables, order, axis, pinned, requested)
        except (CaseSplitLimitError, Infeasible, Unbounded):
            return None


def _state_bound(graph: Graph, d: Derivation, bound: dict[str, dict[str, frozenset[Var]]]) -> None:
    """Record where each desideratum bound (`_bound_by`, by axis or joint ray) in `Derivation.enforced`, and the rules
    it moved in `Derivation.bound`."""
    for label, found in bound.items():
        for family, moved in found.items():
            d.enforced[family] = tuple(dict.fromkeys(d.enforced.get(family, ()) + (label,)))
            # a param-less free multiplier keys by its tensor, as the verdicts `_held_stated` reads do
            names = (_rule_param(graph, v) for v in sorted(moved, key=str))
            d.bound[family] = tuple(dict.fromkeys(d.bound.get(family, ()) + tuple(names)))


def _rule_param(graph: Graph, v: Var) -> str:
    """The parameter whose rule ``v`` (a sigma, mu or alpha) is: a free multiplier's op's, if it has one."""
    return v.owner if v.kind != "alpha" else _output_param(graph, v.owner)


def _rule_owners(graph: Graph, v: Var) -> tuple[str, ...]:
    """The coefficient owners whose rules rest on ``v``: its parameter, and a multiplier's factor too (`Verdict.owners`,
    `parameterization.coefficient_premises`)."""
    return tuple(dict.fromkeys((_rule_param(graph, v), v.owner)))


def _output_param(graph: Graph, name: str) -> str:
    """The parameter of the op whose output is ``name``, else ``name``."""
    return next((op.param.name for op in graph.ops if op.output.name == name and op.param is not None), name)


_FROZEN_NOTE = ("; it {} on a split at the previous solve's scales (a saturation's divisor or a trained scale: "
                "`Frozen`), so stability proves it only at the fixed point")
FROZEN_CONFLICT = _FROZEN_NOTE.format("rests")
FROZEN_MAYBE_CONFLICT = _FROZEN_NOTE.format("may rest")


def _conflict(error: Infeasible, frozen: str) -> DesiderataConflict:
    conflict = error.conflict       # sets ``_unnamed`` when none is named
    return DesiderataConflict(error._reason, conflict, error._unnamed, frozen)


def _frozen_note(error: Infeasible, requested: tuple[Desideratum, ...], frozen: tuple[Desideratum, ...]) -> str:
    """The note for an infeasible desiderata solve on `Frozen` term splits (``frozen``: `_term_splits` and the build's
    held ones): they come last among their splits, so its canonical conflict (`_minimal_conflict`) names one exactly
    when the solve without them has a point; "may rest" when no conflict is named, empty otherwise."""
    if not any(item in frozen for item in requested):
        return ""
    conflict = error.conflict
    if conflict is None:
        return FROZEN_MAYBE_CONFLICT
    return FROZEN_CONFLICT if any(item in frozen for item in conflict.desiderata) else ""


def _on_face(scale: Scale, axes: Collection[str]) -> Scale:
    return normal(tuple(tuple(Mono(tuple((a, p) for a, p in m.powers if a in axes)) for m in g)
                        for g in _monomial_groups(scale)))


def _cone_exclusion(limits: tuple[RayLimit, ...], axes: Collection[str]) -> dict[str, Fraction] | None:
    for limit in limits:
        growth = limit.growth if limit.growth.axes <= set(axes) else _on_face(limit.growth, axes)
        if ray := witness(growth, ONE):
            return ray
    return None


def _excluded_cone(limits: tuple[RayLimit, ...], axes: Collection[str]) -> Fired:
    return _cone_exclusion(limits, axes) is not None


def _admitted_faces(limits: tuple[RayLimit, ...], axes: list[str]) -> list[list[str]]:
    """Maximal coordinate faces avoiding every excluded ray; any such face omits a coordinate of each witness."""
    pending, seen, faces = [frozenset(axes)], set(), []
    while pending:
        face = pending.pop()
        if len(face) < 2 or face in seen or any(face <= other for other in faces):
            continue
        seen.add(face)
        if ray := _cone_exclusion(limits, face):
            pending.extend(face - {a} for a in axes if a in face and ray.get(a, 0) > 0)
        else:
            faces = [other for other in faces if not other < face] + [face]
    return [[a for a in axes if a in face] for face in sorted(faces, key=lambda x: tuple(sorted(x)))]


_UNCHECKED_MAXIMUM = "order solution kept: witness solution not shown maximal over necessary rows" + NOT_SHOWN


def _couplings(graph, rows, stability, mandatory, variables, order, axes, values, pins, evaluate_at,
               desiderata=None, violated=None, unmet=None, conflicts=None, describe=None, held=False, bound=None,
               *, limits=(), opened=None, needs_enforcement=None, necessary_maximum=None):
    """Return coupled envelopes, their certification notes, product rules left unchecked and the crossed fans whose
    init a joint-ray solve floated (none if ``held``: every init is held at its per-axis product).

    Fixed-support component atlases are exact; all fallback and cross-component compositions are labelled with the
    sampling boundary that was checked before they are returned. Face atlases of an excluded component are returned
    separately from executable coefficients. ``bound`` receives the joint rays' binding records
    (`Derivation.ray_binding`) of the solves the returned rules come from: a component kept at the per-axis product,
    or re-solved with its inits held, drops those its solves made, a variable kept at its product its own."""
    envelopes, sampled, unchecked = {}, {}, []
    records = []        # (ray axes, held, outcome); publish only after discarding superseded trials
    discarded: list[tuple[frozenset, bool]] = []      # the components (axes, inits held) whose solves are not returned
    rejected: set[Var] = set()       # the variables kept at their products after their components were fitted
    candidates = [v for v in order if v.kind in RULE_KINDS]

    failed: dict[frozenset, str] = {}     # the axes of a ray whose solve failed -> why, naming the ray

    def solve(w, hold=held, *, record=True):
        if refusal := _domain_refusal(limits, w):
            if record:
                failed.setdefault(frozenset(a for a, x in w.items() if x), refusal.reason)
            return None
        since = _Since()
        try:
            solution = _solve_axis(rows, variables, order, w, pins(w, hold), stability + mandatory(w))
            d = evaluate_at({v: {"t": x} for v, x in solution.items()}, w)
        except (Infeasible, Unbounded, Unsettled, ScaleTooComplex) as error:
            key = frozenset(a for a, x in w.items() if x)
            if record and key not in failed:       # the cap is the engine's limit: no claim that the ray has no stable point
                failed[key] = (f"not evaluated along {ray_label(w)} (outgrew the scale cap: {error})"
                               if isinstance(error, ScaleTooComplex) else
                               f"no stable point along {ray_label(w)} ({_reason(error)})")
            return None
        rates = {"t": Fraction(1)}
        shortage = desiderata and violated(d, rates)
        if shortage and needs_enforcement and not needs_enforcement(d, rates):
            if record:
                records.append((frozenset(a for a, x in w.items() if x), hold, (ray_label(w), w, solution, None)))
        elif shortage:
            failure = fallback = candidate = None
            support = frozenset(a for a, x in w.items() if x)
            ray = ray_label(w)
            try:
                requested = stability + mandatory(w) + desiderata()
                enforced = _solve_axis(rows, variables, order, w, pins(w, hold), requested)
                e = evaluate_at({v: {"t": x} for v, x in enforced.items()}, w)
                failing = violated(e, rates)
                if not failing and necessary_maximum and not necessary_maximum(w, pins(w, hold), enforced):
                    fallback = _UNCHECKED_MAXIMUM
                elif not failing:
                    if record:
                        found = _bound_by(enforced, desiderata(), lambda kept: solution if not kept else _probe(
                            rows, variables, order, w, pins(w, hold), stability + mandatory(w) + kept))
                        if found:
                            records.append((support, hold, (ray, w, enforced, found)))
                    solution, d = enforced, e
                else:
                    failure, candidate = failing, e
            except CertificateValidationError:
                raise
            except Infeasible as error:
                failure = error
            except (CaseSplitLimitError, Unbounded, Unsettled, ScaleTooComplex) as error:
                fallback = f"order solution kept: {_reason(error)}{NOT_SHOWN}"
            if record and (failure is not None or fallback is not None):
                if failure is not None:
                    fallback = describe(failure, w, pins(w, hold), d, candidate)
                records.append((support, hold, (ray, w, solution, fallback)))
        if not record:
            return solution
        labels, sample = _gradient_sampler(graph, variables, evaluate_at, w, solution, d)
        since.keep((lambda c: not c.infeasible and all(c.point[i] == solution[v] for i, v in enumerate(variables)
                                                       if v.kind in RULE_KINDS),
                    lambda r: True))
        certificates, requests = since.made()
        for certificate in certificates:
            _record_gradient_samples(certificate, labels, sample)
        for request in requests:     # the searches over its stability case splits
            result = request[6]
            if len(request) == 7 and result is not None and all(result[v] == solution[v] for v in variables
                                                                 if v.kind in RULE_KINDS and v in result):
                request.append((labels, sample))
        return solution

    def product(v, w):
        return sum(x * values[v].get(ax, Fraction(0)) for ax, x in w.items())

    made: dict[frozenset, tuple[list, list]] = {}    # each pair's diagonal solve: its certificates and searches
    diagonals: dict[frozenset, dict | None] = {}     # and its solution (with the inits held once a group holds them)
    skipped_diagonals: dict[tuple[str, ...], Undetermined] = {}

    def excluded(w):
        if reason := _domain_refusal(limits, w):
            skipped_diagonals[tuple(sorted(w))] = reason
            return True
        return False

    components = _components(axes, solve, product, candidates, diagonals, made, excluded=excluded)
    split = tuple(frozenset(comp) for comp in components if _excluded_cone(limits, comp))
    floated_inits = sorted({v.owner for pair in diagonals if not any(pair <= comp for comp in split) for v in order
                            if v.kind == "sigma" and v not in pins(dict.fromkeys(pair, Fraction(1)), held)})

    h = PIECE_STEP
    held_axes: set[str] = set()                      # the axes of components sampled with every init held
    # by variable, its maps per component: (axes, map, from a certified atlas, the checks made)
    component_maps: dict[Var, list[tuple[list[str], Envelope | Mono, bool, str]]] = {}
    pending = [(c, held) for c in components if len(c) > 1]    # (axes, every init held)
    atlases: dict[frozenset[str], FaceAtlas] = {}
    while pending:
        comp, hold = pending.pop(0)
        on_split = any(set(comp) <= region for region in split)
        if on_split and _excluded_cone(limits, comp):
            pending[:0] = [(face, hold) for face in _admitted_faces(limits, comp)]
            unchecked.append(Verdict(Checked.KEPT, None,
                                     f"({', '.join(comp)}): outside the rule domain on part of the cone; "
                                     "coordinate face readings are separate from executable rules"))
            continue
        interior = pins({axis: Fraction(1) for axis in comp}, hold)
        floated = any(v.kind == "sigma" and v not in interior for v in order)     # an init is solved on its rays

        def certified():
            """(the rendered rules, None) of the component's certified atlas, or (None, why there is none)."""
            family = _cone_family(variables, order, rows, stability + mandatory(comp), comp, lambda w: pins(w, hold))
            if family is None:
                return None, "sampled after pin support or value changes on a component face"
            try:
                # each floated init is a free variable more: the family gets twice the work (its label says so)
                atlas = explore(family, max_regions=PARAMETRIC_REGION_BUDGET * (2 if floated else 1))
            except WorkBudgetExceeded as error:
                return None, f"sampled-on-budget: {error}"
            except AtlasUncertified as error:
                if not floated:
                    raise
                return None, str(error)
            try:
                rendered = _atlas_rules(family, atlas, variables, candidates)
            except DerivationError as error:
                return None, f"sampled after unrepresentable regional map: {error}"
            if desiderata and _off_atlas(comp, rendered, values, diagonals):
                return None, "sampled: the desiderata leave the certified (stability-only) atlas"
            return rendered, None

        _discard_floated(made, comp, lambda w: pins(w, held), interior)
        rendered_maps, fallback_reason = certified()
        if limits and rendered_maps is not None:
            atlases[frozenset(comp)] = FaceAtlas(tuple(comp), rendered_maps)
        if on_split:
            if rendered_maps is None:
                unchecked.append(Verdict(Checked.KEPT, None,
                                         f"({', '.join(comp)}): no certified face map ({fallback_reason})"))
            continue
        if floated and rendered_maps is None:   # an init's coupling is returned from a certified atlas only
            _discard_floated(made, comp, lambda w: pins(w, held), {v for v in order if v.kind == "sigma"})
            for key in [key for key in failed if key <= set(comp)]:
                del failed[key]
            held_axes.update(comp)
            discarded.append((frozenset(comp), hold))
            crossing = tuple(name for name, gaps in _crossed_fans(graph).items() if _crosses(gaps, comp))
            unchecked.append(Verdict(Checked.HELD, crossing, f"every sigma over ({', '.join(comp)}): held, its "
                                                             f"coupling is returned from a certified atlas only "
                                                             f"({fallback_reason})"))
            pending += [(part, True) for part in _components(comp, lambda w: solve(w, True), product, candidates,
                                                             diagonals, excluded=excluded)
                        if len(part) > 1]       # grouped again by the diagonals with the inits held
            continue
        held_note = " (inits held)" if hold else ""
        if rendered_maps is not None:
            checks = ""
            if desiderata:
                checks = (", desiderata checked on its axes and diagonals" if core_available() else
                          ", stability-only atlas; desiderata unchecked: " + UNAVAILABLE.name)
            checks += (", crossed inits floated (twice the atlas work)" if floated else "") + held_note
            for v in candidates:
                component_product = Mono.from_dict({axis: values[v].get(axis, Fraction(0)) for axis in comp})
                if not same(rendered_maps[v], component_product):
                    component_maps.setdefault(v, []).append((comp, rendered_maps[v], True, checks))
            continue
        pieces = {v: set() for v in candidates}
        samples = {}
        # Slopes are read only where every axis grows: on a boundary ray a one-sided difference can
        # mix pieces from both sides of a kink. V is homogeneous of degree 1 (the LP's bounds are
        # linear in the rates), so pieces are linear and a true one satisfies piece . w = V(w).
        component_failed = False
        for ray in _rays(len(comp), (1, 2, 4)):
            w = {ax: Fraction(x) for ax, x in zip(comp, ray)}
            base = samples[ray] = solve(w, hold)
            steps = [(solve({**w, ax: w[ax] + h}, hold), solve({**w, ax: w[ax] - h}, hold)) for ax in comp]
            if base is None or None in itertools.chain(*steps):
                component_failed = True
                break
            for i, (fwd, bwd) in enumerate(steps):      # certified solves too: the envelope must reproduce them
                samples[tuple(x + h * (j == i) for j, x in enumerate(ray))] = fwd
                samples[tuple(x - h * (j == i) for j, x in enumerate(ray))] = bwd
            for v in candidates:
                slope = []
                for fwd, bwd in steps:
                    forward = (fwd[v] - base[v]) / h
                    if (base[v] - bwd[v]) / h != forward:
                        break                             # on a kink
                    slope.append(forward)
                else:
                    if sum(p * x for p, x in zip(slope, ray)) == base[v]:
                        pieces[v].add(tuple(slope))
        if component_failed:
            discarded.append((frozenset(comp), hold))
            unsolved = [why for along, why in failed.items() if along <= set(comp)]
            unchecked.append(Verdict(Checked.KEPT, None, f"every sigma / mu / alpha over ({', '.join(comp)}): "
                                                         f"{unsolved[0]}"))
            continue
        for ray in _rays(len(comp), (0, 1, 2)):          # boundary rays: checked, not read
            if ray not in samples and None not in samples.values():
                samples[ray] = solve({ax: Fraction(x) for ax, x in zip(comp, ray)}, hold)
        unsolved = [why for along, why in failed.items() if along <= set(comp)]
        if unsolved:
            discarded.append((frozenset(comp), hold))
            unchecked.append(Verdict(Checked.KEPT, None, f"every sigma / mu / alpha over ({', '.join(comp)}): "
                                                         f"{unsolved[0]}"))
            continue
        envs = {v: _envelope(pieces[v], {ray: s[v] for ray, s in samples.items()}) for v in candidates
                if any(samples[ray][v] != product(v, dict(zip(comp, ray))) for ray in samples)}   # else exact
        unidentified = [str(v) for v, env in envs.items() if env is None]
        if unidentified:          # the rest alone, with these at the product, is a rule vector no sample certifies
            discarded.append((frozenset(comp), hold))
            unchecked += [Verdict(Checked.KEPT, _rule_owners(graph, v),
                                  f"{v}: {', '.join(comp)} coupled but pieces not identified" if env is None else
                                  f"{v}: {', '.join(comp)} coupled with {', '.join(unidentified)}, whose pieces are not "
                                  "identified") for v, env in envs.items()]
            continue
        for v, (kind, binding) in envs.items():
            component = mono_min(Mono.from_dict(dict(zip(comp, piece))) for piece in binding)
            if kind == "max":
                component = mono_max(Mono.from_dict(dict(zip(comp, piece))) for piece in binding)
            component_maps.setdefault(v, []).append(
                (comp, component, False, (fallback_reason or "sampled after atlas exploration fallback") + held_note))

    # Even disjoint components can compose into a forbidden cone. Keep their atlases for scoped reads, not as a sum.
    blocked = set()
    for v, found in component_maps.items():
        comp = [axis for component, *_ in found for axis in component]
        if _excluded_cone(limits, comp):
            blocked.add(frozenset(comp))
            unchecked.append(Verdict(Checked.KEPT, _rule_owners(graph, v),
                                     f"{v}: the composed cone crosses the rule domain; use scoped joint readings"))
    if blocked:
        split += tuple(sorted(blocked, key=lambda group: tuple(sorted(group))))
        for v, found in component_maps.items():
            kept = [entry for entry in found if not any(set(entry[0]) <= region for region in blocked)]
            if len(kept) != len(found):
                rejected.add(v)
            component_maps[v] = kept
        floated_inits = [name for name in floated_inits if not any(
            v.kind == "sigma" and v.owner == name for v in rejected)]

    # A variable coupled within several independent groups of axes (e.g. a gradient, which inherits
    # a multiplier's rule along one group of axes and an update's width x positions rule): if the groups add
    # up, its rule is the min (or max) over every combination of their pieces. Checked on rays that
    # grow all the groups' axes together.
    for v, found in component_maps.items():
        if not found:
            continue
        comp = [axis for component, *_ in found for axis in component]
        rest = Mono.from_dict({axis: value for axis, value in values[v].items() if axis not in comp})
        envelope = rest
        for _, component, *_ in found:
            envelope += component
        if len(found) > 1:
            solved = {ray: solve({ax: Fraction(x) for ax, x in zip(comp, ray)}, held or bool(held_axes & set(comp)))
                      for ray in _rays(len(comp), (1, 2))}
            if None in solved.values():
                rejected.add(v)
                unchecked.append(Verdict(Checked.KEPT, _rule_owners(graph, v),
                                         f"{v}: coupled in axis groups whose joint rays have no stable point"))
                continue
            if any(envelope.at(dict(zip(comp, ray))) != solution[v] for ray, solution in solved.items()):
                rejected.add(v)
                unchecked.append(Verdict(Checked.KEPT, _rule_owners(graph, v),
                                         f"{v}: coupled in axis groups that do not add up"))
                continue
        envelopes[(v.kind, v.owner)] = envelope
        if len(found) == 1 and found[0][2]:
            sampled[str(v)] = Verdict(Checked.CERTIFIED, _rule_owners(graph, v), f"certified for fixed-support "
                                      f"component ({', '.join(comp)}){found[0][3]}: {envelope}", v)
        else:
            provenance = "; ".join(f"({', '.join(component)}): {ATLAS if atlas else ''}{checks}"
                                   for component, _, atlas, checks in found)
            sampled[str(v)] = Verdict(Checked.SAMPLED, _rule_owners(graph, v),
                                      f"{v}: composed rule in ({', '.join(comp)}), certificate-checked on the samples: "
                                      f"{envelope}; {provenance}", v)
    def returned(v, w):
        envelope = envelopes.get((v.kind, v.owner))
        return product(v, w) if envelope is None else envelope.at(w)

    for along, hold, (ray, w, solution, found) in records:
        if any(along <= comp and hold == h for comp, h in discarded) or any(len(along & comp) > 1 for comp in split):
            continue
        # A diagnostic is about the entire point. An individual rule or a composition may have reverted
        # to its product even when the component survived. Bindings are checked per rule in _adopted_bound.
        if not isinstance(found, dict) and any(returned(v, w) != solution[v] for v in candidates):
            continue
        if isinstance(found, DesiderataConflict):
            if conflicts is not None:
                conflicts[ray] = found
        elif isinstance(found, str):
            if unmet is not None:
                unmet[ray] = found
        elif found is None:
            if opened is not None:
                opened.add(ray)
        elif bound is not None:
            if kept := {family: moved - rejected for family, moved in found.items() if moved - rejected}:
                bound.append(RayBinding(ray, w, solution, kept))
    def read_point(rates):
        w = {axis: rates[axis] for axis in axes if rates.get(axis)}
        with rule_memo.scope(fresh=True), _certifying():
            try:
                point = solve(w, record=False)
                if point is None:
                    return None
                expected = {i: point[v] for i, v in enumerate(variables) if v in point}
                names = _names(variables)
                with _certified_searches(_branch_requests.get()) as searches:
                    for certificate in (*_solve_certificates.get(), *searches):
                        if (certificate.weights == w and certificate.names == names and certificate.point
                                and not (isinstance(certificate, SolveCertificate) and certificate.infeasible)
                                and all(certificate.point[i] == value for i, value in expected.items())):
                            return point
            except CaseSplitLimitError:
                pass
        return None

    face_readings = None
    if split or skipped_diagonals:
        certified_faces = tuple(atlas for face, atlas in atlases.items() if any(face <= region for region in split))
        face_readings = FaceReadings(split, certified_faces, read_point, skipped_diagonals)
    for reason in skipped_diagonals.values():
        unchecked.append(Verdict(Checked.KEPT, None,
                                 f"coupling discovery skipped an excluded diagonal ({reason.reason}); "
                                 "joint readings mixing its axes are undetermined unless certified on a face"))
    return envelopes, sampled, unchecked, floated_inits, face_readings


def _float_held(rows, branches, variables: list[Var], order: list[Var], axes: list[str], pins, inits: list[str],
                given: set[str], rule_at, unpinnable: str) -> HeldCheck:
    """The held ``inits`` floated over the whole cone of ``axes`` (`HeldCheck`): the family of ``rows`` and the case
    splits ``branches`` with ``pins`` (a joint ray's) but for their sigmas; every other sigma pinned must be ``given``.
    ``unpinnable``: why the inits cannot float, if they cannot. ``rule_at``: each rule as `_solve` returns it. The
    enforced desiderata are left out: a relaxation, whose maximum at the returned rules proves them maximal."""
    check = HeldCheck(tuple(axes), tuple(inits))
    floated = {Var("sigma", name) for name in inits}
    held = sorted(v.owner for v in pins(dict.fromkeys(axes, Fraction(1)))
                  if v.kind == "sigma" and v not in floated and v.owner not in given)
    if unpinnable or held:
        return replace(check, unchecked=unpinnable or f"the inits of {', '.join(held)} stay held")
    candidates = [v for v in order if v.kind in RULE_KINDS]
    maps = {}
    for label, pin in (("floated", lambda w: {v: x for v, x in pins(w).items() if v not in floated}), ("held", pins)):
        family = _cone_family(variables, order, rows, branches, axes, pin)
        if family is None:
            return replace(check, unchecked="a cone face changes the pins", **maps)
        try:
            atlas = explore(family, max_regions=PARAMETRIC_REGION_BUDGET * 2)
            rules = _atlas_rules(family, atlas, variables, candidates)
        except (WorkBudgetExceeded, AtlasUncertified, DerivationError) as error:     # an unrenderable map: DerivationError
            return replace(check, unchecked=f"the {label} atlas: {error}", **maps)
        maps[label] = {str(v): rule for v, rule in rules.items()}
        # the held atlas only where floating moved a rule: a gap is reported only where holding reproduces the rules
        if label == "floated" and all(same(rule, rule_at(v)) for v, rule in rules.items()):
            break
    return replace(check, **maps)


def same(a: Envelope | Mono | None, b: Envelope | Mono | None) -> bool:
    """Equal on every ray (None only to None)."""
    return a is b or (a is not None and b is not None and a.le(b) and b.le(a))


def _cone_family(variables: list[Var], order: list[Var], rows, branches, comp: list[str],
                 pins) -> ParametricFamily | None:
    """The lexicographic LP of ``rows`` and the case splits ``branches`` over the cone of ``comp``, with the pins
    ``pins`` gives a ray (`_solve`'s), read linearly off the cone's faces; None if a face changes their support or
    values."""
    index = {variable: i for i, variable in enumerate(variables)}

    def parametric_row(expr):
        bound = -expr.const
        if is_mono(bound):
            bound = Fraction(0), tuple(bound.get(axis) for axis in comp)
        if not isinstance(bound, (Mono, Envelope, tuple)):
            raise EngineBug(f"parametric row has non-symbolic bound {bound!r}")
        return ParametricRow({index[v]: Fraction(c) for v, c in expr.coeffs}, bound)

    interior = pins({axis: Fraction(1) for axis in comp})
    faces = [pins({axis: Fraction(axis == chosen) for axis in comp}) for chosen in comp]
    if not (all(set(face) == set(interior) for face in faces)
            and all(interior[v] == sum(face[v] for face in faces) for v in interior)):
        return None
    pinned = {v: (Fraction(0), tuple(face[v] for face in faces))
              for v in sorted(interior, key=lambda item: (item.kind, item.owner))}
    return ParametricFamily(
        tuple(map(str, variables)), tuple(comp),
        tuple(parametric_row(expr) for expr, _ in rows),
        tuple(ParametricPin(index[v], value) for v, value in pinned.items()),
        tuple(index[v] for v in order if v not in pinned),
        tuple(tuple(ParametricBranch(rows=(parametric_row(alternative),)) for alternative in item.alternatives)
              for item in branches),
    )


def _atlas_rules(family: ParametricFamily, atlas, variables: list[Var], candidates) -> dict:
    """Each candidate's lexicographic maximum over ``family``'s cone, rendered from its certified ``atlas``
    (`DerivationError` for a map no envelope renders)."""
    with _memoised_feasibility():       # the variables' envelopes ask the same region questions
        return {v: atlas_envelope(family, atlas, variables.index(v)) for v in candidates}


RULE_KINDS = ("sigma", "mu", "alpha")
HELD_INITS = "inits held on joint rays"
# the statements `_held_stated` makes, whose per-parameter forms `derive_uncertified` keeps out of `Derivation.stated`
HELD_KINDS = (Checked.SAMPLED.value, Checked.KEPT.value, Checked.BOUNDED.value, HELD_INITS)
# those of them qualifying a coefficient: a per-axis product kept, or read at a bounded built share (its maximality is
# not checked either way)
QUALIFYING_KINDS = (Checked.KEPT.value, Checked.BOUNDED.value, EXCLUDED_RULE_DIRECTIONS, UNAVAILABLE.name)
ATLAS = "certified fixed-support atlas"     # a component's provenance (`_couplings`)


class _Since:
    """The certificates and searches added to the live lists (`_solve_certificates`, `_branch_requests`) since it was
    made (each list is None outside a certifying `derive`)."""

    def __init__(self):
        self.lists = (_solve_certificates.get(), _branch_requests.get())
        self.starts = tuple(0 if items is None else len(items) for items in self.lists)

    def made(self) -> tuple[list, list]:
        return tuple([] if items is None else items[at:] for items, at in zip(self.lists, self.starts))

    def keep(self, keeps) -> None:
        """Keep only the added items ``keeps`` (one predicate per list) accepts."""
        for items, at, kept in zip(self.lists, self.starts, keeps):
            if items is not None:
                items[at:] = [item for item in items[at:] if kept(item)]


@contextmanager
def _recording_solves():
    """Release the live lists' suffix once a solve's caller has collected everything it needs."""
    since = _Since()
    try:
        yield since
    finally:
        # Later solves only read their own suffix, including any certificates and requests replayed by the memo.
        for items, at in zip(since.lists, since.starts):
            if items is not None:
                assert len(items) >= at
                del items[at:]


def _drop_superseded(since: _Since, variables: list[Var], values: dict) -> None:
    """Drop the per-axis solves and searches made since ``start`` in the live lists (`_solve_certificates`,
    `_branch_requests`) whose rules are not their axis's final solution ``values``: superseded by the desiderata or a
    lowered stream change."""
    def final(axis, point: dict) -> bool:
        return all(x == values[v][axis] for v, x in point.items() if v.kind in RULE_KINDS)

    since.keep((lambda c: c.infeasible or final(next(iter(c.weights)), dict(zip(variables, c.point))),
                lambda r: r[6] is None or final(r[3], r[6])))


def _components(axes: list[str], solve, product, candidates, diagonals: dict, made: dict | None = None,
                *, excluded=lambda w: False) -> list:
    """``axes`` grouped by the pair diagonals ``solve`` takes off the per-axis ``product`` (`_couplings`), each
    diagonal's solution recorded in ``diagonals`` and, given ``made``, its certificates and searches there."""
    group = {axis: axis for axis in axes}

    def root(axis):
        while group[axis] != axis:
            axis = group[axis]
        return axis

    for i, a in enumerate(axes):
        for b in axes[i + 1:]:
            w = {a: Fraction(1), b: Fraction(1)}
            if excluded(w):
                continue
            since = _Since()
            diagonal = diagonals[frozenset(w)] = solve(w)
            if made is not None:
                made[frozenset(w)] = since.made()
            if diagonal is None or any(diagonal[v] != product(v, w) for v in candidates):
                group[root(a)] = root(b)
    parts: dict[str, list[str]] = {}
    for axis in axes:
        parts.setdefault(root(axis), []).append(axis)
    return list(parts.values())


def _off_atlas(comp: list[str], rendered: dict, values: dict, diagonals: dict) -> bool:
    """Whether a stability atlas's ``rendered`` rules leave a solve the desiderata may have moved: an axis's own
    solution ``values``, or a pair's diagonal solution in ``diagonals`` (`_couplings`)."""
    rays = [({axis: Fraction(axis == along) for axis in comp}, {v: values[v][along] for v in rendered})
            for along in comp]
    rays += [({axis: Fraction(axis in pair) for axis in comp}, solution) for pair, solution in diagonals.items()
             if pair <= set(comp) and solution is not None]
    return any(solution[v] != rule.at(w) for w, solution in rays for v, rule in rendered.items())


def _discard_floated(made: dict, comp: list[str], pins, pinned) -> None:
    """Drop the searches of each diagonal of ``comp`` (`_couplings`' ``made``) that floated an init in ``pinned``: the
    component's rules hold it, so they need not reproduce them."""
    for pair, (certificates, requests) in made.items():
        if pair <= set(comp) and any(v.kind == "sigma" and v not in pins(dict.fromkeys(pair, Fraction(1)))
                                     for v in pinned):
            _discard(_solve_certificates.get(), certificates)
            _discard(_branch_requests.get(), requests)


def _discard(items: list | None, made: list) -> None:
    """Remove ``made`` (by identity) from a context list (`_solve_certificates`, `_branch_requests`)."""
    if items is not None:
        items[:] = [item for item in items if not any(item is m for m in made)]


def _gradient_sampler(graph, variables, evaluate_at, w, solution, evaluated):
    """The gradient labels and a function giving each gradient's exact evaluation at a certified point along ``w``
    (kept per point, not the whole evaluation; ``evaluated``: the ray solve's evaluation, at ``solution``'s rules)."""
    rule = [i for i, v in enumerate(variables) if v.kind in RULE_KINDS]
    labels = [f"grad[{name}]" for name in graph.params]

    def gradients(d):
        return {f"grad[{name}]": d.params[name].grad.get("t") if name in d.params and d.params[name].grad is not None
                else Fraction(0)
                for name in graph.params}

    cache = {tuple(solution[variables[i]] for i in rule): gradients(evaluated)}

    def sample(label, point):
        key = tuple(point[i] for i in rule)
        if key not in cache:
            cache[key] = gradients(evaluate_at({v: {"t": point[i]} for i, v in enumerate(variables)}, w))
        return cache[key][label]

    return labels, sample


def _record_gradient_samples(certificate, labels, sample) -> None:
    """Record each gradient's evaluation at the certificate's point, with that point and the function
    `_verify_gradients` re-runs on it."""
    _gradient_evaluators.get()[id(certificate)] = certificate, sample
    for label in labels:
        certificate.sample_inputs[label] = dict(enumerate(certificate.point))
        certificate.samples[label] = sample(label, certificate.point)


def _envelope(found: set, samples: dict) -> tuple[str, set] | None:
    """The fewest pieces (slope vectors) whose min (concave) or max (convex) reproduces every sample."""
    for kind, pick in (("min", min), ("max", max)):
        def fits(pieces):
            return all(pick(sum(p * x for p, x in zip(piece, ray)) for piece in pieces) == value
                       for ray, value in samples.items())
        if not found or not fits(found):
            continue
        binding = set(found)
        for piece in sorted(found):
            if len(binding) > 1 and fits(binding - {piece}):
                binding.discard(piece)
        return kind, binding
    return None


# ----- exact evaluation of a solved (or hand-specified) parameterization ----------------------

class _EvalContext(_Channels):
    def __init__(self, graph: Graph, assumptions: Assumptions, factors: dict[str, Mono], like=None):
        """``like``: an evaluation context of the same graph, whose numeric records (`Primitive.numeric_scales`, by
        (output, attribute)) and scales are shared (None: computed here)."""
        self.graph = graph
        self.assumptions = assumptions
        self.deviations = {}
        # by (tensor, copy axis) its `copies.deviation_pass` parts (`_trained_deviations`)
        self.deviation_parts = {}
        self.factors = factors
        if like is None:
            self.numeric_records = {
                (op.output.name, attribute): value
                for op in graph.ops for attribute, value in primitives.of(op).numeric_scales(op, graph).items()}
            self.numeric_scales = {key: value[0] for key, value in self.numeric_records.items()}
        else:
            self.numeric_records = like.numeric_records
            self.numeric_scales = like.numeric_scales
        # by tensor, a lower bound on its forward each rule reads it at too, the result the largest over the box's
        # corners (`_corners`): onset's interval recurrence (`onset._recurrence`)
        self.low: dict[Tensor, Scale] = {} if like is None else like.low
        # where given, by input tensor some rule falls in (`_falls`), whether it was read with a lower bound (True) or
        # at its upper order alone (False), at some read
        self.fell: dict[str, set[bool]] | None = None if like is None else like.fell
        # by stream (None: outside one), the inputs whose box raised a backward reading above its upper corner's
        self.boxed: dict[str | None, set[str]] = {} if like is None else like.boxed
        # by issue, the boxes it rests on: a requirement or probe failed at a box (`_corner_issues`, `_boxed`), or the
        # streams a stream solve found no finite state for (`_unsolved_streams`; their boxes, `_refused`)
        self.box_issues: dict[str, frozenset[str]] = {} if like is None else like.box_issues
        self.unsolved: dict[str, set[str]] = {} if like is None else like.unsolved
        self.issues: list[str] = []
        self.violations: list[Violation] = []      # failed requirements attributed to a row (`Derivation.violations`)
        self.reading: tuple[str, str] | None = None    # (output, quantity) of the rule running there
        self.claim_reads: dict[tuple[str, str], list] = {}     # (quantity, output) -> its rule's last readings (`rule`)
        self.param_reads: dict[str, list] = {}      # use -> its parameter gradient rule's last readings (`_param_uses`)
        self.unsettled: list[str] = []      # why a residual stream's fixed point was not reached (`unsettle`)
        self.stream_gradients: dict | None = None      # the streams' solved gradients (`_backward`)
        self.attained_change: dict[str, Mono | None] = {}     # `_propagate`: change resting on attained terms only
        self.attained_own: dict[str, Mono | None] = {}        # `_propagate`: its own channels' part
        self.unattained_change: dict[str, Mono | None] = {}   # `_propagate`: a bound on a change's unattained part
        self.weak_params: set[str] = set()                    # parameters with no attained update (`_sweep` fills it)
        self.unattained: set[Tensor] = set()                  # tensors with no attained gradient (`_sweep` fills it)
        self.certified_map = False      # a sweep on `exponents.free` axes through the rule language only (`_pass`)
        self.repeats = False            # the pass from no change repeats at its returned streams (`_propagate`)
        self.moment_decisions: set[tuple[str, str]] = set()
        self.regimes: tuple = ()        # the regimes its readings rest on (`_pass`, `_regimes_into`)
        self.row_regimes: dict[tuple[str, str], tuple] = {}     # (quantity, output) -> those its rule's readings log
        # by `reading`, the requirements its rule applied and met where checked (a failed one is a violation)
        self.required: dict[tuple[str, str], set[str]] = {}
        self.domains: dict[tuple, Assumptions] = {}
        self.in_domain = self.init_deviation = False
        self.failed_checks: set[tuple] = set()
        # Scales substituted only in obligations. Scratch reads inherit them; a new pass binds its own.
        self.obligation_starts = {} if like is None else like.obligation_starts
        self.absent: dict[Op, set[int]] = {}
        self.absent_uses: set[str] = set()
        self.held: set[Tensor] = set()
        self.edges: set[tuple[int, int]] = set()
        self.shortcuts: dict[str, set[str]] = defaultdict(set)
        self.copy_reads: set[str] = set()
        self.layer_failures: dict[tuple[str, str], tuple] = {}

    def failed_rows(self, inherited=()):
        """Support of concrete tensor readings, including injected changes, at this sweep's scales."""
        failures = [v for v in (*self.violations, *inherited) if v.rule]
        return _unsound(self.graph, failures, self.assumptions, (), self) if failures else {}

    def restricted_failures(self, source, uses, inherited=None):
        """A re-run inherits its activations' failures and any explicit seeds', not the original cotangents'."""
        failures = [v for v in source.violations if v.rule and v.quantity in ("forward", "delta")]
        failures.extend(self.violations)
        return _unsound(self.graph, failures, self.assumptions, {u for by in uses.values() for u in by},
                        self, inherited)

    def domain_key(self, op, xs, p):
        return (op, exact_key(xs), rule_memo.param_key(p), id(self.assumptions), self.deviation_axis, self.tied,
                self.channel, self.init_deviation)

    def domain(self, op, xs, p, quantity, activations=None):
        """Check forward effects at a consumer's scales. A VJP supplies direct inputs, not auxiliary reads."""
        if not self.checking:
            return
        if activations is not None and (extra := rules.operands(op)[len(op.inputs):]):
            # Only auxiliary tensors not already selected have another interval (at most ranking and logits).
            local = dict(zip(op.inputs, xs))
            added = tuple(dict.fromkeys(t for t in extra if t not in local))
            upper = [activations[t] for t in added]
            free = _free(upper, [self.low.get(t) for t in added])
            if free:
                _box_issues(self, op, [t.name for t in added], free, ["no interior requirement bound"], "over")
            for corner in _corners(upper, free):
                local.update(zip(added, corner))
                self._domain_at(op, [*xs, *(local[t] for t in extra)], p, quantity)
        else:
            self._domain_at(op, xs, p, quantity)

    def _domain_at(self, op, xs, p, quantity):
        # The pass fixes factors and deviations. Resolve the obligation vector before keying the read.
        if op in self.obligation_starts:
            _, start = self.obligation_starts[op]
            if start is not None:
                xs = _stream_domain(op, xs, start)
        key = self.domain_key(op, xs, p)
        # A checked forward already reaches changes and input VJPs (rests_on), not the op's parameter.
        if (key, quantity) in self.domains or (quantity != "param_activation" and (key, "forward") in self.domains):
            return
        outer = self.reading, self.in_domain
        self.reading, self.in_domain = (op.output.name, quantity), True
        try:
            with unlogged(), unrecorded(), shifted(None):
                rules.forward(op, xs, p, self)
            self.domains[key, quantity] = self.assumptions
        finally:
            self.reading, self.in_domain = outer

    def require_le(self, expr: Mono, bound: Mono, why: str, at: tuple[str, str] | None = None) -> None:
        """``at``: the (tensor, quantity) row a check outside a rule (`reading`) is on."""
        if self.checking and self.reading is not None and expr.le(bound):
            self.required.setdefault(self.reading, set()).add(why)
        if self.checking and not expr.le(bound):
            issue = f"violated: {why} (scale {expr})"
            if self.reading is not None:
                name, quantity = self.reading
                check = name, why, exact_key(expr), exact_key(bound), self.init_deviation
                # Compare effects only after executing the channel. The ordinary forward already reaches
                # changes and input cotangents; a parameter activation still needs its own row.
                if self.in_domain and ((check, quantity) in self.failed_checks or (
                        quantity != "param_activation" and (check, "forward") in self.failed_checks)):
                    return
                if self.in_domain or quantity == "forward":
                    self.failed_checks.add((check, quantity))
            self.issues.append(issue)
            if (row := self.reading or at) is not None:
                self.violations.append(Violation(*row, issue, expr - bound, self.reading is not None,
                                                 self.in_domain and row[1] == "delta", self.init_deviation))

    @contextmanager
    def rule(self, op: Op, quantity: str, kept_as: str | None = None):
        """Attribute the requirements failing meanwhile to op's ``quantity`` rule, keep its claim readings
        (`claim_reads`) under ``kept_as`` (default: ``quantity``) and the regimes they log by row (`row_regimes`)."""
        outer, self.reading = self.reading, (op.output.name, quantity)
        probe = _PROBE.get()
        carried = None if probe is None else probe[0].get((op.output.name, kept_as or quantity))
        try:
            shift = None if carried is None else crossover.probe(
                carried, op.output.name, kept_as or quantity, probe[1], primitives.of(op).base_counts(op, self.graph))
            # `shifted(None)` changes nothing where no shift is open
            with claim_reads() as reads, captured_regimes() as logged, (
                    shifted(shift) if shift is not None or shifting() else nullcontext()):
                yield
            self.claim_reads[kept_as or quantity, op.output.name] = reads
            if logged:
                # Discharge at this read, before the row and the whole sweep collect its premises.
                if moments := {r.name for _, r in logged if r.name in premises_table.MOMENTS}:
                    fact = measurable.analyse(self.graph).moments.get(op.output.name)
                    if fact in moments:
                        self.moment_decisions.add((fact, op.output.name))
                        logged = [(index, r) for index, r in logged if r.name != fact]
                log_regimes(logged)
                row = (quantity, op.output.name)
                found = self.row_regimes.get(row, ()) + tuple(r for _, r in logged)
                self.row_regimes[row] = tuple(dict.fromkeys(found))
        except NotUniform as error:     # the innermost rule names the read whose answer differs between slices
            error.op = getattr(error, "op", None) or (op.output.name, quantity)
            raise
        finally:
            self.reading = outer

    def regime(self, input_index: int | None, what: str, saturates: bool, gain: Mono) -> None:
        """Checked on the evaluated scales (`Derivation.regimes`, from `build`'s reads)."""

    def issue(self, message: str) -> None:
        if message not in self.issues:
            self.issues.append(message)

    def unsettle(self, why: str) -> None:
        """Record that a fixed point was not reached, as an issue and in `unsettled`."""
        if why not in self.unsettled:
            self.unsettled.append(why)
        self.issue(why)

    @property
    def settled(self) -> bool:
        return not self.unsettled

    def sound(self, x: Mono) -> Mono:          # evaluation reads exact scales
        return x

    def saturate(self, op: Op, x: Mono, cap: Mono) -> Mono:
        return x.min(cap)

    def factor(self, op: Op) -> Mono:
        fixed = op.factor
        return fixed if fixed is not None else self.factors[op.output.name]


# Copy-deviation rounds, and sweeps of the streams' noise, before evaluate reports them unconverged (a growth proved
# constant is extrapolated to it, `_jump`): fixed points with no extracted map. The streams' changes and gradients are
# solved without it (`_sweep_changes`, `_backward`; the gradients' sweeps run on to it where the solve is refused).
MAX_STREAM_ITERATIONS = 200


@_warning_without_core
def evaluate(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions = Assumptions(),
             factors: dict[str, Mono] | None = None, unsettled: bool = False, optimizer=None) -> Derivation:
    """Propagate concrete (sigma, mu) exponents through the graph and check every desideratum.

    Also usable on a hand-written parameterization (e.g. a paper's table) to audit it. Assumptions the graph's structure
    determines (`resolve_assumptions`, and `Assumptions.propagation`: which part of each change is built through a
    weight's transpose, `provenance.derive_propagation`; `Assumptions.grown_starts`) are derived for this
    parameterization unless given. Degenerate reads (`Derivation.degenerate`) are reported among its issues.
    An evaluation whose fixed points are not reached is refused (`Unsettled`); ``unsettled`` returns it as a diagnostic
    (`Derivation.unsettled`, its rows the last iterate's: no prediction). It evaluates `Graph.executed`.
    ``optimizer``: evaluated under its update structure and finished as `derive_for` finishes its derivation (its
    premises, eps sizes and contract, `Derivation.contract`), so `parameterize` and `param_groups` render the audited
    table for it; None: no optimizer's reads, and no contract to execute under.
    """
    if refused := _excluded_derivation(graph, assumptions):
        return refused
    if optimizer is not None and not isinstance(optimizer, Optimizer):
        raise TypeError(f"evaluate takes an engine optimizer descriptor (e.g. tensor_engine.ADAM), not {optimizer!r}")
    supplied = [value for p in scales.values() for value in (p.sigma, p.mu, p.grown) if value is not None]
    if any("" in v.axes for v in (*supplied, *(factors or {}).values())):
        raise DerivationError("scaling axis names must be nonempty for verified comparisons")
    limits = _growth_limits(graph)
    graph = graph.executed()                # a stream start read after its block is its final stream
    given = assumptions.grown_starts is not None
    if optimizer is not None:
        assumptions = _for(graph, optimizer, assumptions)
    # a parameter given no init scale is zero at init (as `_resolved` reads it): the evaluation's zero set, which the
    # refreshes' copy sums read too
    zero = {name: "zero" for name, s in scales.items() if s.sigma is None}
    with claims_computed() as read, _scoped(zero):
        absorption.refresh(graph)
        refresh_use_attrs(graph)
        d = _evaluate(graph, scales, assumptions, factors, unsettled, zero, limits)
        if d.outside_domain is None and not d.unsettled:
            if optimizer is not None:     # as `derive_for` states them
                _read_premises(graph, d, d.assumptions)
            else:
                _report_desiderata(d)
            d.issues.extend(_unresolved_meetings(d))
            if optimizer is not None:
                steps = _row_steps(d, optimizer)
                _returned_premises(graph, d, steps)
                if steps.shifts:    # the step moves the table's slices: refused (`parts.row_steps_mismatch`)
                    d.row_steps = None
                d = _finished_for(d, optimizer, given)
            else:
                _export_premises(d, d.gradient_sized)
    d.claims_read = frozenset(read)       # what its coefficients compute from (`verification`)
    return _disclosed(d)


def _evaluate(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono] | None,
              unsettled: bool, zero: dict[str, str], limits=()) -> Derivation:
    _check_broadcast_means(graph, assumptions)
    assumptions = resolve_assumptions(graph, assumptions)
    _check_averages(graph, assumptions)
    _check_undecided(graph, assumptions)
    _check_copy_sums(graph, assumptions)
    derivation = _evaluated(graph, scales, assumptions, factors, unsettled)
    derivation.evaluated_zero = zero        # its own copy (`_evaluated`)
    if assumptions.grown_starts is None:            # read at the starts' changes until the set of starts settles
        for _ in range(MAX_FIXED_POINT_ITERATIONS):
            starts = _grown_starts(graph, derivation)
            if starts == derivation.assumptions.grown_starts or (not starts and derivation.assumptions.grown_starts
                                                                  is None):
                break
            derivation = _evaluated(graph, scales, replace(assumptions, grown_starts=starts), factors, unsettled)
            derivation.evaluated_zero = zero
        else:
            raise DerivationError(f"the streams read at their start's change did not settle: {starts}")
    derivation.ray_limits = limits
    derivation.issues.extend(derivation.degenerate_issues())
    _report_balls(graph, derivation)
    _post_solve_premises(derivation)        # what its rows rest on at these scales, as a derivation's
    _cancelled_sums(derivation)
    _tied_updates(derivation)
    return derivation


def _report_balls(graph: Graph, derivation: Derivation) -> None:
    """Adds the norm balls' issues and stated (`norm_ball.ball_effects`) to a returned derivation: a report on its final
    scales, never read by the solver's own evaluations."""
    issues, stated = ball_effects(graph, derivation.scales)
    derivation.issues.extend(issues)
    derivation.stated += tuple(stated)


class Unsettled(DerivationError):
    """An evaluation whose fixed points were not reached, refused to a reader of its rows."""

    def __init__(self, unsettled: tuple[str, ...]):
        super().__init__("an evaluation did not settle; no reading is taken off it: " + "; ".join(unsettled))
        self.unsettled = unsettled

    def __reduce__(self):       # rebuilt from its reasons (across processes), not from its message
        return Unsettled, (self.unsettled,)


_Reading = TypeVar("_Reading", Derivation, _EvalContext)


def _settled(d: _Reading, unsettled: bool) -> _Reading:
    """The derivation or sweep, refused unless it settled or the caller checks settledness itself."""
    if not (unsettled or d.settled):
        raise Unsettled(tuple(d.unsettled))
    return d


def _evaluated(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions = Assumptions(),
               factors: dict[str, Mono] | None = None, unsettled: bool = False) -> Derivation:
    """`evaluate` without the degeneracy report, once per inputs within a `rule_memo` scope, each call given a copy.
    Refused where it did not settle (`_settled`) unless ``unsettled``."""
    factors = dict(factors or {})
    held = rule_memo.token(assumptions)
    key = ("evaluated", graph, id(held), rule_memo.scales_key(scales),
           tuple((name, exact_key(m)) for name, m in factors.items()))
    return _settled(_own_copy(rule_memo.once(key, (graph, held), lambda: _evaluation(graph, scales, assumptions,
                                                                                       factors))), unsettled)


_OWN_DEPTH = 2     # container levels `_own_copy` copies: `tests/test_rule_memo.py` checks no mutable one sits below


def _own_copy(d: Derivation) -> Derivation:
    """``d`` with its own mutable containers and parameter results."""
    def copied(value, depth: int):
        if depth == 0:
            return value
        if isinstance(value, list):
            return [copied(v, depth - 1) for v in value]
        if isinstance(value, dict):
            return {k: copied(v, depth - 1) for k, v in value.items()}
        return replace(value) if isinstance(value, ParamResult) else value
    return replace(d, **{f.name: copied(getattr(d, f.name), _OWN_DEPTH) for f in fields(d) if f.init})


def _evaluation(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions,
                factors: dict[str, Mono]) -> Derivation:
    """`_evaluated`'s evaluation: the assumptions resolved, the scales checked and normalised, then evaluated."""
    assumptions = resolve_assumptions(graph, assumptions)
    _check_frozen(graph, {name for name, s in scales.items() if graph.params[name].zero_init or s.sigma is None})
    scales = {name: _scales(graph.params[name], None if graph.params[name].zero_init else s.sigma, s.mu, s.grown)
              for name, s in scales.items()}
    missing = [op.output.name for op in graph.free_scales if op.output.name not in factors]
    if missing:
        raise DerivationError(f"free multipliers need values to evaluate: {missing}")
    return evaluate_with_shares(graph, scales, assumptions, factors)


def evaluate_with_shares(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions,
                         factors: dict[str, Mono]) -> Derivation:
    """`evaluate_resolved` at the built shares its result implies where ``assumptions`` leave them None
    (`_derived_propagation`), returned unsettled as a diagnostic (`Derivation.unsettled`): the caller reads
    `Derivation.settled`."""
    with _scoped({}):
        return _derived_propagation(assumptions, lambda a: evaluate_resolved(graph, scales, a, factors, unsettled=True))


def _scoped(init: dict):
    """The enclosing derivation's zero set, else ``init``, its init provenance read once, not once per forward op."""
    from .provenance import memoized, memoized_state     # cycle: provenance imports solve
    return nullcontext() if memoized_state() is not None else memoized(init)


UNSETTLED_SHARES = "the built shares of the changes "


# a held init keeps its per-axis rules on joint rays (`_solve_rows`' pins), so the solve reads its use's share at the
# share's per-axis product (e.g. min(1, (n/g)^1/4): 1 on n = g, g^-1/4 per axis); the rules are checked at the share
JOINT_READ = f"the held init's per-axis rules under-read it where axes grow together: {WHOLE_CHANGE_READ}"
JOINT_KEPT = ("the held init's rules, solved at its per-axis product, fail no requirement that rests on it by the "
              "engine's dependency closure (`solve.rests_on`) at the share itself")


def under_read(d: Derivation, shares: Propagation) -> dict[str, Verdict]:
    """By use, for each share in ``shares`` of a held init's use above its per-axis product on some ray, its note: a
    pin (`Checked.BOUNDED`, `JOINT_READ`) where a failed requirement of ``d`` (solved at ``shares``) rests on the use's
    change, else kept (`Checked.KEPT`, `JOINT_KEPT`)."""
    above = {}
    for use, share in shares.shares:
        if share is not None and _output_param(d.graph, use) in d.held_inits:
            per_axis = Mono.from_dict({a: share.get(a) for a in share.axes})
            if not share.le(per_axis):
                above[use] = share, per_axis
    if not above:
        return {}
    resting = rests_on(d.graph, {("delta", use): (use,) for use in above}, d.assumptions)
    out = {}
    for use, (share, per_axis) in above.items():
        failed = [v for v in d.violations if use in resting.get(v.dependency(), ())]
        owners = share_owners(d.graph, use)
        with message():
            head = f"built share of {use}: {share}, above its per-axis product {per_axis} on some ray"
            out[use] = (Verdict(Checked.BOUNDED, owners,
                                f"{head}, and the requirement {failed[0].issue!r} resting on it fails: {JOINT_READ}")
                        if failed else Verdict(Checked.KEPT, owners, f"{head}: {JOINT_KEPT}"))
    return out


@rule_memo.scope()
def _derived_propagation(assumptions: Assumptions, step, start: Propagation | None = None, final=None,
                         floated=None, implied=None) -> Derivation:
    """``step(assumptions)`` (an evaluation or a derivation) with `Assumptions.propagation` filled in when it is None: a
    fixed point of the shares each step's result implies (`provenance.derive_propagation`), started from nothing built
    where every contraction's input changes alike with nothing and with the whole change built
    (`Derivation.built_changes`: the map is then monotone, and the ascent reaches the least fixed point at fixed scales;
    ``final``'s ascent from the cheaper step's fixed point, the least above it), else from the whole change built (the operator-norm bound). Any fixed point over-states no size read, on the
    premise `assumptions.NESTED_SHARE`, stated wherever a share is below 1 (`_nested_stated`).

    A use's share and its scales are mutually dependent, so the map can be decreasing and a plain iteration oscillate:
    it then halves the step (exact for exponents' slope -1 pieces), extrapolates its limit, and tries a flat piece's
    value itself. Shares that do not settle are read at the last iterate at or above the shares it implied
    (`_implied_at_most`, stated), else as the whole change built and reported. A use whose own evaluation is past a
    tractability bound (the scale cap, a search budget) is pinned at the whole change built for good
    (`Derivation.capped_shares`, stated: `provenance.capped_share`), the others iterated; so is a share a held init
    under-reads where a failed requirement rests on it (`under_read`). Where the run from nothing built is not a plain
    ascent (a step down, a pin, a restart), the whole change built is run too and the shares decided start-independent
    where both reach the same, else `assumptions.PROPAGATION_START` stated (`_with_start`); a single start (``start``
    given, or nothing built not valid) has no second to compare.
    ``start``: the shares to begin from, with no ascent first. ``final``: the step whose result is returned
    (`derive`'s with its coupled rules), iterated from the cheaper ``step``'s fixed point, else from the same starts.
    ``floated``: a derivation's floated crossed inits (`_couplings`); where there are some and the shares oscillate as
    envelopes, the derivation is refused (`_UnverifiedInits`). ``implied``: the shares a result implies (default
    `provenance.derive_propagation`)."""
    final = final or step
    implied = implied or derive_propagation
    if assumptions.propagation is not None:
        return _nested_stated(final(assumptions), True)

    assumed = {}        # id(shares) -> (shares, the assumptions with them): one object per shares (`rule_memo` keys on it)
    stepped = {}        # (step, the shares' exact key) -> (its result, implied shares): a restarted iteration revisits them
    unread = {}         # final -> a copy of its result at the default shares before `implied` (which can append notes)
    plain = True        # every iterate a plain ascent: each implies shares at or above its own, nothing pinned or restarted
    upper = False       # the last `iterate` returned `bounded`'s upper-bound read, not a fixed point

    def solved(step, current):
        """(``step``'s result at the shares ``current``, the shares it implies or None where it did not settle)."""
        key = step, tuple((use, exact_key(share)) for use, share in current.shares), exact_key(current.default)
        if key not in stepped:
            if id(current) not in assumed:
                assumed[id(current)] = (current, replace(assumptions, propagation=current))
            result = step(assumed[id(current)][1])
            if step is final and key[1:] == ((), ONE):           # the final step at the default shares, exactly
                unread[step] = _own_copy(result)
            stepped[key] = (result, implied(result) if result.settled else None)
        return stepped[key]

    def nothing_built(step):
        """The shares with nothing built through any contraction, where every contraction's input changes as it does
        with the whole change built (the ascent from them then reaches a fixed point, the least only at fixed scales);
        else None."""
        whole, _ = solved(step, Propagation())
        bottom = Propagation(tuple((use, None) for use in whole.built_changes))
        if not whole.settled or bottom == Propagation():
            return None
        try:
            none, _ = solved(step, bottom)
        except ScaleTooComplex:
            return None
        return bottom if none.settled and none.built_changes == whole.built_changes else None

    def iterate(step, shares):
        """(the derivation at the fixed point, None), or (the last derivation, why the shares are not derived)."""
        nonlocal plain, upper
        upper = False
        seen, trail, weight, derivation = [], [], Fraction(1), None
        last = None         # the shares the previous iterate implied
        bound = None        # (the last iterate at or above the shares it implied, not the default's; its derivation)
        evaluations = {}
        pinned = {}     # use -> why: read as the whole change built for good once its evaluation is past a bound
        joint = {}      # use -> its `under_read` pin: read as the whole change built for good

        def evaluate(current):
            nonlocal weight, seen, trail, last, bound, plain
            if current not in evaluations:
                evaluations[current] = solved(step, current)
            result, derived = evaluations[current]
            new = {use: why for use, why in result.capped_shares.items() if use not in pinned}
            if new:         # a new pin changes the map: its earlier iterates are not revisits, nor a damped trail
                pinned.update(new)
                plain = False
                weight, seen, trail, last, bound = Fraction(1), [], [], None, None
            if derived is None:
                return result, None
            return result, unpinned(derived)

        def unpinned(shares):
            return Propagation(tuple((use, s) for use, s in shares.shares if use not in pinned and use not in joint),
                               shares.default)

        def repinned(derivation, at) -> bool:
            """Whether `under_read` pins a share of ``at`` (where ``derivation`` was solved): a new map."""
            nonlocal weight, seen, trail, last, bound, plain
            found = {use: n for use, n in under_read(derivation, at).items() if n.kind is Checked.BOUNDED}
            if found:
                joint.update(found)
                plain = False
                weight, seen, trail, last, bound = Fraction(1), [], [], None, None
            return bool(found)

        def fixed(derivation):
            """A copy of ``derivation`` at the fixed point with its pins (`capped_shares`, `under_read`) and kept
            under-read shares noted (the evaluation, kept in ``evaluations`` or a memo, carries no pin into a retry)."""
            out = _with_issues(derivation, [])
            out.capped_shares = dict(pinned)
            out.under_read = {**under_read(derivation, derivation.assumptions.propagation), **joint}
            pins = [*(capped_share(derivation.graph, use, why) for use, why in pinned.items()),
                    *out.under_read.values()]
            out.joint_optimality_unchecked = [*derivation.joint_optimality_unchecked,
                                              *(n for n in pins if n not in derivation.joint_optimality_unchecked)]
            return out, None

        def bounded():
            """`fixed` at ``bound``, its shares stated an upper bound."""
            nonlocal upper
            upper = True
            at, derivation = bound
            out, _ = fixed(derivation)
            with message():
                note = Verdict(Checked.BOUNDED, None, f"built share of every use: the shares did not settle; at {at} "
                                                      f"they imply at most themselves: {PRE_FIXED_READ}")
            out.joint_optimality_unchecked.append(note)
            return out, None

        for _ in range(MAX_FIXED_POINT_ITERATIONS):
            try:
                derivation, derived = evaluate(shares)
            except ScaleTooComplex as error:
                if shares == Propagation():
                    raise
                return bounded() if bound is not None else (derivation, f"are not derived ({error})")
            if not derivation.settled:               # shares read off an unsettled evaluation would be meaningless
                if shares == Propagation():
                    return derivation, "are not derived: the residual streams did not settle"
                shares, weight, seen, trail = Propagation(), Fraction(1), [], []      # restart from the default reading
                plain = False
                continue
            # not ascending: damping, extrapolation, the flat-piece read and `bounded` all start from such a step
            plain = plain and _implied_at_most(shares, derived)
            try:
                if (derived == shares or shares != Propagation() and _implied_at_most(derived, shares)) and repinned(
                        derivation, shares):
                    shares = unpinned(shares)
                    continue
                if derived == shares:
                    return fixed(derivation)
                if shares != Propagation() and _implied_at_most(derived, shares):
                    bound = shares, derivation
                flat, last = weight != 1 and derived == last, derived
                if flat:        # a flat piece of the map: its value is the fixed point (a new pin there resets `bound`)
                    there, implied_there = evaluate(derived)
                    if implied_there == derived:
                        if not repinned(there, derived):
                            return fixed(there)
                        shares = unpinned(derived)
                        continue
                if derived in seen and weight == 1:      # revisiting a state: oscillating
                    if floated is not None and floated(derivation) and any(
                            is_envelope(share) for p in (shares, derived) for _, share in p.shares):
                        raise _UnverifiedInits("leaves the built shares oscillating between envelopes")
                    weight = Fraction(1, 2)
                    trail = []                           # the damped iterates start here
                seen.append(shares)
                trail.append(shares)
                if weight != 1 and len(trail) >= 3:      # halving converges geometrically: extrapolate the limit, check it
                    limit = extrapolate_propagation(trail)
                    if limit is not None:
                        derivation, at_limit = evaluate(limit)
                        if at_limit == limit:
                            if not repinned(derivation, limit):
                                return fixed(derivation)
                            shares = unpinned(limit)
                            continue
                shares = damp_propagation(shares, derived, weight)
            except ScaleTooComplex as error:
                return bounded() if bound is not None else (derivation, f"are not derived ({error})")
        # the reason names no iterate: where the iteration stopped depends on its path, the whole-change read does not
        return bounded() if bound is not None else (derivation, "did not settle (they cycle)" if weight != 1 else
                                                    f"did not settle (within {MAX_FIXED_POINT_ITERATIONS} iterations)")

    def run(starts):
        """(the derivation, why its shares are not derived or None, the start its shares were reached from or None,
        whether they are `bounded`'s read): ``step`` from the first of ``starts`` it settles from, then ``final`` from
        its fixed point, else from each start."""
        origin = None
        for shares in starts:
            derivation, why = iterate(step, shares)
            if why is None:
                origin = shares
                break
        if step is not final:
            if why is None:          # the returned rules' shares, from the cheaper step's fixed point
                derivation, why = iterate(final, derivation.assumptions.propagation)
            for shares in starts if why is not None else ():
                derivation, why = iterate(final, shares)
                if why is None:
                    origin = shares
                    break
        return derivation, why, origin if why is None else None, upper

    starts = [start]
    if start is None:
        start = Propagation()
        starts = [s for s in (nothing_built(step), start) if s is not None]
    derivation, why, origin, read_upper = run(starts)
    assert not isinstance(derivation, _ShareStep)
    if why is None and not plain and len(starts) == 2 and origin == starts[0]:
        # not a plain ascent from nothing built: no least fixed point is shown, so the whole change built is run too
        try:
            other, other_why, _, other_upper = run(starts[1:])
        except ScaleTooComplex as error:        # past a tractability bound from there: no fixed point to compare
            other, other_why, other_upper = None, f"are not derived ({error})", False
        derivation = _with_start(derivation, other if other_why is None else other_why, read_upper, other_upper)
    if why is None:
        return _nested_stated(derivation, False)
    if derivation is None or derivation.assumptions.propagation != Propagation():
        derivation = unread.pop(final) if final in unread else final(replace(assumptions, propagation=Propagation()))
    return _with_issues(derivation, [f"{UNSETTLED_SHARES}{why}: read as the whole change built (the operator-norm "
                                     f"bound)"])


def start_independent(d, other) -> Passed:
    """Whether ``other`` (the derivation from the whole change built, or why its shares are not derived) has ``d``'s
    shares."""
    return not isinstance(other, str) and other.assumptions.propagation == d.assumptions.propagation


def _with_start(d, other, upper: bool, other_upper: bool):
    """A copy of ``d`` (reached from nothing built) with its shares' start decided (`start_independent`), else
    `propagation_start` stated for the rules resting on the uses where the two starts' shares differ (every
    contraction where the defaults differ or ``other`` reached no shares). ``upper``, ``other_upper``: the shares are
    `bounded`'s upper-bound read, not a fixed point."""
    def reached(shares, bound):
        return f"the upper-bound read {shares}" if bound else f"the fixed point {shares}"

    out = _with_issues(d, [])
    shares = d.assumptions.propagation
    if start_independent(d, other):
        out.decided = (*d.decided, Decided(PROPAGATION_START, Decision.DERIVED,
                                           f"`solve.start_independent`: the iteration reaches {reached(shares, upper)} "
                                           "from nothing built and from the whole change built alike"))
        return out
    whole = other if isinstance(other, str) else other.assumptions.propagation
    if isinstance(other, str) or shares.default != whole.default:
        uses = [op.output.name for op in contractions(d.graph)]
    else:
        uses = sorted({use for p in (shares, whole) for use, _ in p.shares if shares.share(use) != whole.share(use)})
    premise = propagation_start(sorted({_output_param(d.graph, use) for use in uses}), reached(shares, upper),
                                f"its shares {other}" if isinstance(other, str) else reached(whole, other_upper))
    out.stated = (*d.stated, premise)
    out.param_stated = dict(d.param_stated)
    for name in sorted({owner for use in uses for owner in share_owners(d.graph, use)}):
        out.param_stated[name] = (*out.param_stated.get(name, ()), premise)
    return out


def _nested_stated(d, given: bool):
    """``d`` with `assumptions.nested_share` stated where it reads a built share below 1 (a listed use's, or the
    default's at an unlisted contraction; a listed name the graph lacks reads nothing), in `Derivation.stated` and for
    the rules resting on each share (`provenance.share_owners`), replacing a step's own (an inner evaluation read them
    as given); ``d`` itself where it reads none. ``given``: the assumptions gave the shares."""
    shares = d.assumptions.propagation or Propagation()
    listed = {use for use, _ in shares.shares}
    uses = [use for use, share in shares.shares if share is not None and share != ONE and use in d.graph.tensors]
    if shares.default is not None and shares.default != ONE:
        uses += [op.output.name for op in contractions(d.graph) if op.output.name not in listed]
    if not uses:
        return d
    premise = nested_share(sorted({_output_param(d.graph, use) for use in uses}), given)
    def other(stated):
        return tuple(s for s in stated if s.name != NESTED_BUILT_SHARE)
    out = _with_issues(d, [])
    out.stated = (*other(d.stated), premise)
    out.param_stated = {name: other(stated) for name, stated in d.param_stated.items()}
    for name in sorted({owner for use in uses for owner in share_owners(d.graph, use)}):
        out.param_stated[name] = (*out.param_stated.get(name, ()), premise)
    return out


def _implied_at_most(implied: Propagation, shares: Propagation) -> bool:
    """Whether the shares a derivation at ``shares`` implies are at most ``shares``, use by use and on every ray (no
    built part is below every share). Then every size that derivation reads is at least the size reached from no
    change (the sizes are nondecreasing in a share, so by Knaster-Tarski a pre-fixed point of them is at least their
    least fixed point), a fixed point or not."""
    def at_most(a, b) -> bool:
        return a is None or b is not None and a.le(b)
    uses = {use for p in (implied, shares) for use, _ in p.shares}
    return at_most(implied.default, shares.default) and all(at_most(implied.share(u), shares.share(u)) for u in uses)


def _with_issues(derivation, issues: list[str]):
    """A shallow copy of ``derivation`` with ``issues`` added (a fresh list; every other field shared): the one an
    evaluation memo holds stays without them."""
    out = copy.copy(derivation)
    out.issues = derivation.issues + issues
    return out


# the contexts every `_sweep` inside an evaluation returns (`_swept_contexts`): their regimes are its stated ones
_SWEPT: ContextVar[list | None] = ContextVar("_swept", default=None)


@contextmanager
def _swept_contexts():
    """The contexts every `_sweep` run inside returns, so none of their regimes (`_pass`, `_regimes_into`) is dropped:
    read them once the passes on them are done (`_swept_regimes`)."""
    contexts: list = []
    token = _SWEPT.set(contexts)
    try:
        yield contexts
    finally:
        _SWEPT.reset(token)


def _moment_decisions(contexts: list) -> tuple[Decided, ...]:
    found = defaultdict(set)
    for ctx in contexts:
        for premise, out in ctx.moment_decisions:
            found[premise].add(out)
    return tuple(Decided(name, Decision.DERIVED, f"{', '.join(sorted(ops))}: `Cert.moment`", at=tuple(sorted(ops)))
                 for name, ops in sorted(found.items()))


def _swept_regimes(contexts: list) -> tuple:
    return tuple(dict.fromkeys(regime for ctx in contexts for regime in ctx.regimes))


def _swept_row_regimes(contexts: list) -> dict[tuple[str, str], tuple]:
    """By (quantity, output) the regimes its forward or change rule logged in any of ``contexts``."""
    out: dict[tuple[str, str], tuple] = {}
    for ctx in contexts:
        for row, regimes in ctx.row_regimes.items():
            out[row] = tuple(dict.fromkeys(out.get(row, ()) + regimes))
    return out


def _sweep(*args, **kwargs):
    """`_swept`, its context handed to the open `_swept_contexts`."""
    out = _swept(*args, **kwargs)
    if (contexts := _SWEPT.get()) is not None:
        contexts.append(out[0])
    return out


@structural.scope()     # a sweep outside a derivation (a probe, a reading) shares its structural facts too
def _swept(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
           injected: dict[Tensor, Mono] | None = None, forward: dict[str, Mono] | None = None, like=None,
           sweeps: int | None = None, weak: tuple | None = None, ceiling: dict | None = None,
           held: dict | None = None):
    """Forward scales and changes of a parameterization, the residual streams' accumulated changes iterated to their fixed
    point (a stream feeds its own blocks), at the copies' trained deviations (`_trained_deviations`, which the changes
    read where a fixed-sum mixing acts on them), iterated from exact copies up. ``injected``: changes entering at given
    tensors besides the parameters' updates (`provenance.built_parts`). ``forward``: init scales to read instead of
    propagating them (`state`). ``like``: see `_EvalContext`. ``sweeps``: the most rounds (default
    `MAX_STREAM_ITERATIONS`, read at the call; a round's streams are solved without a count, `_sweep_changes`).
    ``held``: tensor -> (forward scale, change per channel) its producer is read at instead of run (`earliest_layer`).
    ``weak``: the unattained parameters and tensors (default `unattained_gradients`). ``ceiling``: streams above their
    least fixed point (`_sweep_changes`). A growth per round proved constant (`_jump`) is extrapolated to the cap.
    Returns the evaluation context (with its issues and deviations), forward scales, changes per channel and the
    streams' changes."""
    sweeps = MAX_STREAM_ITERATIONS if sweeps is None else sweeps
    flows = copies.flows(graph)
    deviations = {(t, f.axis): ONE if t.producer is None else None
                  for f in flows for t in graph.tensors.values() if t.name in f.tensors}

    def round_(deviations, like, checking):
        """(context, forward scales, changes, streams, the next deviations) of one round from ``deviations``."""
        ctx, fwd, change, streams = _sweep_changes(graph, scales, assumptions, factors, injected, deviations, forward,
                                                   like, checking, weak, ceiling, held)
        return ctx, fwd, change, streams, _trained_deviations(graph, flows, fwd, change, scales, ctx, sweeps=sweeps)

    for index in range(sweeps):
        ctx, fwd, change, streams, found = round_(deviations, like, True)
        like = ctx
        if found == deviations:
            return ctx, fwd, change, streams
        before, deviations = deviations, found
        jump = _jump(lambda state: round_(state, like, True), lambda state: round_(state, like, False)[4],
                     before, deviations, index, sweeps)
        if jump is not None:
            growth, (ctx, fwd, change, streams, deviations) = jump
            with message():
                rates = "; ".join(f"{t.name} along {axis} by {g}" for ((t, axis),), g in growth.items())
                ctx.unsettle(f"copy deviations diverge: from round {index + 1} on, each round multiplies {rates} "
                             f"(proved constant: `_constant_growth`); state after the {sweeps}-round cap: "
                             f"{deviations}")
            return ctx, fwd, change, streams
    with message():
        ctx.unsettle(f"copy deviations did not reach a fixed point within {sweeps} rounds; last state: {deviations}")
    return ctx, fwd, change, streams


def _sweep_changes(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
                   injected: dict[Tensor, Mono] | None, deviations: dict, forward: dict[str, Mono] | None = None,
                   like=None, checking: bool = True, weak: tuple | None = None, ceiling: dict | None = None,
                   held: dict | None = None):
    """`_sweep` at fixed copy deviations: the streams' changes from none up to their least fixed point. The sweeps reach
    it within `SOLVE_AFTER` sweeps, or `_least_fixed_point` decides it exactly: the solution, or a derived divergence
    or jump (`fixpoint.Diverges`, `fixpoint.Jumps`), or a refusal (the sweep's map not extractable, the solve past the
    scale cap, a parameter's cell undecided). No sweep count bounds the result: `SOLVE_AFTER` only defers the solve's
    cost. A sweep outgrowing the scale cap raises `ScaleTooComplex` unless the solve settles the streams. Unsolved, the
    context is unsettled with the reason and the last iterate no result: `parameterize` refuses it,
    `provenance.built_parts` reads no share off it. Inside `fixpoint.bounded`, either failure returns the sweep at
    ``ceiling`` instead where that is a pre-fixed point (checked: the sweep returns streams at most it), so above the
    least fixed point, and every change it gives a bound."""
    streams: dict = {}
    before: dict = {}
    if weak is None:
        weak = unattained_gradients(graph, assumptions, {n for n, p in graph.params.items() if p.zero_init})

    def sweep(state, checking):
        return _pass(graph, scales, assumptions, factors, injected, deviations, forward, like, state, weak, checking,
                     held)

    def solved():
        """The sweep's results at the least fixed point (`_least_fixed_point` over every change), or the solve's
        derived divergence or jump or refusal. A cheaper solve of the changes that moved, the others held, filters
        first: its refusal refuses, its solution or derived outcome is discarded (the sweep's monotonicity in the
        held changes is unchecked). The concrete sweep at the solution checks only that it is a fixed point: that it
        is the least rests on the certified extraction (`exponents.free` over rule-set rules) and `fixpoint`'s rules.
        Inside an enclosing proof (`swept`) anything but a solution refuses that proof: a slice could solve."""
        old, current = _leaves(before), _leaves(streams)
        changes = {p for p, v in current.items() if v is not None}
        moving = {p for p in changes if old.get(p) != current[p]}
        bounds = fixpoint.bounds()
        mark = None if bounds is None else len(bounds)
        try:
            if moving != changes:
                try:
                    _least_fixed_point(sweep, streams, moving)
                except (Diverges, Jumps):       # derived with the others held, unchecked monotone in them: the full
                    pass                        # solve decides
                if mark is not None:
                    del bounds[mark:]       # the filter's solution is discarded, so are its bounds
            least = _least_fixed_point(sweep, streams, changes)
            results = sweep(least, checking)
        except (NotUniform, Unsolved, Diverges, Jumps, ScaleTooComplex) as error:    # the last: past the scale cap
            if mark is not None:
                del bounds[mark:]
            if sweeping():
                raise NotUniform(f"the exact least fixed point refused inside a swept step: {error}") from None
            return error
        bounded = mark is not None and len(bounds) > mark      # this solve read a group at its threshold
        _check_solved_streams(least, results[3], bounded)
        return results

    def above(why):
        """The sweep's results at ``ceiling`` inside `fixpoint.bounded`, or None. Sound where the last iterate is below
        it, its sweep is below it and the sweep's map above the iterate's floor is certified monotone
        (`_least_fixed_point` without the solve, in the iterate's changes): the sweeps from the iterate then stay below
        it. A channel without change at the iterate but one in the ceiling is outside that check: refused."""
        if ceiling is None or fixpoint.bounds() is None or not streams or not _below(streams, ceiling):
            return None
        top = _leaves(ceiling)
        if any(top[p] is not None and v is None for p, v in _leaves(streams).items()):
            return None
        try:
            _least_fixed_point(sweep, streams, {p for p, v in _leaves(streams).items() if v is not None}, solve=False)
            results = sweep(ceiling, checking)
        except (NotUniform, Unsolved, ScaleTooComplex):
            return None
        if not _below(results[3], ceiling):
            return None
        with message():
            fixpoint.bounds().append(f"the streams read at the pre-fixed point {ceiling} ({why})")
        return results

    for _ in range(SOLVE_AFTER):
        try:
            ctx, fwd, change, updated = sweep(streams, checking)
        except ScaleTooComplex as error:
            # the cap is the engine's limit, not the map's: no claim that the streams do not settle
            if streams and not isinstance(found := solved(), Exception) or (found := above(f"a sweep: {error}")):
                return found
            raise
        like = ctx
        if updated == streams:
            return ctx, fwd, change, streams
        if ctx.repeats:     # the pass from no change: the next would be this one again
            return ctx, fwd, change, updated
        before, streams = streams, updated
    found = solved()
    if not isinstance(found, Exception):
        return found
    why = _outcome(found)
    if (bound := above(f"the exact solve: {why}")) is not None:
        return bound
    with message():
        issue = f"residual stream changes {why}; last iterate: {streams}"
    ctx.unsettle(issue)
    ctx.unsolved[issue] = _unsolved_streams(found, streams)
    return ctx, fwd, change, streams


def _outcome(error: Exception) -> str:
    """Why the exact solve did not settle the streams: derived (a divergence, a jump) or refused (its reason)."""
    if isinstance(error, Diverges):
        return f"diverge (derived): {error}"
    if isinstance(error, Jumps):
        return f"jump (derived): {error}"
    if isinstance(error, NotUniform):
        op = getattr(error, "op", None)
        where = f"the {op[1]} rule of {op[0]}" if op else "a read outside any rule"
        return f"are refused: the sweep's map is not extractable at {where}: {error}"
    return f"are refused: no exact least fixed point: {error}"


def _least_fixed_point(sweep, streams: dict, solved: set, solve: bool = True) -> dict:
    """The streams' least fixed point above ``streams`` (an iterate: below it) in the changes at the paths ``solved``,
    the others held, solved exactly (``solve`` False: ``streams``, once the map is checked). ``sweep(state, False)``:
    a sweep's results, its certifying context first and the next state last (`_pass`; `_backward`'s gradients).

    Each solved change x_j becomes b_j + s_j, b_j a monomial below x_j (a floor keeps the state a monomial: x_j + s_j
    would carry x_j's pieces through the pass) and s_j an `exponents.free` axis. One sweep of that state (requirements
    off) computes the sweep's map on every state above b at once, as scales over the axes and the s_j, on the premises
    of `_constant_growth` (a read answering differently on some state raises `NotUniform`; requirements only record
    issues; no branch reads a message's text); the map read off is checked monotone (`fixpoint`). With the iterate
    below its sweep (checked: then the sweeps rise from it, above b), the least fixed point above it is, in s = x - b,
    that of s_j = max(x_j - b_j, sweep_j - b_j), solved by `fixpoint.least_fixed_point` or refused (`Unsolved`;
    `NotUniform` from the pass)."""
    current = _leaves(streams)
    solved = sorted(solved, key=str)        # the elimination order: deterministic
    axes = {path: f":free {len(sweeping())}.{i}" for i, path in enumerate(solved)}
    names = {axis: f"s[{' '.join(map(str, path))}]" for path, axis in axes.items()}

    def named(why: str) -> str:
        for axis in sorted(names, key=len, reverse=True):
            why = why.replace(axis, names[axis])
        return why
    base = {path: _floor(current[path]) for path in solved}
    state = _with_leaves(streams, {p: base[p] + Mono.of(**{axes[p]: 1}) for p in solved})
    refused = None      # why the sweep's map is not solved (raised below, outside the renaming of a callee's)
    try:
        with free(axes.values()), rule_memo.suspended():
            swept_ctx, *_, swept_state = sweep(state, False)
        if not swept_ctx.certified_map:
            refused = "the sweep is not the engine's propagation: its map is not certified"
        else:
            mapped = _leaves(swept_state)
            at_iterate = {axes[p]: current[p] - base[p] for p in solved}
            if mapped.keys() != current.keys() or any((mapped[p] is None) != (v is None) for p, v in current.items()):
                refused = "the swept map changes which channels carry a change"
            elif not all(current[p].le(substituted(mapped[p], at_iterate)) for p in solved):
                refused = "the iterate is not below its sweep (the sweep falls along the iterates)"
            else:
                system = {axes[p]: mono_max([current[p] - base[p], mapped[p] - base[p]]) for p in solved}
                if not solve:
                    fixpoint.check_monotone(system)
                    return streams
                bounds = fixpoint.bounds()
                mark = None if bounds is None else len(bounds)
                with free_budget():
                    found = fixpoint._stream_solve(system, base)
    except CertificateValidationError:
        raise
    except (NotUniform, DerivationError) as error:
        why = f"{named(str(error))} (s: a change over its floor {base})"
        if isinstance(error, (Diverges, Jumps, NotUniform)):    # derived, or naming its op: kept, the message renamed
            error.args = (why,)
            if isinstance(error, Diverges):     # the path whose equation diverges
                error.path = next((p for p, axis in axes.items() if axis == error.variable), None)
            raise
        raise Unsolved(why) from error
    if refused is not None:
        raise Unsolved(f"{named(refused)} (s: a change over its floor {base})")
    if mark is not None:
        with message():
            bounds[mark:] = [f"{named(why)} (s: a change over its floor {base})" for why in bounds[mark:]]
    return _with_leaves(streams, {p: base[p] + found[axes[p]] for p in solved})


def _floor(x) -> Mono:
    """A monomial at most ``x`` on every ray: the least power per axis over the monomials of one of its mins."""
    group = x.groups[0] if is_envelope(x) else (x,)
    return Mono.from_dict({a: min(m.get(a) for m in group) for a in set().union(*(m.axes for m in group))})


def _with_leaves(state: dict, values: dict, path: tuple = ()) -> dict:
    """``state`` (a nested dict) with the leaves at the paths of ``values`` replaced."""
    return {key: _with_leaves(value, values, path + (key,)) if isinstance(value, dict)
            else values.get(path + (key,), value) for key, value in state.items()}


def _jump(run, swept_step, before: dict, after: dict, index: int, cap: int):
    """(growth, ``run``'s results at the input of the cap's last step) where step ``index`` (0-based) led from
    ``before`` to ``after`` and `_constant_growth` (tried at ``index`` 1, 2, 4, 8, ...) proves the growth constant:
    then no later step reaches a fixed point, and the extrapolated input is the capped run's exactly. ``run(state)``: a
    step's results, its next state last; ``swept_step``: the next state, requirements off. None where not tried or not
    proved."""
    if index & (index - 1) or not 0 < index < cap - 2:
        return None
    growth = _constant_growth(swept_step, before, after)
    if growth is None:
        return None
    last = _grown(after, growth, cap - 2 - index)
    results = run(last)
    if results[-1] != _grown(last, growth, 1):
        raise RuntimeError(f"the cap's last step leaves the proved growth {growth}: {results[-1]}")
    return growth, results


def _constant_growth(step, before: dict, after: dict) -> dict | None:
    """{leaf: g} where ``after`` (``step(before)``, a nested dict of exponents or None) is ``before`` plus a monomial
    g >= 0 on every ray at each leaf (g != 0 for some, each such leaf a monomial), proved to hold for every later step:
    step(after + t g) = after + (t + 1) g for every real t >= 0. Else None.

    Proof: give each distinct g a fresh axis s_g and step S = after + s_g where it grows by g. Substituting s_g := t g
    maps S to after + t g and commutes with the step's arithmetic, so the step at after + t g computes the substitution
    of each scale it computes at S while both take the same branches. `exponents.swept` makes them: each read of a scale
    carrying an s_g (comparisons, axes, powers, values, hashes, text) answers alike for every t or raises `NotUniform`,
    and envelopes formed from such scales are refused (their representation could differ). Then step(S) = S + g is the
    claim. Premises: the step's requirements, off here, only record issues, and no branch reads an
    `exponents.message`'s text."""
    old, new = _leaves(before), _leaves(after)
    if old.keys() != new.keys() or any((old[k] is None) != (v is None) for k, v in new.items()):
        return None
    try:
        growth = {k: v - old[k] for k, v in new.items() if v is not None}
    except ScaleTooComplex:
        return None
    if not all(is_mono(g) and ONE.le(g) for g in growth.values()):
        return None
    growth = {k: g for k, g in growth.items() if g != ONE}
    if not growth or not all(is_mono(new[k]) for k in growth):
        return None
    # fresh axes when nested in an enclosing proof's step
    axes = {g: f":step {len(sweeping())}.{i}" for i, g in enumerate(dict.fromkeys(growth.values()))}
    swept_state = _grown(after, {k: Mono.of(**{axes[g]: 1}) for k, g in growth.items()}, 1)
    try:
        with swept(axes.values()), rule_memo.suspended():
            stepped = step(swept_state)
    except (NotUniform, DerivationError):
        return None
    return growth if stepped == _grown(swept_state, growth, 1) else None


def _leaves(state: dict, path: tuple = ()) -> dict:
    """{path: exponent or None} of a nested dict's leaves."""
    out = {}
    for key, value in state.items():
        out.update(_leaves(value, path + (key,)) if isinstance(value, dict) else {path + (key,): value})
    return out


def _below(state: dict, bound: dict) -> bool:
    """Whether every leaf of ``state`` is at most ``bound``'s at its path (None: no change, below every one)."""
    a, b = _leaves(state), _leaves(bound)
    return a.keys() == b.keys() and all(x is None or b[p] is not None and x.le(b[p]) for p, x in a.items())


def _check_solved_streams(least: dict, updated: dict, bounded: bool) -> None:
    """Check the concrete sweep at the solution, or at the upper bound if the solve bounded a group."""
    if updated != least and not (bounded and _below(updated, least)):
        with message():
            raise RuntimeError(f"the solved least fixed point {least} is not "
                               f"{'a pre-fixed point' if bounded else 'one'} of the sweep: it returns {updated}")


def _grown(state: dict, growth: dict, times: int, path: tuple = ()) -> dict:
    """``state`` with ``times`` times its growth added to each leaf of ``growth`` (by path)."""
    return {key: _grown(value, growth, times, path + (key,)) if isinstance(value, dict)
            else value + growth[path + (key,)] * times if path + (key,) in growth else value
            for key, value in state.items()}


def _pass(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
          injected, deviations: dict, forward, like, streams: dict, weak: tuple, checking: bool = True,
          held: dict | None = None):
    """One sweep of `_sweep_changes`: (its context, forward scales, changes, the updated streams). ``weak``:
    `unattained_gradients`' parameters and tensors. ``held``: see `_sweep`. ``checking``: whether
    the rules' requirements are imposed (`_Channels.checking`). The context keeps the regimes its forward and change
    readings rest on (`claims.core.regimes_read`), each once: the returned pass's are the evaluation's."""
    ctx = _EvalContext(graph, assumptions, factors, like)
    ctx.obligation_starts = {op: start for op, start in ctx.obligation_starts.items()
                             if held and op.output in held}
    ctx.deviations = deviations
    ctx.weak_params, ctx.unattained = weak
    ctx.checking = checking
    with regimes_read(None) as log:
        out = _propagate(graph, scales, ctx, streams, injected, forward, held)
    ctx.regimes = tuple(dict.fromkeys(regime for _, regime in log))
    ctx.certified_map = bool(freed())     # the engine's propagation ran on free axes, every rule a rule set's
    return (ctx, *out)


@contextmanager
def _regimes_into(ctx):
    """Adds the regimes the readings inside rest on to ``ctx.regimes`` (a pass after `_pass` logged its own)."""
    with regimes_read(None) as log:
        yield
    ctx.regimes = tuple(dict.fromkeys(ctx.regimes + tuple(regime for _, regime in log)))


def _trained_deviations(graph: Graph, flows, fwd: dict, change: dict, scales: dict[str, ParamScales], ctx,
                        sweeps: int | None = None, previous: dict | None = None) -> dict:
    """By (tensor, copy axis) the trained deviation (`copies.deviations` at the init scales and changes within
    ``sweeps``, the per-copy parameters' updates deviating fully); given ``previous`` (such a result's parts,
    ``deviation_parts`` of the context it was found in), one sweep of it from there (`copies.deviation_pass`). The
    parts are kept in ``ctx.deviation_parts``."""
    out, ctx.deviation_parts = {}, {}
    with _regimes_into(ctx):
        for flow in flows:
            updates = {name: scales[name].mu for name in flow.per_copy}
            found = (copies.deviations(graph, flow, fwd, change, scales, updates, ctx, sweeps) if previous is None
                     else copies.deviation_pass(graph, flow, fwd, change, scales, updates, ctx,
                                                {t: v for (t, axis), v in previous.items() if axis == flow.axis}))
            ctx.deviation_parts.update({(t, flow.axis): v for t, v in found.items()})
            out.update({(t, flow.axis): copies.total(v) for t, v in found.items()})
    return out


# Sweeps before the exact solve (`_sweep_changes`, `_backward`): a cost choice (real streams settle within 3; the solve
# costs ~6), no bound on any result.
SOLVE_AFTER = 4


def _activations(assumptions: Assumptions, fwd: dict, change: dict) -> dict:
    """The scales gradients multiply: at "training" scale an activation is as large as it grows (its init scale or its
    change per step, whichever is larger)."""
    if assumptions.gradient_scale == GradientScale.TRAINING:
        return {t: mono_max([fwd[t]] + [v for v in change[t].values() if v is not None]) if t in change else fwd[t]
                for t in fwd}
    return fwd


def evaluate_resolved(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions,
                      factors: dict[str, Mono], unsettled: bool = False, limit: Callable | None = None) -> Derivation:
    """`evaluate` at assumptions already resolved, e.g. a derivation's own with another gradient scale: its shipped
    scales re-read with nothing re-derived and nothing reported. Refused where it did not settle (`_settled`) unless
    ``unsettled``. ``limit``: the limit the gradients' attainment is read in (`_attained_by_order`)."""
    # the zero inits the scales hold; within a derivation, its own (the one its scales were solved at)
    with _scoped({p: "zero" for p, s in scales.items() if s.sigma is None}), _swept_contexts() as swept:
        return _resolved(graph, scales, assumptions, factors, unsettled, limit, swept)


def _resolved(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
              unsettled: bool, limit: Callable | None, swept: list) -> Derivation:
    """``swept``: the contexts of the sweeps run here (`_swept_contexts`): the main one, the refined attained changes',
    each block's earliest layer's; their regimes are stated."""
    ctx, fwd, change, streams = _sweep(graph, scales, assumptions, factors)
    crossovers = _crossovers(graph, ctx, assumptions, fwd)     # before the gradients' deviation runs (`copies`)
    zero = {n for n in graph.params if _zero_init(scales.get(n))}     # the effective init (an init= override too)
    uncapped = graph.factor_interior() | {t for _, t in graph.factor_absorbers(zero).values()}    # (`_build_rows`)
    for t in graph.tensors.values():
        if t.producer is None or _in_stream(t.producer) or t.name in uncapped:
            continue
        for channel, value in change[t].items():
            if value is not None:
                ctx.require_le(value, ONE, f"{t.name} changes by O(1) per step ({channel})", (t.name, "delta"))
    noise = _propagate_noise(graph, scales, ctx, fwd, change) if _noise_channels(graph) else {}
    for name, by_channel in streams.items():
        for value in by_channel.values():
            if value is not None:                # None: nothing changes the stream (e.g. all of it frozen)
                ctx.require_le(value, ONE, f"stream {name} changes by O(1) per step", (name, "delta"))
    own_fractions, own_issues = _own_fractions(graph, fwd, scales, ctx)

    write_means, buffered_means = _mean_scales(graph, fwd, scales, ctx)
    ctx.issues.extend(own_issues.values())
    ctx.issues.extend(issue for op in graph.ops for issue in primitives.of(op).issues(op, assumptions))
    ctx.issues.extend(_across_issues(graph, fwd, assumptions))
    ctx.issues.extend(_buffer_issues(graph, assumptions))

    acts = _activations(assumptions, fwd, change)
    symmetry = _copy_symmetry(graph, ctx, fwd, scales, assumptions)
    adjusted = set()
    grad, _ = _backward(graph, acts, scales, ctx, symmetry=symmetry, adjusted=adjusted)
    solved = ctx.stream_gradients
    params = {}
    geometry = param_geometry(graph)
    seen = read_states(graph, DepthScales(assumptions, {t.name: v for t, v in fwd.items()}, _changes(change), scales,
                                          factors, write_means, buffered_means))
    uses = _param_uses(graph, grad, acts, scales, ctx, seen)
    from .onset import gradient_free, loss_ignored, loss_read, loss_upstream, untrained
    null = set() if symmetry is None else set(graph.params) - set(uses)
    # a reached parameter's uses zero at the copies' symmetric point: at the training scale the symmetry is the trained
    # deviations', so such a use gets no gradient all run (its residue swamped by the live uses); at the init scale the
    # copies may yet break, so it is read with them broken and its exposure checked
    missing = set()
    if symmetry is not None and assumptions.gradient_scale == GradientScale.INIT:
        upstream = loss_upstream(graph) - loss_ignored(graph)
        signed = signed_reads.cancelled(graph)
        missing = {op.output.name for op in graph.ops if op.param is not None and op.param.name in uses
                   and op.output.name not in uses[op.param.name] and not op.attrs.get("parameter_detached")
                   and op not in signed.uses and op.param.name not in signed.shared and op.output.name in upstream}
    broken: set[str] = set()
    alternate_failures = {}
    primary_uses = set(ctx.param_reads)
    if null or missing:
        fallback = _EvalContext(graph, assumptions, factors, like=ctx)
        fallback.deviations = ctx.deviations
        alternate = _backward(graph, acts, scales, fallback)[0]
        # Only null parameters take this gradient. Other uses are consulted for reach, not their scales.
        retained = _param_uses(graph, alternate, acts, scales, fallback, seen, null)
        uses.update(retained)
        ctx.param_reads.update(fallback.param_reads)
        for why in fallback.unsettled:
            ctx.unsettle(why)
        failed = fallback.restricted_failures(ctx, retained)
        alternate_failures = {key: vs for key, vs in failed.items() if key[0] == "param"}
        for name in sorted(missing):
            tensor = graph.tensors[name]
            if alternate[tensor] is not None:
                broken.add(name)
            # Exposure uses reach at this state, not the fallback's parameter-activation magnitude.
            if vs := failed.get(("grad", name)):
                row = ("param", tensor.producer.param.name)
                alternate_failures[row] = _union(alternate_failures.get(row, ()), vs)
    if broken:
        ctx.issues.extend(f"use {use} of a parameter is zero at the copies' symmetric point: read with the copies "
                          "broken, its data exposure checked (they may break in training)" for use in sorted(broken))
    param_grads = {name: mono_max(values.values()) for name, values in uses.items()}
    for key, found in _param_crossovers(graph, ctx).items():
        crossovers[key] = _union(crossovers.get(key, ()), found)
    uncertain = unproven_edges(graph)
    proven = _proven_grads(graph, acts, scales, ctx, symmetry, param_grads, seen, uncertain)
    support = _eps_support(graph, acts, scales, ctx, symmetry, seen, param_grads, proven, uncertain)
    weak = _attained_by_order(graph, grad, uses, acts, scales, ctx, symmetry, zero, seen, limit)
    if weak != (ctx.weak_params, ctx.unattained):       # the attained changes re-read at the refined sets
        refined = _sweep(graph, scales, assumptions, factors, weak=weak)[0]
        previous = set(ctx.violations)
        for violation in refined.violations:
            if violation.rule and violation not in previous:
                ctx.issues.append(violation.issue)
                ctx.violations.append(violation)
        ctx.attained_change, ctx.unattained_change, ctx.attained_own = (
            refined.attained_change, refined.unattained_change, refined.attained_own)
        ctx.weak_params, ctx.unattained = weak
    layers, tensor_layers, missing = _read_earliest(graph, scales, assumptions, factors, fwd, change, solved, seen,
                                                    ctx, grad, param_grads, adjusted=adjusted)
    ctx.issues.extend(missing)
    read, held, free = loss_read(graph), untrained(graph), gradient_free(graph)
    for name, param in graph.params.items():
        if name not in param_grads and name not in free:    # reached only through parts read at none
            ctx.issues.append(f"parameter {name} does not reach the loss" if name not in read else
                              f"parameter {name} reaches the loss only at positions or feature parts it reads none of")
            continue
        if name in held:
            ctx.issues.append(f"parameter {name} gets an identically zero gradient: held at its init (no step)")
        if name in null:
            ctx.issues.append(f"parameter {name}'s gradient is identically zero at the copies' symmetric point "
                              "(`copies`): its rule is the copies-broken reading")
        s = scales[name]
        structure = dict(assumptions.structures).get(name, assumptions.update_alignment)
        params[name] = (ParamResult(param, s.sigma, None, None, geometry[name], structure) if name in free
                        else ParamResult(param, s.sigma, s.mu, param_grads[name], geometry[name], structure,
                                         unproven=name in proven, proven_grad=proven.get(name),
                                         layer_grads=layers.get(name, ()), eps_support=tuple(support.get(name, ()))))
    grown = _grown_maps(graph, assumptions, change)
    ctx.issues.extend(_grown_operator_issues(grown, assumptions))

    def combined(t, channels):
        return mono_max(change[t][c] for c in channels if change[t][c] is not None)

    unsound = _unsound(graph, [v for v in ctx.violations if v.rule], assumptions, primary_uses, ctx)
    for extra in (alternate_failures, ctx.layer_failures):
        for row, violations in extra.items():
            unsound[row] = _union(unsound.get(row, ()), violations)
    ctx.violations.extend(dict.fromkeys(v for vs in ctx.layer_failures.values() for v in vs))
    for v in dict.fromkeys(v for vs in alternate_failures.values() for v in vs):
        ctx.issues.append(v.issue)
        ctx.violations.append(v)
    d = Derivation(graph, assumptions, params, source=graph,
                   forward={t.name: v for t, v in fwd.items()},
                   delta={t.name: combined(t, CHANNELS) for t in graph.tensors.values()}, streams=streams,
                   grown_operators={op.output.name: reading for op, reading in grown},
                   attained_delta=ctx.attained_change, unattained_delta=ctx.unattained_change,
                   attained_own=ctx.attained_own,
                   unattained_grads=(frozenset(ctx.weak_params), frozenset(t.name for t in ctx.unattained)),
                   unattained_cuts=_cut_edges(graph, assumptions, zero),
                   adjusted_consumers=frozenset(adjusted),
                   own={t.name: combined(t, (Channel.SHARED, Channel.LOCAL)) for t in graph.tensors.values()},
                   grad={t.name: v for t, v in grad.items()},
                   gradient_uses=frozenset(use for by in uses.values() for use in by) | broken,
                   tensor_layers=tensor_layers,
                   issues=ctx.issues, violations=tuple(dict.fromkeys(ctx.violations)),
                   unsound=unsound,
                   crossovers=crossovers,
                   assumed=_own_row_notes(graph, own_fractions),
                   own_fractions=own_fractions, write_means=write_means, buffered_means=buffered_means,
                   decided=_latent_decided(graph, assumptions, change, ctx.required) + _moment_decisions(swept),
                   factors=factors,
                   numeric_scales=ctx.numeric_records,
                   row_regimes=_swept_row_regimes(swept),
                   stated=_stated(graph, assumptions, change, ctx.required) + _swept_regimes(swept)
                   + _tied_stated(graph, assumptions)
                   + _copies_stated(assumptions) + _grown_starts_stated(assumptions)
                   + tuple(coherent_copies_stated(c) for c in _stated_copy_sums(graph, assumptions))
                   + crossover.stated(c for cs in crossovers.values() for c in cs),
                   conventions=crossover.conventions(c for cs in crossovers.values() for c in cs),
                   noise={t.name: mono_max(v for by in noise.values() if (v := by[t]) is not None)
                          for t in graph.tensors.values()} if noise else {},
                   deviation={} if symmetry is None else {(t.name, a): v for (t, a), v in symmetry.deviations.items()},
                   scales=scales, evaluated_factors=dict(factors), unsettled=tuple(ctx.unsettled))
    return _settled(d, unsettled)


EARLIEST_LAYER = Stated(
    "earliest-layer reading",
    "a stream block's ops are read at its representative layer (the stream's state over its L blocks) and at its "
    "earliest (O(1) blocks so far: the stream's start and O(1) blocks' writes, a depth stack read over O(1) entries; "
    "the sums over the later blocks' copies unchanged): each parameter's gradient is the larger reading, its eps "
    "sized at the smaller (a parameter the layers share has one gradient, their sum). A layer between them reads "
    "between them: each reading monotone in the blocks so far, a coherent sum over the layers within a log")
# the fewest blocks the earliest layer's reading is claimed from: an O(1) block against the representative's L, which
# fewer blocks do not separate (the AttnRes queries' eps rows measured slope -0.73 .. -1.53 at 2-8 blocks against -2,
# -1.83 .. -2.15 at 8-32; `test_attnres_query_eps_holds_from_eight_blocks` is a strict xfail while those damped rows
# are undetermined)
EARLIEST_DEPTH = 8


def earliest_layer(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
                   fwd: dict, change: dict, grad: dict, streams: dict, seen: dict, forward_at=None,
                   like: _EvalContext | None = None) -> tuple[dict, dict, dict, _EvalContext]:
    """Each stream block's ops (its start's too) read at the block's earliest layer (`EARLIEST_LAYER`,
    `Assumptions.earliest`) with the same rules and scales, every other op held at the representative's ``fwd``,
    ``change``, gradient ``grad`` (a floor: what the later copies send) and state reads ``seen`` (`read_states`), the
    streams at their solved gradients ``streams``: the
    blocks' tensors' gradients by name, each block's reading by parameter of its ops (one copy per layer), the
    combined gradient by parameter used outside it (one gradient, the copies' sum: the earliest copy beside the later
    copies' floor), and a context with the evaluations' issues; a block whose earliest layer gives no reading
    (unsettled, or its forward refused) is unsettled there.
    ``forward_at(assumptions, held)``: the forward scales by name at a state the rules do not propagate to (an onset
    step's, `onset._forward_at`), else propagated. ``like``: the representative's context, whose interval read
    (`_EvalContext.low`) the blocks keep on the tensors they hold at its values; a block's own tensors have no lower
    bound there (their falls are read at the upper order: `_EvalContext.fell`)."""
    from .roles import blocks
    own = set(graph.params) - set(_tied_gradient_gains(graph, assumptions))
    grads, params, combined = {}, {}, {}
    out = _EvalContext(graph, assumptions, factors)
    layers = blocks(graph)
    support = {} if like is None or not layers else _unsound(
        graph, [v for v in like.violations if v.rule], assumptions, (), like)
    for block in layers.values():
        names = tuple(op.output.name for op in (block.stream.producer, *block.ops))
        layered = {op.param.name for op in block.ops if op.param is not None}
        held = {t: (fwd[t], change[t]) for t in fwd if t.producer is not None and t.name not in names}
        a = replace(assumptions, earliest=names)
        try:
            forward = None if forward_at is None else forward_at(a, {t: v for t, (v, _) in held.items()})
        except InvalidState as error:
            out.unsettle(f"at the earliest layer of {block.stream.name}: {error}: no reading taken")
            continue
        seed = None if like is None else _EvalContext(graph, a, factors, like=like)
        if seed is not None:
            seed.low = {t: v for t, v in like.low.items() if t.name not in names}
        ctx, at_fwd, at_change, _ = _sweep(graph, scales, a, factors, forward=forward, held=held, like=seed)
        ctx.held = set(held)
        acts = _activations(a, at_fwd, at_change)
        symmetry = _copy_symmetry(graph, ctx, at_fwd, scales, a)
        floor = {t: g for t, g in grad.items() if t.name not in names}
        at_grad, _ = _backward(graph, acts, scales, ctx, symmetry=symmetry, at=streams, floor=floor)
        prefix = f"at the earliest layer of {block.stream.name}: "
        if ctx.unsettled:
            out.issues.extend(prefix + issue for issue in ctx.issues)
            out.unsettle(f"at the earliest layer of {block.stream.name}: not settled, no reading taken: "
                         + "; ".join(ctx.unsettled))
            continue
        at_scales = DepthScales(a, {t.name: v for t, v in at_fwd.items()}, _changes(at_change), scales, factors,
                                *_mean_scales(graph, at_fwd, scales, ctx))
        inside = {id(op) for op in graph.ops if op.output.name in names}
        at_seen = {key: v for key, v in seen.items() if key[0] not in inside} | {
            key: v for key, v in read_states(graph, at_scales).items() if key[0] in inside}
        uses = _param_uses(graph, at_grad, acts, scales, ctx, at_seen, own)
        out.issues.extend(prefix + issue for issue in ctx.issues)
        violations = [replace(v, issue=prefix + v.issue) for v in ctx.violations if v.rule]
        # Held activations, gradient floors and solved stream seeds carry their representative support.
        inherited = {}
        for (quantity, name), failures in support.items():
            if quantity == "param":
                continue
            t = graph.tensors[name]
            if quantity == "grad":
                if floor.get(t) is None and not (t.producer and _in_stream(t.producer)):
                    continue
            elif t not in held:
                continue
            inherited[quantity, name] = failures
        for row, failures in _unsound(graph, violations, a, ctx.param_reads, ctx, inherited).items():
            if row[0] == "param" or row[0] == "grad" and row[1] in names:
                out.layer_failures[row] = _union(out.layer_failures.get(row, ()), failures)
        grads.update({t.name: g for t, g in at_grad.items() if t.name in names})
        for name, by in uses.items():
            (params if name in layered else combined).setdefault(name, []).append(mono_max(by.values()))
    return grads, params, {name: mono_max(found) for name, found in combined.items()}, out


def _read_earliest(graph: Graph, scales: dict[str, ParamScales], assumptions: Assumptions, factors: dict[str, Mono],
                   fwd: dict, change: dict, solved: dict | None, seen: dict, ctx: _EvalContext, grad: dict,
                   param_grads: dict, forward_at=None, *, adjusted=None) -> tuple[dict, dict, tuple[str, ...]]:
    """``grad`` and ``param_grads`` raised in place to their earliest layers' readings (`earliest_layer` at the
    streams' ``solved`` gradients and the state reads ``seen``), its issues added to ``ctx``: by parameter whose layers
    read it differently (one copy per layer), the representative's gradient then each differing earliest one (a
    parameter of one gradient is raised alone); the same by tensor (None: no representative gradient); why a block
    gave no reading. ``forward_at``: see `earliest_layer`."""
    if solved is None:      # unsettled: nothing is read off it
        return {}, {}, ()
    grads, params, combined, evaluated = earliest_layer(graph, scales, assumptions, factors, fwd, change, grad, solved,
                                                        seen, forward_at, ctx)
    ctx.issues.extend(evaluated.issues)
    ctx.layer_failures.update(evaluated.layer_failures)
    if adjusted is not None:
        # Even an unchanged maximum can hide a tie at the earliest layer.
        adjusted.update(grads)
        if grads:
            upstream = signed_reads.executed_upstream(graph, (graph.tensors[name] for name in grads))
            adjusted.update(t.name for op in upstream for t in op.inputs)
    tensor_layers = {}
    for t in grad:
        if (g := grads.get(t.name)) is None or grad[t] is not None and g.le(grad[t]) and grad[t].le(g):
            continue
        tensor_layers[t.name] = (grad[t], g)
        grad[t] = g if grad[t] is None else mono_max([grad[t], g])
    layers = {}
    for name, found in params.items():
        other = []
        for g in found:         # each reading once, the representative's left out (envelopes compared by scale)
            if not any(g.le(h) and h.le(g) for h in [param_grads.get(name, g), *other]):
                other.append(g)
        if name in param_grads and other:
            layers[name] = (param_grads[name], *other)
            param_grads[name] = mono_max(layers[name])
    for name, g in combined.items():        # one gradient: raised, no reading of its own
        if name in param_grads:
            param_grads[name] = mono_max([param_grads[name], g])
    return layers, tensor_layers, tuple(evaluated.unsettled)


def at_init(scales: dict[str, ParamScales]) -> dict[str, ParamScales]:
    """The parameters as they are at init: no update read, a grown part only where pretrained (frozen, `rules.forward`)."""
    return {name: ParamScales(s.sigma, None, None if s.mu is not None else s.grown) for name, s in scales.items()}


def _copy_symmetry(graph: Graph, ctx: _EvalContext, fwd: dict, scales: dict[str, ParamScales],
                   assumptions: Assumptions):
    """The copies' state the backward pass reads (`copies.Symmetry`), or None without copies: per copy axis the
    deviations at the gradient scale (at the init scales; the trained ones at training scale) of the per-copy parameters'
    random parts and updates (none at init, their updates at training scale, the sweep's own) and the loss's
    invariances of every tensor (`onset.invariances`)."""
    from .onset import invariances            # cycle: onset imports solve
    flows = copies.flows(graph)
    if not flows:
        return None
    init = assumptions.gradient_scale == GradientScale.INIT
    deviations, shown, relative = {}, {}, {}
    for flow in flows:
        updates = {} if init else {name: scales[name].mu for name in flow.per_copy}
        if init:
            ctx.init_deviation = True
            try:
                found = copies.deviations(graph, flow, fwd, {t: NO_CHANGE for t in fwd}, at_init(scales), updates, ctx)
            finally:
                ctx.init_deviation = False
        else:
            found = {t: v for (t, axis), v in ctx.deviation_parts.items() if axis == flow.axis}
        deviations.update({(t, flow.axis): copies.total(v) for t, v in found.items()})
        shown.update({(t, flow.axis): copies.projected(v) for t, v in found.items()})
        for name, random in flow.per_copy.items():
            s = scales[name]
            parts = [v for v in (s.sigma if random else None, updates.get(name)) if v is not None]
            size = [v for v in (s.sigma, None if init else s.grown) if v is not None]
            relative[(name, flow.axis)] = mono_max(parts) - mono_max(size) if parts and size else None
    return copies.Symmetry(flows, deviations, shown, relative, invariances(graph).kinds)


class Lowering(NamedTuple):
    """Edges (id(op), input index) or uses (output names) read at their witnessed part (`bound_types.typed_run`)."""
    unattained: Unattained
    sites: frozenset


def _param_uses(graph: Graph, grad: dict, acts: dict, scales: dict, ctx: _EvalContext, seen: dict,
                names: set[str] | None = None, lower: Lowering | None = None) -> dict:
    """By parameter, the gradient entry scale each of its uses a gradient reaches contributes (by the use's output name;
    a shared parameter sums its uses), for ``names`` (default: all). ``seen``: `read_states`. A use in ``lower`` at its
    witnessed activation (none if none is)."""
    ignored = signed_reads.cancelled(graph)
    uses: dict[str, dict[str, Mono]] = {}
    tied = _tied_gradient_gains(graph, ctx.assumptions)
    shares = mean_shares(graph)         # a share not derived: `USE_POSITIONS` stated, read as one
    for op in graph.ops:
        if (op.param is None or op in ignored.uses or op.param.name in ignored.shared
                or names is not None and op.param.name not in names
                or op.attrs.get("parameter_detached")):
            continue
        g = grad[op.output]
        if g is None:
            ctx.absent_uses.add(op.output.name)
        else:
            xs = [seen.get((id(op), i), acts[t]) for i, t in enumerate(op.inputs)]

            def run(op=op, xs=xs):
                return {0: [_consume(ctx, op, xs, scales[op.param.name], "param_activation", rules.param_activation,
                                     ctx.assumptions, ctx.factor(op) if op.has_factor else ONE, activations=acts)]}
            if lower is not None and op.output.name in lower.sites:
                typed = typed_run(lower.unattained, op, "param_activation", run)
                activation = None if typed is None else mono_max(typed.lo[0])
                if activation is None:
                    continue
            else:
                with claim_reads() as reads:
                    activation = run()[0][0]
                ctx.param_reads[op.output.name] = reads
            share = shares[op.output.name]
            uses.setdefault(op.param.name, {})[op.output.name] = (g + activation + tied.get(op.output.name, ONE)
                                                                  + (ONE if share is None else share))
    return uses


def _param_grads(graph: Graph, grad: dict, acts: dict, scales: dict, ctx: _EvalContext, seen: dict) -> dict[str, Mono]:
    """Each parameter's gradient entry scale (the largest of its uses'). A parameter none of whose uses gets a gradient
    is absent."""
    uses = _param_uses(graph, grad, acts, scales, ctx, seen)
    return {name: mono_max(values.values()) for name, values in uses.items()}


def state(d: Derivation, scales: dict[str, ParamScales], a: Assumptions, forward: dict[str, Mono] | None = None,
          layers: bool = True, forward_at=None, earliest: dict[str, ParamScales] | None = None,
          low: dict[str, Scale] | None = None, fell: dict[str, set[bool]] | None = None,
          attained: dict[str, tuple[Scale, bool]] | None = None, uniform=None) -> tuple[dict, dict, dict, dict]:
    """(change, tensor gradient, parameter gradient, layer readings) scales by name of a training state of ``d``'s
    parameterization under ``a``: a gradient the largest over its stream blocks' layers, with ``layers`` each
    parameter's that read differently (`_read_earliest`, whose violations the derivation reports; refused where a
    block's earliest layer gives no reading; none without ``layers``). ``scales``: each parameter's accumulated update
    as its grown part, the update being taken as mu (None: none; a zero-init parameter with neither is exactly zero).
    ``forward``: the state's forward scales (default ``d``'s; `onset.orders` passes each step's, `forward_scales`),
    ``forward_at`` the same at the earliest layer (`earliest_layer`), whose copies' parameters are at ``earliest``
    (default ``scales``: grown as the representative's). ``low``: by tensor name, a lower bound on its forward the rules
    read it at too (`_corners`; at the earliest layer only where held at the representative's); ``fell`` collects the
    inputs a rule falls in (`_EvalContext.fell`), ``attained`` each tensor's attained change with whether its unattained
    part is none or shown below it (`uncancelled`). Refused with `BoxDiverges` where every issue rests on boxes
    (`_refused`)."""
    forward = d.forward if forward is None else forward
    seed = _EvalContext(d.graph, a, d.evaluated_factors)
    seed.low = {t: low[t.name] for t in d.graph.tensors.values() if (low or {}).get(t.name) is not None}
    seed.fell = fell
    # open: an onset state's regimes reach no derivation's stated list, as `Orders.stated` does not
    ctx, fwd, change, _ = _sweep(d.graph, scales, a, d.evaluated_factors, forward=forward, like=seed)
    if attained is not None:
        attained.update((t, (v, uncancelled(v, ctx.unattained_change.get(t))))
                        for t, v in ctx.attained_change.items() if v is not None)
    acts = _activations(a, fwd, change)
    adjusted = set() if uniform else None
    grad, _ = _backward(d.graph, acts, scales, ctx, adjusted=adjusted)
    seen = read_states(d.graph, DepthScales(a, {t.name: v for t, v in fwd.items()}, _changes(change), scales,
                                            d.evaluated_factors, *_mean_scales(d.graph, fwd, scales, ctx)))
    param_grads = _param_grads(d.graph, grad, acts, scales, ctx, seen)
    if ctx.issues:
        raise _refused(ctx, ctx.issues)
    read = {}
    if layers:          # a step whose earliest layer gives no reading has no smallest reading: refused
        read, _, missing = _read_earliest(d.graph, scales if earliest is None else earliest, a, d.evaluated_factors,
                                          fwd, change, ctx.stream_gradients, seen, ctx, grad, param_grads, forward_at,
                                          adjusted=adjusted)
        if missing or ctx.issues:
            raise _refused(ctx, [*missing, *ctx.issues])
        if uniform:
            _step_consumers(uniform, d, ctx, acts, scales, grad, adjusted)
    return ({t.name: mono_max(v for v in change[t].values() if v is not None) for t in d.graph.tensors.values()},
            {t.name: v for t, v in grad.items()}, param_grads, read)


def _unsolved_streams(error: Exception, streams: dict) -> set[str]:
    """The streams a failed stream solve leaves with no finite state: a derived divergence's own, else all it swept."""
    keys = [error.path[0]] if isinstance(error, Diverges) and error.path else list(streams)
    return {key[0] if isinstance(key, tuple) else key for key in keys}


class BoxDiverges(InvalidState):
    """A training state refused only through ``tensors``' boxes (`_corners`): the interval read has no valid state
    there (`_refused`)."""

    def __init__(self, why: str, tensors: frozenset[str]):
        super().__init__(why)
        self.tensors = tensors


def _refused(ctx: _EvalContext, issues: list[str]) -> InvalidState:
    """`BoxDiverges` where every issue rests on boxes: a requirement or probe failed at one, or a stream solve found no
    finite state through those raising a reading in its streams (else, none doing so, through those off every stream:
    a retry without the first narrows to the second); else `InvalidState`."""
    why = "invalid training state: " + "; ".join(issues)
    tensors = set()
    for issue in issues:
        found = ctx.box_issues.get(issue)
        if found is None and issue in ctx.unsolved:
            found = (frozenset().union(*(ctx.boxed.get(stream, ()) for stream in ctx.unsolved[issue]))
                     or frozenset(ctx.boxed.get(None, ())))
        if not found:
            return InvalidState(why)
        tensors |= found
    return BoxDiverges(why, frozenset(tensors))


def initial_scales(d: Derivation, scales: dict[str, ParamScales]) -> tuple[dict[str, Mono], list[Violation]]:
    """The executed init snapshot, including the obligations of zero writes read at their grown proxies.
    Unlike a literal onset state, a proxy needs the trained start from the same sweep as the value."""
    if not d.assumptions.grown_starts:
        return forward_scales(d, scales, d.assumptions)
    ctx, fwd, *_ = _sweep(d.graph, scales, d.assumptions, d.evaluated_factors)
    failed = _settled(ctx, False).failed_rows()
    return ({t.name: value for t, value in fwd.items()},
            list(dict.fromkeys(v for t in fwd for v in failed.get(("forward", t.name), ()))))


def forward_scales(d: Derivation, scales: dict[str, ParamScales], a: Assumptions,
                   held: dict | None = None) -> tuple[dict[str, Mono], list[Violation]]:
    """Forward scales by name of ``d``'s graph with its parameters at ``scales`` (a zero-init one read at its grown part,
    `claims.LINEAR_ZERO_INIT_GROWN`), propagated by the forward rules alone (`_propagate`'s forward: an update op's
    stream read imposes requirements only), ``held`` tensors read at their given scale (`earliest_layer`), and the
    requirements failing there (the caller reads them at its state; every issue of a forward rule is such a failed
    requirement)."""
    ctx = _EvalContext(d.graph, a, d.evaluated_factors)
    fwd = {t: ONE for t in d.graph.tensors.values() if t.producer is None}
    for op in d.graph.ops:
        if held is not None and op.output in held:
            fwd[op.output] = held[op.output]
            continue
        with ctx.rule(op, "forward"):
            fwd[op.output] = mono_max(_evaluated_forward(d.graph, op, fwd, scales, ctx))
    return {t.name: v for t, v in fwd.items()}, ctx.violations


def path_change(d: Derivation, name: str, path: list[tuple[Op, int]]) -> dict[str, Mono]:
    """Change per step that parameter ``name``'s update alone sets on its output and along ``path`` (ops after it,
    each with the input it is reached through), by tensor name, the largest over the change channels: its op's change
    rule (`rules.delta`) at unchanged inputs, then each path op's on the path input's change alone (every other
    source of change off), every tensor at its trained scale (`Derivation.trained`) and the copies at their trained
    deviations (`state`'s sweep)."""
    a = replace(d.assumptions, gradient_scale=GradientScale.TRAINING)
    # no regime stated: a seeded-escape lint's path, no coefficient read off it
    ctx = _sweep(d.graph, d.scales, a, d.evaluated_factors, forward=d.forward)[0]
    if not ctx.settled:
        raise DerivationError(f"path change of {name}: its training-scale sweep did not settle: "
                              + "; ".join(ctx.unsettled))
    frozen = {p: replace(s, mu=None) for p, s in d.scales.items()}
    through = {id(op): i for op, i in path}
    change: dict[Tensor, dict] = {}
    for op in d.graph.ops:
        own = op.param is not None and op.param.name == name
        if not own and id(op) not in through:
            continue
        param = op.param.name if op.param else None
        # every other source of change off; a ranking read upstream carries the change the path set on it
        operands = rules.operands(op)
        inputs = {t: change.get(t, NO_CHANGE) for t in operands[len(op.inputs):]} | {t: NO_CHANGE for t in op.inputs}
        if not own:
            entering = op.inputs[through[id(op)]]
            inputs[entering] = change[entering]
        terms = _delta_terms(op, [d.trained(t.name) for t in operands], inputs,
                             d.scales[name] if own else frozen.get(param), frozen.get(param), ctx)
        change[op.output] = {c: mono_max(terms[c]) for c in CHANNELS}
    if ctx.issues:
        raise DerivationError("invalid training state: " + "; ".join(ctx.issues))
    return {t.name: mono_max(v for v in c.values() if v is not None) for t, c in change.items()}


def _depth_copy_sums(graph: Graph, a: Assumptions) -> list[CopySum]:
    """`provenance.depth_copy_sums` outside the blocks whose writes are all read as one vector
    (`Assumptions.depth_tied`), whose tied gradients add coherently whatever the sum."""
    tied = set(a.depth_tied or ())
    return [c for c, updates in depth_copy_sums(graph) if not set(updates) <= tied]


def _tied_gradient_gains(graph: Graph, a: Assumptions) -> dict[str, Mono]:
    """Use name -> the gain of the sum over layers of its gradient contributions, for a parameter shared by every layer
    of its block (`provenance.depth_copy_sums`): a CLT sum where they are mean zero, at init or with no training-built
    common part (`CopySum.common`) at the training gradient scale; else coherent (L), identical or an upper bound."""
    free = {c.site for c in _depth_copy_sums(graph, a) if not c.identical and c.bound is None
            and not (c.common and a.gradient_scale == GradientScale.TRAINING)}
    return {c.site: mono_max(rules.sum_gains(c.count, Coherence.INDEPENDENT if c.site in free else Coherence.ALIGNED))
            for c, _ in depth_copy_sums(graph)}


def _buffered_updates(graph: Graph, a: Assumptions) -> list[Op]:
    """The stream updates whose writes are read coherently over depth, whole (`Assumptions.depth_tied`,
    `roles.buffered_writes`) or in part (`_write_means`, `roles.buffered_parts`), only because their per-layer buffers
    are read as coinciding."""
    def compute():
        from . import roles
        tied = set(a.depth_tied or ())
        whole = set(roles.buffered_writes(graph))
        parts = set(roles.buffered_parts(graph)) - tied - whole       # (a whole one left out reads them differing)
        whole &= tied
        return [op for op in graph.ops if op.output.name in whole
                or (op.output.name in parts and _mean_parts(graph, op, a) is not None)]
    return rule_memo.once(("buffered updates", graph, tuple(a.depth_tied or ())), graph, compute)


def _buffer_issues(graph: Graph, a: Assumptions) -> list[NotMaximal]:
    """`_buffered_updates`: their coherent sum bounds the stability rows, maximal only if the values coincide; the
    parameters are those the writes are computed from and those reading the stream they write (their scale sets the
    sum's, and the rows it bounds)."""
    from .roles import depends_on
    out, tied = [], a.depth_tied or ()
    for update in _buffered_updates(graph, a):
        writes = update.inputs[1:]
        params = tuple(dict.fromkeys(o.param.name for o in graph.ops
                                     if o.param is not None and (any(depends_on(w, o.output) for w in writes)
                                                                 or depends_on(o.output, update.output))))
        out.append(NotMaximal(f"{update.output.name}: the per-layer fixed buffers its writes read are read as "
                              "coinciding across blocks (the graph does not hold their values), so the writes (or "
                              "their part read as identical in every block) add coherently over depth (L), the bound "
                              "the stability rows read; a sign-symmetric per-block draw would give sqrt L (an "
                              "attained reading of the sum is stated: "
                              "`per-layer buffers coincide`)", params,
                              "if the buffers' values are a sign-symmetric per-block draw, leave these writes out of "
                              "`Assumptions.depth_tied` (stated: per-layer buffers differ)"
                              if update.output.name in tied else
                              "none in the Assumptions yet: only a part of the writes reads the buffers, and the graph "
                              "does not hold their values"))
    return out


def _buffers_coincide(updates: list[Op]) -> Stated:
    """The coherent sum of `_buffered_updates`' writes read as attained (by a rule dividing by a tensor computed from the
    stream they write, a requested nondegenerate / non-lazy row, or a reading an evaluation cannot see): attained only
    if the buffers' values coincide."""
    return Stated("per-layer buffers coincide",
                  "These writes' per-layer fixed buffers are read as the same in every block, so the writes (or their "
                  "part read as identical in every block) add coherently over depth (L), which a reading may take as "
                  "attained (a divisor computed from the stream, the nondegenerate or non-lazy rows); it is attained "
                  "only if the buffers' values coincide (a sign-symmetric per-block draw gives sqrt L).",
                  at=tuple(op.output.name for op in updates))


def _buffers_attained(d: Derivation, divided: frozenset[str]) -> tuple[Stated, ...]:
    """`_buffers_coincide` where the solve reads the coherent sum as attained: a rule dividing by a tensor computed
    from the stream the buffered updates write (``divided``), or a requested nondegenerate / non-lazy row."""
    from .roles import depends_on
    updates = _buffered_updates(d.graph, d.assumptions)
    divisors = [name for name in divided for op in updates if depends_on(d.graph.tensors[name], op.output)]
    rows = [f for f in ("nondegenerate", "non_lazy") if f in d.assumptions.desiderata]
    return (_buffers_coincide(updates),) if updates and (divisors or rows) else ()


def _tied_stated(graph: Graph, a: Assumptions) -> tuple:
    """What the derivation reads for depth-tied streams and per-layer buffers without deriving it, stated (never
    silently)."""
    from . import roles
    stated = []
    buffered = [n for n in roles.buffered_writes(graph) if n not in (a.depth_tied or ())]
    if buffered:
        stated.append(Stated("per-layer buffers differ", "`Assumptions.depth_tied` leaves out these writes, which "
                             "differ across blocks only through a per-layer fixed buffer (`GraphModel.fixed_buffer`) "
                             "the graph does not hold, so the buffers' part is read as a CLT sum (sqrt L; what is "
                             "identical in every block whatever they hold adds coherently); if their values coincide "
                             "it adds coherently (L) and this reading under-estimates it.", at=tuple(buffered)))
    unproved = {name: why for name, why in roles.unproved_writes(graph).items() if name not in (a.depth_tied or ())}
    if unproved:
        stated.append(Stated("writes mean zero over depth", "A part of these writes carried through a per-block value, "
                             "or added at an upper bound of its scale, is read coherently over depth (L, an upper "
                             "bound); any other part neither identical in every block nor shown mean zero given the "
                             "earlier blocks (a sign-symmetric per-block draw) is read as a CLT sum (sqrt L), though a "
                             "mean it keeps across blocks would add coherently.", at=tuple(unproved),
                             reasons=tuple(f"{name}: {why}" for name, why in unproved.items())))
    stated += [_depth_copy_stated(c, a) for c in _depth_copy_sums(graph, a)]
    names = [n for n in roles.depth_tied_streams(graph) if a.depth_tied]
    if names:
        stated.append(Stated("depth-tied blocks", "These streams' layers share every weight, and their inputs "
                             "are taken as near-identical (the stream is dominated by what precedes the blocks' "
                             "writes), so the branch outputs at init, the propagated and rotated changes and the tied "
                             "weights' gradient contributions are read as coherent sums over depth (L, not sqrt L: "
                             "claims.RESIDUAL_DEPTH_SUMS' worst case); how near-identical the inputs are is not "
                             "derived.", at=tuple(names)))
    return tuple(stated)


COPY_COMMON_PREFIX = "common part of copy sum at "


def _copy_stated(site: str) -> Stated:
    """The training-built mean a sum over copies read as coherent rests on (`provenance.copy_common`), per sum."""
    return Stated(f"{COPY_COMMON_PREFIX}{site}",
                  "the copies' gradients' mean (zero at init where a readout reads them, `provenance.copy_sums`) is "
                  "taken nonzero once a trainable weight on or after their consumers has moved (its update, built "
                  "from the copies' values, gives the downstream gradient a part common to them; measured in "
                  "experiments/copy_gradient.py), so "
                  "the sum is read as coherent at the training gradient scale; necessary, not sufficient: the mean's "
                  f"size is not derived{UPPER_BOUND_MEAN}")


def _copies_stated(a: Assumptions) -> tuple:
    """`_copy_stated` for each sum over copies the derivation reads as coherent (never silently)."""
    return tuple(_copy_stated(site) for site in a.copy_common or ())


def _depth_copy_stated(c: CopySum, a: Assumptions) -> Stated:
    """How the L layers' gradient contributions of a depth-tied use (`_depth_copy_sums`) are summed, and why."""
    if c.bound is not None:
        return coherent_copies_stated(c)
    if c.identical:
        return Stated("identical depth copies", "Every layer's use reads the same inputs and a Jacobian to its write "
                      "the same in every layer, and the stream's cotangent at every write shares the part the identity "
                      "path carries from the loss: the L gradient contributions add coherently (L).", at=(c.site,))
    if c.common and a.gradient_scale == GradientScale.TRAINING:
        return Stated("common part of depth copies", "Each layer's gradient contribution, mean zero at init through "
                      "its layer's own draws or zero parameters, gains a part common to every layer once one of those "
                      "trains (its update is built from the cotangent every layer shares): read coherent (L) at the "
                      "training gradient scale, an upper bound (the part's size is not derived).", at=(c.site,))
    return Stated("independent depth copies", "The L layers' gradient contributions, each mean zero (through its "
                  "layer's own draws, none of them trained, or fresh noise), are read as uncorrelated: a CLT sum "
                  "(sqrt L), exact in the width limit only (finite width leaves correlations through the shared "
                  "stream).", at=(c.site,))


def _tied_sources_stated(graph: Graph, d: Derivation, optimizer, geometry) -> dict[str, tuple[Stated, ...]]:
    """A depth sum read as a CLT sum at the training scale whose copies are computed from a trained depth-tied
    parameter q (`CopySum.tied`): q's update eta S^e, S its gradient summed over the layers (~ sqrt L) and e its step's
    gradient degree (`Optimizer.homogeneity_for`), builds sum_l dq T_l ~ eta S^(e+1) ~ L^((e+1)/2) at an eta not
    growing with depth: at most the CLT sum for e <= 0 (stated), above it otherwise or with no one degree (not
    derived)."""
    if d.assumptions.gradient_scale != GradientScale.TRAINING:
        return {}
    result: dict[str, tuple[Stated, ...]] = {}
    for c, _ in depth_copy_sums(graph):
        if not c.tied or c.identical or c.common or c.bound is not None:
            continue
        name = graph.tensors[c.site].producer.param.name
        degrees = {q: optimizer.homogeneity_for(graph.params[q], geometry[q]) for q in c.tied}
        above = [q for q, h in degrees.items() if h is None or h.gradient > 0]
        if above:
            d.issues.append(NotDerived(
                f"unresolved: {name}'s depth sum at {c.site}: the depth-tied {', '.join(above)} it is computed from "
                "steps at a gradient degree above 0, or at none (a manifold step or a non-homogeneous update), so its "
                "update's part over the layers is not shown at most the CLT sum's (premise: a depth-tied source's "
                "step of gradient degree at most 0)", (name,)))
        else:
            result[name] = result.get(name, ()) + (Stated(
                f"depth-tied source of degree at most 0 at {c.site}", "Each depth-tied source's update part over the "
                "layers is at most the CLT sum's (sqrt L), given its lr does not grow with depth and its own gradient "
                "sums the layers' as a CLT sum.", at=tuple(degrees),
                reasons=tuple(f"{q}: gradient degree {h.gradient}" for q, h in degrees.items())),)
    return result


def _stated_copy_sums(graph: Graph, a: Assumptions) -> list[CopySum]:
    """The expands' and uses' members' sums over copies ``a`` reads coherent as a bound (`provenance.bounded_copy_sums`; a parameter
    use's bound is its broadcast mean's statement, `_broadcast_param_stated`)."""
    return [c for c in bounded_copy_sums(graph, a) if sum_kind(graph, c) != "use"]


def _coherent_copies_param_stated(graph: Graph, a: Assumptions) -> dict[str, tuple[Stated, ...]]:
    """`provenance.coherent_copies_stated` for each parameter whose gradient reads such a sum
    (`provenance.copy_sum_readers`), or sums its uses over depth at an upper bound (`_depth_copy_sums`: a derived bound,
    or a training-built common part read coherent): its gradient, and the lr or eps sized from it, rest on the bound."""
    result: dict[str, tuple[Stated, ...]] = {}
    for c in _stated_copy_sums(graph, a):
        for name in copy_sum_readers(graph, c.site, c.members):
            result[name] = result.get(name, ()) + (coherent_copies_stated(c),)
    for c in _depth_copy_sums(graph, a):
        if c.bound is not None or c.common and a.gradient_scale == GradientScale.TRAINING:
            name = graph.tensors[c.site].producer.param.name
            result[name] = result.get(name, ()) + (_depth_copy_stated(c, a),)
    return result


def _copy_param_stated(d: Derivation) -> dict[str, tuple[Stated, ...]]:
    """`_copy_stated` for each trained parameter whose training-scale gradient the coherent reading of a copy sum sets:
    its gradient's order changes when that sum alone is read as independent (CLT). One evaluation per such sum; none
    off an unsettled derivation, and every trained parameter where that reading does not settle (`Unsettled`) or
    outgrows the scale cap (its message an issue of ``d``)."""
    a = d.assumptions
    result: dict[str, tuple[Stated, ...]] = {}
    if a.gradient_scale == GradientScale.INIT or not d.settled:
        return result
    for site in a.copy_common or ():
        alone = replace(a, copy_common=tuple(s for s in a.copy_common if s != site))
        try:
            evaluated = evaluate_resolved(d.graph, d.scales, alone, d.evaluated_factors, unsettled=True)
            unread, without = not evaluated.settled, evaluated.params
        except ScaleTooComplex as error:
            unread, without = True, d.params
            d.issues.append(f"{_copy_stated(site).name}: the reading without it was refused ({error}): stated for "
                            "every trained parameter")
        for name in sorted(n for n, r in d.params.items()
                           if n in without and (unread or without[n].grad != r.grad)):
            result[name] = result.get(name, ()) + (_copy_stated(site),)
    return result


def _check_sign_positions(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses a sign step on a trained matrix use whose P_eff is the min of two incomparable powers
    (`defn.bases.refreshed_positions`' ``incomparable``): claims.SIGN_UPDATE_COHERENCE reads one; no other structure reads
    P_eff."""
    for op in graph.ops:
        if ("incomparable" in op.attrs and op.param.trainable
                and rules.param_structure(op, assumptions) == Structure.SIGN):
            raise DerivationError(f"{op.output.name}: {op.attrs['incomparable']} are incomparable: a sign step's "
                                  "P_eff, their min, is no one power")


def _check_copy_sums(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses resolved ``assumptions`` reading below coherent at init a sum over copies derived identical or a
    ``bound`` (`provenance.copy_sums`): an expand's left out of `init_coherent`, a use's broadcast mean below Theta(1)
    (a structural zero or a ray's carried mean excepted). Members' sums are read from the derivation alone."""
    means = dict(assumptions.broadcast_means or ())
    ignored = {name for name, mean in broadcast_parameter_means(graph) if mean.exponent is None} | {
        name for name, mean in means.items() if mean.carried}
    if left := [c for c in copy_sums(graph) if (c.bound or c.identical) and not c.members and c.site not in ignored
                and not (reads_copies_coherent(graph, c, assumptions)
                         and (c.site not in means or ONE.le(means[c.site].exponent)))]:
        why = left[0].bound or f"{left[0].site}: its copies are identical (nothing separates them)"
        raise CoherentCopySum(f"{why}; the assumptions leave it out or read it below Theta(1) (leave init_coherent / "
                              "broadcast_means None to read it coherent)",
                              frozenset().union(*(copy_sum_readers(graph, c.site) for c in left)))


def _check_averages(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses resolved ``assumptions`` whose `init_coherent` leaves out the averaged count of an average over a growing
    count whose operands meet at init: the rules would read independent terms, which have no exponent rule there.
    Derivations and `evaluate` check it on their own graph (not on the solver's projections along a ray,
    `Graph.along`)."""
    left_out = sorted(set(coherent_averages(graph)) - set(rules.coherent_average_names(assumptions)))
    if left_out:
        raise DerivationError(f"init_coherent leaves out the averaged count of {left_out}, averages over a growing "
                              "count whose operands meet at init: their independent reading has no exponent rule "
                              "(leave init_coherent None to derive the coherent one)")


def _check_undecided(graph: Graph, assumptions: Assumptions) -> None:
    """Refuses resolved ``assumptions`` whose `init_coherent` reads a sum nothing decides (`provenance.undecided_sums`)
    CLT along some of its dims, an explicit ``init_coherent=()`` included: nothing licenses it (`UNDECIDED_SUMS`)."""
    entries = _entries(graph, assumptions)
    left_out = sorted(f"{name} along {', '.join(dims)}" for name, dims in undecided_sums(graph).items()
                      if Counter(dims) - entries.get(graph.tensors[name].source, Counter()))
    if left_out:
        raise DerivationError(f"init_coherent reads {left_out} CLT, sums nothing decides: no premise licenses it "
                              "(leave init_coherent None to read them coherent)")


def _grown_starts_stated(a: Assumptions) -> tuple:
    """What the derivation reads for the streams whose start outgrows its init (`Assumptions.grown_starts`), stated."""
    if not a.grown_starts:
        return ()
    return (Stated("streams read at their start's change",
                   "Each stream's zero-init writes are bounded over depth against max(init, its start's change); the "
                   "change overtakes the init only above a crossover width set by the base lr.",
                   at=tuple(a.grown_starts)),)


def _grown_starts_off(streams: tuple[str, ...]) -> Stated:
    """The streams `derive_for` does not read at their start's change because some step grows with the gradient."""
    return Stated("streams not read at their start's change",
                  "A step growing with the gradient is sized by the run's largest gradient (`onset.peak_gradients`), "
                  "not derived with a vanishing start read at its change, so each stream's zero-init writes keep the "
                  "init bound: not derived, non-maximal after the first step.", at=tuple(streams))


def _grown_maps(graph: Graph, a: Assumptions, change: dict[Tensor, dict]) -> list[tuple[Op, tuple[Stated, ...] | None]]:
    """The trained matrix uses in a growing stream's branches whose grown part acts on a propagated stream change (the
    maps `GROWN_MAP_NEAR_IDENTITY` is about), each with its update operator's reading (`rules.grown_operator`). A flat
    reading below the Frobenius ceiling fan_in rests on its counted rank (`calculus.flat_rank_premise`) and the
    descriptor's spectrum premises (`_descriptor_operators`); at the ceiling (claims.NORMALIZED_UPDATE_OPERATOR: any
    normalised step, any rank) on nothing."""
    from .primitives.linear import read_fans
    branches = [t for op in _growing_updates(graph) if change[op.output][Channel.PROP_GROWN] is not None
                for t in op.inputs[1:]]
    out = []
    for op in Graph.upstream_ops(tuple(branches)):
        x = op.inputs[0] if op.inputs else None
        if (op.param is None or not op.param.trainable or not op.param.is_matrix or not primitives.of(op).applies_matrix(op)
                or x not in change or change[x][Channel.PROP] is None and change[x][Channel.PROP_GROWN] is None):
            continue
        (fi, fo), how, rank = read_fans(op), rules.param_structure(op, a), rules.update_rank(op, a)
        reading = rules.grown_operator(fi, fo, how)
        if reading == () and how == Structure.FLAT and not _at_ceiling(fi, fo, how, rank):
            reading = _flat_rank_reading(graph, op, rank)
        out.append((op, reading))
    return out


def _at_ceiling(fi: Mono, fo: Mono, how, rank) -> bool:
    """Whether a use's tested gain (P_eff = fan_in) reaches the Frobenius ceiling fan_in, which bounds every normalised
    step's RMS operator norm (claims.NORMALIZED_UPDATE_OPERATOR)."""
    return fi.le(mono_max(rules.update_gains(fi, fo, how, positions=fi, rank=rank)))


def _flat_rank_reading(graph: Graph, op: Op, rank) -> tuple[Stated, ...]:
    """What a flat use's counted rank rests on: `calculus.flat_rank_premise`, where a rank marked read
    (`ExactRank.read`) is evidence only as this graph's own reading (`read_rank`, its premises stated); one the graph
    does not read is a declared rank."""
    if isinstance(rank, ExactRank) and rank.read:
        try:
            reading = read_rank(param_geometry(graph)[op.param.name], None)
        except DerivationError:     # no reading here (unknown base sizes): the rank is only declared
            reading = None
        # unlifted here, a single term reads "one"; the transform's lag lift reads it ExactRank(ONE)
        if reading is not None and rank in (reading.rank, ExactRank(ONE) if reading.rank == "one" else None):
            return reading.stated
        rank = ExactRank(rank.r)
    premise = flat_rank_premise(rank)
    return () if premise is None else (premise,)


def _grown_operator_issues(grown: list[tuple[Op, tuple[Stated, ...] | None]], a: Assumptions) -> list[str]:
    """The grown maps (`_grown_maps`) whose tested gain is refuted as their operator scale: the forced response is not
    certified."""
    return [f"{op.output.name}: its {rules.param_structure(op, a)} update's RMS operator norm outgrows its tested gain "
            "(claims.NORMALIZED_UPDATE_OPERATOR's floor), so `grown-map near identity` at that gain is false and the "
            "stream's grown-map response is not certified" for op, reading in grown if reading is None]


def _diluted_reads(graph: Graph, assumptions: Assumptions) -> tuple[Stated, ...]:
    """`DILUTED_READS` for the contractions read CLT along a dim only a diluted read leaves CLT, where their
    ``init_coherent`` entry is the derived one (a supplied entry other than it is the user's reading)."""
    supplied = _entries(graph, assumptions)
    sites = [(c.op, f"along {', '.join(d.name for d in c.diluted)}") for c in init_coherence(graph) if c.diluted
             and supplied.get(graph.tensors[c.op].source, Counter()) == Counter(d.name for d in c.coherent)]
    return (stated_for(DILUTED_READS, sites),) if sites else ()


def _undecided_reads(graph: Graph, assumptions: Assumptions) -> tuple[Stated, ...]:
    """`UNDECIDED_SUMS` for the sums nothing decides (`provenance.undecided_sums`) where the ``init_coherent`` entry is
    the derived one (a supplied entry other than it is the user's reading)."""
    derived, entries = coherent_at_init(graph), _entries(graph, assumptions)
    sums = {name: dims for name, dims in undecided_sums(graph).items()
            if entries.get(graph.tensors[name].source, Counter()) == Counter(derived.get(name, ()))}
    return (replace(UNDECIDED_SUMS, at=tuple(sums), reasons=tuple(f"{name}: along {', '.join(dims)}"
                                                                   for name, dims in sums.items())),) if sums else ()


def _clt_premises(graph: Graph, assumptions: Assumptions) -> tuple[Stated, ...]:
    """The premises of the decisions that read a sum CLT (`provenance.premised_sums`), where ``init_coherent`` leaves
    one of those dims CLT."""
    entries = _entries(graph, assumptions)
    return tuple(premise for name, (dims, premises) in premised_sums(graph).items()
                 if Counter(dims) - entries.get(graph.tensors[name].source, Counter()) for premise in premises)


def _entries(graph: Graph, assumptions: Assumptions) -> dict:
    """Resolved ``init_coherent`` as each output's source -> its dims (`Counter`, the averaged count aside)."""
    return {output.source: Counter(name for name in dims if name != AVERAGED)
            for output, dims in assumptions.init_coherent}


def _stated(graph: Graph, assumptions: Assumptions, change: dict[Tensor, dict], required: dict) -> tuple:
    """The stated assumptions of the graph (`Graph.stated`), each once, then those the ops reading correlated operands
    as independent rest on (`provenance.correlated_operands`); an op's own (`Primitive.stated`) are stated where its
    rows read them (`_export_premises`). ``required``: the requirements each rule applied and met
    (`_EvalContext.required`)."""
    copied = (copies.COPY_DEVIATION, copies.CENTERED_BUILT) if copies.flows(graph) else ()
    stated = [*graph.stated, *copied, *correlated_operands(graph)[1], *overlap_premises(graph, assumptions),
              *entrywise_cones.stated(summed_cones(graph, assumptions)[1]),
              *((stated_for(COHERENT_AVERAGE, [(name, None) for name in read]),)
                if (read := rules.coherent_average_names(assumptions)) else ()),
              *_diluted_reads(graph, assumptions),
              *_undecided_reads(graph, assumptions), *_clt_premises(graph, assumptions),
              *(s for op in graph.ops for read in primitives.of(op).regime_reads(op) for s in read.assumes)]
    if any(op.param is not None and op.param.is_matrix for op in graph.ops):
        stated.append(PROJECTION_MOMENTS)
    growing = _growing_updates(graph)
    if any(change[op.output][Channel.PROP] is not None for op in growing):
        stated.append(DEPTH_COHERENCE)
    if any(term is not None for op in growing for term in change[op.output].values()):     # the stream changes
        stated.append(TRAINED_DEPTH_COHERENCE if assumptions.depth_coherence == Coherence.ALIGNED
                      else ASSERTED_DEPTH_COHERENCE)
    built, behind = _gated_reads(graph)
    if built:
        stated.append(BUILT_READ_COHERENCE)
    if behind:
        stated.append(RANDOM_READER_CLT)
    grown = [op for op in growing if change[op.output][Channel.PROP_GROWN] is not None]
    if grown:
        stated.append(GROWN_MAP_NEAR_IDENTITY)
    if unchecked := [op.output.name for op in grown if not _bounds_grown_response(op, required)]:
        stated.append(_grown_response_unchecked(unchecked))
    # Reliance is not tracked per desideratum row: any requested desideratum on a growing stream with a grown term.
    if assumptions.desiderata and grown:
        stated.append(GROWN_MAP_ATTAINMENT)
    # an evaluation does not see which readings take the buffered writes' coherent sum as attained: any may
    if buffered := _buffered_updates(graph, assumptions):
        stated.append(_buffers_coincide(buffered))
    if below := index_maps.uncertified_builds(graph, _branched(graph)):
        stated.append(_built_below_certified(below))
    if index_maps.rests_on_fitted(graph, _branched(graph)):
        stated.append(BLOCKS_FIT)
    if index_maps.rests_on_counts(graph, _branched(graph)):
        stated.append(EXTENTS_AT_LEAST_ONE)
    return tuple(dict.fromkeys(stated))


def _growing_updates(graph: Graph) -> list[Op]:
    """The stream updates whose stream's depth sum grows."""
    return [op for op in graph.ops if op.stream_role == "update"
            and rules.sum_grows(primitives.of(start := graph.stream_of(op.output).producer).stream_depth(start))]


def _latent_decided(graph: Graph, a: Assumptions, change: dict[Tensor, dict], required: dict) -> tuple[Decided, ...]:
    """The obligations decided in place of `grown response unchecked` (its near-identity row applied,
    `_bounds_grown_response`) and of `per-layer buffers differ` (the coherent bound read, `_buffer_issues`)."""
    applied = [op.output.name for op in _growing_updates(graph)
               if change[op.output][Channel.PROP_GROWN] is not None and _bounds_grown_response(op, required)]
    bounded = [op.output.name for op in _buffered_updates(graph, a)]
    return (((Decided("grown response unchecked", Decision.DERIVED, f"{', '.join(applied)}: the near-identity row "
                      "(per-block grown action at most L^-1 of the incoming change) applied"),) if applied else ())
            + ((Decided("per-layer buffers differ", Decision.BOUNDED, f"{', '.join(bounded)}: the buffers read as "
                        "coinciding, the coherent bound, reported NotMaximal"),) if bounded else ()))


def _near_identity_checks(op: Op) -> set[str]:
    """The requirements of the stream update's change rule that bound what it adds by its incoming stream change (a
    `Require` against ``Change(0)``: the per-block grown action at most L^-1 relative to it, `GROWN_MAP_NEAR_IDENTITY`)."""
    from .rulelang import Change, Require, walk
    rule_set = primitives.of(op).rule_set
    return set() if rule_set is None else {
        node.why.format(kind=op.kind, name=op.output.name) for node in walk(rule_set.delta)
        if isinstance(node, Require) and isinstance(node.bound, Change) and node.bound.index == 0}


def _bounds_grown_response(op: Op, required: dict) -> bool:
    """Whether the stream update's change rule met (``required``, `_EvalContext.required`) a near-identity check
    (`_near_identity_checks`)."""
    return bool(_near_identity_checks(op) & required.get((op.output.name, "delta"), set()))


def _built_below_certified(below: tuple) -> Stated:
    """Traced builds whose free counts may lie below the lengths the certain reads hold from."""
    return Stated("build below certified reads",
                  "A traced build's free count may lie below the length from which the positions the loss certainly "
                  "reads hold (`index_maps.uncertified_builds`): there the rules read the longer builds' reads.",
                  at=tuple(dict.fromkeys(leaf for leaf, _, _ in below)),
                  reasons=tuple(f"{leaf}: built {'not recorded' if built is None else built} (from {start})"
                                for leaf, built, start in below))


def _grown_response_unchecked(updates: list[str]) -> Stated:
    """The stream updates whose change rule sums the blocks' grown-map changes with no near-identity check."""
    return Stated("grown response unchecked",
                  "The update sums its blocks' grown-map changes over depth with no applied check that each block's "
                  "action is at most L^-1 of the incoming stream change, so their compounded response is assumed "
                  "within that reading (a depth stack's uniform mixture compounds a per-entry action a relative to "
                  "the incoming change as L^(a - 1): bounded only for a <= 1).", at=tuple(updates))


def _eps_crossovers(graph: Graph, fwd: dict[Tensor, Mono]) -> dict[tuple[str, str], tuple[Crossover, ...]]:
    """At the forward row of each op with a floored divisor (`Primitive.eps_moment`), along each axis its moment's init
    scale moves on: the ratio where the moment, from its declared base value (`primitives.base.declared_base`), meets
    eps and the branch the rules read (`primitives.base.floor_bound`) changes, on whichever side of the base the moment
    moves toward eps: the eps-free branch holds below it for a falling moment and above it (an onset, below the base
    when the base is above eps) for a growing one; the floor-bound one below it for a growing moment and above it for
    a falling one. Its location is derived only where the base value bounds the
    moment on the side that makes it conservative (the eps-free branch: exact or a lower bound; the floor-bound one:
    exact or an upper bound); a base value not derived (`UNIT`) or bounded the other way leaves it unknown (None). It
    is read only over the interval where every upstream divisor's reading holds (`_inside`; outside it the moment
    moves at another order). A moment of exponent 0 has none: both branches share the exponents. Read at init: an
    input's change adds to the moment. Fields resting on a crossover are undetermined on its far side
    (`parameterization.PastCrossover`)."""
    out = {}
    supported: dict[Tensor, dict[str, Interval]] = {}     # by axis, where every upstream divisor's reading holds
    premised: dict[Tensor, dict[str, tuple[Stated, ...]]] = {}  # by axis, the premises those readings rest on
    moments: dict[Tensor, tuple[BaseCount, ...]] = {}     # the upstream divisors' moments that region is read from
    for op in graph.ops:
        upstream = _intersected([supported.get(t, {}) for t in op.inputs])
        supported[op.output] = upstream
        inherited = {axis: tuple(dict.fromkeys(s for t in op.inputs for s in premised.get(t, {}).get(axis, ())))
                     for axis in {axis for t in op.inputs for axis in premised.get(t, {})}}
        premised[op.output] = inherited
        upstream_moments = tuple(dict.fromkeys(m for t in op.inputs for m in moments.get(t, ())))
        moments[op.output] = upstream_moments
        primitive = primitives.of(op)
        if primitive.eps_moment(op, [fwd[t] for t in op.inputs], [None] * len(op.inputs)) is None:
            continue        # no floored divisor (whatever its bases): no base value read
        moment, eps, side = primitive.eps_moment(op, [fwd[t] for t in op.inputs],
                                                 [declared_base(t, graph) for t in op.inputs])
        bound = floor_bound(op)
        sides = (EXACT, AT_MOST) if bound else (EXACT, AT_LEAST)
        under = ("the moment's base constants" if side == EXACT else "the moment's base value",)
        premise = ()
        if side not in sides:       # no bound on the side read: a lower one under its inputs' premises
            lower = primitive.eps_moment(op, [fwd[t] for t in op.inputs], [premised_base(t, graph) for t in op.inputs])
            if lower[2] in sides:
                eps, side = lower[1], lower[2]
                found = lower_premises(op, graph)
                assert found, f"{op.output.name}: a premised reading reaches its side resting on no premise"
                premise = tuple(lower_premise(check, op.output.name, sorted(p for p in found if p.check == check))
                                for check in sorted({p.check for p in found}))
        known = side in sides
        # its location reads its moment and, through the region, its upstream divisors' moments
        moment_count = BaseCount("moment", f"{op.output.name}'s eps moment", moment, None)

        def record(axis, order, leading, dropped, holds):
            kind = "identity" if holds == "below" else "alternatives"
            at = _inside(_meets(eps, order, holds == "above") if known else None, upstream.get(axis, WHOLE), holds)
            # a location read over its upstream divisors' region rests on their premises too
            rests = premise if at is None else tuple(dict.fromkeys(premise + inherited.get(axis, ())))
            return Crossover(op.output.name, "forward", axis, crossover.FLOORED_DIVISOR, kind, leading, dropped, (),
                             at, 1, None, under, False, rests, holds=holds,
                             others=(moment_count, *upstream_moments))
        records = []
        for axis in sorted(moment.axes):
            order = moment.get(axis)
            if order != 0:      # the branch ends where the moment moves toward eps: above the base or below it
                leading, dropped = (Fraction(0), order) if bound else (order, Fraction(0))
                records.append(record(axis, order, leading, dropped, "below" if (order > 0) == bound else "above"))
        if records:
            out["forward", op.output.name] = tuple(records)
            supported[op.output] = _intersected([upstream, {c.axis: _validity(c) for c in records}])
            premised[op.output] = {**inherited, **{c.axis: tuple(dict.fromkeys(inherited.get(c.axis, ()) + c.under))
                                                   for c in records if c.premised}}
            moments[op.output] = (*upstream_moments, moment_count)
    return out


Interval = tuple[float, float] | None  # boundary: float — (lowest, highest) ratio where a reading holds; None: not derived
WHOLE: Interval = (0.0, math.inf)  # boundary: float — every positive ratio


def _inside(at: float | None, region: Interval, holds: str) -> float | None:
    """A divisor's own crossover ``at``, read over ``region`` (where every upstream reading holds, so its moment moves
    at its derived order): a branch end ("below") is kept, or the region's own end where that comes first (the branch
    holds at least to it); an onset ("above") is kept inside the region, at its start where it falls before it, and is
    unknown past its end (the moment there moves at another order)."""
    if at is None or region is None:
        return None
    low, high = region
    if holds == "below":
        return None if at < low else min(at, high)
    return None if at > high else max(at, low)


def _validity(c: Crossover) -> Interval:  # boundary: float — numeric crossover ratio bounds
    """Where the branch read at ``c`` holds along its axis (None: not derived)."""
    if c.crossover is None:
        return None
    return (0.0, c.crossover) if c.holds == "below" else (c.crossover, math.inf)


def _intersected(found: list[dict[str, Interval]]) -> dict[str, Interval]:
    """By axis, the intersection of the intervals ``found`` (an underived one or an empty intersection: None)."""
    out: dict[str, Interval] = {}
    for intervals in found:
        for axis, interval in intervals.items():
            current = out.get(axis, WHOLE)
            if interval is None or current is None:
                out[axis] = None
                continue
            low, high = max(current[0], interval[0]), min(current[1], interval[1])
            out[axis] = (low, high) if low <= high else None
    return out


def _meets(eps: float | None, order: Fraction, up: bool) -> float | None:  # boundary: float — a crossover ratio
    """The ratio r with r^order = eps (eps over the moment's base value; None: unknown), rounded up or toward 0
    (`certified.bound`: past the float range a branch end the largest float, an onset inf); an eps of 0 is met at no
    positive ratio (inf for a falling moment, 0 for a growing one). A non-finite one (a base value whose square
    underflows) places none: None."""
    if eps is None or not math.isfinite(eps):  # boundary: float — an underflowed moment's ratio
        return None
    if eps == 0:
        return math.inf if order < 0 else 0.0  # boundary: float — a saturated crossover ratio
    return certified.bound([(Fraction(eps), 1 / order)], up)


def _own_row_notes(graph: Graph, fractions: dict[str, OwnFraction]) -> list[str]:
    """Where a linear use reads the own rows its structure derives (`own_rows`) over a fixed count V of outputs (a tied
    head on V tokens) with its coherent term active (`OwnFraction`): that term is one output's, so the RMS over all of
    them exceeds the remainder's CLT sum only past a crossover in their ratio (~ sqrt V, a base size), below which the
    CLT exponent holds."""
    from .own_rows import own_rows
    from .provenance import init_provenance     # cycle: provenance imports solve
    rows = own_rows(graph, init_provenance(graph))
    notes = []
    for op in graph.ops:
        f = fractions.get(op.output.name)
        if (f is None or op.output.name not in rows or rows[op.output.name].missing is not None
                or f.coherent.le(f.remainder)):
            continue
        if any(d.size.axes for d in op.output.dims):
            continue
        notes.append(f"{op.output.name} reads its own rows over a fixed count V of outputs: its coherent init term "
                     f"{f.coherent} is the own row's output's, so over all outputs it exceeds the remainder's CLT sum "
                     f"({f.remainder}) only once their ratio outgrows sqrt V (a crossover set by V, a base size), "
                     "below which the CLT exponent holds")
    return notes


@dataclass(frozen=True)
class OwnExponents:
    """`primitives.base.OwnGains`'s algebra on scale exponents (evaluated scales, or the LP's affine forms): gains
    multiply by adding."""
    scales: dict[str, ParamScales]
    ctx: _EvalContext | _LPContext
    one = ONE
    fresh: str | None = None     # the stream whose blocks each write their own copy of the rows (`_own_component`)
    read: list | None = None     # where given, the ops whose parameter value a rule read (`_own_walk`)
    mean_zero: frozenset = frozenset()  # the updates whose writes are mean zero over the blocks (`_own_component`)

    def number(self, v):
        return ONE if v else None

    def factor(self, op: Op):
        return self.ctx.factor(op)

    def param(self, op: Op):
        if self.read is not None:
            self.read.append(op)
        return self.scales[op.param.name].sigma

    def size(self, dims) -> Mono:
        return total_size(dims)

    def sign(self, gain: Mono | None) -> Mono:
        return ONE

    def blocks(self, op: Op) -> Mono:
        """The stream's depth: one graph pass reads all its blocks' writes of the same rows, an aligned sum (an upper
        bound where their coefficients' signs differ); a CLT sum where the writes are mean zero given the earlier
        blocks (`mean_zero`: claims.RESIDUAL_FORWARD); one where each block writes its own copy (`fresh`)."""
        if op.attrs["stream"] == self.fresh:
            return ONE
        return rules.init_gain(op.attrs["depth"]) if op.output.name in self.mean_zero else op.attrs["depth"]

    def mul(self, *gains):
        return None if None in gains else sum(gains, ONE)

    def div(self, gain, by):
        return None if gain is None or by is None else gain - by


def _unsound(graph: Graph, violations: list[Violation], assumptions: Assumptions, parameter_uses: Collection,
             sweep=None, inherited=None) -> dict:
    """By (quantity, name) the violations an exponent rests on (`rests_on`)."""
    own = defaultdict(dict)
    for row, failures in (inherited or {}).items():
        own[row].update(dict.fromkeys(failures))
    for v in violations:
        # Keep the originating edge until the live-edge cut in rests_on. A sibling may read the same tensor.
        own[v.quantity, v.tensor][v] = None
    seeds = {row: tuple(found) for row, found in own.items()}
    found = rests_on(graph, seeds, assumptions, structural_vjp=True, parameter_uses=parameter_uses, sweep=sweep)
    if seeds and not core_available():
        # No verified cuts: never lose a failure the uncut graph would report.
        for row, failures in rests_on(graph, seeds, assumptions).items():
            found[row] = _union(found.get(row, ()), failures)
    return found


def _crossovers(graph: Graph, ctx: _EvalContext, assumptions: Assumptions, fwd: dict[Tensor, Mono]) -> dict:
    """By (quantity, name) the crossovers (`crossover.crossovers` of each rule's claim readings, with its primitive's
    `base_counts`, and `_eps_crossovers`) its exponent rests on: `rests_on`'s closure, which over-includes (a rule's
    crossovers reach every row reading it, whether or not they move it there: `_reach` is precise). A copy deviation
    run (`copies`) counts as its op's change rule. Tensor gradient rules' readings are not recorded, so a gradient or
    parameter row holds only the floored divisors' (their backward reads the same branch; a parameter gradient rule's
    own readings are added by `_param_crossovers`); a step sized by its gradient carries them on to its change row
    (`_use_crossovers`).
    Every rule must have run (`_propagate` reads given init scales without running their rules)."""
    missing = [op.output.name for op in graph.ops for q in ("forward", "delta")
               if (q, op.output.name) not in ctx.claim_reads]
    if missing:
        raise RuntimeError(f"no claim readings of the rules of {missing[:3]}: their crossovers would be dropped")
    counts = {op.output.name: primitives.of(op).base_counts(op, graph) for op in graph.ops}
    own: dict[tuple[str, str], tuple] = _eps_crossovers(graph, fwd)
    for (quantity, name), reads in ctx.claim_reads.items():
        if found := tuple(crossover.crossovers(name, quantity, reads, counts[name])):
            row = "delta" if quantity.startswith(copies.DEVIATION_ROW) else quantity
            own[row, name] = _union(own.get((row, name), ()), found)
    out = {}
    for key, found in rests_on(graph, own, assumptions).items():
        if key[0] not in ("forward", "delta"):
            found = tuple(c for c in found if c.claim == crossover.FLOORED_DIVISOR)
        if found:
            out[key] = found
    return out


def _param_crossovers(graph: Graph, ctx: _EvalContext) -> dict:
    """By ("param", parameter), the crossovers of its uses' gradient rules' own claim readings (`_param_uses`): not
    closed over the gradients and scales the rule reads, as `_crossovers` closes the forward and change rows."""
    out: dict[tuple[str, str], tuple] = {}
    for op in graph.ops:
        reads = ctx.param_reads.get(op.output.name)
        if reads and (found := tuple(crossover.crossovers(op.output.name, "param", reads,
                                                          primitives.of(op).base_counts(op, graph)))):
            out["param", op.param.name] = _union(out.get(("param", op.param.name), ()), found)
    return out


# the probed claim readings, ({(tensor, quantity): {(claim, leading, dropped)}}, shift as a share of each gap)
_PROBE: ContextVar[tuple[dict, Fraction] | None] = ContextVar("crossover_probe", default=None)
# the most rounds and sweeps a probe's sweep runs: real models settle in 2 (`MAX_STREAM_ITERATIONS`); a raised claim
# on a cycle of gain 1 never settles (`_hop_rates`)
PROBE_SWEEPS = 8
# the hops `_hop_rates` iterates and the longest period it reads: 32 hops keep a probe of 1/1024 of the gap small
PROBE_HOPS, MAX_PERIOD = 32, 4


def _reach(d: Derivation, axis: str) -> dict:
    """By forward or change row, how each "above" crossover along ``axis`` reaches it (`crossover.reach`; a "below"
    one, the rank reading's, and a floored divisor's branch change are no claim reading to probe: across one the row is
    not derived, `Derivation.crossed_along`; nor is a composed one, `crossover.composed`: a probe shifts one claim's
    reading, not an argument set to another's dropped term, so it is absent here whether or not it moves a row):
    the derivation's sweep re-run at its scales on the ray (`provenance.along_ray`: every scale an exponent of the
    one axis "t", so a probe leaves no two scales incomparable) with the crossover's claim readings probed (`crossover.probe`, `_PROBE`):
    lowered and raised by `crossover.PROBE` of the gap (raising catches a tie, a max of equal terms such as a stream's
    blocks, which lowering one leaves), lowered by the whole gap. A row is reached where a probe moves its slope, which
    the crossover's direction is read from. A raised sweep that does not settle within PROBE_SWEEPS is hopped
    (`_hop_rates`, `crossover.CYCLE_RATE`), else gives the sign of the rows' response only (`crossover.reach`,
    ``diverging``). Its conventions are recorded (`crossover.CROSSOVER_PROBE`, in ``d.conventions``). Where another
    probe's sweep fails or does not settle, the crossover reaches the rows of its `rests_on` closure, mixed; so do
    all, where the derivation or its unprobed re-run does not settle (`Reach.why` says which). The sweep re-run
    unprobed must give the derivation's rows on the ray."""
    found = list(dict.fromkeys(c for (quantity, _), cs in d.crossovers.items() if quantity != "param" for c in cs
                               if c.axis == axis and c.holds == "above" and c.claim != crossover.FLOORED_DIVISOR
                               and not crossover.is_composed(c)))
    if not found:
        return {}
    d.conventions = tuple(dict.fromkeys(d.conventions + (crossover.CROSSOVER_PROBE,)))

    def unprobed(why):
        return {key: tuple(crossover.Reach(c, crossover.MIXED, None, why) for c in cs if c in found)
                for key, cs in d.crossovers.items() if any(c in found for c in cs)}

    if not d.settled:       # its re-run on the ray would not settle either; only its cost would differ
        return unprobed("the derivation's own sweep does not settle")
    ray = {axis: Fraction(1)}
    along = along_ray(d, ray)
    base, settled = _probed_rows(along, None)
    if base is None:
        return unprobed("the derivation's sweep on the ray violates a rule requirement")
    if not settled:
        return unprobed(f"the derivation's sweep re-run on the ray does not settle within {MAX_STREAM_ITERATIONS} "
                        "sweeps")
    derived = {(q, name): d.exponent_at(q, name, ray)
               for q in ("forward", "delta") for name in getattr(d, q)}
    if any(derived.get(key) != slope for key, slope in base.items()):
        raise RuntimeError("the derivation's sweep re-run at its scales on the ray does not give its rows")
    out, start = {}, None
    for c in found:
        grown = set()
        carried = {(c.tensor, c.quantity): {(c.claim, c.leading, c.dropped)}}
        probes, failed = [], []
        for share, side in ((crossover.PROBE, "lowered"), (-crossover.PROBE, "raised"), (Fraction(1), "whole-gap")):
            try:
                rows, settled = _probed_rows(along, (carried, share), PROBE_SWEEPS)
            except DerivationError as error:
                rows, settled = None, False
                failed.append(f"its {side} probe's sweep fails ({error})")
            if rows is not None and not settled and share > 0:
                failed.append(f"its {side} probe's sweep does not settle within {PROBE_SWEEPS} sweeps")
            probes.append((rows, settled))
        (lowered, _), (raised, raised_settled), (far, _) = probes
        diverging = raised is not None and not raised_settled
        hopped = None
        if diverging:
            start = start or _fixed_point(along)
            try:
                hopped = _hop_rates(along, start, (carried, -crossover.PROBE))
            except DerivationError as error:
                hopped = None
                failed.append(f"its raised probe's hops fail ({error})")
            if hopped is not None and hopped[1] is not None:
                raised, grown = hopped
                diverging = False
        sources = [rows for rows, _ in probes]
        if hopped is not None:
            sources.append(hopped[0])
        diagnostics = _ProbeRows({}, sources=sources)
        for key, slope in base.items():
            if key in diagnostics.invalid:
                reached = crossover.Reach(c, crossover.MIXED, None, "probe violates a forward requirement")
            elif failed:
                reached = (crossover.Reach(c, crossover.MIXED, None, "; ".join(failed))
                           if c in d.crossovers.get(key, ()) else None)
            else:
                reached = crossover.reach(c, slope, lowered[key], raised[key], far[key], diverging)
                if reached is not None and reached.coefficient is not None and key in grown:
                    reached = replace(reached, cycle=True)
                    d.conventions = tuple(dict.fromkeys(d.conventions + (crossover.CYCLE_RATE,)))
            if reached is not None:
                out.setdefault(key, []).append(replace(reached, violations=diagnostics.violations.get(key, ())))
    return {key: tuple(found) for key, found in out.items()}


def _fixed_point(along):
    """(streams, copy deviations, context, rows) of the unprobed sweep on the ray ``along``, checked to be a fixed
    point of one hop (`_hop`)."""
    with rule_memo.scope(fresh=True):
        # no regime stated: the crossover reach re-runs the derivation's own sweep (its regimes stated by `_resolved`)
        ctx, _, _, streams = _sweep(along.graph, along.scales, along.assumptions, along.evaluated_factors)
        start = (streams, ctx.deviations)
        *again, rows = _hop(along, start, ctx)
        if tuple(again[:2]) != start:
            raise RuntimeError("a hop from the derivation's fixed point on the ray leaves it")
    return streams, ctx.deviations, ctx, rows


def _hop(along, state: tuple, like):
    """One sweep of every fixed point from ``state`` (streams, copy deviations): (streams, deviations, context,
    rows)."""
    streams, deviations = state
    graph, scales = along.graph, along.scales
    # no regime stated: a probe's hop (`_reach`), a diagnostic resting on `crossover.CROSSOVER_PROBE`
    ctx, fwd, change, streams = _pass(graph, scales, along.assumptions, along.evaluated_factors, None, deviations,
                                      None, like, streams, (like.weak_params, like.unattained))
    deviations = _trained_deviations(graph, copies.flows(graph), fwd, change, scales, ctx,
                                     previous=like.deviation_parts)
    return streams, deviations, ctx, _rows(ctx, fwd, change)


def _hop_rates(along, start: tuple, probe: tuple[dict, Fraction]) -> tuple[dict, set | None]:
    """A raised probe whose sweep does not settle, hopped `PROBE_HOPS` times from the fixed point ``start``
    (`_fixed_point`; `crossover.CYCLE_RATE`): `_periodic_rates`, or just the diagnostics and None."""
    streams, deviations, ctx, base = start
    trail = []
    token = _PROBE.set(probe)
    try:
        with rule_memo.scope(fresh=True):
            for _ in range(PROBE_HOPS):
                streams, deviations, ctx, rows = _hop(along, (streams, deviations), ctx)
                trail.append(rows)
    finally:
        _PROBE.reset(token)
    periodic = None if base is None else _periodic_rates(trail, base)
    return periodic if periodic is not None else (_ProbeRows({}, sources=trail), None)


def _periodic_rates(trail: list[dict], base: dict) -> tuple[dict, set] | None:
    """({row: slope}, the rows growing) of rows hopped ``trail`` from ``base``, where for one period up to
    `MAX_PERIOD` every hop of the last three periods is the hop a period before plus one same growth: a settled row its
    last slope, a growing one its base slope plus its growth per hop (its last slope where its base has no change, which
    `crossover.reach` reads mixed); None where no period fits."""
    last = trail[-1]
    for period in range(1, MAX_PERIOD + 1):
        window = trail[-4 * period:]
        if any((hop[key] is None) != (value is None) for hop in window for key, value in last.items()):
            continue
        growth = [{key: None if value is None else value - before[key] for key, value in hop.items()}
                  for before, hop in zip(window, window[period:])]
        if all(g == growth[0] for g in growth):
            rates = {key: base[key] + rise / period if rise and base[key] is not None else last[key]
                     for key, rise in growth[0].items()}
            return _ProbeRows(rates, sources=trail), {key for key, rise in growth[0].items() if rise}
    return None


class _ProbeRows(dict):
    """Diagnostic slopes together with the rule requirements the perturbation breached."""
    def __init__(self, rows, sources=()):
        super().__init__(rows)
        self.invalid = set()
        by_row = defaultdict(dict)
        for source in sources:
            if isinstance(source, _ProbeRows):
                self.invalid.update(source.invalid)
                for key, failures in source.violations.items():
                    by_row[key].update(dict.fromkeys(failures))
        self.violations = {key: tuple(found) for key, found in by_row.items()}


def _rows(ctx, fwd: dict, change: dict) -> dict | None:
    """Refuse an invalid baseline; a deliberate displacement is diagnostic only (Reach.violations)."""
    failed = tuple(v for v in ctx.violations if v.rule)
    if failed and _PROBE.get() is None:
        return None
    rows = {}
    for t, v in fwd.items():
        rows["forward", t.name] = v.get("t")
        moved = mono_max(c for c in change[t].values() if c is not None)
        rows["delta", t.name] = None if moved is None else moved.get("t")
    result = _ProbeRows(rows)
    if failed:
        # A perturbation deliberately lifts a change beyond its cap to measure a cycle's formal growth
        # (CYCLE_RATE). Preserve that diagnostic, but never probe through a failed forward domain.
        result.violations = _unsound(ctx.graph, failed, ctx.assumptions, (), ctx)
        result.invalid = {key for key, vs in result.violations.items()
                          if any(v.quantity == "forward" or v.forward_domain for v in vs)}
    return result


def _probed_rows(along, probe: tuple[dict, Fraction] | None, sweeps: int | None = None):
    """({(forward or delta, tensor): slope, None: no change}, whether it settled within ``sweeps``) of the sweep of a
    derivation on its ray (``along``, `provenance.along_ray`) under ``probe`` (`_PROBE`). Each sweep has its own rule
    memo, even inside another scope: the probe changes the rules' readings, and one memo kept across the probes
    outgrows memory on large graphs."""
    token = _PROBE.set(probe)
    try:
        with rule_memo.scope(fresh=True):
            # no regime stated: a probed sweep (`_reach`), a diagnostic resting on `crossover.CROSSOVER_PROBE`
            ctx, fwd, change, _ = _sweep(along.graph, along.scales, along.assumptions, along.evaluated_factors,
                                         sweeps=sweeps)
        return _rows(ctx, fwd, change), ctx.settled
    finally:
        _PROBE.reset(token)


def activation_rows(op, operands, trained, sweep):
    """Rows supplying a VJP's activation reading and its bound, also for a manually seeded cotangent."""
    if sweep is not None and op in sweep.obligation_starts:
        source, _ = sweep.obligation_starts[op]
        yield "delta", source.name
    for t in operands:
        yield "forward", t.name
        if trained:
            yield "delta", t.name


def rests_on(graph: Graph, own: dict[tuple[str, str], tuple], assumptions: Assumptions,
             gradient_sized: Collection[str] = (), *, inert: frozenset[str] = frozenset(),
             structural_vjp: bool = False, parameter_uses: Collection | None = None, sweep=None) -> dict:
    """By (quantity, name) the items ``own`` gives the rules an exponent rests on, closed under stream membership (a
    stream op's scales are its stream's) and these reads: a change reads its inputs' forward scales and changes, a
    forward its inputs' forward scales but not those it is invariant to (`_scale_free`), a gradient its consumers'
    gradients and its consumers' inputs' scales (and outputs' forward), a ``param`` row its uses' gradients and inputs'
    scales (the trained scales under `GradientScale.TRAINING`), a change of an op whose parameter is among
    ``gradient_sized`` (its step reads its gradient's scale) that parameter's row. `evaluate_lax_sound_upto`
    (Violated.lean) proves only the input and stream closure for changes; the other reads are read off the code, not
    proved. Refusal reach cuts constant-zero ops via ``inert`` and follows only structurally live backward edges when
    ``structural_vjp`` is set. Those cuts do not remove forward value dependencies."""
    if not own:
        return {}
    items = list(dict.fromkeys(item for found in own.values() for item in found))
    index = {item: i for i, item in enumerate(items)}
    mask = {key: sum(1 << index[item] for item in found) for key, found in own.items()}   # the items as bit sets
    init_deviations = sum(1 << i for i, v in enumerate(items) if isinstance(v, Violation) and v.init_deviation)
    members = [(op.output.name, graph.stream_of(op.output).name) for op in graph.ops if op.output.name not in inert and _in_stream(op)]
    trained = assumptions.gradient_scale == GradientScale.TRAINING
    reads = [(op, [t.name for i, t in enumerate(op.inputs) if i not in _scale_free(op)]) for op in graph.ops
             if op.output.name not in inert]
    # Domain-only operands (ranking or logits) supply scales but receive no cotangent through that read.
    operands = {op: rules.operands(op) if structural_vjp else op.inputs for op, _ in reads}
    # The trained start is a bound, not a value operand. Even an INIT cotangent reads that obligation.
    bounds = {} if sweep is None else {op: t.name for op, (t, _) in sweep.obligation_starts.items()}
    if structural_vjp:
        from .onset import gradient_reach
        gradients, uses = gradient_reach(graph)
        backward = [(op, backward_cuts(op)[0], op.output.name in uses)
                    for op, _ in reads if op.output.name in gradients]
    else:
        backward = [(op, (False,) * len(op.inputs), op.param is not None) for op, _ in reads]
    fwd, change, grad, param = {}, {}, {}, {}
    grad.update((name, bits) for (quantity, name), bits in mask.items() if quantity == "grad")
    while True:
        before = tuple(dict(rests) for rests in (fwd, change, grad, param))
        for op, scaled in reads:
            out = op.output.name
            fwd[out] = fwd.get(out, 0) | mask.get(("forward", out), 0)
            if sweep is not None and op.output in sweep.held:
                # A held value has its representative support, not that of the local block's operands.
                change[out] = change.get(out, 0) | mask.get(("delta", out), 0)
                continue
            if op in bounds:
                fwd[out] |= change.get(bounds[op], 0)
            for name in scaled:
                fwd[out] |= fwd.get(name, 0)
            for t in operands[op][len(op.inputs):]:
                fwd[out] |= fwd.get(t.name, 0)
            change[out] = change.get(out, 0) | fwd[out] | mask.get(("delta", out), 0)
            if op.param is not None and op.param.name in gradient_sized:
                change[out] |= param.get(op.param.name, 0)
            for t in operands[op]:
                change[out] |= fwd.get(t.name, 0) | change.get(t.name, 0)
        for op, cuts, param_live in reversed(backward):
            out = op.output.name
            if sweep is not None and op in sweep.absent:
                # Absent only because of a failed downstream reading? Carry that uncertainty through the
                # independently live edges, without importing unrelated failures from unconsumed values.
                if unsupported := grad.get(out, 0):
                    if param_live and out in sweep.absent_uses:
                        param[op.param.name] = param.get(op.param.name, 0) | unsupported
                    for i in sweep.absent[op]:
                        if not cuts[i]:
                            name = op.inputs[i].name
                            grad[name] = grad.get(name, 0) | unsupported
                    for source in sweep.shortcuts.get(out, ()):
                        grad[source] = grad.get(source, 0) | unsupported
                continue
            acts = 0
            for quantity, name in activation_rows(op, operands[op], trained, sweep):
                acts |= (change if quantity == "delta" else fwd).get(name, 0)
            if param_live and (parameter_uses is None or out in parameter_uses):
                param[op.param.name] = (param.get(op.param.name, 0) | mask.get(("param", op.param.name), 0)
                                        | mask.get(("param_activation", out), 0) | grad.get(out, 0) | acts)
            if sweep is not None and out in sweep.copy_reads:
                if trained:
                    acts |= change.get(out, 0)
                elif init_deviations:
                    for t in (*operands[op], op.output):
                        acts |= change.get(t.name, 0) & init_deviations
            for i, (t, cut) in enumerate(zip(op.inputs, cuts)):
                if not cut and (sweep is None or (id(op), i) in sweep.edges):
                    grad[t.name] = (grad.get(t.name, 0) | mask.get(("grad", t.name), 0) | grad.get(out, 0)
                                    | mask.get(("backward", out), 0) | fwd.get(out, 0) | acts)
            if sweep is not None:
                for source in sweep.shortcuts.get(out, ()):
                    grad[source] = (grad.get(source, 0) | grad.get(out, 0) | fwd.get(source, 0)
                                    | (change.get(source, 0) if trained else 0))
        for rests in (fwd, change, grad):
            streams: dict[str, int] = {}
            for out, stream in members:
                streams[stream] = streams.get(stream, 0) | rests.get(out, 0)
            rests.update({out: streams[stream] for out, stream in members})
        if (fwd, change, grad, param) == before:
            break
    return {(quantity, name): tuple(item for i, item in enumerate(items) if bits >> i & 1)
            for quantity, by in (("forward", fwd), ("delta", change), ("grad", grad), ("param", param))
            for name, bits in by.items() if bits}


def _union(*parts: tuple) -> tuple:
    """The ordered union of tuples."""
    return tuple(dict.fromkeys(item for part in parts for item in part))


def _scale_free(op: Op) -> set[int]:
    """The inputs op's output is exactly invariant to rescaling (`Primitive.rescaling`: a free slot of degree 0
    resting on nothing), so its forward scale reads none of theirs. A floored norm's slot is degree 0 only under a
    statement (its forward reads the input's scale through the floor, `defn.normalise.through_floor`)."""
    r = primitives.of(op).rescaling(op)
    return {i for i in range(len(op.inputs))
            if r.degrees.get(i, 0) == 0 and not any(t.get(i) for t in r.ties) and not r.stated.get(i)}


def _across_issues(graph: Graph, fwd: dict, assumptions: Assumptions) -> list[str]:
    """The coherent `Dependence.across` reads left an upper bound: by their inputs' Gram (`Correlated.issue`), else by
    their weights' logits shrinking on a ray where the count grows (the score-value covariance then falls with them, o ~
    max(count^-beta/2, sd(logits) r^-1/2) v over an input of rank r, the first the values' common part at
    value_independence beta; at n^-1/2 scores along seq tied to width, T = 64..1024, o / W_v measured slope -0.37,
    flat along seq at a fixed width): at beta 0 that part is the values' scale, and the read holds. A rule reading
    that covariance at a derived overlap (`Assumptions.across_overlaps`) decides both."""
    issues, beta = [], Beta(assumptions.value_independence)
    for c in correlated_operands(graph)[0]:
        if assumptions.overlap_of(c.op) is not None:
            continue
        issue = None if c.repeated_ids and beta == "0" else c.issue
        if c.count is not None and c.logits is None:
            rs = primitives.of(graph.tensors[c.op].producer).rule_set
            if rs is not None and rs.reads_logits:
                issue = ((issue + "; ") if issue else f"{c.op}: ") + (
                    "no verified source of the weights' logits; read coherent, an upper bound")
        if not issue and beta != "0" and c.logits is not None and (
                ray := vanishes_where_grows(fwd[graph.tensors[c.logits]], c.count)):
            with message():
                issue = (f"{c.op}: {c.kind} reads its operands coherent across its growing count, attained at "
                         f"Theta(1) logits; its weights' logits {c.logits} ({fwd[graph.tensors[c.logits]]}) "
                         f"shrink on the ray {ray_label(ray)}, where the read falls to max(count^-{beta.fraction / 2}"
                         f" (the values' common part at value_independence {beta}), sd(logits) rank^-1/2) of the "
                         "values': an upper bound there")
        if issue:
            issues.append((c.op, issue))
    if not issues:
        return []
    floors = _eps_uncertified(graph, fwd, {name for name, _ in issues})
    if isinstance(floors, str):
        return [issue for _, issue in issues] + [floors]
    return [issue + floors[name] for name, issue in issues]


# Limit inlining in the diagnostic, never the reachability check. Large relations print as shared unions.
_INLINE_FLOORS = 16


def _eps_uncertified(graph: Graph, fwd: dict, names: set[str]) -> dict[str, str] | str:
    """Track all bounds reaching each floored divisor. A small union travels forward as reader names;
    a larger one travels as a reference to its inputs. Only the latter need backward propagation."""
    reached, joins, groups = {}, {}, []
    queries = []
    for op in graph.ops:
        name = op.output.name
        parts = dict.fromkeys(part for t in op.inputs for part in reached.get(t, ()))
        if parts and primitives.of(op).eps_moment(op, [fwd[t] for t in op.inputs], [None] * len(op.inputs)) is not None:
            queries.append((name, tuple(parts)))
        if name in names:
            parts[name] = None
        if len(parts) > _INLINE_FLOORS or (len(parts) > 1 and any(isinstance(p, int) for p in parts)):
            key = frozenset(parts)
            if key not in joins:
                joins[key] = len(groups)
                groups.append(tuple(parts))
            reached[op.output] = (joins[key],)
        elif parts:
            reached[op.output] = tuple(parts)

    # Propagate floor indices only through shared groups. A region wide in both directions already
    # has a lossless, linear-size representation: print that instead of expanding a transitive closure.
    targets = [set() for _ in groups]
    sources = [set() for _ in queries]

    def send(parts, floors):
        for part in parts:
            if isinstance(part, int):
                targets[part].update(floors)
            else:
                for floor in floors:
                    sources[floor].add(part)

    for i, (_, parts) in enumerate(queries):
        send(parts, (i,))
    for group in reversed(range(len(groups))):
        if len(targets[group]) > _INLINE_FLOORS:
            return _shared_floor_warning(groups, queries)
        send(groups[group], targets[group])
    eps = {name: [] for name in names}
    for (floor, _), readers in zip(queries, sources):
        for name in readers:
            eps[name].append(floor)
    return {name: (f"; the floored divisors of {', '.join(ops)} downstream read their eps crossovers "
                   f"(`{crossover.FLOORED_DIVISOR}`) at that bound: where the read falls below it their eps-free branch "
                   "ends earlier") if ops else "" for name, ops in eps.items()}


def _shared_floor_warning(groups, queries):
    """Emit the complete ordered relation, not a sample or a blanket warning."""
    import json
    table = json.dumps({"groups": groups, "floors": queries}, ensure_ascii=False)
    return (f"Downstream eps crossovers (`{crossover.FLOORED_DIVISOR}`): each [divisor, readers] in floors (graph "
            "order) uses those readers' coherent upper bounds. Where a read falls below its bound the eps-free "
            "branch ends earlier. Reader lists are unions: strings name readers, integers index groups from 0. "
            f"Shared dependencies: {table}")


def reads_own_row(op: Op, a: Assumptions) -> bool:
    """Whether ``op`` is a weight's use coherent at init: its input may carry the weight's own rows
    (`claims.LINEAR_INIT_COHERENT`)."""
    return primitives.of(op).applies_matrix(op) and rules.init_coherent(op, a)


@dataclass(frozen=True)
class Own:
    """A use's input's own component (`_own_component`): its ``scales``, one per path (their max), and what leaves its
    paths' coefficients uncertified (``inexact``: exponent-only `Primitive.own_gains`, parameter values unknown at
    init). ``missing``: why it is not derived (``scales`` then the part derived, a lower bound, possibly none)."""
    scales: tuple[Mono | Affine, ...]
    inexact: tuple[str, ...]
    missing: str | None = None
    # the scales of paths whose coefficients' signs are certified (exact rules reading no random draw): attained
    attained: tuple[Mono | Affine, ...] = ()


def _own_scales(graph: Graph, target: Op, fwd: dict, algebra: OwnExponents) -> Own | None:
    """`_own_component`, None where it is not derived."""
    own = _own_component(graph, target, fwd, algebra)
    return None if own.missing else own


def _own_component(graph: Graph, target: Op, fwd: dict, algebra: OwnExponents) -> Own:
    """``target``'s input's own component: its weight's rows, one term of an upstream use of the same parameter (s k x),
    carried along the tensors `provenance` marks with the weight's own key (a tensor without it has none) by
    `Primitive.own_gains` read on exponents. A stream's start, read at a typical layer, also carries what its blocks
    wrote: a fixed point of `_own_walk` within one pass per stream and one more. Where its uses (the parameter's
    carriers and the target) all read a per-block copy of the rows in one stream's block (`roles.per_block_copy`),
    that stream's blocks each write other rows: one write is the target's, its start carries none. In the LP a norm's division is a negative forward
    read (`_LPContext.sound`). Not derived: an op carrying the key with no own rule, copies of the rows from different
    blocks (the uses one copy reads, as a lower bound), no carrier, or blocks feeding their own writes back without
    settling."""
    from .provenance import OWN, init_provenance      # cycle: provenance imports solve
    from .roles import blocks, mean_zero_writes, per_block_copy     # (roles imports the primitives, as this does)
    key, stream_blocks = target.param.name + OWN, blocks(graph)
    algebra = replace(algebra, mean_zero=frozenset(name for name in mean_zero_writes(graph)
                                                   if name not in (algebra.ctx.assumptions.depth_tied or ())))
    carriers = [op for op in Graph.upstream_ops(target.inputs) if key in init_provenance(graph).parity[op.output.name]]
    carriers.sort(key=graph.ops.index)
    copy = {op: per_block_copy(graph, op, stream_blocks) for op in carriers + [target] if op.param is target.param}
    if len(set(copy.values())) > 1:
        shared = [op for op in carriers if copy.get(op) is None] if copy[target] is None else []
        partial = _own_fixed_point(graph, target, shared, fwd, algebra, stream_blocks, None)
        mixed = ", ".join(sorted(f"{op.output.name} ({c or 'one copy'})" for op, c in copy.items()))
        return replace(partial, missing=f"its uses read copies of the rows from different blocks: {mixed}")
    return _own_fixed_point(graph, target, carriers, fwd, algebra, stream_blocks, copy[target])


def _own_fixed_point(graph: Graph, target: Op, carriers: list[Op], fwd: dict, algebra: OwnExponents,
                     stream_blocks: dict, fresh: str | None) -> Own:
    """`_own_component` over ``carriers``, the blocks of stream ``fresh`` (None: none) writing a copy each."""
    algebra = replace(algebra, fresh=fresh)
    carried: dict[Tensor, frozenset] = {}
    for _ in range(len(stream_blocks) + 1):
        walked = _own_walk(graph, target, carriers, fwd, algebra, carried)
        if isinstance(walked, str):
            return Own((), (), walked)
        own, written = walked
        written = {start: terms for start, terms in written.items() if start.name != fresh}
        if written == carried:
            found = own.get(target.inputs[0], {})
            inexact = tuple(dict.fromkeys(why for whys in found.values() for why in whys))
            return Own(tuple(found), inexact, None if found else "no op path carries it",
                       tuple(term for term, whys in found.items() if not whys))
        carried = written
    return Own((), (), "its stream's blocks feed their own writes back (no fixed point)")


def _own_walk(graph: Graph, target: Op, carriers: list[Op], fwd: dict, algebra: OwnExponents,
              carried: dict[Tensor, frozenset]):
    """One pass of `_own_component`, each stream start also carrying ``carried``: (by tensor, its own scales, each with
    what leaves its coefficient's sign uncertified on its path: inexact rules, a rule reading a parameter's random
    draw; each stream start's blocks' writes), or why it is not derived. A stream's update
    sums its blocks' writes of the rows aligned over its depth, or as a CLT sum where they are mean zero
    (`OwnExponents.blocks`). An op with no own rule carries it only as a Z-dot term (`_zdot_own`)."""
    own: dict[Tensor, dict] = {}
    written: dict[Tensor, frozenset] = {}
    for op in carriers:
        if op.param is target.param:    # one term of its sum carries the row: s k x (`own_rows`' row coefficient)
            own[op.output] = {algebra.mul(fwd[op.inputs[0]], algebra.param(op), algebra.factor(op)): frozenset()}
            continue
        if (rule := primitives.of(op).own_gains(op)) is None:
            terms = _zdot_own(graph, op, fwd, algebra, own)
            if isinstance(terms, str):
                return terms
        else:
            terms = _ruled_own(op, rule, fwd, algebra, own)
        for c, whys in carried.get(op.output, ()):
            terms[c] = terms.get(c, frozenset()) | whys
        own[op.output] = terms
        if op.stream_role == "update" and terms:
            start = Graph.stream_of(op.output)
            written[start] = written.get(start, frozenset()) | frozenset(terms.items())
    return own, written


def _ruled_own(op: Op, rule, fwd: dict, algebra: OwnExponents, own: dict) -> dict:
    """The own components ``op`` carries by its `Primitive.own_gains` ``rule``: each input's, times its gain paths."""
    xs = [fwd[t] for t in op.inputs]
    read = replace(algebra, read=[])
    gains = rule.gains(xs, fwd[op.output], read)
    why = frozenset({f"{op.kind} {op.output.name}: {rule.inexact}"} if rule.inexact else ()) | frozenset(
        f"{op.kind} {op.output.name}: reads {o.param.name}'s {unknown}" for o in read.read
        if (unknown := unknown_value(o)))
    folded = frozenset({f"{op.kind} {op.output.name}: its blocks' writes read aligned over depth, an upper bound "
                        "where a coefficient above is not certified"})
    once = (rule.gains(xs, fwd[op.output], replace(algebra, fresh=op.attrs["stream"]))     # a write read once
            if op.stream_role == "update" else gains)
    terms: dict = {}
    for t, g, g1 in zip(op.inputs, gains, once):
        for gp, gp1 in zip(gain_paths(g), gain_paths(g1)):
            for c, whys in own.get(t, {}).items():
                notes = whys | why | (folded if whys and gp != gp1 and op.output.name not in algebra.mean_zero
                                      else frozenset())
                terms[c + gp] = terms.get(c + gp, frozenset()) | notes
    return terms


def _zdot_own(graph: Graph, op: Op, fwd: dict, algebra: OwnExponents, own: dict) -> dict | str:
    """The own components ``op`` carries as TP's Z-dot term (`provenance.InitProvenance.zdot`: a use of W after its
    other side): each vector u fed there carries its own ones times k k' s^2 sum_i E[dx_i/dh_i], x the use's input and
    h = k' W u (claims.TRANSPOSE_REUSE_STEIN), read on exponents with x's component along W's rows at its own scale.
    Proved where one vector was fed, it reads no W and x reads W only through W u (its Theta reading on
    `SMOOTH_ZDOT_INPUT`); else stated (`ZDOT_OWN_TERM`), each fed vector paired with the rows' largest scale: an upper
    bound. A non-Gaussian init is outside it too, restated by `init_law.stated`, the derivation not knowing the law."""
    from .provenance import init_provenance      # cycle: provenance imports solve
    no_rule = f"{op.kind} {op.output.name} carries it with no own rule"
    fed = init_provenance(graph).zdot.get(op.output.name)
    if fed is None:
        return no_rule
    rows = _own_component(graph, op, fwd, algebra)
    if rows.missing:
        return f"{no_rule}: its Z-dot term's component along {op.param.name}'s rows is not derived ({rows.missing})"
    dims = [graph.dims.get(name) for name in rules.coherent_dims(op, algebra.ctx.assumptions)]
    if not dims or None in dims:
        return f"{no_rule}: its Z-dot term's summed side is not read coherent along its dims"
    site = f"{op.kind} {op.output.name}: a Z-dot term, read on exponents ({SMOOTH_ZDOT_INPUT.name} premised)"
    uncovered = _zdot_uncovered(graph, op, fed)
    why = frozenset(rows.inexact) | {site + (f"; {ZDOT_OWN_TERM.name} assumed ({uncovered}): each fed vector paired "
                                             "with the rows' largest scale, an upper bound" if uncovered else "")}
    sigma, factor, fan_in = algebra.param(op), algebra.factor(op), algebra.size(dims)
    terms: dict = {}
    for u in map(graph.tensors.get, fed):
        for c, whys in own.get(u, {}).items():
            for o in rows.scales:
                (term,) = TRANSPOSE_REUSE_STEIN.exponent(own=c, rows=o, fed=fwd[u], sigma=sigma, factor=factor,
                                                        fan_in=fan_in)
                notes = whys | why
                if term in terms:
                    notes |= terms[term]
                terms[term] = notes
    return terms


def _zdot_uncovered(graph: Graph, op: Op, fed: tuple[str, ...]) -> str | None:
    """Why ``op``'s Z-dot term is outside claims.TRANSPOSE_REUSE_STEIN's case (one fed vector u reading no W, the
    use's input reading W only through W u), None where it is inside."""
    w = op.param.name
    if len(fed) > 1:
        return f"several vectors fed to {w}'s other side: {', '.join(fed)}"
    if any(o.param is op.param for o in Graph.upstream_ops((graph.tensors[fed[0]],))):
        return f"{fed[0]}, fed to {w}'s other side, reads {w}"
    uses = [o for o in Graph.upstream_ops(op.inputs) if o.param is op.param]
    if [o.inputs[0].name for o in uses] != [fed[0]]:
        return f"{op.inputs[0].name} reads {w} through {', '.join(sorted(o.output.name for o in uses))}"
    return None


def _forward(op: Op, xs: list, p: ParamScales | None, ctx, own: Own | None, means: dict | None = None) -> list:
    """`rules.forward`, with a use reading its weight's own rows split as `claims.LINEAR_INIT_COHERENT` decomposes its
    input: the coherent reading at each of the own component's scales (`_own_scales`) and the incoherent one (the
    remainder's CLT sum) at the input's. None: the coherent reading at the input's full scale, an upper bound. A stream
    update's writes with a coherent part (``means``: by write input, its scales, `_write_means`) add that part
    coherently over depth: its rule read as for writes that are one vector (`Assumptions.depth_tied`) at those scales,
    beside the CLT reading of the whole writes (claims.SUM_OF_MEAN_PLUS_NOISE: the rest is mean zero)."""
    if means is not None:
        a = ctx.assumptions
        ctx.assumptions = _one_vector(a, op)
        try:
            coherent = [t for ys in _substituted(xs, means) for t in rule_forward(op, ys, p, ctx)]
        finally:
            ctx.assumptions = a
        return _forward(op, xs, p, ctx, own) + coherent
    if own is None:
        return rule_forward(op, xs, p, ctx)
    return [t for o in own.scales for t in rule_forward(op, [o, *xs[1:]], p, ctx)] + _remainder(op, xs, p, ctx)


def _one_vector(a: Assumptions, op: Op) -> Assumptions:
    """``a`` with the update ``op``'s writes read as one vector in every block, once per rule-memo scope."""
    same = rule_memo.token(a)
    return rule_memo.once(("one vector", id(same), op), same, lambda: replace(
        a, depth_tied=(*(a.depth_tied or ()), op.output.name)))


def _mean_parts(graph: Graph, op: Op, a: Assumptions, buffers_differ: bool = False) -> dict | None:
    """`roles.write_means` of the stream update ``op`` not read as one vector (`Assumptions.depth_tied`) where every
    summed write carries a part identical in every block (whole writes left out of `depth_tied` too: they still add
    coherently); None otherwise. The buffers are read as differing where ``buffers_differ`` or where `depth_tied` leaves
    out a `roles.buffered_writes` update (stated: `per-layer buffers differ`); then an input weighing the writes that
    differs per block through them (a write weight shifted by a buffer) leaves no coherent part either."""
    from . import roles             # cycle: roles imports the primitives, which import this module's readers
    tied = rules.stream_depth_tied(op, a)
    if tied and not buffers_differ:
        return None
    differ = buffers_differ or op.output.name in roles.buffered_writes(graph)
    if (found := roles.write_means(graph, op, differ)) is None:
        return None
    indices = roles.summed_writes(op)
    writes = [found.get(id(op.inputs[i]), roles.WHOLE) for i in indices]
    weighed = differ and any(found.get(id(t), roles.WHOLE) != roles.WHOLE
                             for i, t in enumerate(op.inputs) if i and i not in indices)
    return found if all(w.carries for w in writes) and not weighed else None


def _write_means(graph: Graph, op: Op, fwd: dict, algebra: OwnExponents, buffers_differ: bool = False) -> dict | None:
    """By summed write of the stream update ``op`` (its input index, `roles.summed_writes`), the scales of its part
    added coherently over depth: identical in every block (`_mean_parts`: tensors computed outside the block or from
    nothing that differs across blocks, or the mean an op adds, `roles._Mean.adds`, carried by exact linear own rules,
    `Primitive.own_gains`, read on exponents at ``fwd``), or built from zero by the blocks' own updates
    (`_built_writes`). None: no such part."""
    from . import roles
    built = _built_writes(graph, op, fwd, algebra.ctx.assumptions)
    if (found := _mean_parts(graph, op, algebra.ctx.assumptions, buffers_differ)) is None:
        return {i: built.get(i, (fwd[op.inputs[i]],)) for i in roles.summed_writes(op)} if built else None
    indices = roles.summed_writes(op)
    scales: dict[Tensor, tuple] = {}
    for o in graph.ops[:graph.ops.index(op)]:
        mean = found.get(id(o.output))
        if mean is None or not mean.carries or mean == roles.WHOLE:
            continue
        rule = primitives.of(o).own_gains(o)
        gains = [] if rule is None else rule.gains([fwd[t] for t in o.inputs], fwd[o.output], algebra)
        terms = [c + gp for t, g in zip(o.inputs, gains) for gp in gain_paths(g)
                 for c in scales.get(t, (fwd[t],) if found.get(id(t), roles.WHOLE) == roles.WHOLE else ())]
        if mean.adds:
            terms.append(fwd[o.output])          # an added term at the output's scale (`roles._Mean.adds`)
        scales[o.output] = tuple(dict.fromkeys(terms))
    return {i: built.get(i, scales.get(op.inputs[i], (fwd[op.inputs[i]],))) for i in indices}


def _built_writes(graph: Graph, op: Op, fwd: dict, a: Assumptions) -> dict[int, tuple]:
    """The summed writes of the stream update ``op`` exactly zero at init, at the scales whose one-vector depth sum is
    theirs: what they write is what the blocks' own updates build, which adds over depth as those updates do (the
    stated `rules.depth_coherence`, `rules.sum_gains`; a step's writes all follow the stream's gradient), not as
    independent draws (claims.RESIDUAL_DEPTH_BOUND's hypothesis). Aligned, the coherent sum bounds it whatever their
    Gram ratio (claims.RESIDUAL_DEPTH_SUMS (2)); at a beta it rests on the stated coherence. None for one block or where
    the writes are read as one vector already (`Assumptions.depth_tied`)."""
    from . import roles
    from .onset import zero_at_init       # (imports solve)
    how, depth = rules.depth_coherence(Channel.SHARED, op, a), op.attrs.get("depth")
    if depth is None or rules.stream_depth_tied(op, a) or how == Coherence.INDEPENDENT:
        return {}
    zeros = provenance._cached("zero tensors", graph, None,
                               lambda init: zero_at_init(graph, provenance.zero_params(graph, init))[1])
    return {i: tuple(fwd[op.inputs[i]] + g - depth for g in rules.sum_gains(depth, how))
            for i in roles.summed_writes(op) if zeros[op.inputs[i].name]}


def _substituted(xs: list, means: dict):
    """``xs`` with each summed write at one of its identical part's scales, every combination."""
    for scales in itertools.product(*means.values()):
        yield [dict(zip(means, scales)).get(i, x) for i, x in enumerate(xs)]


def _remainder(op: Op, xs: list, p: ParamScales | None, ctx) -> list:
    """`rules.forward` at the incoherent reading: the CLT sum of the part of the input independent of the rows."""
    a = ctx.assumptions
    ctx.assumptions = _incoherent(a, op)
    try:
        return rule_forward(op, xs, p, ctx)
    finally:
        ctx.assumptions = a


def _incoherent(a: Assumptions, op: Op) -> Assumptions:
    """``a`` without ``op``'s summed dims among those coherent at init (its averaged count kept), once per rule-memo
    scope."""
    same = rule_memo.token(a)
    kept = ((t, dims if t.source is not op.output.source else tuple(d for d in dims if d == AVERAGED))
            for t, dims in a.init_coherent)
    return rule_memo.once(("incoherent", id(same), op), same, lambda: replace(
        a, init_coherent=tuple((t, dims) for t, dims in kept if dims)))


def _evaluated_forward(graph: Graph, op: Op, fwd: dict[Tensor, Mono], scales: dict[str, ParamScales],
                       ctx: _EvalContext) -> list:
    """The op's forward terms at its inputs' evaluated scales ``fwd`` (`_forward`, its own rows at `_own_scales`)."""
    xs, p = [fwd[t] for t in rules.operands(op)], scales.get(op.param.name if op.param else None)
    algebra = OwnExponents(scales, ctx)
    own = _own_scales(graph, op, fwd, algebra) if reads_own_row(op, ctx.assumptions) else None
    means = _write_means(graph, op, fwd, algebra)
    if own is not None or means is not None:
        return _forward(op, xs, p, ctx, own, means)
    terms = rule_memo.forward_terms(rules.forward, op, xs, p, ctx)
    if ctx.checking and primitives.of(op).conditional(op):
        ctx.domains[ctx.domain_key(op, xs, p), "forward"] = ctx.assumptions
    return terms


@dataclass(frozen=True)
class OwnFraction:
    """An init-coherent use's own component (`_own_scales`) at ``fraction`` of its input's scale. Its output is the
    larger of the coherent mean at the own scale and the remainder's CLT sum at the input's (`_forward`); the
    coherent term is the larger along an axis while fraction >= ``threshold`` there."""
    fraction: Mono
    threshold: Mono
    coherent: Mono       # the coherent term at the own scale
    remainder: Mono      # the remainder's CLT term
    inexact: tuple[str, ...] = ()     # what leaves its own scale's coefficients uncertified (`Own`)

    def __str__(self) -> str:
        wins = (self.remainder.le(self.coherent), self.coherent.le(self.remainder))
        active = {(True, True): "both", (True, False): "coherent", (False, True): "remainder",
                  (False, False): "coherent on some rays, remainder on others"}[wins]
        rests = f"; resting on {'; '.join(self.inexact)}" if self.inexact else ""
        return (f"own fraction {self.fraction} (coherent term {self.coherent} while the fraction >= {self.threshold}; "
                f"remainder {self.remainder}): {active}{rests}")


def _own_fractions(graph: Graph, fwd: dict[Tensor, Mono], scales: dict[str, ParamScales],
                   ctx: _EvalContext) -> tuple[dict[str, OwnFraction], dict[str, str]]:
    """Every use reading its weight's own rows: (its `OwnFraction` where a path carries the own component, by output
    name), and its issues by output name: an underived component (its coherent reading takes the own row at the
    input's full scale, an overestimate) or one exceeding its input's scale (the forward under-reads it: a
    `Violation` of the use's forward)."""
    fractions, issues = {}, {}
    algebra = OwnExponents(scales, ctx)
    for target in graph.ops:
        if not reads_own_row(target, ctx.assumptions):
            continue
        x, p = fwd[target.inputs[0]], scales[target.param.name]
        own = _own_component(graph, target, fwd, algebra)
        o, xs = mono_max(own.scales) if own.scales else None, [fwd[t] for t in rules.operands(target)]
        if own.missing and (o is None or o.le(x)):
            issues[target.output.name] = (
                f"assumed: {target.output.name}'s input carries {target.param.name}'s own row at the input's scale "
                f"{x} (claims.LINEAR_INIT_COHERENT), but its own component's scale is not derived ({own.missing}): "
                "the coherent init reading overestimates")
            continue
        attained = mono_max(own.attained) if own.attained else None
        if attained is not None and not attained.le(x):
            issue = (f"violated: {target.output.name}'s input's own component of {target.param.name}'s rows "
                     f"({attained}, its coefficients' signs certified: attained) exceeds the input's scale {x}: the "
                     "forward reads a tensor carrying it below that component (e.g. a residual's depth sum reading a "
                     "write every block repeats as a CLT sum), and the parameterization rests on the coherent reading "
                     "at it")
            issues[target.output.name] = issue
            ctx.violations.append(Violation(target.output.name, "forward", issue, attained - x))
            if own.missing:         # the part derived already exceeds the input: no reading to report
                continue
        elif not o.le(x):
            read = (f"not derived (read at the input's full scale), its derived part {o} (a lower bound for the parts "
                    "not derived)" if own.missing else f"read at {o}")
            why = "; ".join((*own.inexact, *([own.missing] if own.missing else ())))
            issues[target.output.name] = (
                f"assumed: {target.output.name}'s input's own component of {target.param.name}'s rows is {read}, "
                f"above the input's scale {x} through uncertified paths ({why}): undetermined (the coherent reading "
                "may overestimate, the forward may under-read)")
            if own.missing:
                continue
        coherent = mono_max(rule_forward(target, [o, *xs[1:]], p, ctx))
        remainder = mono_max(_remainder(target, xs, p, ctx))
        fractions[target.output.name] = OwnFraction(o - x, remainder - coherent + o - x, coherent, remainder,
                                                    own.inexact)
    return fractions, issues


def _stream_index(graph: Graph):
    """The owner of each stream view, the writes and the number of summands, in one
    topological sweep. A Fold names its state input; inherit its owner on updates.
    Another stream's view counts as moving, just as a trainable parameter does."""
    def collect():
        starts, writes, summands = {}, defaultdict(list), Counter()
        moving = set()
        for op in graph.ops:
            role = op.stream_role
            if role == "start":
                starts[op.output] = op.output.name
                summands[op.output.name] = int(op.inputs[op.stream_input] in moving)
            elif role == "update":
                owner = starts[op.inputs[op.stream_input]]
                starts[op.output] = owner
                summands[owner] += 1
                writes[owner].extend(t.name for t in op.inputs if t not in starts)
            if role is not None or op.param is not None and op.param.trainable or any(t in moving for t in op.inputs):
                moving.add(op.output)
        return starts, writes, summands

    return rule_memo.once(("stream index", graph), graph, collect)


def _summed_streams(graph: Graph) -> frozenset[str]:
    """The streams whose accumulated change has no lower-bound justification (`_accumulation_checked`)."""
    with rule_memo.scope():
        return frozenset(op.output.name for op in graph.ops if op.stream_role == "start"
                         and not _accumulation_checked(graph, op.output.name))


def _stream_writes(graph: Graph, stream: str) -> list[str]:
    """The writes ``stream`` accumulates: each update op's non-stream operands."""
    _, writes, _ = _stream_index(graph)
    return writes.get(stream, [])


def _accumulation_checked(graph: Graph, stream: str) -> Passed:
    """Whether ``stream``'s accumulated change has a lower-bound justification: it has at most one summand, counting
    each update op and a start a trainable parameter moves (one update op's depth copies: `GROWN_MAP_ATTAINMENT`).
    Summands may cancel (W and -W, a write cancelling a re-read), so then S and Sprop (their terms' max) are an upper
    bound only. A start's own carry (`_carry`, its noncancellation stated) is a separate witness."""
    _, _, summands = _stream_index(graph)
    return summands[stream] <= 1


def _feeding(starts) -> set[Tensor]:
    """The tensors the streams ``starts`` are computed from, outside every stream."""
    found, pending = set(), [t for start in starts for t in rules.operands(start.producer)]
    while pending:
        t = pending.pop()
        if t not in found and t.producer is not None and not _in_stream(t.producer):
            found.add(t)
            pending += t.producer.inputs
    return found


class _Carried(NamedTuple):
    """An attained change a tensor carries (`_carry`)."""
    sources: tuple[str, ...]    # whose changes: "parameter <name>" (its own update's), "stream <start>" (its start's)
    change: dict                # their part of its change, per channel (empty where withheld)
    met: tuple[str, ...]        # the sources two copies of which met here or upstream: no lower bound of them


def _copy_sources(t: Tensor) -> frozenset[str]:
    """The carry sources (`_Carried.sources`) ``t``'s change copies: a stream's view ("stream <start>") or a
    parameter's output ("parameter <name>", a tied use alike), reached through parameter-free ops."""
    op = t.producer
    if op is None:
        return frozenset()
    if _in_stream(op):
        return frozenset({f"stream {Graph.stream_of(t).name}"})
    if op.param is not None:
        return frozenset({f"parameter {op.param.name}"})
    return frozenset().union(*map(_copy_sources, op.inputs))


def _carry(op: Op, xs: list, carried_of: dict[Tensor, _Carried], ctx, exact: dict) -> _Carried | None:
    """``op``'s attained change from its operands' (`carried_of`), by its rule at the scales ``exact`` (none for an
    exactly zero input, so a product with it carries nothing; `_attained_runs`). Every view of an identity stream is
    its start plus the blocks' writes, so the start's change reaches it whole. Where two operands carry one source, at
    any op but one placing its operands in disjoint slots (`Primitive.joins_operands`), that source's copies may cancel
    (``h - h``, ``x * (1 / x)``): withheld and met. (A copy through a partial operand ends at that op: `build` carries
    nothing there.)"""
    reads = [carried_of[t] for t in rules.operands(op) if t in carried_of]
    if not reads:
        return None
    sources = [s for carried in reads for s in carried.sources]
    twice = () if primitives.of(op).joins_operands(op) else (s for s in sources if sources.count(s) > 1)
    met = tuple(dict.fromkeys((*twice, *(s for carried in reads for s in carried.met))))
    kept = {t: carried_of[t].change for t in rules.operands(op) if t in carried_of
            and not set(carried_of[t].sources) & set(met)}
    return _Carried(tuple(dict.fromkeys(sources)), _attained_runs(op, xs, kept, ctx, exact) if kept else {}, met)


def _own_budget(op: Op, maps: dict[int, Mono]) -> Mono:
    """How far below its natural scale one block's own change of ``op``'s output may be and not be lazy: for an op of
    a stream's map (``maps``, `roles.stream_maps`) the stream's depth, over which the L blocks' own changes of the
    stream add (one block's is L^-1 of it by the stream's budget); for any other op nothing."""
    return maps.get(id(op), ONE)


def _in_stream(op: Op) -> bool:
    """Whether the op is part of a residual stream (`Primitive.stream_role`): its output carries the stream's single
    accumulated change."""
    return op.stream_role is not None


def _propagate(graph: Graph, scales: dict[str, ParamScales], ctx: _EvalContext, streams: dict[str, Mono],
               injected: dict[Tensor, Mono] | None = None, forward: dict[str, Mono] | None = None,
               held: dict | None = None):
    """One forward sweep. Returns scales per tensor and the updated stream changes. ``injected``: a change entering at a
    tensor (a random rotation of an upstream change: the "local" channel) besides the parameters' updates. ``forward``:
    the init scales, by tensor name, read instead of propagated. ``held``: see `_sweep`."""
    frozen = {name: ParamScales(s.sigma, None, s.grown) for name, s in scales.items()}
    fwd: dict[Tensor, Mono] = {}
    change: dict[Tensor, dict] = {}
    partial: dict[Tensor, dict] = {}    # tensors with an unattained change term -> their attained change per channel
    zero_inits = tuple(sorted(name for name, s in scales.items() if _zero_init(s)))
    unattained = _unattained(graph, set(zero_inits), ctx.assumptions)
    summed = _summed_streams(graph)
    interior = graph.factor_interior()
    for t in graph.tensors.values():
        if t.producer is None:
            fwd[t], change[t] = ONE, NO_CHANGE
    updated = dict(streams)
    stream_ops = []         # (stream, writes, the change read) of each stream op
    zero = {t: False for t in fwd}
    for op in graph.ops:
        out = op.output
        name = op.param.name if op.param else None
        xs = [fwd[t] for t in rules.operands(op)]
        zero[out] = primitives.of(op).forward_zero(op, [zero[t] for t in op.inputs], _zero_init(scales.get(name)))
        if held is not None and out in held:
            fwd[out], change[out] = held[out]
            continue
        ctx.channel = Channel.SHARED
        source, read = _start_change(op, change, ctx.assumptions, zero)
        if source is not None:  # an empty change still supplies the decision to use the init bound
            ctx.obligation_starts[op] = source, mono_max(read)
        if forward is not None:     # read, not run: its callers record no crossovers (`_crossovers` refuses a context without them)
            fwd[out] = forward[out.name]
        elif read:
            with ctx.rule(op, "forward"):
                fwd[out] = mono_max(_forward_with_trained_stream(
                    op, xs, mono_max([xs[op.stream_input], *read]), scales.get(name), ctx))
        else:
            with ctx.rule(op, "forward"):
                fwd[out] = mono_max(_evaluated_forward(graph, op, fwd, scales, ctx))
        if out.name not in interior or _in_stream(op):          # (`Graph.factor_interior`: no O(1) scale of its own)
            ctx.require_le(fwd[out], ONE, f"{out.name} is O(1) at init", (out.name, "forward"))
        if out in graph.unit_tensors and fwd[out] != ONE:
            ctx.issues.append(f"violated: {out.name} is exactly unit scale at init (scale {fwd[out]})")
        operands = rules.operands(op)
        operand_xs = [fwd[t] for t in operands]

        def delta_at(xs, on, op=op, name=name):
            return rule_memo.delta_terms(_delta_terms, op, xs, change, scales.get(name), frozen.get(name), on)
        axes, points, free, probe, corners = _interval(
            ctx, op, operands, operand_xs, lambda xs, on: _by_channel(delta_at(xs, on)))
        with claims_used() as used, ctx.rule(op, "delta"):
            terms = delta_at(operand_xs, ctx)
            if free:
                corner_ctx = _EvalContext(graph, ctx.assumptions, ctx.factors, like=ctx)    # the other corners' requirements
                corner_ctx.deviations, corner_ctx.checking = ctx.deviations, ctx.checking
                with corner_ctx.rule(op, "delta"):
                    for corner in corners[1:]:      # the change at the box's other corners
                        terms = {c: found + terms[c] for c, found in delta_at(corner, corner_ctx).items()}
        if free:
            _box_issues(ctx, op, [t.name for t in axes], free, corner_ctx.issues, "at a corner of")
            _boxed(ctx, op, [t.name for t in axes], graph.stream_of(out).name if _in_stream(op) else None, free,
                   _by_channel(terms), probe, points)
        if ctx.fell is not None:
            _record_falls(ctx, axes, points, free, _by_channel(terms), probe)
        claims_ok = not unattained.inputs(op, used, "delta")
        update_ok = name not in ctx.weak_params
        blurred = _blurred(op)
        params = _delta_params(op, scales, frozen, update_ok)
        # (a stream op's attained change is its carry, `_start_change`: no delta re-run drops its roles)
        whole = (claims_ok and update_ok and not blurred and not any(t in partial for t in rules.operands(op))
                 and not (_in_stream(op) and graph.stream_of(out).name in summed)
                 and (_in_stream(op) or not _role_gaps(_delta_readings(unattained, op, change, params,
                                                                       ctx.assumptions))))
        if injected and out in injected:
            terms[Channel.LOCAL] = terms[Channel.LOCAL] + [injected[out]]
        if _in_stream(op):
            stream = graph.stream_of(out).name
            previous = streams.get(stream, {})
            current = updated.get(stream, {})
            writes = {Channel.PROP: terms[Channel.PROP],
                      Channel.PROP_GROWN: terms[Channel.PROP_GROWN] + terms[Channel.SHARED] + terms[Channel.LOCAL]}
            updated[stream] = _merged(writes, previous, current)
            selected = streams.get(stream, updated[stream])
            stream_ops.append((stream, writes, selected))
            change[out] = {**NO_CHANGE, **selected}
            attained, rest = change[out] if whole else NO_CHANGE, change[out]
        else:
            change[out] = {c: mono_max(terms[c]) for c in CHANNELS}
            attained = rest = change[out]
            if not whole:       # the rule re-run on the attained contributions (`_attained_change`)
                carried = _carries_attained(op, ctx.unattained)
                kept = partial | blurred
                inputs = {t: change[t] if t not in kept else kept[t] if carried else NO_CHANGE
                          for t in rules.operands(op)}

                live = scales.get(name) if update_ok else frozen.get(name)
                scratch = _EvalContext(graph, ctx.assumptions, ctx.factors, like=ctx)
                scratch.deviations = ctx.deviations

                def run(on) -> dict:
                    return rule_memo.delta_terms(_delta_terms, op, operand_xs, inputs, live, frozen.get(name), on)
                typed = None if claims_ok else rule_memo.typed_delta(
                    lambda view: typed_run(unattained, op, "delta", lambda: run(view)), op, operand_xs, inputs, live,
                    frozen.get(name), scratch, zero_inits)
                found = run(scratch) if claims_ok else None if typed is None or not typed.tagged else typed.lo
                if scratch.issues:  # no lower witness at the filtered operands; keep the full upper reading
                    found = typed = None
                if found is not None and _role_gaps(readings := _delta_readings(unattained, op, inputs, params,
                                                                                 ctx.assumptions)):
                    found = _attained_roles(op, found, readings, [operand_xs], inputs, params, scratch)
                attained = NO_CHANGE if found is None else {c: mono_max(found[c]) for c in CHANNELS}
                if typed is not None and typed.tagged and update_ok and not any(t in partial for t in inputs):
                    # only its upper-only claims' terms and gone roles are unattained: they bound that part (else the
                    # whole change)
                    gone = {c: typed.rest[c] + [t for t in typed.lo[c] if t not in found[c]] for c in CHANNELS}
                    rest = {c: mono_max(gone[c]) for c in CHANNELS if gone[c]}
        if not whole:
            partial[out] = attained
            bounds = [v for v in rest.values() if v is not None]
            ctx.unattained_change[out.name] = mono_max(bounds) if bounds else None
        values = [v for v in attained.values() if v is not None]
        ctx.attained_change[out.name] = mono_max(values) if values else None
        own = [attained[c] for c in (Channel.SHARED, Channel.LOCAL) if attained[c] is not None]
        ctx.attained_own[out.name] = mono_max(own) if own else None
    # read on the pass from no change only (later passes: `updated == streams` catches it); not in a swept proof (each
    # comparison a read) or under a search budget (it counts the passes run)
    ctx.repeats = (not streams and not sweeping() and search_steps_remaining() is None
                   and _repeats(updated, stream_ops))
    return fwd, change, updated


def _merged(writes: dict, previous: dict, current: dict) -> dict:
    """A stream op's writes merged into its stream's change: the pass's input ``previous`` and its running ``current``."""
    return {c: mono_max(w + [v for v in (previous.get(c), current.get(c)) if v is not None]) for c, w in writes.items()}


def _repeats(updated: dict, stream_ops: list) -> bool:
    """Whether `_propagate` at ``updated`` repeats the pass that returned it exactly: every stream op read its stream's
    final change, so every rule reads the same inputs and writes the same, and merging those writes returns
    ``updated``."""
    def exact(change: dict) -> dict:
        return {c: exact_key(v) for c, v in change.items()}
    if any(exact(read) != exact(updated[stream]) for stream, _, read in stream_ops):
        return False
    again = dict(updated)
    try:
        for stream, writes, _ in stream_ops:
            again[stream] = _merged(writes, updated[stream], again[stream])
    except ScaleTooComplex:     # that pass would outgrow the cap: run it
        return False
    return all(exact(again[stream]) == exact(change) for stream, change in updated.items())


TRAINED_STREAM = ":trained stream"   # the variable an update op reads its stream at in training (`_start_change`)


def _start_change(op: Op, change: dict, assumptions: Assumptions, zero: dict) -> tuple[Tensor | None, list]:
    """The change of the stream's start, which an update op whose writes are all zero at init (read at their grown size)
    bounds them against besides the stream's init, where that start outgrows its init (`Assumptions.grown_starts`)."""
    if op.stream_role != "update" or any(not zero[t] for i, t in enumerate(op.inputs) if i != op.stream_input):
        return None, []
    stream = Graph.stream_of(op.output)
    if stream.name not in (assumptions.grown_starts or ()):
        return None, []
    source = stream.producer.inputs[stream.producer.stream_input]
    return source, [v for v in change[source].values() if v is not None]


def _stream_domain(op, xs, start, resolved=False):
    """Project only the state port of the Fold (`defn.fold.role`), at its LP or concrete bound."""
    inputs = list(xs)
    slot = op.stream_input
    inputs[slot] = start if resolved else mono_max([xs[slot], start])
    return inputs


def _forward_with_trained_stream(op: Op, xs: list, trained, p: ParamScales | None, ctx) -> list:
    """An update op's forward terms at its inputs' init scales, its rule's requirements (the writes' depth bound) at
    the stream's ``trained`` read (`_start_change`). Only the init call's claim readings are kept (`claim_reads`): its
    terms are the value; the trained call imposes requirements only."""
    ctx.requirements_only = True
    try:
        with claim_reads():
            rule_forward(op, _stream_domain(op, xs, trained, resolved=True), p, ctx)
    finally:
        ctx.requirements_only = False
    checking, ctx.checking = ctx.checking, False
    try:
        return rule_forward(op, xs, p, ctx)
    finally:
        ctx.checking = checking


def _zero_init(scales: ParamScales | None) -> bool | None:
    """Whether a parameter is exactly zero at init (a trainable zero-init one; None: no parameter)."""
    return None if scales is None else scales.sigma is None and scales.mu is not None


def _trained_stream_reads(graph: Graph, d: Derivation) -> dict[str, Mono]:
    """Each update op's stream read in training (`_start_change`) at ``d``: max(its stream input, the start's change),
    by the variable's owner."""
    reads = {}
    for op in graph.ops:
        stream = Graph.stream_of(op.output) if op.stream_role == "update" else None
        if stream is not None and stream.name in (d.assumptions.grown_starts or ()):
            change = d.delta[stream.producer.inputs[stream.producer.stream_input].name]
            changes = [] if change is None else [change]
            reads[op.output.name + TRAINED_STREAM] = mono_max([d.forward[op.inputs[op.stream_input].name], *changes])
    return reads


def _known(graph: Graph, d: Derivation) -> dict[str, Mono]:
    """The scales the next solve reads where it needs exact ones: forward scales and the update ops' stream reads."""
    return {**d.forward, **_trained_stream_reads(graph, d)}


def _grown_starts(graph: Graph, d: Derivation) -> tuple[str, ...]:
    """The streams whose start changes per step by more than its init on some axis (`Assumptions.grown_starts`)."""
    def grown(t: Tensor) -> bool:
        return d.delta[t.name] is not None and not d.delta[t.name].le(d.forward[t.name])
    return tuple(sorted(op.output.name for op in graph.ops
                        if op.stream_role == "start" and grown(op.inputs[op.stream_input])))


def _trained_scale(fwd: Mono, change: dict) -> Mono:
    return mono_max([fwd] + [v for v in change.values() if v is not None])


def _propagate_noise(graph: Graph, scales: dict[str, ParamScales], ctx: _EvalContext, fwd: dict,
                     change: dict) -> dict:
    """Every tensor's noise in each noise channel the graph injects into (`_noise_terms`), the residual streams'
    noise iterated to its fixed point as their changes are; "noise <= 1" checks go to ``ctx.issues``."""
    with _regimes_into(ctx):
        frozen = {name: ParamScales(s.sigma, None, s.grown) for name, s in scales.items()}
        trained = {t: _trained_scale(fwd[t], change[t]) for t in fwd}
        result = {}
        for c in _noise_channels(graph):
            streams: dict[str, Mono | None] = {}
            for _ in range(MAX_STREAM_ITERATIONS):
                noise = {t: None for t in graph.tensors.values() if t.producer is None}
                updated = dict(streams)
                for op in graph.ops:
                    name = op.param.name if op.param else None
                    operands = rules.operands(op)
                    terms = _noise_terms(op, [trained[t] for t in operands], [noise[t] for t in operands],
                                         frozen.get(name), ctx, c)
                    if _in_stream(op):
                        stream = graph.stream_of(op.output).name
                        updated[stream] = mono_max(terms + [v for v in (streams.get(stream), updated.get(stream))
                                                            if v is not None])
                        noise[op.output] = streams.get(stream, updated[stream])
                    else:
                        noise[op.output] = mono_max(terms)
                if updated == streams:
                    break
                streams = updated
            else:
                ctx.unsettle(f"residual streams' {c} did not reach a fixed point within {MAX_STREAM_ITERATIONS} "
                             f"sweeps; last state: {updated}")
            for t, value in noise.items():
                if value is not None:
                    # its row: the change's, whose closure (`rests_on`) covers the changes the noise reads
                    ctx.require_le(value, ONE, f"{t.name}'s {c} is O(1) per step", (t.name, "delta"))
            result[c] = noise
        return result


def _backward(graph: Graph, fwd: dict[Tensor, Mono], scales: dict[str, ParamScales],
              ctx: _EvalContext, seeds: dict[Tensor, list[Mono]] | None = None, symmetry=None,
              drop: frozenset = frozenset(), withheld: frozenset = frozenset(), at: dict | None = None,
              floor: dict | None = None, lower: Lowering | None = None, adjusted=None) -> tuple[dict, dict]:
    """Gradient scale of every tensor (the max of its consumers' contributions), and with ``symmetry``
    (`copies.Symmetry`) by (tensor, copy axis) the centered part of every gradient on a copy flow (None: copy-constant;
    else empty). ``seeds``: gradients entering at given tensors instead of the loss's (`_backward_sweep`'s): what is
    then returned is the part of the gradient that comes from those seeds (`provenance.derive_propagation`); a
    tensor with no growing dim passes none of it on (in the limit a sum over growing coordinates depends on the seeds'
    W0 only through moments: Z-dot of a scalar, claims.NETSOR_YANG_ZDOT).

    Two facts of the unrolled network that a representative block's single consumer does not show:
    * a tensor computed outside a stream's block and read by an op inside it (e.g. a global KV read by every decoder
      block, a conditioning vector read by every block) is read once per block: its gradient sums that op's
      contribution over the stream's depth (`_repeated_reads`);
    * every stream op's output stands for the stream at a typical layer, so it carries the stream's single gradient
      (the largest over its stream ops; swept to a fixed point, or solved exactly as the stream's change is in
      `_sweep_changes`: the outcome or refusal unsettles ``ctx``, inside `fixpoint.bounded` a pre-fixed point): what
      the representative block's consumers send to the stream reaches the stream's later ops too (e.g. a stream
      update passing the stream's gradient on to the tensor it writes). The solved streams are kept as
      ``ctx.stream_gradients``.

    ``at``: the streams' solved gradients, read at the earliest layer (`earliest_layer`) instead of solved: there every
    read a block's copies repeat sends its one copy unsummed, the stream's gradient is the larger of the solved one and
    what its own history reads send (`_earliest`), swept once more, and a tensor's gradient is at least its ``floor``
    (the representative's sum over the later copies, for the tensors the earliest layer holds)."""
    from .onset import loss_ignored           # cycle: onset imports solve
    repeated = _repeated_reads(graph, ctx.assumptions)
    # the loss's seeds only: other seeds read other positions
    unread = None if seeds is not None else (position_reads(graph),
                                             _depth_sums(graph, ctx.assumptions, _branch_reads(graph)))
    stream_of = {op: graph.stream_of(op.output).name for op in graph.ops if _in_stream(op)}
    ignored = loss_ignored(graph)
    # other seeds read other positions: only the loss's sweep keeps a source read at some positions at the max
    summed = (summed_cones(graph, ctx.assumptions)[0] if seeds is None else
              [c for c in entrywise_cones.cones(graph)[0].values() if not any(read in repeated for read in c.reads)])
    cones = tuple(c for c in summed if not c.reads & drop and _vanishing(fwd[c.source]))

    def sweep(state, checking=True):
        target = ctx
        if not checking:
            target = _EvalContext(graph, ctx.assumptions, ctx.factors, like=ctx)
            target.checking = False
        with nullcontext() if checking else unlogged():
            grad, centered, reads = _backward_sweep(graph, fwd, scales, target, repeated, stream_of, state, ignored,
                                                    seeds, symmetry, drop, unread, cones, withheld, floor or {},
                                                    lower, adjusted)
        target.certified_map = bool(freed())     # its rules run rule sets or shipped copy rules (`check_rule_sets`)
        updated: dict = {}
        for op, stream in stream_of.items():
            values = [(stream, grad[op.output])] + [((stream, a), v) for (t, a), v in centered.items() if t is op.output]
            for key, value in values:
                kept = [v for v in (updated.get(key), value) if v is not None]
                if kept:
                    updated[key] = mono_max(kept)
        return target, grad, centered, reads, updated

    def settled(state, grad, centered, reads):
        """The sweep at the fixed point ``state``, kept."""
        ctx.stream_gradients = state
        return grad, centered

    if at is not None:
        _, grad, centered, reads, _ = sweep(at)
        raised = _earliest(at, reads)
        return (grad, centered) if raised == at else sweep(raised)[1:3]
    streams: dict = {}               # stream -> gradient; (stream, axis) -> centered part
    count, capped = 0, ""
    while count < SOLVE_AFTER:       # sweeps that reach a new leaf do not count: the leaves are finitely many
        try:
            _, grad, centered, reads, updated = sweep(streams)
        except ScaleTooComplex as error:
            if not streams:
                raise
            capped = f" (a sweep outgrew the scale cap: {error})"
            break
        if updated == streams:
            return settled(streams, grad, centered, reads)
        count = count + 1 if updated.keys() == streams.keys() else 0
        streams = updated

    bounds = fixpoint.bounds()
    mark = None if bounds is None else len(bounds)
    try:
        least = _least_fixed_point(sweep, streams, set(_leaves(streams)))
        _, solved_grad, solved_centered, solved_reads, updated = sweep(least)
    except (NotUniform, Unsolved, Diverges, Jumps, ScaleTooComplex) as error:
        if mark is not None:
            del bounds[mark:]
        if sweeping():
            raise NotUniform(f"the exact least fixed point refused inside a swept step: {error}") from None
        # refused, not derived: the first loop's chain from no gradient goes on, a block deeper per sweep; a state the
        # sweep maps to itself is every deeper block's gradient, monotone map or not (then not always the least)
        if not (capped or isinstance(error, (Diverges, Jumps))):
            try:
                for _ in range(MAX_STREAM_ITERATIONS):
                    _, grad, centered, reads, updated = sweep(streams)
                    if updated == streams:
                        return settled(streams, grad, centered, reads)
                    streams = updated
            except ScaleTooComplex as cap:
                capped = f" (a sweep outgrew the scale cap: {cap})"
        with message():
            issue = f"residual stream gradients {_outcome(error)}{capped}; last iterate: {streams}"
        ctx.unsettle(issue)
        ctx.unsolved[issue] = _unsolved_streams(error, streams)
        return grad, centered
    _check_solved_streams(least, updated, mark is not None and len(bounds) > mark)
    return settled(least, solved_grad, solved_centered, solved_reads)


def _backward_sweep(graph: Graph, fwd, scales, ctx, repeated: dict, stream_of: dict, streams: dict,
                    ignored: frozenset[str], seeds: dict[Tensor, list[Mono]] | None = None, symmetry=None,
                    drop: frozenset = frozenset(), unread: tuple | None = None, cones: tuple = (),
                    withheld: frozenset = frozenset(), floor: dict | None = None, lower: Lowering | None = None,
                    adjusted=None):
    """One reverse sweep of `_backward`, with the streams' gradients (and centered parts) of the previous sweep; the
    tensors the loss is invariant to (``ignored``, `onset.loss_ignored`) have none; the edges ``drop`` (id(op), input
    index) pass none, those in ``lower`` their witnessed part (`_attained_by_order`). Also returns, by history stream
    start, what each of its reads sends it at the earliest layer, one copy each (`_earliest`). ``unread``:
    (`position_reads`, the branch reads' `_depth_sums`): where the loss reads a tensor at some positions only, the
    gradient at the others is also swept (its branch reads summed over the blocks, the rest the outputs' such gradient
    through `rules.backward`), and a tensor read at none of them carries that. A vanishing source of the ``cones``
    (`entrywise_cones`) reads each exit's gradient times its own scale to the exit's order, not its paths' max.
    ``floor``: a gradient each tensor has at least (`_backward`)."""
    floor = floor or {}
    contributions: dict[Tensor, list[Mono]] = {t: [floor[t]] if floor.get(t) is not None else []
                                               for t in graph.tensors.values()}
    (positions, edge_reads), branch = unread or (({}, {}), {})
    # A key records that the unread route was used, even if its rule supplied no numerical term.
    elsewhere: dict[Tensor, list[Mono]] = {}
    reads: dict[Op, list] = {}                   # history stream start -> its reads' gradients per copy
    parts: dict[tuple, list[Mono]] = {}           # (tensor, axis) -> centered contributions
    axes = (lambda t: frozenset()) if symmetry is None else symmetry.axes
    seeded = seeds is not None
    cut = frozenset().union(*(c.reads for c in cones))
    if adjusted is not None:
        # A local rule alone cannot witness an aggregate with extra summands or restricted edges.
        adjusted.update(t.name for t in floor)
        adjusted.update(op.output.name for op in stream_of)
        adjusted.update(c.source.name for c in cones)
    exits: dict[Tensor, list[tuple[Tensor, int]]] = {}
    for c in cones:
        for e, k in c.orders.items():
            exits.setdefault(e, []).append((c.source, k))
    if seeds is None:
        # per entry, the one each loss's objective reduces to (`objectives.seed`), auxiliary losses included
        seeds = {t: [objective_seed(graph, t)] for t in graph.loss_inputs}
    for t, values in seeds.items():
        contributions[t].extend(values)
        for a in axes(t):
            parts.setdefault((t, a), []).extend(values)
    grad: dict[Tensor, Mono | None] = {}
    centered: dict[tuple, Mono | None] = {}

    def route(op, i, t):
        """Which readings feed this edge, even if a rule returns no contribution or its seed was empty."""
        edge = id(op), i
        read = edge_reads.get(edge)
        summed = edge in branch
        unread_only = read is not None and read.unread and not summed
        kept = edge not in cut and edge not in withheld and (not unread_only or op.output in elsewhere)
        # A branch's read reaches its unread positions (where undetermined, it may).
        partial = _partial(positions.get(t))
        direct = partial and summed and (read is None or read.must is None or not read.exact)
        if partial and (direct or op.output in elsewhere):
            elsewhere.setdefault(t, [])
            kept = True
        return kept, unread_only, direct

    for op in reversed(graph.ops):
        if op.output.name in ignored:
            grad[op.output] = None
            centered.update({(op.output, a): None for a in axes(op.output)})
            continue
        typical = streams.get(stream_of[op]) if op in stream_of else None
        g = mono_max(contributions[op.output] + ([typical] if typical is not None else []))
        if seeded and total_size(op.output.dims) == ONE:
            # finitely many sums over growing coordinates: their dependence on the seeds' W0 vanishes; a tensor fixed
            # along some axes only keeps it (the conservative reading on every axis)
            g = None
        grad[op.output] = g
        for a in axes(op.output):
            typical = streams.get((stream_of[op], a)) if op in stream_of else None
            found = parts.get((op.output, a), []) + ([typical] if typical is not None else [])
            centered[(op.output, a)] = mono_max(found) if found else None
        if g is None:
            ctx.absent[op] = set()
            for i, t in enumerate(op.inputs):
                if (id(op), i) not in drop and route(op, i, t)[0]:
                    ctx.absent[op].add(i)
            for source, k in exits.get(op.output, ()):
                if fwd[source] is not None or k == 0:
                    ctx.shortcuts[op.output.name].add(source.name)
            continue
        ctx.absent.pop(op, None)
        for source, k in exits.get(op.output, ()):     # phi_e'(u) g: u^k g, none at an exact zero u with k > 0
            if fwd[source] is not None or k == 0:
                order = ONE if k == 0 else fwd[source] * k
                contributions[source].append(g + order)
                ctx.shortcuts[op.output.name].add(source.name)
                for a in axes(source):
                    if centered.get((op.output, a)) is not None:
                        parts.setdefault((source, a), []).append(centered[(op.output, a)] + order)
        p = scales[op.param.name] if op.param else None
        factor = ctx.factor(op) if op.has_factor else None
        xs = [fwd[t] for t in op.inputs]

        def run(corners, on=ctx, op=op, g=g, p=p, factor=factor):
            if symmetry is None:
                return (_largest([_consume(on, op, xs, p, "backward", rules.backward, g, p, factor, ctx.assumptions,
                                           activations=fwd) for xs in corners]),
                        [{} for _ in op.inputs])
            on.copy_reads.add(op.output.name)
            out = {a: centered[(op.output, a)] for a in axes(op.output)}
            found = [_consume(on, op, xs, p, "backward", rules.copy_backward, g, p, factor, ctx.assumptions,
                              ctx.numeric_scales, symmetry.at(op, fwd[op.output], out), activations=fwd)
                     for xs in corners]
            return (_largest([gxs for gxs, _ in found]),
                    [{a: mono_max(c[i][a] for _, c in found if c[i].get(a) is not None)
                      for a in dict.fromkeys(a for _, c in found for a in c[i])} for i in range(len(found[0][1]))])

        inputs, points, free, probe, corners = _interval(
            ctx, op, op.inputs, xs, lambda xs, on, run=run: run([xs], on)[0])
        gxs, cxs = run(corners)
        if free:
            _boxed(ctx, op, [t.name for t in inputs], stream_of.get(op), free, gxs, probe, points)
        if ctx.fell is not None:
            _record_falls(ctx, inputs, points, free, gxs, probe)
        u = mono_max(elsewhere[op.output]) if op.output in elsewhere else None

        def unread_run(corners=corners, op=op, u=u, p=p, factor=factor):
            return _largest([_consume(ctx, op, xs, p, "backward", rules.backward, u, p, factor, ctx.assumptions,
                                      activations=fwd) for xs in corners])
        uxs = unread_run() if u is not None else [None] * len(op.inputs)
        lowered = None
        if lower is not None and any((id(op), i) in lower.sites for i in range(len(op.inputs))):
            # witnessed parts at the upper corner alone: a box's lower corner bounds, it witnesses nothing
            lowered = (_witnessed_parts(lower.unattained, op, lambda: run([xs])[0]),
                       _witnessed_parts(lower.unattained, op, lambda: unread_run([xs])) if u is not None
                       else [None] * len(op.inputs))
        for i, (t, gx) in enumerate(zip(op.inputs, gxs)):
            edge = (id(op), i)
            read = edge_reads.get(edge)
            if adjusted is not None and (
                    free or edge in repeated or edge in branch or edge in drop or edge in cut or edge in withheld
                    or lowered is not None or _partial(read) or _partial(positions.get(t))
                    or read is not None and read.unread or axes(t) or axes(op.output)):
                adjusted.add(t.name)
            if edge in drop:
                continue
            kept, unread_only, direct = route(op, i, t)
            if kept:
                ctx.edges.add(edge)
            cx_of, ux, ux_of = cxs[i], None, uxs[i]
            if lowered is not None and (id(op), i) in lower.sites:   # its witnessed part (no centered part attained)
                gx, cx_of, ux_of = lowered[0][i], {}, lowered[1][i]
            # an edge the loss reads at no position or feature part (an empty table row, a concat part a slice
            # drops) sends only what reaches the output's unread positions (none where it is read at every one); a
            # cut branch edge's reads are the branch's, summed below
            if unread_only:
                gx = ux_of
                cx_of = {a: None if cx is None or gx is None else mono_min([cx, gx]) for a, cx in cx_of.items()}
            if _partial(positions.get(t)):      # read at some positions only
                summed = edge in branch
                ux = gx if direct else ux_of
                if ux is not None:
                    elsewhere[t].extend([ux + gain for gain in branch[edge]] if summed else [ux])
                # read at no position: only the unread gradient reaches it (none reaching it: liveness's, kept a
                # bound); at undetermined ones (joined over its readers, so at every edge) the smaller of the two, a
                # direct none kept (an eps sized there damps neither)
                if (id(op), i) not in withheld and not summed and ux is not None and (
                        gx is not None if not positions[t].exact else positions[t].may == frozenset()):
                    gx = ux if positions[t].may == frozenset() else mono_min([gx, ux])     # centered parts at most it
                    cx_of = {a: None if cx is None else mono_min([cx, gx]) for a, cx in cx_of.items()}
            if (id(op), i) in withheld:     # its direct reading withheld: the unread positions' alone, if any
                gx = ux
                cx_of = {a: None if cx is None or gx is None else mono_min([cx, gx]) for a, cx in cx_of.items()}
            if gx is None or (id(op), i) in cut:   # none reaches it (e.g. a stopped one), or its cone's exits send it
                continue
            gains, start = repeated.get(edge, (None, None))
            if op.output.name in ctx.assumptions.earliest:      # one copy: the earliest layer's (the floor the rest)
                gains = None
                if start is not None and at_earliest(op, start.output, ctx.assumptions):
                    reads.setdefault(start, []).append(gx)
            contributions[t].extend([gx] if gains is None else [gx + gain for gain in gains])
            for a, cx in cx_of.items():
                if cx is not None:
                    parts.setdefault((t, a), []).extend([cx] if gains is None else [cx + gain for gain in gains])
    for t in graph.tensors.values():
        if t.producer is None:
            grad[t] = None if t.name in ignored else mono_max(contributions[t])
            for a in axes(t):
                found = [] if t.name in ignored else parts.get((t, a), [])
                centered[(t, a)] = mono_max(found) if found else None
    return grad, centered, reads


def _free(xs: list, lows: list) -> dict[int, Scale]:
    """By input, the lower end of its box where it has one below its scale (the interval recurrence's, a theorem on
    paper): its lower bound, or the smaller of the two on each ray where that bound is not below the scale."""
    found = {}
    for i, (x, low) in enumerate(zip(xs, lows)):
        if low is not None and x is not None:
            end = low if low.le(x) else mono_min([low, x])
            if end != x:
                found[i] = end
    return found


def _interval(ctx, op, operands, xs, run):
    """One coordinate per tensor, expanded into every occurrence for actual and synthetic reads."""
    if not ctx.low and ctx.fell is None:
        return operands, xs, {}, None, [xs]
    inputs = list(dict.fromkeys(operands))
    index = {t: i for i, t in enumerate(inputs)}
    scales = dict(zip(operands, xs))
    points = [scales[t] for t in inputs]

    def expand(at):
        return [at[index[t]] for t in operands]

    def probe(at):
        scratch = _EvalContext(ctx.graph, ctx.assumptions, ctx.factors, like=ctx)
        scratch.deviations = ctx.deviations
        found = run(expand(at), scratch)
        return None if scratch.issues else found

    free = _free(points, [ctx.low.get(t) for t in inputs])
    if free and primitives.of(op).conditional(op):
        # Inequalities between envelopes need not hold inside even when every vertex passes.
        # Report concrete endpoint failures; otherwise decline the interval (onset states any dropped box).
        with _isolated():
            if probe(points) is None:
                return inputs, points, {}, probe, [xs]
            low = [free.get(i, x) for i, x in enumerate(points)]
            if probe(low) is None:
                return inputs, points, free, probe, [xs, expand(low)]
        _box_issues(ctx, op, [t.name for t in inputs], free, ["no interior requirement bound"], "over")
        return inputs, points, {}, probe, [xs]
    else:
        free = _falling(probe, points, free)
    return inputs, points, free, probe, [expand(c) for c in _corners(points, free)]


def _falling(run, xs: list, free: dict[int, Scale]) -> dict[int, Scale]:
    """``free`` narrowed to the inputs ``run`` falls in (`_falls`, at the upper corner): over the box of one it does not
    fall in, a max-plus rule's largest value sits at its upper end (a lemma on paper)."""
    if not free:
        return free
    with _isolated():
        upper = run(xs)
    if upper is None:
        return {}       # the real upper call records the failure; there is no valid box to expand
    return {i: free[i] for i in _falls(run, xs, free, upper, set(range(len(xs))) - free.keys())}


def _box_issues(ctx, op: Op, names: list[str], free: dict[int, Scale], issues: list[str], where: str) -> None:
    """Each of ``issues`` (a requirement or probe failing in ``free``'s box) as ``ctx``'s, resting on those boxes."""
    boxes = frozenset(names[i] for i in free)
    for issue in issues:
        text = f"{op.output.name}: {issue} {where} the box of {sorted(boxes)}"
        ctx.issue(text)
        ctx.box_issues[text] = boxes


def _corners(xs: list, free: dict[int, Scale]) -> list[list]:
    """The corners of the box each input in ``free`` spans from its lower end to its scale, the upper corner (``xs``)
    first: a max-plus rule's largest value over the box sits at one of them (a lemma on paper)."""
    corners = []
    for picks in itertools.product((False, True), repeat=len(free)):
        corner = list(xs)
        for (i, end), pick in zip(free.items(), picks):
            if pick:
                corner[i] = end
        corners.append(corner)
    return corners


LOWERED = Mono.of(**{"lowered input": -1})      # `_falls`' probe: an input lowered on an axis of its own


def _by_channel(terms: dict) -> list:
    """A change's largest term per channel (None: none), in `CHANNELS`' order."""
    return [mono_max(terms[c]) if terms[c] else None for c in CHANNELS]


def _isolated() -> ExitStack:
    """A probe read apart from the derivation: its claims, regimes and branches are not the derivation's (the memo
    serves it: a replay equals a run, its logs replayed into these)."""
    stack = ExitStack()
    for context in (claims_used(), claim_reads(), captured_regimes(), unrecorded()):
        stack.enter_context(context)
    return stack


def _boxed(ctx, op: Op, names: list[str], stream: str | None, free: dict[int, Scale], largest: list,
           run: Callable[[list], list], xs: list) -> None:
    """Records in ``ctx.boxed`` the inputs (by name) of ``free`` whose box raised ``largest`` (the corners' reading)
    above the upper corner's; where the rule reads above its corners' at the box's centre (not max-plus there, so Lemma
    0 does not bound it: a probe, not a proof of the form), an issue resting on those boxes (`_box_issues`)."""
    with _isolated():
        upper = run(xs)
    if upper != largest:
        ctx.boxed.setdefault(stream, set()).update(names[i] for i in free)
    centre = [(x + free[i]) / 2 if i in free and is_mono(x) and is_mono(free[i]) else x
              for i, x in enumerate(xs)]
    if centre != xs:
        with _isolated():
            inside = run(centre)
        if inside is None:
            _box_issues(ctx, op, names, free, ["rule requirements failed"], "at the centre of")
        elif any(r is not None and (h is None or not r.le(h)) for r, h in zip(inside, largest)):
            _box_issues(ctx, op, names, free, [f"{op.kind}'s rule exceeds its corners' reading"], "at the centre of")


def _record_falls(ctx, tensors: list[Tensor], xs: list, free: dict[int, Scale], largest: list,
                  run: Callable[[list], list]) -> None:
    """Records in ``ctx.fell`` the inputs ``run`` falls in (`_falls`), by name, each with whether it had a lower bound
    (`_EvalContext.low`); an input already recorded so is not probed again."""
    bounded = [t in ctx.low for t in tensors]
    probed = {i for i, t in enumerate(tensors) if bounded[i] in ctx.fell.get(t.name, ())}
    for i in _falls(run, xs, free, largest, probed):
        ctx.fell.setdefault(tensors[i].name, set()).add(bounded[i])


def _falls(run: Callable[[list], list], xs: list, free: dict[int, Scale], largest: list, skip: set[int]) -> list[int]:
    """The inputs (outside ``skip``) whose lowering alone (by `LOWERED`) at either end of its box raises some result of
    ``run`` above ``largest`` on some ray: those it falls in (a normaliser divides by its input). Read apart from the
    derivation (`_isolated`); a rule that refuses the probe falls, the conservative reading, except inside a proof
    (`exponents.sweeping`): there a slice may answer it, so the refusal refuses the proof."""
    found = []
    for i, x in enumerate(xs):
        if x is None or i in skip:
            continue
        for end in (x, free[i]) if i in free else (x,):
            probed = [end + LOWERED if j == i else y for j, y in enumerate(xs)]
            with _isolated():
                try:
                    raised = run(probed)
                except DerivationError:
                    if sweeping():
                        raise
                    raised = None
            if raised is None or any(r is not None and (h is None or not r.le(h)) for r, h in zip(raised, largest)):
                found.append(i)
                break
    return found


def _largest(readings: list[list]) -> list:
    """By input, the largest of the corners' gradients (None: none at any)."""
    return [mono_max(g for g in found if g is not None) for found in zip(*readings)]


def _witnessed_parts(unattained: Unattained, op: Op, run: Callable[[], list]) -> list:
    """By input, the witnessed part (`bound_types.typed_run`) of ``run()``'s backward gradients at op (None: none)."""
    typed = typed_run(unattained, op, "backward", lambda: {i: [] if gx is None else [gx] for i, gx in enumerate(run())})
    found = {} if typed is None else {i: mono_max(terms) for i, terms in typed.lo.items()}
    return [found.get(i) for i in range(len(op.inputs))]


def summed_cones(graph: Graph, a: Assumptions) -> tuple[tuple, tuple[Tensor, ...]]:
    """The `entrywise_cones` the backward sweep reads summed, and the sources of those it keeps at the max: no order
    derived, or reads it sums otherwise (a block's repeated read, a tensor the loss reads at some positions only)."""
    found, undetermined = entrywise_cones.cones(graph)
    if not found:
        return (), undetermined
    repeated, positions = _repeated_reads(graph, a), position_reads(graph)[0]
    kept = [c for c in found.values() if not any(read in repeated for read in c.reads)
            and not _partial(positions[c.source])]
    return tuple(kept), (*undetermined, *(c.source for c in found.values() if c not in kept))


def _vanishing(x: Mono | Envelope | None) -> bool:
    """Whether a forward scale is at most Theta(1) on every ray and below it on some (None: exactly zero)."""
    return x is None or (x.le(ONE) and not ONE.le(x))


def stack_reads(graph: Graph) -> frozenset[str]:
    """The outputs of the ops reading a depth stack (`Primitive.keeps_writes`)."""
    return frozenset(op.output.name for op, _, _ in _history_reads(graph))


def profiled_reads(graph: Graph) -> frozenset[str]:
    """The `stack_reads` whose scale the loss sees (no normaliser after them: `onset.loss_scale_invariant`)."""
    from .onset import loss_scale_invariant        # cycle: onset imports solve
    return stack_reads(graph) - loss_scale_invariant(graph)


def _history_reads(graph: Graph):
    """(op, input index, stream start) of every read of a history stream (`Primitive.keeps_writes`) by an op outside
    it."""
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            if not _in_stream(op) and t.producer is not None and _in_stream(t.producer):
                start = graph.stream_of(t).producer
                if primitives.of(start).keeps_writes:
                    yield op, i, start


def state_reads(graph: Graph, d) -> dict[tuple[int, int], tuple[Op, Mono | None, Stated]]:
    """(id(op), input index) -> (op, the scale its own parameter's gradient sees that input at, the premise), for the
    inputs a trained read of a history stream declares its projection off the state removes
    (`Primitive.state_projection`) where the loss ignores the read's scale (not `profiled_reads`): what is left of
    them is minus the sources the projection keeps (g . sum_s alpha_s v_s = 0): the updates' writes summed over the
    depth, as their own `Primitive.depth_share` sums them at ``d``'s scales (a derivation's, or `DepthScales`; one
    block's at the earliest layer, `earliest_layer`), and the read's other inputs: the init sums, at the training scale
    the changes' too. None where an update's sum is not
    derived: the state is kept, not a derived reading. A read no source survives the projection of is refused."""
    from .roles import blocks
    profiled, found = profiled_reads(graph), blocks(graph)
    training = d.assumptions.gradient_scale == GradientScale.TRAINING
    writes: dict[tuple[Op, bool], list[Mono | None]] = {}
    out = {}

    def trained(init: Mono, change: Mono | None) -> Mono:
        return mono_max([init] + ([change] if training and change is not None else []))
    for op, i, start in _history_reads(graph):
        declared = primitives.of(op).state_projection(op, i)
        if declared is None or op.output.name in profiled or op.param is None or not op.param.trainable:
            continue
        removed, premise = declared
        block = found.get(start.output.name)
        kept = [t for j, t in enumerate(op.inputs) if j not in removed]
        if block is None and not kept:
            raise DerivationError(
                f"{op.output.name}: no source survives the projection off the read's direction (no update op writes "
                f"to the stream {start.output.name}, and the read has no other input), so the gradient of its "
                f"parameter {op.param.name} sees none: freeze the parameter or write through an update")
        first = at_earliest(op, start.output, d.assumptions)
        if block is not None and (start, first) not in writes:
            shares = [primitives.of(update).depth_share(update, d) for update in block.updates]
            writes[(start, first)] = [trained(s.each, s.each_change) if first else
                                      None if s.init is None else trained(s.init, s.change) for s in shares]
        sums = (writes[(start, first)] if block is not None else []) + [
            trained(d.forward[t.name], d.delta.get(t.name)) for t in kept]
        seen = None if None in sums else mono_max(sums)
        out.update({(id(op), j): (op, seen, premise) for j in removed})
    return out


def read_states(graph: Graph, d) -> dict[tuple[int, int], Mono]:
    """`state_reads`' scales where derived: what `_param_uses` passes a read's parameter in place of its inputs'."""
    return {key: seen for key, (_, seen, _) in state_reads(graph, d).items() if seen is not None}


def _changes(change: dict) -> dict[str, Mono | None]:
    """Each tensor's change by name, the largest over its channels (`Derivation.delta`)."""
    return {t.name: mono_max(v for v in by.values() if v is not None) for t, by in change.items()}


def _mean_scales(graph: Graph, fwd: dict, scales: dict[str, ParamScales], ctx) -> tuple[dict, dict]:
    """`Derivation.write_means` and `Derivation.buffered_means` at the forward scales ``fwd``."""
    def mean_scale(op, buffers_differ=False):
        means = _write_means(graph, op, fwd, OwnExponents(scales, ctx), buffers_differ)
        return None if means is None else mono_max(t for terms in means.values() for t in terms)
    return ({op.output.name: mean for op in graph.ops if (mean := mean_scale(op)) is not None},
            {op.output.name: mean_scale(op, True) for op in _buffered_updates(graph, ctx.assumptions)})


def _state_read_premises(d: Derivation) -> None:
    """State on each read's parameter what `state_reads` did with it: its premise where it reads the writes' sum,
    `UNDERIVED_DEPTH_SUM` where the state was kept."""
    for op, seen, premise in state_reads(d.graph, d).values():
        premise = UNDERIVED_DEPTH_SUM if seen is None else premise
        d.stated = tuple(dict.fromkeys(d.stated + (premise,)))
        d.param_stated[op.param.name] = tuple(dict.fromkeys(d.param_stated.get(op.param.name, ()) + (premise,)))


def _earliest_layer_premises(d: Derivation) -> None:
    """State `EARLIEST_LAYER` on each parameter whose stream block's layers read it differently."""
    for name, r in d.params.items():
        if r.layer_grads:
            d.stated = tuple(dict.fromkeys(d.stated + (EARLIEST_LAYER,)))
            d.param_stated[name] = tuple(dict.fromkeys(d.param_stated.get(name, ()) + (EARLIEST_LAYER,)))


def _earliest(streams: dict, reads: dict) -> dict:
    """``streams`` with each history stream's gradient at its earliest entries': the larger of the solved one (the sum
    over the later blocks' copies) and what its reads send at the earliest layer, one copy each (``reads``); its
    centered parts at least that gradient (an upper bound: raising a part by the total's raise can under-state a part
    the reads dominate where another term sets the typical total)."""
    out = dict(streams)
    for start, found in reads.items():
        typical = streams.get(start.output.name)
        if typical is None:
            continue
        earliest = mono_max([typical, *found])
        for key, value in streams.items():
            if isinstance(key, tuple) and key[0] == start.output.name:
                out[key] = mono_max([value, earliest])
        out[start.output.name] = earliest
    return out


def _repeated_reads(graph: Graph, a: Assumptions) -> dict[tuple[int, int], tuple[list, Op | None]]:
    """(id(op), input index) -> the gain terms of the sum over blocks, for every input of an op in a stream's block
    (`roles.blocks`) that every copy of the block reads: a tensor computed outside the block that is not part of a
    stream, or the stream itself when its start keeps every block's writes as entries that every later block reads
    (`Primitive.keeps_writes`, a depth stack) and the op reads it (is not a stream op), paired with that start (at the
    earliest layer it sends its one copy, `_backward`; else None). The executor runs the block once per layer, every
    copy reading the same tensor (or entry), so its gradient sums the copies' contributions (the multivariate chain
    rule). The sum's coherence is that of the copies' backward signals: independent at init (``gradient_scale`` "init":
    each block's own random weights), else that of their grown parts, which carry the stream's gradient (the init parts
    do not, an upper bound): the transpose of the grown maps acting on a change, so read as the forward reads those
    ("prop_grown", `rules.depth_coherence`). A read into a gate zero at init (`_built_repeated_reads`) reads at that
    coherence at init too: its term is already the gate's grown part. Any other stream tensor is left out: a stream op's
    output stands for the stream at one typical layer, read once per layer."""
    found = _block_reads(graph)
    gains = _depth_sums(graph, a, found)
    return {key: (gains[key], block.stream.producer if history else None)
            for block, reads in found for key, history in reads.items()}


def _depth_sums(graph: Graph, a: Assumptions, found: list[tuple[Block, Iterable[tuple[int, int]]]]) -> dict:
    """(id(op), input index) -> the gain terms of the sum over its block's copies of each read ``found`` lists per
    block, at the coherence `_repeated_reads` reads."""
    built = _built_repeated_reads(graph) if a.gradient_scale == GradientScale.INIT else None
    out = {}
    for block, keys in found:
        start = block.stream.producer
        hows = {rules.depth_coherence(rules.Channel.PROP_GROWN, op, a) for op in block.updates}   # aligned if tied
        grown = Coherence.ALIGNED if Coherence.ALIGNED in hows else hows.pop()
        depth = primitives.of(start).stream_depth(start)
        for key in keys:
            how = Coherence.INDEPENDENT if built is not None and key not in built else grown
            out[key] = rules.sum_gains(depth, how)
    return out


def _branch_reads(graph: Graph) -> list[tuple[Block, list[tuple[int, int]]]]:
    """Per stream block, its non-stream ops' reads of the stream (id(op), input index): each block's branch reads the
    stream at its own layer."""
    from .roles import blocks
    return [(block, [(id(op), i) for op in block.ops if not _in_stream(op) for i, t in enumerate(op.inputs)
                     if t.producer is not None and _in_stream(t.producer) and graph.stream_of(t) is block.stream])
            for block in blocks(graph).values()]


def position_reads(graph: Graph) -> tuple[dict, dict]:
    """(per tensor, what the loss reads of it through no stream's branch read, `_branch_reads`; per edge, what it
    reads: `index_maps.reads`). At a tensor's unread positions its gradient is what the branches send, summed over the
    blocks (`_backward_sweep`). Once per graph within a `rule_memo` scope."""
    return rule_memo.once(("position reads", graph), graph, lambda: index_maps.reads(graph, _branched(graph)))


def _branched(graph: Graph) -> frozenset:
    """The edges a stream's branch reads (`_branch_reads`), cut from `position_reads`."""
    return frozenset(key for _, keys in _branch_reads(graph) for key in keys)


def _partial(read) -> bool:
    """Whether a tensor is read at some positions only (not every one; None: no read tracked)."""
    return read is not None and read.must is not None


def _block_reads(graph: Graph) -> list[tuple[Block, dict[tuple[int, int], bool]]]:
    """Per stream block, the reads `_repeated_reads` sums over blocks: (id(op), input index) -> whether it is a read of
    the stream's history (a depth stack's entries)."""
    from .roles import blocks
    out = []
    for block in blocks(graph).values():
        history = primitives.of(block.stream.producer).keeps_writes
        inside = {op.output for op in block.ops}
        reads: dict[tuple[int, int], bool] = {}
        out.append((block, reads))
        for op in block.ops:
            for i, t in enumerate(op.inputs):
                if t.producer is not None and _in_stream(t.producer):
                    if history and not _in_stream(op) and graph.stream_of(t) is block.stream:
                        reads[(id(op), i)] = True
                elif t not in inside:
                    reads[(id(op), i)] = False
    return out


def _built_repeated_reads(graph: Graph) -> frozenset[tuple[int, int]]:
    """The reads of `_block_reads`, in a block of growing depth, that reach a per-block gate through no random
    parameter, no stream op and no other consumer (`_gated_reads`): each block's term is the gate's grown part acting
    on its gradient, a self-product of what its updates read (`assumptions.BUILT_READ_COHERENCE`)."""
    return _gated_reads(graph)[0]


def _gated_reads(graph: Graph) -> tuple[frozenset[tuple[int, int]], frozenset[tuple[int, int]]]:
    """(built, behind a random parameter): the reads of `_block_reads`, in a block of growing depth, by what their
    forward paths reach. A gate is a trained parameter zero at init (the enclosing scope's zero set,
    `provenance.zero_at_init`), not depth-tied, whose zero leaves the read input's gradient identically zero
    (`Primitive.backward_zero`) and which varies along every growing dim of that input (a matrix, a per-feature gain;
    a growing key dim counts too, the conservative reading). Built: every path reaches a gate through no random
    parameter and no stream op. Behind: some path reaches one past a random parameter (`RANDOM_READER_CLT`)."""
    from .provenance import cached     # cycle: provenance imports solve

    def compute():
        consumers, memo = _consumers(graph), {}
        out = {"built": set(), "behind": set()}
        for block, reads in _block_reads(graph):
            start = block.stream.producer
            if rules.sum_grows(primitives.of(start).stream_depth(start)):
                for op in block.ops:
                    for i in range(len(op.inputs)):
                        if (id(op), i) in reads and (found := _gate_reach(graph, consumers, memo, op, i)) is not None:
                            out[found].add((id(op), i))
        return frozenset(out["built"]), frozenset(out["behind"])
    return cached(("gated reads",), graph, compute)


def _consumers(graph: Graph) -> dict[int, list[tuple[Op, int]]]:
    """By tensor id, the (op, input index) pairs reading it."""
    consumers: dict[int, list[tuple[Op, int]]] = {}
    for op in graph.ops:
        for i, t in enumerate(op.inputs):
            consumers.setdefault(id(t), []).append((op, i))
    return consumers


def _gate_reach(graph: Graph, consumers: dict[int, list[tuple[Op, int]]], memo: dict[int, str | None], op: Op,
                i: int) -> str | None:
    """What input ``i`` of ``op`` reaches (`_gated_reads`): "built", "behind" or None (no gate, or a zero parameter that
    does not gate this input: conservative); ``memo``: by op id, what its output reaches."""
    from .provenance import zero_at_init     # cycle: provenance imports solve
    p = op.param
    if _in_stream(op):
        return None
    if p is not None and zero_at_init(p):
        growing = {d.name for d in op.inputs[i].dims if d.size.powers}
        gate = (p.trainable and not p.depth_tied
                and primitives.of(op).backward_zero(op, [False] * len(op.inputs), True)[0][i]
                and (p.is_matrix or growing <= {d.name for d in p.shape}))
        return "built" if gate else None
    if id(op) not in memo:
        found = [_gate_reach(graph, consumers, memo, c, j) for c, j in consumers.get(id(op.output), ())]
        random = p is not None and primitives.differs_at_init(op)
        memo[id(op)] = ("behind" if any(found) else None) if random else (
            "built" if found and all(f == "built" for f in found) else "behind" if "behind" in found else None)
    return memo[id(op)]
