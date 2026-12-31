"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

import functools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from fractions import Fraction

from . import core, finite_width
from .assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY,
                          EXCHANGE_EXECUTION_ARITHMETIC, MAXIMALITY_UNCHECKED, ONSET_EPS_SCHEDULE, PER_TOKEN_POSITIONS,
                          UNIT_BASE_RATIOS, UNIT_LOSS_GRADIENT, UNREACHED_PARAMETER, Decided, Decision, Deduplicated,
                          NotDerived, Stated)
from .capture import Capture
from .claims import SIGN_UPDATE_COHERENCE
from .claims.core import claims_computed
from .crossover import FLOORED_DIVISOR, Crossover
from .errors import DerivationError, EngineBug
from .graph import Tensor
from .calculus import DecayRadius, Optimizer, stock_class, update_descriptors, update_identity, with_settings
from .context_count import CONTEXT_CLOCKS, CONTEXT_IN_BATCH, CONTEXT_JOINT_COUNT, context_reading
from .contract import Contract, mismatch
from .decay_reading import DECAY_BOX, DECAY_HORIZON, DecayReading, DecayRun, Reading, readings, run_record, step_shares
from .defn import memo as structural
from .exponents import ONE, Envelope, Mono, is_envelope, mono_max
from .linear_filter import Filter
from .sde import (OPTIMUM_TRANSFER, B, D, BaseHyperparameters, CertificateStatus, CorrectorStatus, Exposure,
                  MixedExposure, TrainingScale, Undetermined, base_of, parameter_exposures, parameter_schedules)
from .param_geometry import step_positions
from .parts import row_steps_mismatch
from .primitives.route import SelectionTail, Steps, eps_selections
from .solve import (EXCLUDED_RULE_DIRECTIONS, QUALIFYING_KINDS, Derivation, ParamResult, RayLimit, downstream, eps_mismatch,
                    eps_sized_for, require_ray_domain, steps_grow_with_gradient, structure_mismatch)
from .roles import ParamRole, parameter_roles
from .rules import update_gains
from .symbolic_betas import Gaps, as_gaps
from .verification import Verification, statuses


# ----- gauges ----------------------------------------------------------------------------------

class Gauge:
    """Where scale sits between a stored weight and its forward multiplier (`MultiplierFree`, `UnitInit`)."""
    name = "gauge"
    unit = False        # executed as unit scaling: unit stored entries, base gains and op constants in the forward

    def multiplier(self, r: ParamResult) -> Mono:
        raise NotImplementedError


class MultiplierFree(Gauge):
    """All width dependence in init std and learning rate; multipliers are 1 (muP Table 3 style,
    `docs/papers/tp5.md:67-76`)."""
    name = "mup"

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE


class UnitInit(Gauge):
    """Every stored weight has unit-scale init; the multiplier carries sigma (u-muP style) and, executed, each use's
    base gain and unit scaling's op constants (`UNIT_BASE_RATIOS`)."""
    name = "unit"
    unit = True

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE if r.sigma is None else r.sigma


def _schedule_factor(base, factor):
    """Compose a coefficient with its schedule without hiding an undetermined premise."""
    if base is None or isinstance(base, Undetermined):
        return base
    if isinstance(factor, Undetermined):
        return factor
    return base + factor


# ----- rendering -------------------------------------------------------------------------------

STEP_FIELDS = ("lr", "eps", "weight_decay")


@dataclass(frozen=True)
class PastCrossover:
    """A floored divisor's recorded crossover (`solve._eps_crossovers`), a rank reading's on the step fields it moves
    (`rank_crossovers`), or a selection's region its eps operand reads its base regime in (`route.eps_selections`),
    whose far side holds sizes the branch its rule reads does not:
    ``fields`` of a rule resting on it are undetermined ``side`` it ("past": the branch ends there; "below": an onset
    the branch holds only above; "selection": outside ``tail``), where ``branch`` holds. ``limit``: a divisor's output
    attenuation exponent in the scaling limit along ``axis``, min(a, 0)/p for its moment's order a and root degree
    1/p, a non-binding diagnostic (no solve reads it; None for a selection or rank reading). ``orders``: the moment's
    (the selected count's, the rank terms' ratio's) order along each axis it moves on, so a joint move is read as one
    along ``axis``.
    ``premise``: the ops whose premises its location rests on (`assumptions.lower_premise`: floored norms' rows above
    eps, Sinkhorn logits within their bound); a build that has not confirmed them reads the location as not derived."""
    fields: tuple[str, ...]
    tensor: str
    axis: str
    side: str
    at: float | None        # the crossover's ratio to the base build (None: not derived)
    branch: str             # "eps-dominated" or "eps-free"; a selection's "unselected members"
    limit: Fraction | None
    orders: tuple[tuple[str, Fraction], ...]
    premise: tuple[str, ...] = ()
    tail: SelectionTail | None = None

    def __post_init__(self):
        if self.tail is None and not dict(self.orders).get(self.axis):
            raise ValueError(f"{self.tensor}: its crossover's axis {self.axis!r} is no axis its moment moves on "
                             f"({dict(self.orders)})")

    def excludes(self, ratios: Mapping[str, float], confirmed: frozenset[str] = frozenset(),
                 reference: Mapping[str, float] | None = None, steps: Steps = None) -> bool:
        """Whether a build at ``ratios`` (to the base build, where the branch is selected; every axis the moment moves
        on named, else refused) may lie off the branch: the ratio along ``axis`` moving the moment as far as ``ratios``
        (positive) do, against the crossover, decided exactly on the floats (`core`); a premised location only
        where its premise is ``confirmed`` (`require_branch`); where no location is derived, never where the divisor's
        own rows were shown above eps at this build at init (``confirmed`` holds it `at_build` these ratios,
        `validate.divisor_rows`, `assumptions.DIVISOR_ROWS_AT_BUILD`) on an eps-free base branch. A selection's, a
        transfer to it from ``reference``, the build the base values hold at (None: the base build), of a run
        ``steps`` long there, that its tail refuses (`SelectionTail.refusal`). A located branch the base lies off
        (`base_off`): every build but the base."""
        if self.tail is not None:
            return self.tail.refusal(reference or {}, ratios, steps) is not None
        own = dict(self.orders)[self.axis]
        if missing := sorted(axis for axis, _ in self.orders if axis not in ratios):
            raise ValueError(f"{self.tensor}: the ratios {dict(ratios)} omit axes {missing} its crossover moves on: "
                             "name every axis of the build")
        moved = [(Fraction(ratios[axis]), order / own) for axis, order in self.orders]
        if (side := core.sign_of_product(moved)) == 0:
            return False        # the base build: the branch's own
        at = self.at if set(self.premise) <= confirmed else None
        if at is None:      # no derived location: only this build's own rows at init place it (`DIVISOR_ROWS_AT_BUILD`)
            if self.branch == "eps-dominated" and at_build(self.tensor, ratios) in confirmed:
                return False
            return self.side != "past" or side > 0
        if math.isinf(at) or at <= 0:  # boundary: float — a crossover at no positive ratio
            return (self.side == "past") == (at <= 0)
        if self.base_off:      # the branch's law starts past the base build: tuned there, it transfers to no other
            return True
        beyond = core.sign_of_product([*moved, (Fraction(at), Fraction(-1))])
        return beyond >= 0 if self.side == "past" else beyond < 0

    @property
    def base_off(self) -> bool:
        """Whether the base build lies off the branch (a located onset above it, or an end below it), as a rank
        reading's limit term can (`rank_crossovers`)."""
        if self.tail is not None or self.at is None:
            return False
        located = not math.isinf(self.at) and self.at > 0  # boundary: float — a located positive ratio
        return located and (self.at > 1 if self.side == "below" else self.at < 1)

    def __str__(self) -> str:
        if self.tail is not None:
            return f"{', '.join(self.fields)} undetermined {self.tail}"
        at = "an underived ratio" if self.at is None else f"~{self.at:.3g}x"
        under = f", located under the premises of {', '.join(self.premise)}" if self.premise else ""
        limit = "" if self.limit is None else f" (its limit attenuation exponent {self.limit}, a diagnostic)"
        off = ", which the base build lies off: transfers to no other build" if self.base_off else ""
        return (f"{', '.join(self.fields)} undetermined {self.side} crossover at {self.axis} {at}{under}: "
                f"{self.branch} branch of {self.tensor}{limit}{off}")


def _upstream_names(op) -> set[str]:
    """The outputs of the ops ``op`` is computed from."""
    found, pending = set(), list(op.inputs)
    while pending:
        t = pending.pop()
        if t.producer is not None and t.name not in found:
            found.add(t.name)
            pending += t.producer.inputs
    return found


def inherited_premises(d: Derivation) -> dict[Crossover, frozenset]:
    """Per floored divisor's forward crossover, the premises (`primitives.base.Premise`) its location rests on: its
    own inputs' (`lower_premises`) where premised, and, located, every upstream divisor's along its axis: it is read
    over the region their readings hold (`solve._inside`), so it may be clipped to their ends."""
    from .primitives.base import lower_premises
    ops = {op.output.name: op for op in d.graph.ops}
    divisors = [c for cs in d.crossovers.values() for c in cs if c.claim == FLOORED_DIVISOR and c.quantity == "forward"]

    @functools.cache
    def premises(c: Crossover) -> frozenset:
        found = lower_premises(ops[c.tensor], d.graph) if c.premised else frozenset()
        if c.crossover is not None:
            upstream = _upstream_names(ops[c.tensor])
            found = found.union(*(premises(u) for u in divisors if u.axis == c.axis and u.tensor in upstream))
        # an unknown location (a refuted premise's) keeps its premises stated but rests on none
        assert found or not c.premised or c.crossover is None, f"{c.tensor}: a premised location names no source"
        return found
    return {c: premises(c) for c in divisors}


def _past(d: Derivation, rows: Mapping[tuple[str, str], tuple[str, ...]],
          inherited: Mapping[Crossover, frozenset]) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers recorded on ``rows``, each with the fields of the rows it sits on
    (``inherited``: `inherited_premises` of ``d``)."""
    found: dict[Crossover, tuple[str, ...]] = {}
    for key, fields in rows.items():
        for c in d.crossovers.get(key, ()):
            if c.claim == FLOORED_DIVISOR:
                found[c] = tuple(dict.fromkeys(found.get(c, ()) + fields))
    from .primitives import of
    ops = {op.output.name: op for op in d.graph.ops}

    def orders(name: str) -> tuple[tuple[str, Fraction], ...]:
        op = ops[name]
        moment = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs], [None] * len(op.inputs))[0]
        return tuple((axis, moment.get(axis)) for axis in sorted(moment.axes))

    def premise(c: Crossover) -> tuple[str, ...]:
        return tuple(sorted({p.source for p in inherited[c]}))
    # a crossover the branch holds below (`Crossover.holds`) ends it: past it is off; one it holds above is an onset
    return tuple(PastCrossover(fields, c.tensor, c.axis, "past" if c.holds == "below" else "below", c.crossover,
                               "eps-free" if c.leading == 0 else "eps-dominated",     # the far side's: off the base's
                               min(c.leading + c.dropped, Fraction(0)) / of(ops[c.tensor]).eps_power(ops[c.tensor]),
                               orders(c.tensor), premise(c))
                 for c, fields in found.items())


def past_crossovers(d: Derivation, name: str, uses: Sequence[Tensor], inherited: Mapping[Crossover, frozenset],
                    selections: Sequence[SelectionTail] = ()) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers on whose far side parameter ``name``'s coefficients are undetermined: the
    forward rows its ``uses`` (their outputs) feed (the multiplier and init the solve reads off them, `rests_on`'s
    closure) and their change rows' and its own gradient row's (the step's coefficients); and its eps operand's
    ``selections`` (`route.eps_selections`), each once. ``inherited``: `inherited_premises` of ``d``."""
    rows = {("forward", t.name): ("multiplier", "init_std") for t in downstream(d.graph, uses)}
    return (_past(d, rows | {("delta", t.name): STEP_FIELDS for t in uses} | {("param", name): STEP_FIELDS}, inherited)
            + tuple(PastCrossover(("eps",), tail.tensor, ", ".join(tail.axes), "selection", None, "unselected members",
                                  None, tail.selected[1], tail=tail)
                    for tail in dict.fromkeys(selections)))


def rank_moves(optimizer: Optimizer, r: ParamResult, alpha: Mono) -> tuple[str, ...]:
    """The step fields of ``r`` whose exponents read its gradient's rank (`reads_rank`'s probe, at rank one against
    full rank): lr, and any weight decay sized from it, where the step's action per unit lr (its stored entry, or the
    manifold's that replaces it, plus a flat update's gain, `rules.update_gains`) differs; eps where its eps does."""
    transform, manifold = optimizer.transform_for(r.param, r.geometry), optimizer.manifold_for(r.param, r.geometry)
    stored = (alpha + optimizer.step_gradient(r), r.geometry.read_fan_in, r.param.fan_out)
    eps_stored = (alpha + (r.grad if r.eps_gradient is None else r.eps_gradient),) + stored[1:]
    structure = optimizer.structure_for(r.param, r.geometry)

    def at(rank: str):
        probe = with_settings(transform, moving=True, rank=rank)
        entry = (probe.entry(*stored) if manifold is None
                 else manifold.step_entry(r, alpha, lambda: probe.entry(*stored)))
        gain = mono_max(update_gains(stored[1], stored[2], structure, rank=ONE if rank == "one" else None))
        eps = probe.eps(*eps_stored) if manifold is None else manifold.eps(lambda: probe.eps(*eps_stored))
        return entry + gain, eps
    (one_action, one_eps), (full_action, full_eps) = at("one"), at("full")
    decays = optimizer.weight_decay(r, ONE) is not None      # none on a fixed radius
    moved = ("lr",) + ("weight_decay",) * decays if one_action != full_action else ()
    return moved + (("eps",) if one_eps != full_eps else ())


def rank_crossovers(optimizer: Optimizer, r: ParamResult, alpha: Mono,
                    uses: Sequence[Tensor]) -> tuple[PastCrossover, ...]:
    """Its rank reading's crossovers (`RankReading.crossovers_at` at each of its ``uses``) on the fields they move
    (`rank_moves`): its derived exponent holds above an "above" one (an onset, side "below") and below a "below" one."""
    reading = optimizer.rank_reading(r.param, r.geometry)
    fields = () if reading is None else rank_moves(optimizer, r, alpha)
    if not fields:
        return ()
    found = []
    for c in (c for t in uses for c in reading.crossovers_at(t.name)):
        a, b = c.base       # the two terms meeting there: their ratio is what moves the reading across it
        orders = tuple((axis, b.size.get(axis) - a.size.get(axis)) for axis in sorted(a.size.axes | b.size.axes)
                       if b.size.get(axis) != a.size.get(axis))
        regime = "" if c.regime == "any" else f", {c.regime}"
        found.append(PastCrossover(fields, c.tensor, c.axis, "below" if c.holds == "above" else "past", c.crossover,
                                   f"{c.claim} limit ({' x '.join(map(str, (a.what, b.what)))}{regime})", None, orders))
    return tuple(dict.fromkeys(found))


@dataclass(frozen=True)
class FactorBranch:
    """A factor's joint-ray domain, and any local crossovers that narrow it further."""
    limits: tuple[RayLimit, ...]
    past: tuple[PastCrossover, ...]


def factor_branches(d: Derivation) -> dict[str, FactorBranch | Undetermined]:
    """Each factor's joint-ray domain with its crossovers, or an outright refusal, for `require_factor_branch`."""
    if d.outside_domain is not None:
        return dict(d.factors)
    inherited = inherited_premises(d)
    result = {}
    for name in d.factors:
        past = _past(d, {("forward", t.name): ("factor",) for t in downstream(d.graph, [d.graph.tensors[name]])},
                     inherited)
        result[name] = FactorBranch(d.ray_limits, past)
    return result


def premise_remedy(off: list[PastCrossover], confirmed: frozenset[str], ratios: Mapping[str, float],
                   kwarg: str = "confirmed") -> str:
    """What to pass as the ``kwarg`` evidence of the build refused so that every crossover of ``off`` admits it: the
    premised ops (`validate.premise_readings`) and the divisor rows at the build (`validate.divisor_rows`) it needs.
    Where one is not placed by any (a selection's tail, or no derived location), none is offered and it is named."""
    ops, rows, unplaced = set(), set(), []
    for p in off:
        row = at_build(p.tensor, ratios)
        if p.tail is not None:
            unplaced.append(p.tensor)
        elif p.at is not None and not p.excludes(ratios, confirmed | set(p.premise)):
            ops |= set(p.premise) - confirmed
        elif p.branch == "eps-dominated" and not p.excludes(ratios, confirmed | {row}):
            rows.add(row)
        else:
            unplaced.append(p.tensor)
    together = confirmed | ops | rows       # `excludes` is not monotone: a confirmed premise hands the call to its `at`
    unplaced += [p.tensor for p in off if p.excludes(ratios, together) and p.tensor not in unplaced]
    if unplaced:
        return f"; no confirmation places {', '.join(sorted(set(unplaced)))}"
    ways = []
    if ops:
        ways.append(f"the ops {', '.join(sorted(ops))}, once their premises are shown met "
                        "(`validate.premise_readings`)")
    if rows:
        ways.append(f"{', '.join(sorted(rows))}, once the divisor's rows are shown above eps at this build "
                    "(`validate.divisor_rows`)")
    if not ways:
        return ""
    build = " (the reference build's)" if kwarg == "reference_confirmed" else ""
    return f"; to place them pass `{kwarg}=`{build} " + " and ".join(ways)


def require_factor_branch(branches: Mapping[str, FactorBranch | Undetermined], names,
                          ratios: Mapping[str, float], confirmed: frozenset[str] = frozenset()) -> None:
    """Refuse a factor whose coefficient or branch does not cover the build."""
    if unknown := [name for name in names if name not in branches]:
        raise ValueError(f"derived factors {unknown} have no branches: pass their derivation's `factor_branches`")
    refused, found = [], []
    for name in names:
        branch = branches[name]
        if isinstance(branch, Undetermined):
            refused.append(f"{name}: {branch}")
            continue
        require_ray_domain(branch.limits, ratios)
        found.extend((name, p) for p in branch.past if p.excludes(ratios, confirmed))
    if refused or found:
        off = "; ".join([*refused, *(f"{name}: {p}" for name, p in found)])
        remedy = premise_remedy([p for _, p in found], confirmed, ratios)
        raise DerivationError(f"derived factors at ratios {dict(ratios)}: {off}{remedy}")


def at_build(name: str, ratios: Mapping[str, float]) -> str:
    """``name`` read at the build of ``ratios`` (the axes moved off the base; a ratio 1 names none)."""
    moved = ", ".join(f"{axis}={Fraction(ratio)}" for axis, ratio in sorted(ratios.items()) if Fraction(ratio) != 1)
    return f"{name} at {moved or 'the base'}"


def require_branch(rule: Rule, ratios: Mapping[str, float], fields: tuple[str, ...],
                   confirmed: frozenset[str] = frozenset(), reference: Mapping[str, float] | None = None,
                   steps: Steps = None, kwarg: str = "confirmed") -> None:
    """Refuse applying ``rule``'s ``fields`` at ``ratios`` where a build there may lie off the branch they rest on.
    ``confirmed``: the ops whose premises were shown met (`CheckReading.held`), the caller's obligation: each premise
    read at the build at ``ratios`` (a reading of another build confirms nothing here), a base value's (Sinkhorns,
    pools) also at the base build, which places the location (`validate.transferable`: both required); only these
    confirm a premised location (`PastCrossover.premise`); and divisors named `at_build` the ratios their rows were read at
    (`validate.divisor_rows` on `validate.UserModule` at its ``scale``: they place only that build on an eps-free
    divisor's branch). ``reference``: the build the base values hold at, ``steps``: the run's steps there
    (`PastCrossover.excludes`). ``kwarg``: the caller's name for ``confirmed``, which a refusal's remedy names."""
    limits = rule.ray_limits + (rule.step_limits if set(fields) & set(STEP_FIELDS) else ())
    require_ray_domain(limits, ratios, rule.multiplier if isinstance(rule.multiplier, Undetermined) else None)
    if reference is not None:
        require_ray_domain(limits, reference)
    found = [p for p in rule.past_crossover
             if p.excludes(ratios, confirmed, reference, steps) and set(p.fields) & set(fields)]
    if found:
        off = "; ".join(str(p) if p.tail is None else f"{p}: {p.tail.refusal(reference or {}, ratios, steps)}"
                        for p in found)
        remedy = premise_remedy(found, confirmed, ratios, kwarg)
        raise DerivationError(f"{rule.param} at ratios {dict(ratios)}: {off}{remedy}")


class Status(Enum):
    """Whether a rule's parameter is stepped: frozen by the user, not stepped by the derivation
    (`Derivation.unstepped`: loss-invariant), or reached by no loss (`UNREACHED_PARAMETER`: no init either)."""
    STEPPED = "stepped"
    FROZEN = "frozen"
    UNSTEPPED = "unstepped"
    UNREACHED = "unreached"


@dataclass
class Rule:
    """One parameter's rendered coefficients (`parameterize`): exponents of its multiplier, init std, lr, eps, weight
    decay and 1 - beta clocks over the scaling axes, and what they rest on (``assumes``, ``verification``)."""
    param: str
    shape: str
    multiplier: Mono | Envelope | Undetermined
    init_std: Mono | Envelope | Undetermined | None               # None: zero init (an unreached parameter's: no init)
    lr: Mono | Envelope | Undetermined | None      # None: a frozen parameter, never optimised
    eps: Mono | Envelope | Undetermined | None
    weight_decay: Mono | Envelope | Undetermined | None = ONE
    one_minus_beta1: Mono | Envelope | Undetermined | None = ONE
    one_minus_beta2: Mono | Envelope | Undetermined | None = ONE
    exposure: Exposure | MixedExposure = field(default_factory=Exposure, kw_only=True)
    # the axes the run's tokens per optimizer step grow along (`param_geometry.step_positions`); None: not rendered
    step_positions: frozenset[str] | None = field(default=None, kw_only=True)
    assumes: tuple[Stated, ...] = field(default=(), kw_only=True)
    deduplicated: tuple[Deduplicated, ...] = field(default=(), kw_only=True)    # dropped beside a parent in ``assumes``
    decided: tuple[Decided, ...] = field(default=(), kw_only=True)    # obligations decided at this use, under a guard
    corrector_status: CorrectorStatus | None = field(default=None, kw_only=True)
    offset_certificate_status: CertificateStatus | None = field(default=None, kw_only=True)
    biased_drift: str | None = field(default=None, kw_only=True)
    augmented_state: str | None = field(default=None, kw_only=True)
    memory_class: str | None = field(default=None, kw_only=True)
    response_source: str | None = field(default=None, kw_only=True)
    gradient_coupled_l2: bool = field(default=False, kw_only=True)
    capture: Capture | None = field(default=None, kw_only=True)    # its input-capture certificate (`capture`)
    # the premises (of ``assumes``) qualifying its `PRODUCT_COEFFICIENTS` (`coefficient_premises`); empty: none
    qualified_by: tuple[Stated, ...] = field(default=(), kw_only=True)
    ray_limits: tuple[RayLimit, ...] = field(default=(), kw_only=True)
    step_limits: tuple[RayLimit, ...] = field(default=(), kw_only=True)      # where its step is undetermined
    role: ParamRole | None = field(kw_only=True)    # None: not derived (the multi-axis check graph)
    # the `torch.optim` class that executes its step from its group's scalars (`Transform.stock` of a plain step: no
    # manifold or coupled L2); None: `EngineOptimizer` only
    stock: str | None = field(kw_only=True)
    status: Status = field(kw_only=True)
    unit: bool = field(default=False, kw_only=True)     # rendered by a unit gauge (`Gauge.unit`)
    update: tuple | None = field(default=None, kw_only=True, compare=False)  # rendered optimizer (`calculus.update_descriptor`)
    # (transform name, on a manifold), rendered or loaded (`calculus.update_identity`): `stock` is checked by it
    update_identity: tuple[str, bool] | None = field(default=None, kw_only=True, compare=False)
    # the crossovers past which its fields are undetermined (`past_crossovers`, `rank_crossovers`)
    past_crossover: tuple[PastCrossover, ...] = field(default=(), kw_only=True, compare=False)
    # the optimizer contract its coefficients were derived under (`Derivation.contract`), which `param_groups` executes
    # against; None: no contract (rendered from a derivation without one, built by hand, or loaded without one)
    contract: Contract | None = field(default=None, kw_only=True, compare=False)
    # by coefficient with a value, how it is verified (`verification.statuses`); None: not rendered by `parameterize`
    verification: Mapping[str, Verification] | None = field(default=None, kw_only=True, compare=False)
    # the derivation's refusals naming it (`NotDerived`): its coefficients are not derived, so `rule_for` refuses it
    refused: tuple[str, ...] = field(default=(), kw_only=True)
    # one copy's step over what it stores (`decay_reading.step_shares`); None: not stepped
    step_share: Mono | Envelope | Undetermined | None = field(default=None, kw_only=True)
    # where the step share is below 1 and a run is declared: the reading its weight decay takes (None: undetermined
    # in c, or no run) and both readings with where each holds (`decay_reading.readings`)
    decay_reading: DecayReading | None = field(default=None, kw_only=True)
    decay_readings: tuple[Reading, ...] = field(default=(), kw_only=True)
    # (coefficient, crossover) per open envelope whose two branches meet at a crossover (`finite_width.crossovers`)
    crossovers: tuple[tuple[str, str], ...] = field(default=(), kw_only=True)


# the coefficients `parameterize` computes from sigma / mu / alpha (the 1 - beta clocks are not)
PRODUCT_COEFFICIENTS = ("init_std", "multiplier", "lr", "eps", "weight_decay")
COEFFICIENTS = ("multiplier", "init_std", "lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")


def unit_rules(rules: Mapping[str, Rule]) -> bool:
    """Whether ``rules`` are rendered by a unit gauge (`Gauge.unit`), so execution is unit scaling; mixed is refused."""
    units = {r.unit for r in rules.values()}
    if len(units) > 1:
        raise ValueError("the rules mix a unit gauge's and another gauge's: render them with one gauge")
    return units == {True}


def unit_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """`UNIT_BASE_RATIOS`, if ``rules`` are executed as unit scaling (`unit_rules`)."""
    return (UNIT_BASE_RATIOS,) if unit_rules(rules) else ()


def unreached_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """`UNREACHED_PARAMETER`, if any of ``rules`` is for such a parameter."""
    return (UNREACHED_PARAMETER,) if any(r.status is Status.UNREACHED for r in rules.values()) else ()


def coefficient_premises(d: Derivation) -> dict[str, tuple[Stated, ...]]:
    """By coefficient owner, every parameter (stepped, frozen or not stepped) and every derived factor (a free module's
    or a marker's multiplier), the premises under which its sigma / mu / alpha are not checked maximal (a per-axis
    product kept, a built share bounded, or an excluded ray domain; `solve.QUALIFYING_KINDS`).
    These qualify the same coefficients in `Rule`, rule exports and codegen."""
    return {name: tuple(s for s in d.param_stated.get(name, ()) if s.name in QUALIFYING_KINDS)
            for name in (*d.source.params, *d.factors)}


def qualified_stated(rules: Mapping[str, Rule]) -> tuple[Stated, ...]:
    """Every premise qualifying any of ``rules``' coefficients (`Rule.qualified_by`), once each."""
    return tuple(dict.fromkeys(s for r in rules.values() for s in r.qualified_by))


def rule_for(rules: Mapping[str, Rule], name: str, trainable: bool) -> Rule:
    """The rule of parameter ``name`` to apply; a parameter the derivation gave none, or whose coefficients it refused
    (`Rule.refused`), is refused."""
    if name not in rules:
        raise DerivationError(f"missing rule for {'trainable' if trainable else 'frozen'} parameter {name!r}: "
                              "the derivation gave it none (`Derivation.issues`)")
    if rules[name].refused:
        raise DerivationError(f"{name}: its coefficients are not derived: {rules[name].refused[0]}")
    return rules[name]


def optimizer_refusal(d: Derivation, optimizer: Optimizer) -> Exception | None:
    """Why ``d``, derived for other steps or eps than ``optimizer``'s, cannot be read under it (None: it can)."""
    if d.assumptions.grown_starts and steps_grow_with_gradient(d.graph, optimizer):
        streams = ", ".join(d.assumptions.grown_starts)
        return ValueError(f"the derivation reads streams {streams} at their start's change, which a step growing with "
                          "the gradient does not support: derive it with derive_for(graph, optimizer), which reads "
                          "them at their init")
    if (why := row_steps_mismatch(d, optimizer) or eps_mismatch(d, optimizer)
            or structure_mismatch(d, optimizer)) is not None:
        return ValueError(f"{why}: derive it again with derive_for(graph, {optimizer.name})")
    for name, recorded in (d.contract or {}).items():   # its capture data and premises are the recorded optimizer's
        r = d.params[name]
        if (why := mismatch(recorded, optimizer, r.param, r.geometry)) is not None:
            return ValueError(f"{name}: the derivation was {why}")
    return None


def refusal(d: Derivation, optimizer: Optimizer,
            training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> Exception | None:
    """The error `parameterize` refuses ``d`` with under ``optimizer`` and ``training`` (None: it renders it)."""
    if (error := optimizer_refusal(d, optimizer)) is not None:
        return error
    if not d.settled:
        return DerivationError("coefficients not derived: the derivation's fixed points did not settle ("
                               + "; ".join(d.unsettled) + ")")
    if training and d.graph.positions.axes & (B + D).axes:
        return ValueError(f"graph positions {d.graph.positions} grow with the training batch/tokens; they must be per "
                          "token")
    for name, r in d.params.items():
        if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry):
            if training is None:
                return ValueError(f"{name}: gradient-coupled L2 requires batch/duration training assumptions")
            if r.sigma is None:
                return ValueError(f"{name}: gradient-coupled L2 requires a derived parameter scale")
    return None


@structural.scope()     # share terms and their facts across the rendering
def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE,
                 run: DecayRun | Mapping[str, DecayRun] | None = None,
                 base: BaseHyperparameters | Mapping[str, BaseHyperparameters] | None = None) -> dict[str, Rule]:
    """Render a derivation as optimizer hyperparameter rules.

    Args:
        d: Derived parameter scales and their stated assumptions.
        optimizer: Optimizer descriptor whose update calculus determines lr and damping.
        gauge: Placement of scale between stored weights and forward multipliers.
        training: Optional SDE-matching batch/duration factors for lr, eps, weight decay,
            and 1 - beta.
        decay_radius: Scale maintained by coupled weight decay.
        run: The declared base run, whose horizon c chooses the decay reading of groups whose step share is below 1
            (one, or one per parameter name, as each group's base lr and weight decay may differ).
        base: The groups' base betas and eps, at which ``training``'s schedules decide the moving-beta step bound
            (`sde.parameter_schedules`; one, or one per parameter name; `param_groups` must render at them).

    Returns:
        A rule for each parameter name. The result assumes the graph, optimizer,
        gauge, and every item in ``d.stated`` describe the executed model.

    Weight decay (PyTorch-coupled) holds each weight's equilibrium norm at a scale (claim
    `weight_decay_equilibrium`, `Optimizer.weight_decay`): ``decay_radius`` "update" (default) puts it at the
    step scale, so ratio = 1 and lr wd is one horizon for every group; "init" holds the random-walk radius. A
    zero-init weight, or a step above its init, under "init" holds the step's scale as "update" does.
    Under "update", a group whose step share is below 1 keeps the horizon reading and states its box without ``run``;
    with it, `decay_reading.readings` chooses. Weight-relative steps and gradient-coupled L2 keep their own decay.
    A frozen or unstepped parameter (`Derivation.unstepped`, with why) gets no optimizer hyperparameters (all None); a
    dropped one has no multiplier and a zero init, or no init at all if no loss reaches it (`UNREACHED_PARAMETER`);
    `Rule.status` says which.
    A derivation whose sliced parameters' row-block steps or whose eps sizes are not ``optimizer``'s
    (`parts.row_steps_mismatch`, `solve.eps_mismatch`), or whose fixed points did not settle (`Derivation.unsettled`:
    its scales rest on no fixed point), is refused; one derived without an optimizer has its eps sized for this one
    (`solve.eps_sized_for`, as ``derive(optimizer=...)`` sizes them). Each rule carries how its coefficients are
    verified (`Rule.verification`) and the refusals naming it (`Rule.refused`).
    """
    if not isinstance(d, Derivation) or not isinstance(optimizer, Optimizer):
        raise TypeError("parameterize takes derive_for(graph, optimizer)'s Derivation and the same engine optimizer "
                        "descriptor (e.g. tensor_engine.ADAM)")
    if refused := d.outside_domain:
        premises, roles = coefficient_premises(d), parameter_roles(d.graph)
        rules = {}
        for name, p in d.graph.params.items():
            step = (refused,) * 5 if p.trainable else (None,) * 5
            rules[name] = Rule(name, _shape(p), refused, refused, *step, refused=(refused.reason,),
                               assumes=premises[name], qualified_by=premises[name], ray_limits=d.ray_limits,
                               role=roles[name], stock=None,
                               status=Status.STEPPED if p.trainable else Status.FROZEN)
        for name, found in statuses(d, rules, ()).items():
            rules[name].verification = found
        return rules
    with claims_computed() as read:
        rules = _rendered(d, optimizer, gauge, training, decay_radius, run, base)
    _read_context(d, rules)
    for name, found in statuses(d, rules, read).items():
        rules[name].verification = found
    for name, rule in rules.items():        # a hint on executing the rule, not a claim it computes from
        rule.ray_limits = d.ray_limits
        rule.crossovers = finite_width.crossovers(d, name, {c: getattr(rule, c) for c in BRANCHED})
        rule.contract = (d.contract or {}).get(name)
    for issue in d.issues:
        for name in issue.params if isinstance(issue, NotDerived) else ():
            if name not in rules:
                raise DerivationError(f"a refusal names {name!r}, which has no rule: {issue}")
            rules[name].refused += (str(issue),)
    if misfiled := {s.name for s in d.stated + tuple(s for r in rules.values() for s in r.assumes) if s.convention}:
        raise EngineBug(f"conventions filed as premises: {sorted(misfiled)}")
    return rules


def _read_context(d: Derivation, rules: dict[str, Rule]) -> None:
    """Along a moving context (`context_count.context_reading`): a stepped parameter whose cotangent mixes positions gets
    its step not derived where the context grows or shrinks (``step_limits``; its other axes' exponents and its forward
    kept), another whose step reads a context axis its declared count stated; clocks and decay stated as not derived."""
    growths, mixed = context_reading(d.graph)
    if not growths:
        return
    axes = {axis for growth in growths for axis in growth.axes}
    for name, rule in rules.items():
        if rule.lr is None:
            continue
        clocks = (CONTEXT_CLOCKS,) if rule.one_minus_beta1 is not None or rule.weight_decay is not None else ()
        if name in mixed:
            rule.step_limits += tuple(RayLimit(name, sign * growth, mixed[name]) for growth in growths for sign in (1, -1))
        reads = name not in mixed and any(isinstance(c, (Mono, Envelope)) and c.axes & axes
                                          for c in (rule.lr, rule.eps, rule.weight_decay))
        rule.assumes = tuple(dict.fromkeys(rule.assumes + clocks + (CONTEXT_JOINT_COUNT, CONTEXT_IN_BATCH) * reads))


def _rendered(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius, run,
              base) -> dict[str, Rule]:
    if (error := refusal(d, optimizer, training)) is not None:
        raise error
    radius = DecayRadius(decay_radius).value
    if run is not None and radius != DecayRadius.UPDATE.value:
        raise ValueError(f"a declared run chooses between the horizon and fixed-point readings of the update radius; "
                         f"decay_radius {radius!r} is a reading of its own")
    if run is not None and training is not None:
        raise ValueError("a declared decay run reads the base recurrence (1 - lr wd)^steps; batch / duration "
                         "schedules hold lr wd steps, not that retention, so the transferred readings are not derived")
    if base is not None and training is None:
        raise ValueError("base betas and eps decide only the batch / duration schedules' moving-beta step bound; "
                         "pass training")
    d = eps_sized_for(d, optimizer)
    rules = {}
    invariant = None        # the exactly scale-invariant parameters, found once where a decay needs them
    per_token = (PER_TOKEN_POSITIONS,) if d.graph.positions != ONE else ()
    unit_base = (UNIT_BASE_RATIOS,) if gauge.unit else ()     # where a stepped rule's base lr and eps act
    exposures = parameter_exposures(d.graph, d.trained_uses)
    run_positions = step_positions(d.graph)      # the same for every rule: tokens per step are the run's
    roles = parameter_roles(d.graph)
    coupled = {name: r for name, r in d.params.items()
               if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry)}
    schedules = {} if training is None else parameter_schedules(
        d, optimizer, training, {name: r.sigma - gauge.multiplier(r) for name, r in coupled.items()}, base)
    descriptors = update_descriptors(optimizer, d.params)
    selections, outputs = eps_selections(d, optimizer), {}
    for op in d.graph.ops:
        if op.param is not None:
            outputs.setdefault(op.param.name, []).append(op.output)
    premises = coefficient_premises(d)
    inherited = inherited_premises(d)
    shares = step_shares(d)
    unruled = [name for name in d.unstepped if name not in d.params]
    source_roles = parameter_roles(d.source) if unruled else {}
    for name in unruled:
        status = Status.UNSTEPPED if name in d.dropped else Status.UNREACHED
        rules[name] = Rule(name, _shape(d.source.params[name]), ONE, None, None, None, None, None, None,
                           assumes=tuple(dict.fromkeys(d.unstepped[name] + premises[name])),
                           qualified_by=premises[name],
                           role=source_roles[name], stock=None, status=status, unit=gauge.unit)
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        init = None if r.sigma is None else r.sigma - alpha
        if r.mu is None:                    # frozen, or not stepped (`Derivation.unstepped`): its init only
            status = Status.UNSTEPPED if name in d.unstepped else Status.FROZEN
            past = tuple(replace(p, fields=fields) for p in past_crossovers(d, name, outputs[name], inherited)
                         if (fields := tuple(f for f in p.fields if f not in STEP_FIELDS)))
            rules[name] = Rule(name, _shape(r.param), alpha, init, None, None, None, None, None,
                               assumes=tuple(dict.fromkeys(d.unstepped.get(name, ()) + d.param_stated.get(name, ()))),
                               qualified_by=premises[name], role=roles[name], stock=None,
                               status=status, unit=gauge.unit, past_crossover=past)
            continue
        extra = schedules.get(name)
        coupled_l2 = name in coupled
        lr, eps = optimizer.lr(r, alpha), optimizer.eps(r, alpha)
        wd = optimizer.weight_decay(r, lr, radius)
        transform = optimizer.transform_for(r.param, r.geometry)
        reading, alternatives, decay_box, chosen = None, (), (), ()
        share = shares.get(name)
        lazy = share is not None and share != ONE and isinstance(wd, Mono | Envelope)
        if lazy and radius == DecayRadius.UPDATE.value and not coupled_l2 and not transform.weight_relative:
            if run is None:
                decay_box = (DECAY_BOX, DECAY_HORIZON)
            else:
                if invariant is None:
                    from .rescaling import scale_invariant      # rescaling imports this module
                    invariant = scale_invariant(d.graph, optimizer)
                own = base_of(run, name, "run")
                wd, reading, alternatives, decay_box = readings(name, wd, share, own, name in invariant)
                chosen = (run_record(own),) if reading is not None else ()
        beta1, beta2 = ONE, ONE
        if extra:
            lr = _schedule_factor(lr, extra.lr)
            beta1, beta2 = extra.one_minus_beta1, extra.one_minus_beta2
            wd = _schedule_factor(wd, extra.weight_decay)
            alternatives = tuple(replace(a, weight_decay=_schedule_factor(a.weight_decay, extra.weight_decay))
                                 for a in alternatives)
            eps = _schedule_factor(eps, extra.eps)
            if coupled_l2:
                wd = (extra.weight_decay_gradient_coupled if isinstance(extra.weight_decay_gradient_coupled, Undetermined)
                      else alpha + r.grad + extra.weight_decay_gradient_coupled)
        decayed = wd is not None and not isinstance(wd, Undetermined) and not coupled_l2
        capture = d.capture.get(name)
        manifold = optimizer.manifold_for(r.param, r.geometry)
        # certificates hold for the derivation's contract, which `refusal` requires; they rest on execution arithmetic
        exchanges = tuple(EXCHANGE_EXECUTION_ARITHMETIC for c in d.exchange_certificates if name in c.params)
        stated = (d.param_stated.get(name, ()) + exchanges
                  + tuple(s for tail in selections.get(name, ()) for s in tail.under))
        # a determined SDE lr factor is a trajectory match; transferring a tuned optimum with it is stated on top
        transfer = () if extra is None or isinstance(extra.lr, Undetermined) else (OPTIMUM_TRANSFER,)
        # an eps at an onset reading below the trained gradient, scaled by the training noise's batch law
        onset_eps = (() if extra is None or eps is None or r.eps_gradient is None or r.grad.le(r.eps_gradient)
                     else (ONSET_EPS_SCHEDULE,))
        scheduled = () if extra is None else extra.assumes + per_token + transfer + onset_eps
        decay = ()
        decided = chosen + (() if extra is None else extra.decided)
        if decayed:
            # `decay_tangent_momentum`'s step: a constant eta (not weight-relative) times a one-pole linear filter,
            # with no projection after it (a manifold or ball changes the recurrence)
            betas = Gaps.betas()
            tangent = (manifold is None and transform.linear and not transform.weight_relative and beta1 == ONE
                       and one_pole(transform.momentum_filter(betas), betas))
            if tangent and invariant is None:
                from .rescaling import scale_invariant      # rescaling imports this module
                invariant = scale_invariant(d.graph, optimizer)
            # the fixed-point reading's coherent learned part has K_a = (1 + a) / (1 - a): `DECAY_FIXED_POINT` replaces both
            coherent = reading is DecayReading.FIXED_POINT
            if tangent and name in invariant and not coherent:     # decided at this use: `decay_tangent_momentum`
                decided += (Decided(DECAY_EQUILIBRIUM_TANGENT.name, Decision.DERIVED,
                                    "decay_tangent_momentum: a one-pole linear step on an exactly scale-invariant "
                                    "weight"),)
            equilibrium = () if coherent or (tangent and name in invariant) else (DECAY_EQUILIBRIUM,)
            decay = (DECAY_STEP_STATIONARITY,) + equilibrium
        rules[name] = Rule(name, _shape(r.param), alpha, init, lr, eps, wd, beta1, beta2,
                           assumes=tuple(dict.fromkeys(scheduled + stated + decay + decay_box + unit_base)),
                           decided=decided, deduplicated=d.deduplicated.get(name, ()),
                           corrector_status=None if extra is None else extra.corrector_status,
                           offset_certificate_status=None if extra is None else extra.offset_certificate_status,
                           biased_drift=None if extra is None else extra.biased_drift,
                           augmented_state=None if extra is None else extra.augmented_state,
                           memory_class=None if extra is None else
                           optimizer.rule_data_for(r.param, r.geometry).memory_class.value,
                           response_source=None if extra is None else extra.response_source,
                           gradient_coupled_l2=coupled_l2, capture=capture, exposure=exposures[name],
                           step_positions=run_positions,
                           qualified_by=premises[name],
                           role=roles[name], stock=stock_class(optimizer, r.param, r.geometry),
                           status=Status.STEPPED,
                           unit=gauge.unit, update=descriptors[name],
                           update_identity=update_identity(descriptors[name]), step_share=share,
                           past_crossover=past_crossovers(d, name, outputs[name], inherited,
                                                           selections.get(name, ()))
                           + rank_crossovers(optimizer, r, alpha, outputs[name]),
                           decay_reading=reading,
                           decay_readings=alternatives)
    return {name: rules[name] for name in d.source.params if name in rules}


def one_pole(filt: Filter, betas) -> bool:
    """Whether the filter is m_t = beta m_{t-1} + c g_t (heavy ball, an EMA, or no memory): h_k = h_0 beta^k, with
    the pole beta one of ``betas`` (declared in [0, 1))."""
    return len(filt.taps) == 1 and all(len(filt.tails) == 1 and as_gaps(c) == as_gaps(filt.taps[0])
                                       and any(as_gaps(r) == b for b in betas) for c, r in filt.tails)


def _shape(param) -> str:
    return " x ".join(dim.name for dim in param.shape)


BRANCHED = ("init_std", "lr")    # the coefficients whose open envelope a crossover may decide (`finite_width.crossovers`)
_REMEDIES = {SIGN_UPDATE_COHERENCE.name: "declare P_eff (finite_width.declare); finite_width.moving decides the branch "
                                         "for given builds",
             finite_width.CROSSED_FANS: f"init_ decides it where the base build's counts locate the meeting "
                                        f"(finite_width.init_branch), conditional on "
                                        f"{finite_width.CROSSED_FAN_CONSTANTS.name}"}


def _branch_line(rule: Rule, coefficient: str) -> str:
    """`format_table`'s footnote on ``rule``'s open ``coefficient`` envelope: the crossover deciding its branch."""
    found = [c for f, c in rule.crossovers if f == coefficient]
    if not found:
        return f"{rule.param}: its {coefficient}'s branch depends on the build's sizes, which no declared input decides"
    return (f"{rule.param}: its {coefficient}'s branch depends on the build's sizes ({', '.join(found)} crossover); "
            f"{'; '.join(_REMEDIES[c] for c in found)}")


def format_table(rules: dict[str, Rule]) -> str:
    """Display symbolic coefficients from :func:`parameterize` as a plain-text table; a ``*`` marks a rule whose
    `PRODUCT_COEFFICIENTS` are not shown maximal, a ``~`` one with excluded ray directions
    (`Rule.qualified_by`), a ``+`` one resting on `UNIT_LOSS_GRADIENT`, a ``^``
    one with fields valid only on one side of a crossover (`Rule.past_crossover`), a ``!`` one the
    derivation refuses (`Rule.refused`: its coefficients are not derived, printed as refused), a ``%`` one whose step
    is not derived where an axis moves (`Rule.step_limits`; the footer lists each limit once, its growing direction),
    a ``?`` one resting on unresolved issues (`Verification.issues`), each with its footer. A traced shape names each
    dim by its base size: ``n4`` scales along an axis, ``f8`` is fixed."""
    if not isinstance(rules, Mapping):
        raise TypeError("format_table takes the rules parameterize(derivation, optimizer) returns")
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta1", "1-beta2")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    def init_cell(r) -> str:     # no init std: zero init, or none drawn for a parameter no loss reaches
        return str(r.init_std) if r.init_std is not None else "-" if r.status is Status.UNREACHED else "0"

    def name(r) -> str:
        premises = {s.name for s in r.qualified_by}
        return (r.param + "*" * bool(premises - {EXCLUDED_RULE_DIRECTIONS})
                + "~" * (EXCLUDED_RULE_DIRECTIONS in premises) + "+" * (UNIT_LOSS_GRADIENT in r.assumes)
                + "^" * bool(r.past_crossover) + "!" * bool(r.refused) + "%" * bool(r.step_limits)
                + "?" * bool(issues(r)))

    def issues(r) -> dict:
        return dict.fromkeys(i for v in (r.verification or {}).values() for i in v.issues)

    def cells(r) -> tuple[str, ...]:
        if r.refused:       # not derived: no number to apply (`rule_for` refuses it)
            return ("refused",) * len(COEFFICIENTS)
        return (str(r.multiplier), init_cell(r), cell(r.lr), cell(r.eps),
                cell(r.weight_decay), cell(r.one_minus_beta1), cell(r.one_minus_beta2))

    rows = [header] + [(name(r), r.shape, *cells(r)) for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    qualified = {s.name for r in rules.values() for s in r.qualified_by}
    if qualified - {EXCLUDED_RULE_DIRECTIONS}:
        lines.append(f"* {MAXIMALITY_UNCHECKED} (Rule.qualified_by)")
    if EXCLUDED_RULE_DIRECTIONS in qualified:
        lines.append("~ excluded rule directions: coefficients not derived on those rays (Rule.qualified_by)")
    lines += [f"^ {r.param}: {p}" for r in rules.values() for p in r.past_crossover]
    if any(UNIT_LOSS_GRADIENT in r.assumes for r in rules.values()):
        lines.append(f"+ {UNIT_LOSS_GRADIENT.name}: {UNIT_LOSS_GRADIENT.statement} (Rule.assumes)")
    lines += [f"! {r.param}: not derived, not to be applied: {reason}" for r in rules.values() for reason in r.refused]
    lines += [f"% {r.param}: its lr, eps and decay where {limit.growth} grows or shrinks: {limit.reason}" for r in rules.values()
              for limit in r.step_limits if limit.growth.at({a: Fraction(1) for a in limit.growth.axes}) > 0]
    lines += [f"? unresolved: {issue} (Verification.issues)"
              for issue in dict.fromkeys(i for r in rules.values() for i in issues(r))]
    lines += [_branch_line(r, c) for r in rules.values() for c in BRANCHED if is_envelope(getattr(r, c))]
    return "\n".join(lines)
