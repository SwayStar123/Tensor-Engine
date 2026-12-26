"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping, Sequence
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
from .graph import Tensor, onto_scale
from .calculus import DecayRadius, Optimizer, stock_class, update_descriptors, update_identity
from .contract import Contract, mismatch
from .decay_reading import DECAY_BOX, DECAY_HORIZON, DecayReading, DecayRun, Reading, readings, run_record, step_shares
from .exponents import ONE, Envelope, Mono, Scale, is_envelope, mono_max, mono_min
from .linear_filter import Filter
from .sde import (OPTIMUM_TRANSFER, B, D, BaseHyperparameters, CertificateStatus, CorrectorStatus, Exposure,
                  TrainingScale, Undetermined, base_of, parameter_exposures, parameter_schedules)
from .parts import row_steps_mismatch
from .primitives.route import SelectionTail, Steps, eps_selections
from .solve import (EXCLUDED_RULE_DIRECTIONS, QUALIFYING_KINDS, Derivation, ParamResult, RayLimit, downstream, eps_mismatch,
                    cone_label, eps_sized_for, mixed_reading, require_ray_domain, same, steps_grow_with_gradient,
                    structure_mismatch)
from .roles import ParamRole, parameter_roles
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
RENDERED_STEP_FIELDS = (*STEP_FIELDS, "one_minus_beta1", "one_minus_beta2")    # what `param_groups` renders


@dataclass(frozen=True)
class PastCrossover:
    """A floored divisor's recorded crossover (`solve._eps_crossovers`), or a selection's region its eps operand reads
    its base regime in (`route.eps_selections`), whose far side holds sizes the branch its rule reads does not:
    ``fields`` of a rule resting on it are undetermined ``side`` it ("past": the branch ends there; "below": an onset
    the branch holds only above; "selection": outside ``tail``), where ``branch`` holds. ``limit``: a divisor's output
    attenuation exponent in the scaling limit along ``axis``, 1/2 min(a, 0) for its moment's order a
    (sqrt(min(1, m / eps))), a non-binding diagnostic (no solve reads it; None for a selection). ``orders``: the
    moment's (the selected count's) order along each axis it moves on, so a joint move is read as one along ``axis``.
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
        ``steps`` long there, that its tail refuses (`SelectionTail.refusal`)."""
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
        beyond = core.sign_of_product([*moved, (Fraction(at), Fraction(-1))])
        return beyond >= 0 if self.side == "past" else beyond < 0

    def __str__(self) -> str:
        if self.tail is not None:
            return f"{', '.join(self.fields)} undetermined {self.tail}"
        at = "an underived ratio" if self.at is None else f"~{self.at:.3g}x"
        under = f", located under the premises of {', '.join(self.premise)}" if self.premise else ""
        limit = "" if self.limit is None else f" (its limit attenuation exponent {self.limit}, a diagnostic)"
        return (f"{', '.join(self.fields)} undetermined {self.side} crossover at {self.axis} {at}{under}: "
                f"{self.branch} branch of {self.tensor}{limit}")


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
                               min(c.leading + c.dropped, Fraction(0)) / 2, orders(c.tensor), premise(c))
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


@dataclass(eq=False)
class MixedBuilds:
    """Reads coefficients at a build above the base on some axes and below it on others (`solve.mixed_reading`):
    a split reading takes each per-axis product, an envelope's only if its axes share a sign; a cone reading takes the
    coefficients that equal, on every direction of the cone, those ``render`` gives ``derivation`` derived there
    (`Derivation.on`); ``held``: the axes ``render``'s batch / duration factors read, which the cone does not map."""
    derivation: Derivation
    render: Callable[[Derivation], Mapping[tuple[str, str], Scale | Undetermined | None]]
    held: frozenset[str] = frozenset()
    memo: dict = field(default_factory=dict, repr=False)

    def refused(self, ratios: Mapping[str, float],
                coefficients: Mapping[tuple[str, str], Scale | Undetermined | None]) -> list[str]:
        """Why each of ``coefficients`` ((owner, field) -> scale) has no reading at the build of ``ratios``."""
        d = self.derivation
        reading = mixed_reading(d.graph, d.assumptions, ratios, build=True)
        read = {key: scale for key, scale in coefficients.items() if isinstance(scale, Mono | Envelope)}
        if reading is None or not read:
            return []
        if isinstance(reading, Undetermined):
            return [f"{', '.join(f'{owner} {name}' for owner, name in read)}: {reading.reason}"]
        shrinking = reading.shrinking
        if reading.cone is None:
            growing = {axis for axis, ratio in ratios.items() if ratio > 1}
            return [f"{at_build(owner, ratios)} {name}: the envelope {scale} reads {', '.join(sorted(shrinking))} "
                    "below the base and another axis above it, which its corner reading does not split"
                    for (owner, name), scale in read.items()
                    if isinstance(scale, Envelope) and scale.axes & shrinking and scale.axes & growing]
        cone = dict(reading.cone)
        theirs = self._on(cone)
        return [f"{at_build(owner, ratios)} {name}: {scale} does not hold with {', '.join(sorted(shrinking))} below "
                f"the base (on the cone {cone_label(cone)}: {why})" for (owner, name), scale in read.items()
                if (why := _cone_mismatch(theirs, (owner, name), scale, cone, d.graph.scaling_axes))]

    def _on(self, cone: dict) -> Mapping[tuple[str, str], Scale | Undetermined | None] | Undetermined:
        key = tuple((axis, tuple(sorted(rates.items()))) for axis, rates in sorted(cone.items()))
        if key not in self.memo:
            moved = {axis for rates in cone.values() for axis, rate in rates.items() if rate}
            derived = self.derivation.on(cone)
            if held := sorted(moved & self.held):
                self.memo[key] = Undetermined(f"the batch / duration factors read {held}, which the cone mixes")
            elif isinstance(derived, Undetermined):
                self.memo[key] = derived
            else:
                try:
                    self.memo[key] = self.render(derived)
                except DerivationError as error:
                    self.memo[key] = Undetermined(f"not rendered on the cone: {error}")
        return self.memo[key]


def _cone_mismatch(theirs, key: tuple[str, str], mine: Scale, cone: dict, graph_axes: set[str]) -> str:
    """Why ``mine`` is not, mapped onto ``cone``, the cone's own reading of ``key``; empty: it is. The graph's axes off
    the cone are at their base, the others (batch / duration) kept."""
    if isinstance(theirs, Undetermined):
        return theirs.reason
    found = theirs.get(key)
    if not isinstance(found, Mono | Envelope):
        return f"derived there as {found}"
    kept = {axis: {axis: Fraction(1)} for axis in (mine.axes | found.axes) - graph_axes - cone.keys()}
    mapped = _onto(mine, cone | kept)
    return "" if same(_onto(found, {axis: {axis: Fraction(1)} for axis in cone} | kept), mapped) else (
        f"derived there as {found}, read as {mapped}")


def _onto(scale: Scale, axes: Mapping[str, Mapping[str, Fraction]]) -> Scale:
    """`graph.onto_scale` of a monomial or an envelope."""
    if isinstance(scale, Mono):
        return onto_scale(scale, axes)
    return mono_max(mono_min(onto_scale(m, axes) for m in group) for group in scale.groups)


def require_mixed(mixed: MixedBuilds | None, ratios: Mapping[str, float],
                  coefficients: Mapping[tuple[str, str], Scale | Undetermined | None]) -> None:
    """Refuse the ``coefficients`` with no reading at a build above the base on some axes and below it on others."""
    below = any(ratio < 1 for ratio in ratios.values())
    if not (below and any(ratio > 1 for ratio in ratios.values())):
        return
    if mixed is None and any(isinstance(scale, Mono | Envelope) for scale in coefficients.values()):
        raise DerivationError(f"at ratios {dict(ratios)}: rules without their derivation have no reading below the "
                              "base on some axes and above it on others")
    if mixed is not None and (refused := mixed.refused(ratios, coefficients)):
        raise DerivationError(f"at ratios {dict(ratios)}: " + "; ".join(refused))


@dataclass(frozen=True)
class FactorBranch:
    """A factor's joint-ray domain, any local crossovers that narrow it further, and its reading at builds below the
    base on some axes and above it on others (``mixed``; None: none, loaded without its derivation)."""
    limits: tuple[RayLimit, ...]
    past: tuple[PastCrossover, ...]
    factor: Scale | Undetermined
    mixed: MixedBuilds | None


def factor_branches(d: Derivation) -> dict[str, FactorBranch | Undetermined]:
    """Crossovers, joint-ray domains, or an outright refusal, for `require_factor_branch`."""
    if d.outside_domain is not None:
        return dict(d.factors)
    inherited = inherited_premises(d)
    mixed = mixed_factors(d)
    result = {}
    for name, factor in d.factors.items():
        past = _past(d, {("forward", t.name): ("factor",) for t in downstream(d.graph, [d.graph.tensors[name]])},
                     inherited)
        result[name] = FactorBranch(d.ray_limits, past, factor, mixed)
    return result


def mixed_factors(d: Derivation) -> MixedBuilds:
    """`MixedBuilds` of ``d``'s factors, keyed (name, "factor")."""
    return MixedBuilds(d, _factors_on)


def _factors_on(d: Derivation) -> dict[tuple[str, str], Scale | Undetermined]:
    return {(name, "factor"): factor for name, factor in d.factors.items()}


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
        require_mixed(branch.mixed, ratios, {(name, "factor"): branch.factor})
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
    require_ray_domain(rule.ray_limits, ratios, rule.multiplier if isinstance(rule.multiplier, Undetermined) else None)
    read = {(rule.param, name): getattr(rule, name) for name in fields}
    require_mixed(rule.mixed, ratios, read)
    if reference is not None:
        require_ray_domain(rule.ray_limits, reference)
        require_mixed(rule.mixed, reference, read)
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
    exposure: Exposure = field(default_factory=Exposure, kw_only=True)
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
    # its reading at builds below the base on some axes and above it on others; None: none (built by hand, or loaded)
    mixed: MixedBuilds | None = field(default=None, kw_only=True, repr=False, compare=False)
    role: ParamRole | None = field(kw_only=True)    # None: not derived (the multi-axis check graph)
    # the `torch.optim` class that executes its step from its group's scalars (`Transform.stock` of a plain step: no
    # manifold or coupled L2); None: `EngineOptimizer` only
    stock: str | None = field(kw_only=True)
    status: Status = field(kw_only=True)
    unit: bool = field(default=False, kw_only=True)     # rendered by a unit gauge (`Gauge.unit`)
    update: tuple | None = field(default=None, kw_only=True, compare=False)  # rendered optimizer (`calculus.update_descriptor`)
    # (transform name, on a manifold), rendered or loaded (`calculus.update_identity`): `stock` is checked by it
    update_identity: tuple[str, bool] | None = field(default=None, kw_only=True, compare=False)
    # the floored divisors' crossovers past which its fields are undetermined (`past_crossovers`)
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
    # the claim of the step-one crossover its lr envelope's two branches meet at (`_lr_crossovers`; empty: none)
    lr_crossovers: tuple[str, ...] = field(default=(), kw_only=True)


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


def refusal(d: Derivation, optimizer: Optimizer,
            training: TrainingScale | Mapping[str, TrainingScale] | None = None) -> Exception | None:
    """The error `parameterize` refuses ``d`` with under ``optimizer`` and ``training`` (None: it renders it). A
    derivation recording no optimizer contract for a stepped parameter (`derive`'s) read none of an optimizer's
    premises or checks, so it is refused."""
    if d.contract is None or any(r.mu is not None and name not in d.contract for name, r in d.params.items()):
        return ValueError(f"the derivation records no optimizer contract for its stepped parameters (derive() reads "
                          f"no optimizer's premises or checks): derive it with derive_for(graph, {optimizer.name})")
    if (error := _refusal(d, optimizer, training)) is not None:
        return error
    for name, recorded in d.contract.items():   # its capture data and premises are the recorded optimizer's
        r = d.params[name]
        if (why := mismatch(recorded, optimizer, r.param, r.geometry)) is not None:
            return ValueError(f"{name}: the derivation was {why}")
    return None


def _refusal(d: Derivation, optimizer: Optimizer, training) -> Exception | None:
    """`refusal` but for the optimizer contract; settledness is checked on the derivation rendered
    (`solve.eps_sized_for`)."""
    if d.assumptions.grown_starts and steps_grow_with_gradient(d.graph, optimizer):
        streams = ", ".join(d.assumptions.grown_starts)
        return ValueError(f"the derivation reads streams {streams} at their start's change, which a step growing with "
                          "the gradient does not support: derive it with derive_for(graph, optimizer), which reads "
                          "them at their init")
    if (why := row_steps_mismatch(d, optimizer) or eps_mismatch(d, optimizer)
            or structure_mismatch(d, optimizer)) is not None:
        return ValueError(f"{why}: derive it again with derive_for(graph, {optimizer.name})")
    if not (sized := eps_sized_for(d, optimizer)).settled:
        return DerivationError("coefficients not derived: the derivation's fixed points did not settle ("
                               + "; ".join(sized.unsettled) + ")")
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
    A derivation not made by `derive_for` (no optimizer contract), whose contract, sliced parameters' row-block steps,
    update reads or eps sizes are not ``optimizer``'s (`contract.mismatch`, `parts.row_steps_mismatch`,
    `solve.structure_mismatch`, `solve.eps_mismatch`), or whose fixed points did not settle (`Derivation.unsettled`:
    its scales rest on no fixed point), is refused (`refusal`). Rules are rendered from, and verified against, ``d``
    with its eps sized for ``optimizer`` (`solve.eps_sized_for`). Each rule carries how its coefficients are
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
                               assumes=d.param_stated.get(name, ()), qualified_by=premises[name],
                               ray_limits=d.ray_limits,
                               role=roles[name], stock=None,
                               status=Status.STEPPED if p.trainable else Status.FROZEN)
        for name, found in statuses(d, rules, ()).items():
            rules[name].verification = found
        return rules
    with claims_computed() as read:
        if (error := refusal(d, optimizer, training)) is not None:
            raise error
        d = eps_sized_for(d, optimizer)     # the derivation rendered: its premises, issues and decisions are charged
        rules = _rendered(d, optimizer, gauge, training, decay_radius, run, base)
    for name, found in statuses(d, rules, read).items():
        rules[name].verification = found
    mixed = MixedBuilds(d, functools.partial(_coefficients_on, optimizer=optimizer, gauge=gauge, training=training,
                                             decay_radius=decay_radius, run=run, base=base), _read_axes(training))
    for name, rule in rules.items():        # a hint on executing the rule, not a claim it computes from
        rule.ray_limits = d.ray_limits
        rule.mixed = mixed
        rule.lr_crossovers = _lr_crossovers(d, name, rule.lr)
        rule.contract = d.contract.get(name)
    for issue in d.issues:
        for name in issue.params if isinstance(issue, NotDerived) else ():
            if name not in rules:
                raise DerivationError(f"a refusal names {name!r}, which has no rule: {issue}")
            rules[name].refused += (str(issue),)
    if misfiled := {s.name for s in d.stated + tuple(s for r in rules.values() for s in r.assumes) if s.convention}:
        raise EngineBug(f"conventions filed as premises: {sorted(misfiled)}")
    return rules


def _coefficients_on(d: Derivation, **arguments) -> dict[tuple[str, str], Scale | Undetermined | None]:
    """Each (parameter, coefficient) of ``d``'s rules (`MixedBuilds.render`)."""
    return {(name, coefficient): getattr(rule, coefficient) for name, rule in parameterize(d, **arguments).items()
            for coefficient in COEFFICIENTS}


def _read_axes(value) -> frozenset[str]:
    """The axes the scales and axis ranges in ``value`` (batch / duration factors, one or by parameter) name."""
    if isinstance(value, Mono | Envelope):
        return frozenset(value.axes)
    if isinstance(value, TrainingScale):
        own = frozenset(axis for axis, *_ in value.axis_ranges)
        return own.union(*(_read_axes(getattr(value, f.name)) for f in dataclasses.fields(value)))
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = tuple(getattr(value, f.name) for f in dataclasses.fields(value))
    if isinstance(value, Mapping):
        value = tuple(value.values())
    return frozenset().union(*map(_read_axes, value)) if isinstance(value, tuple | list) else frozenset()


def compared_rules(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius, run) -> dict[str, Rule]:
    """``d``'s rules under ``optimizer``, for comparing their coefficients only (`rules_data`'s provenance ablations,
    read by `derive` under assumptions `derive_for` would override): every refusal but the optimizer contract's; they
    carry none of the optimizer's premises, so they are never executed or exported."""
    if (error := _refusal(d, optimizer, training)) is not None:
        raise error
    return _rendered(eps_sized_for(d, optimizer), optimizer, gauge, training, decay_radius, run, None)


def _rendered(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius, run,
              base) -> dict[str, Rule]:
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
    rules = {}
    invariant = None        # the exactly scale-invariant parameters, found once where a decay needs them
    per_token = (PER_TOKEN_POSITIONS,) if d.graph.positions != ONE else ()
    unit_base = (UNIT_BASE_RATIOS,) if gauge.unit else ()     # where a stepped rule's base lr and eps act
    exposures = parameter_exposures(d.graph, d.trained_uses)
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
                           assumes=tuple(dict.fromkeys(d.unstepped[name] + d.param_stated.get(name, ()))),
                           qualified_by=premises[name],
                           role=source_roles[name], stock=None, status=status, unit=gauge.unit)
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        init = None if r.sigma is None else r.sigma - alpha
        if r.mu is None:                    # frozen, or not stepped (`Derivation.unstepped`): its init only
            status = Status.UNSTEPPED if name in d.unstepped else Status.FROZEN
            past = tuple(replace(p, fields=fields) for p in past_crossovers(d, name, outputs[name], inherited)
                         if (fields := tuple(f for f in p.fields if f not in STEP_FIELDS)))
            own = d.unstepped.get(name, ()) + d.param_stated.get(name, ())    # its init rests on them as a step's does
            rules[name] = Rule(name, _shape(r.param), alpha, init, None, None, None, None, None,
                               assumes=tuple(dict.fromkeys(own)),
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
                           qualified_by=premises[name],
                           role=roles[name], stock=stock_class(optimizer, r.param, r.geometry),
                           status=Status.STEPPED,
                           unit=gauge.unit, update=descriptors[name],
                           update_identity=update_identity(descriptors[name]), step_share=share,
                           past_crossover=past_crossovers(d, name, outputs[name], inherited,
                                                           selections.get(name, ())),
                           decay_reading=reading,
                           decay_readings=alternatives)
    return {name: rules[name] for name in d.source.params if name in rules}


def _lr_crossovers(d: Derivation, name: str, lr) -> tuple[str, ...]:
    """The claim of the step-one crossover ``lr``'s branches meet at where it is structurally the min of that
    crossover's two branches (`finite_width.sign_branches`: a declared P_eff decides its branch), else none."""
    matched = is_envelope(lr) and finite_width.sign_branches(d, name, lr) is not None
    return (SIGN_UPDATE_COHERENCE.name,) if matched else ()


def one_pole(filt: Filter, betas) -> bool:
    """Whether the filter is m_t = beta m_{t-1} + c g_t (heavy ball, an EMA, or no memory): h_k = h_0 beta^k, with
    the pole beta one of ``betas`` (declared in [0, 1))."""
    return len(filt.taps) == 1 and all(len(filt.tails) == 1 and as_gaps(c) == as_gaps(filt.taps[0])
                                       and any(as_gaps(r) == b for b in betas) for c, r in filt.tails)


def _shape(param) -> str:
    return " x ".join(dim.name for dim in param.shape)


def format_table(rules: dict[str, Rule]) -> str:
    """Display symbolic coefficients from :func:`parameterize` as a plain-text table; a ``*`` marks a rule whose
    `PRODUCT_COEFFICIENTS` are not shown maximal, a ``~`` one with excluded ray directions
    (`Rule.qualified_by`), a ``+`` one resting on `UNIT_LOSS_GRADIENT`, a ``^``
    one with fields valid only on one side of a floored divisor's crossover (`Rule.past_crossover`), a ``!`` one the
    derivation refuses (`Rule.refused`: its coefficients are not derived), each with its footer. A traced shape names
    each dim by its base size: ``n4`` scales along an axis, ``f8`` is fixed."""
    if not isinstance(rules, Mapping):
        raise TypeError("format_table takes the rules parameterize(derivation, optimizer) returns")
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta1", "1-beta2")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    def name(r) -> str:
        premises = {s.name for s in r.qualified_by}
        return (r.param + "*" * bool(premises - {EXCLUDED_RULE_DIRECTIONS})
                + "~" * (EXCLUDED_RULE_DIRECTIONS in premises) + "+" * (UNIT_LOSS_GRADIENT in r.assumes)
                + "^" * bool(r.past_crossover) + "!" * bool(r.refused))

    rows = [header] + [(name(r), r.shape, str(r.multiplier),
                        "0" if r.init_std is None else str(r.init_std), cell(r.lr), cell(r.eps),
                        cell(r.weight_decay), cell(r.one_minus_beta1), cell(r.one_minus_beta2))
                       for r in rules.values()]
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
    lines += [f"{r.param}: its lr's branch depends on the build's sizes ({', '.join(r.lr_crossovers)} crossover); "
              "declare P_eff (finite_width.declare); finite_width.moving decides the branch for given builds"
              if r.lr_crossovers else f"{r.param}: its lr's branch depends on the build's sizes, which no declared "
              "input decides" for r in rules.values() if is_envelope(r.lr)]
    return "\n".join(lines)
