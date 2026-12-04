"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

import dis
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields, replace
from enum import Enum
from fractions import Fraction
from types import CodeType, FunctionType, MappingProxyType

from . import certified, finite_width
from .assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY,
                          EXCHANGE_EXECUTION_ARITHMETIC, MAXIMALITY_UNCHECKED, ONSET_EPS_SCHEDULE, PER_TOKEN_POSITIONS,
                          UNIT_BASE_RATIOS, UNIT_LOSS_GRADIENT, UNREACHED_PARAMETER, Decided, Decision, NotDerived, Stated)
from .capture import Capture
from .claims import SIGN_UPDATE_COHERENCE
from .claims.core import claims_computed
from .crossover import FLOORED_DIVISOR, Crossover
from .errors import DerivationError
from .graph import Tensor
from .calculus import DecayRadius, Optimizer, stock_class, update_descriptors, update_identity
from .contract import Contract, mismatch
from .decay_reading import DECAY_BOX, DECAY_HORIZON, DecayReading, DecayRun, Reading, readings, run_record, step_shares
from .exponents import ONE, Envelope, Mono, NotUniform, Var, is_envelope, is_mono, swept
from .linear_filter import Filter
from .sde import (OPTIMUM_TRANSFER, B, D, CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined,
                  parameter_exposures, parameter_schedules)
from .parts import row_steps_mismatch
from .primitives.route import SelectionTail, Steps, eps_selections
from .tagged_solve import FORMAL
from .solve import (QUALIFYING_KINDS, Derivation, ParamResult, eps_mismatch, eps_sized_for,
                    steps_grow_with_gradient, structure_mismatch)
from .roles import ParamRole, parameter_roles
from .symbolic_betas import Gaps, as_gaps
from .verification import Reads, Verification, statuses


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
    reads_solve = ("init_std",)     # the multiplier is ONE for every solution
    multiplier_form = ()            # its form over the solve's scales (`PROBED_FORMS`)

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE


class UnitInit(Gauge):
    """Every stored weight has unit-scale init; the multiplier carries sigma (u-muP style) and, executed, each use's
    base gain and unit scaling's op constants (`UNIT_BASE_RATIOS`)."""
    name = "unit"
    unit = True
    reads_solve = ("multiplier",)   # a nonzero init is sigma - sigma = ONE for every solution
    multiplier_form = (("sigma", Fraction(1)),)     # a nonzero init's (a zero init reads no init scale)

    def multiplier(self, r: ParamResult) -> Mono:
        return ONE if r.sigma is None else r.sigma


# the gauges whose `reads_solve` (the rendered coefficients reading the solve's scales, hand-declared for the class's
# own `multiplier`) the probe of `tests/test_verification.py` executes (`bind_gauge`)
PROBED_GAUGES = (MultiplierFree, UnitInit)
# their multiplier functions (with their code) and declarations as imported, which the probe ran and `bind_gauge`
# honours (a function they called would not be bound: they call none, so a replaced helper would go undetected)
PROBED_MULTIPLIERS = MappingProxyType({kind: kind.multiplier for kind in PROBED_GAUGES})
PROBED_READS = MappingProxyType({kind: kind.reads_solve for kind in PROBED_GAUGES})
PROBED_FORMS = MappingProxyType({kind: kind.multiplier_form for kind in PROBED_GAUGES})
PROBED_CODES = MappingProxyType({kind: kind.multiplier.__code__ for kind in PROBED_GAUGES})


def _global_loads(code: CodeType) -> set[str]:
    """The names ``code`` and its nested functions load as globals (LOAD_GLOBAL; not attributes, as ``sigma``). A
    probed multiplier loads names no other way (a class body's LOAD_NAME would fail in `PROBED_RENDERERS`, loudly)."""
    return ({op.argval for op in dis.get_instructions(code) if op.opname == "LOAD_GLOBAL"}
            | {name for inner in code.co_consts if isinstance(inner, CodeType) for name in _global_loads(inner)})


def _bound_names(function: FunctionType) -> dict[str, object]:
    """What each name ``function``'s code loads as a global resolves to now: its module's binding, else a builtin's
    (one bound by neither is left out: calling the function would fail)."""
    builtins = function.__builtins__
    return {name: function.__globals__[name] if name in function.__globals__ else builtins[name]
            for name in _global_loads(function.__code__) if name in function.__globals__ or name in builtins}


# the globals (`ONE`) and builtins their code names, as bound at import
PROBED_GLOBALS = MappingProxyType({kind: MappingProxyType(_bound_names(kind.multiplier)) for kind in PROBED_GAUGES})
# what a probed gauge renders by: its recorded code over a copy of those bindings and no others (no live builtins), so
# code run after a rendering binds its gauge (an optimizer's hooks) cannot change what renders it
PROBED_RENDERERS = MappingProxyType({
    kind: FunctionType(PROBED_CODES[kind], {**PROBED_GLOBALS[kind], "__builtins__": {}}, f"probed {kind.__name__}")
    for kind in PROBED_GAUGES})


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
    """A floored divisor's recorded crossover (`solve._eps_crossovers`), or a selection's region its eps operand reads
    its base regime in (`route.eps_selections`), whose far side holds sizes the branch its rule reads does not:
    ``fields`` of a rule resting on it are undetermined ``side`` it ("past": the branch ends there; "below": an onset
    the branch holds only above; "selection": outside ``tail``), where ``branch`` holds. ``limit``: a divisor's output
    attenuation exponent in the scaling limit along ``axis``, 1/2 min(a, 0) for its moment's order a
    (sqrt(min(1, m / eps))), a non-binding diagnostic (no solve reads it; None for a selection). ``orders``: the
    moment's (the selected count's) order along each axis it moves on, so a joint move is read as one along ``axis``.
    ``premise``: the floored norms upstream whose rows its location assumes above eps
    (`assumptions.floor_rows_above_eps`); a build that has not confirmed them reads the location as not derived."""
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
        (positive) do, against the crossover, decided exactly on the floats (`certified`); a premised location only
        where that build ``confirmed`` its premise. A selection's, a transfer to it from ``reference``, the build the
        base values hold at (None: the base build), of a run ``steps`` long there, that its tail refuses
        (`SelectionTail.refusal`)."""
        if self.tail is not None:
            return self.tail.refusal(reference or {}, ratios, steps) is not None
        own = dict(self.orders)[self.axis]
        if missing := sorted(axis for axis, _ in self.orders if axis not in ratios):
            raise ValueError(f"{self.tensor}: the ratios {dict(ratios)} omit axes {missing} its crossover moves on: "
                             "name every axis of the build")
        moved = [(Fraction(ratios[axis]), order / own) for axis, order in self.orders]
        if certified.product_is_one(moved):
            return False        # the base build: the branch's own
        at = self.at if set(self.premise) <= confirmed else None
        if at is None:
            return self.side != "past" or certified.sign_of_log(moved) > 0
        if math.isinf(at) or at <= 0:  # boundary: float — a crossover at no positive ratio
            return (self.side == "past") == (at <= 0)
        beyond = certified.sign_of_log([*moved, (Fraction(at), Fraction(-1))])
        return beyond >= 0 if self.side == "past" else beyond < 0

    def __str__(self) -> str:
        if self.tail is not None:
            return f"{', '.join(self.fields)} undetermined {self.tail}"
        at = "an underived ratio" if self.at is None else f"~{self.at:.3g}x"
        under = f", located under rows of {', '.join(self.premise)} above eps" if self.premise else ""
        limit = "" if self.limit is None else f" (its limit attenuation exponent {self.limit}, a diagnostic)"
        return (f"{', '.join(self.fields)} undetermined {self.side} crossover at {self.axis} {at}{under}: "
                f"{self.branch} branch of {self.tensor}{limit}")


def _downstream(d: Derivation, starts) -> set:
    found = set(starts)
    for op in d.graph.ops:
        if found.intersection(op.inputs):
            found.add(op.output)
    return found


def _past(d: Derivation, rows: Mapping[tuple[str, str], tuple[str, ...]]) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers recorded on ``rows``, each with the fields of the rows it sits on."""
    found: dict[Crossover, tuple[str, ...]] = {}
    for key, fields in rows.items():
        for c in d.crossovers.get(key, ()):
            if c.claim == FLOORED_DIVISOR:
                found[c] = tuple(dict.fromkeys(found.get(c, ()) + fields))
    from .primitives import of
    from .primitives.base import floored_sources
    ops = {op.output.name: op for op in d.graph.ops}

    def orders(name: str) -> tuple[tuple[str, Fraction], ...]:
        op = ops[name]
        moment = of(op).eps_moment(op, [d.forward[t.name] for t in op.inputs], [None] * len(op.inputs))[0]
        return tuple((axis, moment.get(axis)) for axis in sorted(moment.axes))

    def premise(c: Crossover) -> tuple[str, ...]:
        if not c.premised:
            return ()
        sources = tuple(o.output.name for o in floored_sources(ops[c.tensor]))
        assert sources, f"{c.tensor}: a premised location names no floored source"
        return sources
    # a crossover the branch holds below (`Crossover.holds`) ends it: past it is off; one it holds above is an onset
    return tuple(PastCrossover(fields, c.tensor, c.axis, "past" if c.holds == "below" else "below", c.crossover,
                               "eps-free" if c.leading == 0 else "eps-dominated",     # the far side's: off the base's
                               min(c.leading + c.dropped, Fraction(0)) / 2, orders(c.tensor), premise(c))
                 for c, fields in found.items())


def past_crossovers(d: Derivation, name: str, uses: Sequence[Tensor],
                    selections: Sequence[SelectionTail] = ()) -> tuple[PastCrossover, ...]:
    """The floored divisors' crossovers on whose far side parameter ``name``'s coefficients are undetermined: the
    forward rows its ``uses`` (their outputs) feed (the multiplier and init the solve reads off them, `rests_on`'s
    closure) and their change rows' and its own gradient row's (the step's coefficients); and its eps operand's
    ``selections`` (`route.eps_selections`), each once."""
    rows = {("forward", t.name): ("multiplier", "init_std") for t in _downstream(d, uses)}
    return (_past(d, rows | {("delta", t.name): STEP_FIELDS for t in uses} | {("param", name): STEP_FIELDS})
            + tuple(PastCrossover(("eps",), tail.tensor, ", ".join(tail.axes), "selection", None, "unselected members",
                                  None, tail.selected[1], tail=tail)
                    for tail in dict.fromkeys(selections)))


def factor_branches(d: Derivation) -> dict[str, tuple[PastCrossover, ...]]:
    """Per derived factor (`Derivation.factors`), the floored divisors' crossovers on the forward rows it feeds: what
    applying it is checked against (`require_factor_branch`); data, as `Rule.past_crossover` is."""
    return {name: _past(d, {("forward", t.name): ("factor",) for t in _downstream(d, [d.graph.tensors[name]])})
            for name in d.factors}


def require_factor_branch(branches: Mapping[str, tuple[PastCrossover, ...]], names, ratios: Mapping[str, float],
                          confirmed: frozenset[str] = frozenset()) -> None:
    """Refuse applying derived factors ``names`` at ``ratios`` where a build there may lie off the branch of a floored
    divisor on a forward row they feed (``branches``: their derivation's `factor_branches`; ``confirmed``: as
    `require_branch`)."""
    if unknown := [name for name in names if name not in branches]:
        raise ValueError(f"derived factors {unknown} have no branches: pass their derivation's `factor_branches`")
    off = [f"{name}: {p}" for name in names for p in branches[name] if p.excludes(ratios, confirmed)]
    if off:
        raise DerivationError(f"derived factors at ratios {dict(ratios)}: {'; '.join(off)}")


def require_branch(rule: Rule, ratios: Mapping[str, float], fields: tuple[str, ...],
                   confirmed: frozenset[str] = frozenset(), reference: Mapping[str, float] | None = None,
                   steps: Steps = None) -> None:
    """Refuse applying ``rule``'s ``fields`` at ``ratios`` where a build there may lie off the branch they rest on.
    ``confirmed``: the floored norms whose rows a build at ``ratios`` was shown above eps (`CheckReading.held` of
    `validate.upstream_floor_rows` on that build; the caller's obligation: a reading of another build confirms nothing
    here): only these confirm a premised location (`PastCrossover.premise`). ``reference``: the build the base values
    hold at, ``steps``: the run's steps there (`PastCrossover.excludes`)."""
    off = [str(p) if p.tail is None else f"{p}: {p.tail.refusal(reference or {}, ratios, steps)}"
           for p in rule.past_crossover
           if p.excludes(ratios, confirmed, reference, steps) and set(p.fields) & set(fields)]
    if off:
        raise DerivationError(f"{rule.param} at ratios {dict(ratios)}: {'; '.join(off)}")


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
    multiplier: Mono | Envelope
    init_std: Mono | Envelope | None               # None: zero init (an unreached parameter's: no init)
    lr: Mono | Envelope | Undetermined | None      # None: a frozen parameter, never optimised
    eps: Mono | Envelope | Undetermined | None
    weight_decay: Mono | Envelope | Undetermined | None = ONE
    one_minus_beta1: Mono | Envelope | None = ONE
    one_minus_beta2: Mono | Envelope | None = ONE
    exposure: Exposure = field(default_factory=Exposure, kw_only=True)
    assumes: tuple[Stated, ...] = field(default=(), kw_only=True)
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
GAUGED = ("multiplier", "init_std")     # the coefficients a gauge renders (`bind_gauge`)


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
    product kept, a built share bounded: `solve.QUALIFYING_KINDS`); empty: none. The one source of `Rule.qualified_by`,
    `rules_data`'s premises and `codegen.generate`'s. A factor named as a parameter (its op's output) shares its
    premises."""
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
    """The error `parameterize` refuses ``d`` with under ``optimizer`` and ``training`` (None: it renders it)."""
    if d.assumptions.grown_starts and steps_grow_with_gradient(d.graph, optimizer):
        streams = ", ".join(d.assumptions.grown_starts)
        return DerivationError(f"the derivation reads streams {streams} at their start's change, which a step growing "
                               "with the gradient does not support: derive it with derive_for(graph, optimizer), "
                               "which reads them at their init")
    if (why := row_steps_mismatch(d, optimizer) or eps_mismatch(d, optimizer)
            or structure_mismatch(d, optimizer)) is not None:
        return ValueError(f"{why}: derive it again with derive_for(graph, {optimizer.name})")
    for name, recorded in (d.contract or {}).items():   # its capture data and premises are the recorded optimizer's
        r = d.params[name]
        if (why := mismatch(recorded, optimizer, r.param, r.geometry)) is not None:
            return ValueError(f"{name}: the derivation was {why}")
    if not d.settled:
        return DerivationError("coefficients not derived: the derivation's fixed points did not settle ("
                               + "; ".join(d.unsettled) + ")")
    if training and d.graph.positions.axes & (B + D).axes:
        return ValueError(f"graph positions {d.graph.positions} grow with the training batch/tokens; they must be per "
                          "token")
    for name, r in d.params.items():        # which parameters step, and at what scale, are the derivation's
        if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry):
            if training is None:
                return DerivationError(f"{name}: gradient-coupled L2 requires batch/duration training assumptions")
            if r.sigma is None:
                return DerivationError(f"{name}: gradient-coupled L2 requires a derived parameter scale")
    return None


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE, run: DecayRun | None = None) -> dict[str, Rule]:
    """Render a derivation as optimizer hyperparameter rules.

    Args:
        d: Derived parameter scales and their stated assumptions.
        optimizer: Optimizer descriptor whose update calculus determines lr and damping.
        gauge: Placement of scale between stored weights and forward multipliers (decided once: `bind_gauge`).
        training: Optional SDE-matching batch/duration factors for lr, eps, weight decay,
            and 1 - beta.
        decay_radius: Scale maintained by coupled weight decay.
        run: The declared base run, whose horizon c chooses the decay reading of groups whose step share is below 1.

    Returns:
        A rule for each parameter name. The result assumes the graph, optimizer,
        gauge, and every item in ``d.stated`` describe the executed model.

    Weight decay (PyTorch-coupled) holds each weight's equilibrium norm at a scale (claim
    `weight_decay_equilibrium`, `Optimizer.weight_decay`): ``decay_radius`` "update" (default) puts it at the
    step scale, so ratio = 1 and lr wd is one horizon for every group; "init" holds the random-walk radius. A
    zero-init weight under "init" falls back to "update".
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
    return _parameterize(d, optimizer, bind_gauge(gauge), training, decay_radius, run)


def _parameterize(d: Derivation, optimizer: Optimizer, binding: GaugeBinding,
                  training: TrainingScale | Mapping[str, TrainingScale] | None, decay_radius: DecayRadius | str,
                  run: DecayRun | None) -> dict[str, Rule]:
    """`parameterize` under ``binding``, a rendering's decision on its gauge (`bind_gauge`'s alone), carried through
    (`rules_data.export_rules` renders each provenance alternative under the export's)."""
    if not isinstance(d, Derivation) or not isinstance(optimizer, Optimizer):
        raise TypeError("rendering takes derive_for(graph, optimizer)'s Derivation and the same engine optimizer "
                        "descriptor (e.g. tensor_engine.ADAM)")
    with claims_computed() as read:
        sized, rules, reads = _rendered(d, optimizer, binding, training, decay_radius, run)
    for name, found in statuses(sized, rules, read, reads).items():
        rules[name].verification = found
    for name, rule in rules.items():        # a hint on executing the rule, not a claim it computes from
        rule.lr_crossovers = _lr_crossovers(d, name, rule.lr)
        rule.contract = (d.contract or {}).get(name)
    for issue in d.issues:
        for name in issue.params if isinstance(issue, NotDerived) else ():
            if name not in rules:       # the engine's own inconsistency, never an alternative's refusal
                raise RuntimeError(f"a refusal names {name!r}, which has no rule: {issue}")
            rules[name].refused += (str(issue),)
    return rules


def _rendered(d: Derivation, optimizer: Optimizer, binding: GaugeBinding, training, decay_radius,
              run) -> tuple[Derivation, dict[str, Rule], dict[str, dict[str, Reads]]]:
    """``d`` sized for ``optimizer`` (`eps_sized_for`), the rules rendered from it under ``binding`` (the one decision
    on its gauge, carried through: nothing reads the gauge again), and by rule and coefficient what its value reads
    (`verification.Reads`)."""
    _decided(binding)
    if (error := refusal(d, optimizer, training)) is not None:
        raise error
    radius = DecayRadius(decay_radius).value
    if run is not None and radius != DecayRadius.UPDATE.value:
        raise ValueError(f"a declared run chooses between the horizon and fixed-point readings of the update radius; "
                         f"decay_radius {radius!r} is a reading of its own")
    if run is not None and training is not None:
        raise ValueError("a declared decay run reads the base recurrence (1 - lr wd)^steps; batch / duration "
                         "schedules hold lr wd steps, not that retention, so the transferred readings are not derived")
    d = eps_sized_for(d, optimizer)
    rules, reads = {}, {}
    invariant = None        # the exactly scale-invariant parameters, found once where a decay needs them
    per_token = (PER_TOKEN_POSITIONS,) if d.graph.positions != ONE else ()
    unit_base = (UNIT_BASE_RATIOS,) if binding.unit else ()     # where a stepped rule's base lr and eps act
    exposures = parameter_exposures(d.graph, d.trained_uses)
    roles = parameter_roles(d.graph)
    coupled = {name: r for name, r in d.params.items()
               if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry)}
    schedules = {} if training is None else parameter_schedules(
        d, optimizer, training, {name: r.sigma - binding.multiplier(r) for name, r in coupled.items()})
    descriptors = update_descriptors(optimizer, d.params)
    selections, outputs = eps_selections(d, optimizer), {}
    for op in d.graph.ops:
        if op.param is not None:
            outputs.setdefault(op.param.name, []).append(op.output)
    premises = coefficient_premises(d)
    shares = step_shares(d)
    axes = () if d.traced is None else tuple(axis.axis for axis in d.traced.axes)     # where forms are verified
    unruled = [name for name in d.unstepped if name not in d.params]
    source_roles = parameter_roles(d.source) if unruled else {}
    for name in unruled:
        status = Status.UNSTEPPED if name in d.dropped else Status.UNREACHED
        rules[name] = Rule(name, _shape(d.source.params[name]), ONE, None, None, None, None, None, None,
                           assumes=tuple(dict.fromkeys(d.unstepped[name] + premises[name])),
                           qualified_by=premises[name],
                           role=source_roles[name], stock=None, status=status, unit=binding.unit)
        reads[name] = dict.fromkeys(COEFFICIENTS, Reads(stated=rules[name].assumes))     # charged in full
    for name, r in d.params.items():
        alpha = binding.multiplier(r)
        init = None if r.sigma is None else r.sigma - alpha
        if r.mu is None:                    # frozen, or not stepped (`Derivation.unstepped`): its init only
            status = Status.UNSTEPPED if name in d.unstepped else Status.FROZEN
            past = tuple(replace(p, fields=fields) for p in past_crossovers(d, name, outputs[name])
                         if (fields := tuple(f for f in p.fields if f not in STEP_FIELDS)))
            rules[name] = Rule(name, _shape(r.param), alpha, init, None, None, None, None, None,
                               assumes=tuple(dict.fromkeys(d.unstepped.get(name, ()) + premises[name])),
                               qualified_by=premises[name], role=roles[name], stock=None,
                               status=status, unit=binding.unit, past_crossover=past)
            reads[name] = _gauged(binding, d.unstepped.get(name, ()), r, axes)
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
                wd, reading, alternatives, decay_box = readings(name, wd, share, run, name in invariant)
                chosen = (run_record(run),) if reading is not None else ()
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
        common = exchanges + (() if extra is None else extra.assumes + per_token + transfer)   # every scheduled one
        # a step's size: lr's effect rests on the decayed radius (the gradient scale) and the selections' eps reads
        under = tuple(s for tail in selections.get(name, ()) for s in tail.under)
        step = common + unit_base + decay + decay_box + under
        clock = Reads(stated=common) if extra is not None else Reads(False, False, common)     # unscheduled: ONE
        reads[name] = {**_gauged(binding, exchanges + unit_base, r, axes), "lr": Reads(stated=step, form=LR_FORM),
                       "eps": Reads(stated=step + onset_eps), "weight_decay": Reads(stated=step),
                       "one_minus_beta1": clock, "one_minus_beta2": clock}
        rules[name] = Rule(name, _shape(r.param), alpha, init, lr, eps, wd, beta1, beta2,
                           assumes=tuple(dict.fromkeys(scheduled + stated + decay + decay_box + unit_base)),
                           decided=decided,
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
                           unit=binding.unit, update=descriptors[name],
                           update_identity=update_identity(descriptors[name]), step_share=share,
                           past_crossover=past_crossovers(d, name, outputs[name], selections.get(name, ())),
                           decay_reading=reading,
                           decay_readings=alternatives)
    return d, {name: rules[name] for name in d.source.params if name in rules}, reads


def check_probed(gauge) -> type | None:
    """The probed gauge class (`PROBED_GAUGES`) ``gauge`` is an exact instance of, by identity (an ``__eq__`` can
    spoof one), with no instance state (a library gauge has none: nothing shadows its class), the default attribute
    lookup, and its class holding the multiplier the probe ran with its code and the globals it loads as imported
    (`PROBED_MULTIPLIERS`, `PROBED_CODES`, `PROBED_GLOBALS`); else None. `bind_gauge` renders such a gauge by that
    function itself."""
    kind = type(gauge)
    found = next((probed for probed in PROBED_GAUGES if kind is probed), None)
    if found is None or vars(gauge) or kind.__getattribute__ is not object.__getattribute__:
        return None
    function = PROBED_MULTIPLIERS[found]
    now, recorded = _bound_names(function), PROBED_GLOBALS[found]
    bound = now.keys() == recorded.keys() and all(now[name] is value for name, value in recorded.items())
    return found if (vars(kind).get("multiplier") is function and function.__code__ is PROBED_CODES[found]
                     and bound) else None


_BOUND = object()       # `bind_gauge`'s token: no other code mints a `GaugeBinding`


@dataclass(frozen=True)
class GaugeBinding:
    """One rendering's decision on its gauge (`bind_gauge`, taken once and carried through): the probed class it is
    (`check_probed`; None: not a probed gauge), the multiplier it renders by, what its gauged coefficients read of
    the solve, and whether it is a unit gauge (`Gauge.unit`, read once)."""
    kind: type | None
    multiplier: Callable[[ParamResult], Mono]
    reads: tuple[str, ...]
    unit: bool
    token: object = field(default=None, init=False, compare=False, repr=False)     # `bind_gauge`'s (`_decided`)


def bind_gauge(gauge: Gauge) -> GaugeBinding:
    """``gauge`` decided once, the only way a binding is made (one passed in is refused: nothing vouches for it): a
    probed gauge renders by the code the probe ran over the globals it read (`PROBED_RENDERERS`) and reads its
    declaration as imported (`PROBED_READS`); any other (a subclass, a replaced, overridden or intercepted multiplier)
    by its own multiplier, bound now, reading the solve in every coefficient a gauge renders."""
    if isinstance(gauge, GaugeBinding):
        raise TypeError("a gauge is decided by bind_gauge alone: pass the Gauge, not a GaugeBinding")
    kind, unit = check_probed(gauge), bool(gauge.unit)
    if kind is None:
        binding = GaugeBinding(None, gauge.multiplier, GAUGED, unit)
    else:
        renderer = PROBED_RENDERERS[kind]
        binding = GaugeBinding(kind, lambda r: renderer(gauge, r), PROBED_READS[kind], unit)
    object.__setattr__(binding, "token", _BOUND)
    return binding


def _decided(binding: GaugeBinding) -> None:
    """TypeError unless `bind_gauge` minted ``binding`` (hand-built or `replace`d is refused; the token guards against
    mistakes, as `Irreducible`'s does, not against `object.__setattr__`)."""
    if type(binding) is not GaugeBinding or binding.token is not _BOUND:
        raise TypeError("a gauge is decided by bind_gauge alone: this binding is not one it minted")


def known_multiplier(binding: GaugeBinding) -> dict[str, Fraction] | str:
    """The bound gauge's multiplier at a nonzero init as a form over the `SOLVED` scales, known by construction for a
    probed gauge (``binding.kind``: its declared `multiplier_form` as imported, `PROBED_FORMS`), else why none."""
    if binding.kind is None:
        return "the gauge's multiplier is not a library gauge's, so it has no form known by construction"
    return dict(PROBED_FORMS[binding.kind])


# an lr has no form: what transform code a step runs is not known by construction (todo O32)
LR_FORM = "an lr's form is not known by construction: its step runs the transform's code"


def _less(form: dict[str, Fraction], alpha: dict[str, Fraction]) -> dict[str, Fraction]:
    return {f: form.get(f, 0) - alpha.get(f, 0) for f in form.keys() | alpha.keys()}


def _confirmed(r: ParamResult, value, axes: tuple[str, ...],
               known: dict[str, Fraction] | str) -> tuple[tuple[Var, Fraction], ...] | str:
    """The ``known`` form (by construction) as `verification.Reads.form` where the probes confirm it (`_solve_form`),
    else why none: a probe never establishes a form."""
    if isinstance(known, str):
        return known
    form = tuple((Var(f, r.param.name), c) for f, c in known.items() if c)
    probed = _solve_form(r, value, axes)
    if isinstance(probed, str) or set(probed) == set(form):
        return probed
    return f"its probed form {probed} is not its form by construction {form}"


def _gauged(binding: GaugeBinding, stated: tuple[Stated, ...], r: ParamResult,
            axes: tuple[str, ...]) -> dict[str, Reads]:
    """What the gauged coefficients read under ``binding``: the solve where it says so, and ``stated``; their forms
    over the LP's variables where known by construction (`known_multiplier`) and confirmed (`_confirmed`) by the
    multiplier that rendered them."""
    found, alpha = {}, known_multiplier(binding)
    values = {"multiplier": binding.multiplier, "init_std": lambda q: q.sigma - binding.multiplier(q)}
    known = {"multiplier": alpha, "init_std": alpha if isinstance(alpha, str) else _less({"sigma": Fraction(1)}, alpha)}
    for c in GAUGED:
        solve = c in binding.reads
        form = ("it reads no LP scale" if not solve else "it reads no init scale" if r.sigma is None
                else _confirmed(r, values[c], axes, known[c]))
        found[c] = Reads(solve=solve, rendering=solve, stated=stated, form=form)
    return found


SOLVED = ("sigma", "mu")     # the `ParamResult` fields the LP solves, as its variables' kinds


def _moved(r: ParamResult, shift) -> ParamResult:
    """``r`` with each scale (each field, each entry of a tuple field) moved by ``shift(field, entry)`` (None: kept)."""
    changes = {}
    for f in fields(r):
        value = getattr(r, f.name)
        scales = value if isinstance(value, tuple) else (value,)
        if scales and all(isinstance(x, Mono | Envelope) for x in scales):
            moved = tuple(x if (by := shift(f.name, i)) is None else x + by for i, x in enumerate(scales))
            changes[f.name] = moved if isinstance(value, tuple) else moved[0]
    return replace(r, **changes)


def _solve_form(r: ParamResult, value, axes: tuple[str, ...]) -> tuple[tuple[Var, Fraction], ...] | str:
    """``value(r)`` as a form over the LP's sigma and mu of ``r``'s parameter (`verification.Reads.form`), else why
    none. Every scale of ``r`` is probed on a swept axis of its own (a branch on one refuses, a power of any but
    `SOLVED` shows), and the form is verified on the solve's ``axes``: each scale moved by +-1 along each moves the
    value by its coefficient (an operation that cancels a probe, an axis projection, is caught there)."""
    probes = {}

    def probe(field, entry):
        probes[f"{FORMAL}d {field} {entry}"] = field
        return Mono.of(**{f"{FORMAL}d {field} {entry}": 1})
    probed = _moved(r, probe)
    try:
        with swept(probes):
            out = value(probed)
    except NotUniform as error:
        return f"its rendering branches on the solve ({error})"
    if not is_mono(out):
        return f"its rendering is no monomial ({out})"
    powers = dict(out.powers)
    if read := sorted({field for axis, field in probes.items() if powers.get(axis) and field not in SOLVED}):
        return f"it reads the {' and '.join(read)}"
    coefficient = {field: powers.get(axis, 0) for axis, field in probes.items()}
    if not axes:
        return "no solve axis to verify its form on"
    base = value(r)
    for field, entry in {(field, int(axis.rsplit(" ", 1)[1])) for axis, field in probes.items()}:
        for axis in axes:
            for step in (1, -1):
                moved = value(_moved(r, lambda f, i: Mono.of(**{axis: step}) if (f, i) == (field, entry) else None))
                if moved != base + Mono.of(**{axis: coefficient[field] * step}):
                    return f"its form is not verified: {field} moved by {step} along {axis} moves it to {moved}"
    return tuple((Var(f, r.param.name), c) for f, c in coefficient.items() if f in SOLVED and c)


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
    `PRODUCT_COEFFICIENTS` are qualified (`Rule.qualified_by`), a ``+`` one resting on `UNIT_LOSS_GRADIENT`, a ``^``
    one with fields valid only on one side of a floored divisor's crossover (`Rule.past_crossover`), a ``!`` one the
    derivation refuses (`Rule.refused`: its coefficients are not derived), each with its footer. A traced shape names
    each dim by its base size: ``n4`` scales along an axis, ``f8`` is fixed."""
    if not isinstance(rules, Mapping):
        raise TypeError("format_table takes the rules parameterize(derivation, optimizer) returns")
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta1", "1-beta2")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    def name(r) -> str:
        return (r.param + "*" * bool(r.qualified_by) + "+" * (UNIT_LOSS_GRADIENT in r.assumes)
                + "^" * bool(r.past_crossover) + "!" * bool(r.refused))

    rows = [header] + [(name(r), r.shape, str(r.multiplier),
                        "0" if r.init_std is None else str(r.init_std), cell(r.lr), cell(r.eps),
                        cell(r.weight_decay), cell(r.one_minus_beta1), cell(r.one_minus_beta2))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if any(r.qualified_by for r in rules.values()):
        lines.append(f"* {MAXIMALITY_UNCHECKED} (Rule.qualified_by)")
    lines += [f"^ {r.param}: {p}" for r in rules.values() for p in r.past_crossover]
    if any(UNIT_LOSS_GRADIENT in r.assumes for r in rules.values()):
        lines.append(f"+ {UNIT_LOSS_GRADIENT.name}: {UNIT_LOSS_GRADIENT.statement} (Rule.assumes)")
    lines += [f"! {r.param}: not derived, not to be applied: {reason}" for r in rules.values() for reason in r.refused]
    lines += [f"{r.param}: its lr's branch depends on the build's sizes ({', '.join(r.lr_crossovers)} crossover); "
              "declare P_eff (finite_width.declare); finite_width.moving decides the branch for given builds"
              if r.lr_crossovers else f"{r.param}: its lr's branch depends on the build's sizes, which no declared "
              "input decides" for r in rules.values() if is_envelope(r.lr)]
    return "\n".join(lines)
