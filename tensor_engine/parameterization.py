"""Turn gauge-invariant (sigma, mu) exponents into concrete hyperparameter scalings.

Only the effective weight ``W_eff = multiplier * W`` and its per-step change matter
to the network (abc-symmetry). A *gauge* decides how sigma is split between the
multiplier and the stored init std; an *optimizer* decides which learning rate
produces a given effective update size, and where Adam's epsilon must sit.

Exponents throughout: multiplier alpha, init std (sigma - alpha), learning rate.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from enum import Enum

from .assumptions import (DECAY_EQUILIBRIUM, DECAY_EQUILIBRIUM_TANGENT, DECAY_STEP_STATIONARITY,
                          EXCHANGE_EXECUTION_ARITHMETIC, MAXIMALITY_UNCHECKED, ONSET_EPS_SCHEDULE, PER_TOKEN_POSITIONS,
                          UNIT_BASE_RATIOS, UNIT_LOSS_GRADIENT, UNREACHED_PARAMETER, Decided, Decision, NotDerived, Stated)
from .capture import Capture
from .claims.core import claims_computed
from .errors import DerivationError
from .calculus import DecayRadius, Optimizer, update_descriptors
from .decay_reading import DECAY_BOX, DECAY_HORIZON, DecayReading, DecayRun, Reading, readings, run_record, step_shares
from .exponents import ONE, Envelope, Mono
from .linear_filter import Filter
from .sde import (OPTIMUM_TRANSFER, B, D, CertificateStatus, CorrectorStatus, Exposure, TrainingScale, Undetermined,
                  parameter_exposures, parameter_schedules)
from .parts import row_steps_mismatch
from .solve import (QUALIFYING_KINDS, Derivation, ParamResult, eps_mismatch, eps_sized_for,
                    steps_grow_with_gradient, structure_mismatch)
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
    # A plain per-parameter step (`Transform.plain_step`, no manifold): what a stock torch optimizer
    # given these lr / eps / wd groups executes (codegen). Frozen parameters have no step.
    plain_step: bool = field(kw_only=True)
    status: Status = field(kw_only=True)
    unit: bool = field(default=False, kw_only=True)     # rendered by a unit gauge (`Gauge.unit`)
    update: tuple | None = field(default=None, kw_only=True, compare=False)  # rendered optimizer (`calculus.update_descriptor`)
    # the descriptor `parameterize` rendered it for; None: not rendered by it (built by hand, or loaded from data)
    optimizer: Optimizer | None = field(default=None, kw_only=True, compare=False)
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
        return ValueError(f"the derivation reads streams {streams} at their start's change, which a step growing with "
                          "the gradient does not support: derive it with derive_for(graph, optimizer), which reads "
                          "them at their init")
    if (why := row_steps_mismatch(d, optimizer) or eps_mismatch(d, optimizer)
            or structure_mismatch(d, optimizer)) is not None:
        return ValueError(f"{why}: derive it again with derive_for(graph, {optimizer.name})")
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


def parameterize(d: Derivation, optimizer: Optimizer, gauge: Gauge = MultiplierFree(),
                 training: TrainingScale | Mapping[str, TrainingScale] | None = None,
                 decay_radius: DecayRadius | str = DecayRadius.UPDATE, run: DecayRun | None = None) -> dict[str, Rule]:
    """Render a derivation as optimizer hyperparameter rules.

    Args:
        d: Derived parameter scales and their stated assumptions.
        optimizer: Optimizer descriptor whose update calculus determines lr and damping.
        gauge: Placement of scale between stored weights and forward multipliers.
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
    if not isinstance(d, Derivation) or not isinstance(optimizer, Optimizer):
        raise TypeError("parameterize takes derive_for(graph, optimizer)'s Derivation and the same engine optimizer "
                        "descriptor (e.g. tensor_engine.ADAM)")
    with claims_computed() as read:
        rules = _rendered(d, optimizer, gauge, training, decay_radius, run)
    for name, found in statuses(d, rules, read).items():
        rules[name].verification = found
    for rule in rules.values():
        rule.optimizer = optimizer
    for issue in d.issues:
        for name in issue.params if isinstance(issue, NotDerived) else ():
            if name not in rules:
                raise DerivationError(f"a refusal names {name!r}, which has no rule: {issue}")
            rules[name].refused += (str(issue),)
    return rules


def _rendered(d: Derivation, optimizer: Optimizer, gauge: Gauge, training, decay_radius, run) -> dict[str, Rule]:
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
    rules = {}
    invariant = None        # the exactly scale-invariant parameters, found once where a decay needs them
    per_token = (PER_TOKEN_POSITIONS,) if d.graph.positions != ONE else ()
    unit_base = (UNIT_BASE_RATIOS,) if gauge.unit else ()     # where a stepped rule's base lr and eps act
    exposures = parameter_exposures(d.graph, d.trained_uses)
    roles = parameter_roles(d.graph)
    coupled = {name: r for name, r in d.params.items()
               if r.mu is not None and optimizer.gradient_coupled_l2_for(r.param, r.geometry)}
    schedules = {} if training is None else parameter_schedules(
        d, optimizer, training, {name: r.sigma - gauge.multiplier(r) for name, r in coupled.items()})
    descriptors = update_descriptors(optimizer, d.params)
    premises = coefficient_premises(d)
    shares = step_shares(d)
    unruled = [name for name in d.unstepped if name not in d.params]
    source_roles = parameter_roles(d.source) if unruled else {}
    for name in unruled:
        status = Status.UNSTEPPED if name in d.dropped else Status.UNREACHED
        rules[name] = Rule(name, _shape(d.source.params[name]), ONE, None, None, None, None, None, None,
                           assumes=tuple(dict.fromkeys(d.unstepped[name] + premises[name])),
                           qualified_by=premises[name],
                           role=source_roles[name], plain_step=False, status=status, unit=gauge.unit)
    for name, r in d.params.items():
        alpha = gauge.multiplier(r)
        init = None if r.sigma is None else r.sigma - alpha
        if r.mu is None:                    # frozen, or not stepped (`Derivation.unstepped`): its init only
            status = Status.UNSTEPPED if name in d.unstepped else Status.FROZEN
            rules[name] = Rule(name, _shape(r.param), alpha, init, None, None, None, None, None,
                               assumes=tuple(dict.fromkeys(d.unstepped.get(name, ()) + premises[name])),
                               qualified_by=premises[name], role=roles[name], plain_step=False, status=status,
                               unit=gauge.unit)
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
        plain = manifold is None and transform.plain_step
        # Certificates are conditional on execution arithmetic and bound to their update descriptors.
        exchanges = tuple(EXCHANGE_EXECUTION_ARITHMETIC if c.descriptors == descriptors else c.stated
                          for c in d.exchange_certificates if name in c.params)
        stated = d.param_stated.get(name, ()) + exchanges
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
                           role=roles[name], plain_step=plain and not coupled_l2, status=Status.STEPPED,
                           unit=gauge.unit, update=descriptors[name], step_share=share,
                           decay_reading=reading, decay_readings=alternatives)
    return {name: rules[name] for name in d.source.params if name in rules}


def one_pole(filt: Filter, betas) -> bool:
    """Whether the filter is m_t = beta m_{t-1} + c g_t (heavy ball, an EMA, or no memory): h_k = h_0 beta^k, with
    the pole beta one of ``betas`` (declared in [0, 1))."""
    return len(filt.taps) == 1 and all(len(filt.tails) == 1 and as_gaps(c) == as_gaps(filt.taps[0])
                                       and any(as_gaps(r) == b for b in betas) for c, r in filt.tails)


def _shape(param) -> str:
    return " x ".join(dim.name for dim in param.shape)


def format_table(rules: dict[str, Rule]) -> str:
    """Display symbolic coefficients from :func:`parameterize` as a plain-text table; a ``*`` marks a rule whose
    `PRODUCT_COEFFICIENTS` are qualified (`Rule.qualified_by`), a ``+`` one resting on `UNIT_LOSS_GRADIENT`, a ``!``
    one the derivation refuses (`Rule.refused`: its coefficients are not derived), each with its footer. A traced shape
    names each dim by its base size: ``n4`` scales along an axis, ``f8`` is fixed."""
    if not isinstance(rules, Mapping):
        raise TypeError("format_table takes the rules parameterize(derivation, optimizer) returns")
    header = ("param", "shape", "multiplier", "init std", "lr", "eps", "wd", "1-beta1", "1-beta2")
    def cell(m) -> str:
        return "-" if m is None else str(m)

    def name(r) -> str:
        return r.param + "*" * bool(r.qualified_by) + "+" * (UNIT_LOSS_GRADIENT in r.assumes) + "!" * bool(r.refused)

    rows = [header] + [(name(r), r.shape, str(r.multiplier),
                        "0" if r.init_std is None else str(r.init_std), cell(r.lr), cell(r.eps),
                        cell(r.weight_decay), cell(r.one_minus_beta1), cell(r.one_minus_beta2))
                       for r in rules.values()]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    lines = ["  ".join(cell.ljust(w) for cell, w in zip(row, widths)).rstrip() for row in rows]
    lines.insert(1, "  ".join("-" * w for w in widths))
    if any(r.qualified_by for r in rules.values()):
        lines.append(f"* {MAXIMALITY_UNCHECKED} (Rule.qualified_by)")
    if any(UNIT_LOSS_GRADIENT in r.assumes for r in rules.values()):
        lines.append(f"+ {UNIT_LOSS_GRADIENT.name}: {UNIT_LOSS_GRADIENT.statement} (Rule.assumes)")
    lines += [f"! {r.param}: not derived, not to be applied: {reason}" for r in rules.values() for reason in r.refused]
    return "\n".join(lines)
