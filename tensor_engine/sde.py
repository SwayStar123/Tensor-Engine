"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import (AT_LEAST_ONE_STEP, BATCH_COUPLED_STATISTICS, BETA_CLOCK_KEPT, CENTRED_RESPONSE_LAW, Choice,
                          Decided, Decision, FILTERED_RMS, GradientScale, IN_BATCH_SCORES, LIMITING_MEMBER_TAIL,
                          MOVING_BETA_STEP_BOUND, PER_SAMPLE_NOISE, REPRESENTABLE_SECOND_MOMENT, ROW_MEMORY,
                          ROW_STEP_HITS, STEP_DIFFUSION_RESPONSE, Stated)
from .calculus import (DECLARED_MOMENTUM_FILTER, SHARED_DAMPING, GapOrder, MemoryClass, MemoryClocks, Optimizer,
                       ResponseScope, Transform, TransformRuleData, checked_memory_class, transform_rule_data)
from .claims import ADAM_CLOCK_BOUND, SDE_MOMENT_CANDIDATE
from .claims.post_filter import DEGREE_ZERO_SCALING, INVARIANT_SUSCEPTIBILITY
from . import certified, core
from .errors import DerivationError, UnsupportedMeasurementError, reraise_prefixed
from .exponents import Mono
from .grades import MARK, Expression
from .param_geometry import UNRECORDED, op_share
from .symbolic_betas import Gaps, NotEvaluated, as_gaps
from .graph import ONE_HOT, Graph
from .param_geometry import is_lookup_input

if TYPE_CHECKING:
    from .solve import Derivation

B = Mono.of(batch=1)
D = Mono.of(tokens=1)


@dataclass(frozen=True)
class Exposure:
    """A parameter's fraction of the data: an exact reference value and its scaling monomial."""
    scale: Mono = Mono()
    constant: Fraction = Fraction(1)

    def __post_init__(self):
        if isinstance(self.constant, bool) or not isinstance(self.constant, (int, Fraction)):
            raise ValueError("exposure constant must be an exact rational")
        object.__setattr__(self, "constant", Fraction(self.constant))
        if self.constant <= 0:
            raise ValueError("exposure constant must be positive")

    def seen(self, x: Mono) -> Mono:
        """Read a scale at the parameter's own batch and tokens."""
        return core.unit_shift(x, self.scale)


def exposure_unit(exposure: Exposure) -> Mono:
    """Convert a selected-token gradient to the rule's units under independent summation (`EXPOSURE_UNITS`)."""
    return exposure.scale + SDE_MOMENT_CANDIDATE.exponent(source=Mono(), axis=exposure.scale)[0]


def exposure_unit_errors(d: Derivation, exposures: Mapping[str, Exposure], uses: frozenset[str]) -> dict[str, str]:
    """Where the trained weight gradient refuses `exposure_unit`. A coherent gain over the independent count
    along the exposure invalidates the selected-token noise law, even if ``d`` reads gradients at init."""
    from .primitives import of       # the primitives import this module
    errors = {}
    trained = replace(d, assumptions=replace(d.assumptions, gradient_scale=GradientScale.TRAINING))
    for op in d.graph.ops:
        if op.output.name not in uses or "support_over" not in op.attrs:
            continue
        axes = exposures[op.param.name].scale.axes
        try:
            sums = of(op).accumulations(op, trained)
        except DerivationError as error:
            errors[op.param.name] = f"its weight gradient is not derived: {error}"
            continue
        for sum_ in sums:
            if (sum_.what in ("weight gradient", "row gradient")
                    and (sum_.gain - sum_.length * Fraction(1, 2)).axes & axes):
                errors[op.param.name] = (
                    f"{op.output.name}: its trained weight gradient sums its selected terms coherently along "
                    f"{', '.join(sorted(axes))} (gain {sum_.gain} over {sum_.length} terms), so the schedule's "
                    "per-selected-token noise sigma (B E)^-1/2 does not hold")
    return errors


def parameter_exposures(graph: Graph, uses: Iterable[str]) -> dict[str, Exposure]:
    """Per-parameter data factors read by batch/duration clocks from routed supports, over the given parameter
    ``uses`` (op output names): the caller passes those the gradients come from (`Derivation.trained_uses`)."""
    uses = frozenset(uses)
    params = {op.output.name: op.param.name for op in graph.ops if op.param is not None}
    if unknown := sorted(uses - params.keys()):
        raise ValueError(f"exposures asked for names that are not parameter uses of the graph: {unknown}")
    found: dict[str, list[tuple[str, Exposure]]] = {}
    for op in graph.ops:
        if op.output.name not in uses:
            continue
        over = op.attrs.get("support_over")
        exposure = Exposure()
        if over is not None:
            if op_share(op) == UNRECORDED:
                raise DerivationError(f"{op.output.name}: a routed share k / N is not recorded (no route exposure): "
                                      "its data exposure is not derived")
            exposure = Exposure(op.attrs["exposure_scale"], op.attrs["exposure_constant"])
        found.setdefault(op.param.name, []).append((op.output.name, exposure))
    result = {}
    for name, entries in found.items():
        distinct = {exposure for _, exposure in entries}
        if len(distinct) > 1:
            details = ", ".join(f"{op}={exposure}" for op, exposure in entries)
            raise DerivationError(f"{name}: parameter uses have different data exposures: {details}")
        result[name] = distinct.pop()
    return result


@dataclass(frozen=True)
class BaseHyperparameters:
    """Base values for filter readings and moving-beta bounds, checked again when rendering the groups."""
    betas: tuple[float, float]
    eps: float

    def __post_init__(self):
        values = (*self.betas, self.eps) if isinstance(self.betas, tuple) else None
        if values is None or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values):
            raise ValueError(f"base betas must be a tuple of numbers and eps a number, got {self.betas!r}, "
                             f"{self.eps!r}")
        if len(self.betas) != 2 or not all(0 <= beta < 1 for beta in self.betas):
            raise ValueError(f"base betas must be two values in [0, 1), got {self.betas}")
        if not (math.isfinite(self.eps) and self.eps >= 0):  # boundary: float — the user-supplied base eps
            raise ValueError(f"base eps must be finite and >= 0, got {self.eps}")


def base_of(value, name: str, setting: str):
    """``name``'s own base ``setting`` value: ``value`` itself, one for every parameter, or its entry where ``value``
    maps engine names to their own (a torch optimizer's groups, `stock_reading.read_optimizer`)."""
    if not isinstance(value, Mapping):
        return value
    if name not in value:
        raise ValueError(f"{name}: {setting} gives no base value for it")
    return value[name]


def parameter_schedules(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                        parameter_scales: Mapping[str, Mono] | None = None,
                        base: BaseHyperparameters | Mapping[str, BaseHyperparameters] | None = None
                        ) -> dict[str, ScheduleExponents]:
    """Each stepped parameter's `schedule` at its exposure, under ``training`` (one scale, or one per parameter);
    ``parameter_scales``: the stored scales gradient-coupled L2 holds (`schedule`'s ``parameter_scale``); ``base``: the
    groups' base betas and eps, one or one per parameter (None: not given, so nothing is decided at them); each carries
    `BATCH_COUPLED_STATISTICS` where the derivation states it."""
    if IN_BATCH_SCORES in d.stated:
        raise DerivationError("batch and duration rules are not derived, even at the identity TrainingScale (its "
                         f"schedules would read the step as independent examples): {IN_BATCH_SCORES.statement}")
    exposures, unit_errors = d.schedule_exposures
    summed = sums_batch(d.graph)
    coupled = (BATCH_COUPLED_STATISTICS,) if BATCH_COUPLED_STATISTICS in d.stated else ()
    result = {}
    for name, r in d.params.items():
        if r.mu is None:         # frozen or untrained: no step
            continue
        if isinstance(training, Mapping) and name not in training:
            raise ValueError(f"{name}: missing batch/duration assumptions")
        group = training[name] if isinstance(training, Mapping) else training
        data = optimizer.rule_data_for(r.param, r.geometry)
        if data.memory_class is not MemoryClass.FIXED and data.transform.cap is not None:
            raise DerivationError(f"{name}: transform {data.transform} counts a rank R under {data.memory_class.value} "
                             "memory: past step one R is lifted by its lag count (`calculus.LAG_LIFT`), which moves "
                             "with the memory clocks along batch and duration, and the schedule does not derive it")
        own = base_of(base, name, "base")
        try:
            scheduled = schedule(data, group, betas=None if own is None else own.betas,
                                 fans=(r.geometry.read_fan_in, r.geometry.fan_out),
                                 eps=None if own is None else own.eps, exposure=exposures[name],
                                 unit_error=unit_errors.get(name), summed=summed,
                                 parameter_scale=(parameter_scales or {}).get(name), zero_init=r.sigma is None)
        except (ValueError, DerivationError) as error:
            reraise_prefixed(error, f"{name}: transform {optimizer.transform_for(r.param, r.geometry)}: ")
        routed = (LIMITING_MEMBER_TAIL,) if exposures[name] != Exposure() else ()
        result[name] = replace(scheduled, assumes=scheduled.assumes + coupled + routed + row_premises(d, name))
    return result


NO_JOINT_DRIFT_DIFFUSION_SCALING = (
    "declared response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
)
NO_ISO_HORIZON_FAMILY = (
    "no iso-horizon family: the mean gradient and the step's gradient noise violate 2 * mean_gradient - "
    "2 * step_noise = batch/tokens, so the run's drift and diffusion do not both stay Theta(1); the batch and duration "
    "factors are derived on the family only (`TrainingScale.noise_dominated`)"
)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states, with "
    "relaxation clocks and decay fixed in normalised time, on the family where A, read at the parameter's own batch "
    "and tokens, scales as the step's noise times (B/D)^1/2 (off it no lr keeps both Theta(1): refused); Delta "
    "(`TrainingScale.displacement`, Theta(1) unless stated) scales lr by Delta; a state faster than the run also "
    "needs its coefficients and corrector drift convergent across scales. Proved per class only (findings "
    "2026-11-10). The constant decay horizon is a trajectory-matching choice, not by itself a claim of final-loss "
    "optimality.",
)
UNREAD_DURATION_EXPONENT = (
    "an asserted duration exponent sets a joint drift-diffusion match's tokens power; a declared response or a "
    "mean-dominated drift-only rule takes its D power from its own statement instead (the whole schedule refused)"
)


def sums_batch(graph) -> bool:
    """Whether the objectives sum over the batch (a mean is the step's); undeclared, or differing between loss
    inputs, raises."""
    reductions = {graph.objectives[t].batch for t in graph.loss_inputs}
    if None in reductions or len(reductions) != 1:
        raise DerivationError(f"batch rules read the objectives' batch reduction, here {sorted(map(str, reductions))}: "
                              "declare one, Graph.loss(t, Objective(batch=...)) or trace(objective=)")
    return reductions == {"sum"}


def seen_scale(scale: TrainingScale, exposure: Exposure, summed: bool, unit: Mono | Undetermined) -> TrainingScale:
    """Read A, sigma and Delta at B E and D E. Convert A and sigma to the rule's units before deriving any
    response, including the global B for a batch sum. A declared response already uses those units."""
    # The unit cancels in ratios. `schedule` and `step_root_moment` refuse the scales that still need it.
    factor = B if summed else Mono()
    if not isinstance(unit, Undetermined):
        factor = factor + unit
    return replace(scale, mean_gradient=exposure.seen(scale.mean_gradient) + factor,
                   token_noise=exposure.seen(scale.token_noise) + factor,
                   displacement=exposure.seen(scale.displacement))


def step_root_moment(graph: Graph, scale: TrainingScale, scheduled: ScheduleExponents
                     ) -> tuple[Mono | None, tuple[Stated, ...], str | None]:
    """The parameter's root second moment at its effective batch and tokens, in the rule's gradient units."""
    exposure, unit = scheduled.exposure, scheduled.unit
    _, b, dominance, error = seen_scale(scale, exposure, sums_batch(graph), unit).moments(
        batch=exposure.seen(B), tokens=exposure.seen(D), require_first=False)
    if isinstance(unit, Undetermined):
        return None, (dominance,), unit.reason
    units = (EXPOSURE_UNITS,) if unit != Mono() else ()
    return b, (dominance, *units), error


def asserted_duration_exponent(gamma: Fraction, matched: Fraction) -> Stated:
    """The premise setting a joint drift-diffusion match's tokens power: ``gamma`` asserted, ``matched`` its own."""
    return Stated(
        "asserted duration exponent",
        f"The tuned lr * gain^p / Delta (p the step's first grade) scales as D^{gamma} at its own tokens, fixed "
        "batch and schedule shape, over the transfer range: asserted; gamma_D is not graph-determined (refereed). "
        "The batch power is the family's (the (T, tau) reduction, noise dominance at both ends, refereed); lr, step "
        "RMS and step diffusion move with gamma_D, decay and coupled L2 against it; eps, betas and per-step decay do "
        "not. "
        f"The matched horizon (D / B_simple fixed) is gamma_D = {matched}.",
    )


CO_SCALED_EPS = "co-scaled eps"
DOMINANT_EPS = "dominant eps"


def eps_premise(data: TransformRuleData, dominant: bool) -> Stated:
    """The premise of an emitted eps, read off the step's records: co-scaled, eps's gradient degree is its damped
    quantities'; dominant, the power at which eps enters the step once it replaces them (as ``schedule`` reads it)."""
    if dominant:
        (power,) = data.output.without(data.damping, MARK).powers_of(MARK)
        enters = Mono.of(eps=power)
        return Stated(
            DOMINANT_EPS,
            "eps dominates every damped quantity it is added to over the whole transfer range and run (binding "
            "wherever that quantity is largest over the range; not checked), so it replaces them and enters the step "
            f"as {enters}: an lr rule, where one is derived, fixes only lr * {enters} (a constant eps is a gauge).")
    degrees = sorted({grade.gradient for quantity in data.damping for grade in quantity.grades})
    if len(degrees) == 1:
        exact = "exactly" if data.transform.covariant else "to leading order (the step is not exactly covariant)"
        identity = (f"eps scales as the quantities it is added to (gradient degree {degrees[0]}): rescaling the "
                    f"gradient stream g -> c g with eps -> {Mono.of(c=degrees[0])} eps scales the step by "
                    f"{Mono.of(c=data.output.grade.gradient)}, {exact}")
    else:
        identity = (f"eps is added to quantities of gradient degrees {', '.join(map(str, degrees))}: no rescaling of "
                    "eps keeps the step's form, and it tracks the smallest of their scales")
    return Stated(
        CO_SCALED_EPS,
        f"{identity}. A batch or duration change is not an exact gradient rescaling (a mean gradient A gives an RMS "
        "sqrt(A^2 + sigma^2 / B)): eps at this scale, with this schedule's lr and steps, rests on the response "
        "premises stated with it. The damped quantities are filter averages of the gradient statistics over the "
        "path the run visits, not the current state's values. Assumed, not derived: on a noise-dominated scale and "
        "a fixed problem those path averages carry no D power beyond their filter clocks' (the run stays "
        "noise-dominated and its noise scale does not move with D; false where the noise falls with the loss). "
        "Under that assumption this eps keeps its size relative to them along duration; it is not proved a "
        "final-loss optimum.")


def _unasserted_duration(lr: Mono, tokens: Mono) -> Undetermined:
    """The undetermined duration factors of a joint match: ``lr``, the effective step, and ``tokens``,
    the parameter's own."""
    matched = lr.get("tokens")
    own = "D" if tokens == D else f"({tokens})"
    return Undetermined(
        f"duration exponent not asserted (`TrainingScale.duration_exponent`): lr * gain^p / Delta ~ "
        f"{lr - tokens * matched} {own}^gamma_D with gamma_D not graph-determined; in [-1, 0] under a "
        f"constant or floored schedule with noise dominance (-1 transport-limited, 0 logarithmic loss); the matched "
        f"horizon is gamma_D = {matched}", matched_horizon=matched)


def matched_horizon(lr: Mono | Undetermined) -> Fraction | None:
    """The matched-horizon gamma_D an unasserted lr names (its family's own), or None for any other lr."""
    return lr.matched_horizon if isinstance(lr, Undetermined) else None


DISPLACEMENT_READING = Stated(
    "displacement read at the parameter's data",
    "Delta is read at the parameter's own batch and tokens, as A: set by the data the parameter sees (statistical), "
    "not fixed by the loss's geometry.",
)
EXPOSURE_UNITS = Stated(
    "exposed gradient in the rule's units",
    "With independent terms the static gradient carries sqrt(E), so the schedule multiplies (B E)^-1/2 by sqrt(E).",
)
OPTIMUM_TRANSFER = Stated(
    "uniform terminal-risk transfer",
    "The tuned optimum follows the matched lr eta0(K) = A K^-alpha (K: the parameter's horizon D/B at its exposure's "
    "effective batch and duration) if, at each K, R_K(eta0 z) = c_K + a_K Psi(z) + e_K(z) with a_K > 0, |e_K| <= a_K "
    "eps_K (small only with the losses uniformly integrable along K) on a domain holding the tuned global minimiser, "
    "and Psi(z) - Psi(1) >= m (log z)^2: then |log eta*/eta0| <= sqrt((2 eps_K + delta_K)/m) at tuning tolerance a_K "
    "delta_K (on paper; findings 2026-11-10).",
)
FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the fixed-memory state has its stationary law (unique under fourth moments, on paper) with response "
    "J and integrated covariance Gamma; assumed: the moving-parameter limit's Poisson-corrector drift B (not zero in "
    "general, on paper; zero only for a step that is a function of the gradient history alone (not "
    "`Transform.weight_relative`), under parameter-independent symmetric innovations: a weight-relative step has B(w) "
    "= 4 w / 3 at beta1 = 1/2) is bounded in normalised time, the corrector regular and summable, and J, Gamma and B "
    "convergent across scales.",
)
DECLARED_RESPONSE = Stated(
    "declared transform response",
    "The stationary mean response and integrated covariance are stated for the declared memory clocks, with an offset "
    "R(0) = O(sqrt(B/D)) that has a limit, the Poisson-corrector drift, coefficients convergent across scales and the "
    "limit's averaging conditions (on paper).",
)
COUPLED_L2_BALANCE = Stated(
    "coupled L2 force balance",
    "Gradient-coupled L2 balances the mean force at the parameter scale, taken as the init scale (width) times the trained scale along batch and duration, so lambda * theta scales as the first-moment scale.",
)
SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter clocks scale with the horizon (1 - beta_i = c_i B/D) and the bias-corrected state converges jointly "
    "with the parameters from its zero init, entrance included (equations: findings 2026-11-10); proved on paper for "
    "Adam with eps co-scaled (fixed e >= 0, 0/0 read as 0) under Lipschitz F, bounded elliptic Lipschitz Sigma^1/2 and "
    "uniform fourth moments, for sign with Sigma_ii >= lambda > 0 (a separate derivation, refereed); assumed for other "
    "readouts (a dominant eps's linear one included).",
)
CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The declared transform response has a finite, positive linear susceptibility J (its drift descends) and the "
    "stated covariance bound. Centring does not give it: a centred three-point law with every moment makes stationary "
    "Adam's J negative (X in {1, 10, -1000}, p ~ (8990, 1001, 19), betas (1/5, 1e-5), eps 1e-3: J < -2/25, on paper). "
    "Adam (e > 0) has J >= e / (tau + e)^2, tau^2 = E X^2, under sign-symmetric scalar innovations, and J > 0 at "
    "beta1 = beta2 (on paper, not yet formalised).",
)
HYBRID_LIMIT = Stated(
    "hybrid two-moment limit",
    "The first-moment filter has fixed memory and is read linearly, the bias-corrected running second moment has a "
    "B/D clock, e > 0, and the joint limit is d theta = -c Q (F dt + Sigma^1/2 dW) - l theta dt, dV = c2 (diag Sigma - "
    "V) dt, Q = 1 / (sqrt(V / g2) + e), g2 = 1 - exp(-c2 t): the fixed filter's DC gain 1 adds no correction drift "
    "(on paper, not yet formalised). A nonlinear readout of the fixed filter is a fast-state readout instead.",
)
FAST_STATE_DIFFUSION_LIMIT = Stated(
    "fast-state diffusion limit",
    "A readout of a filter faster than the run (fixed memory, or a clock between fixed and B/D) converges jointly with "
    "the parameters to a diffusion in the parameter alone, with a Poisson-corrector drift and convergent effective "
    "coefficients: proved on paper only in subclasses (an analysis on paper of its moving-variance case for a < 1/4; "
    "every a < 1 in a further derivation on paper, refereed), false for general fast Adam (findings 2026-11-10). At "
    "finite K the readout's filtered mean-to-noise ratio, vanishing only as (B/D)^((1 - a)/2) on a clock (B/D)^a, "
    "moves the optimal lr (measured on sign: findings 2026-11-06).",
)
INVARIANT_LINEAR_RESPONSE = Stated(
    "nonzero response along the force",
    "The readout Q is exactly degree 0 with its eps co-scaled, so under any innovation law its mean and lagged second "
    f"moments read the filtered mean over the filtered noise only ({DEGREE_ZERO_SCALING.name}): the batch exponent "
    "needs a nonzero linear response along the force, not a monotone map or a positive semidefinite J. Stated by "
    "the user (`TrainingScale.force_response`), not derived: J g != 0 at the mean gradient g under the run's "
    "innovation covariance Sigma, with <J g, g> > 0 (the drift descends). Proved where Sigma is a multiple of the identity and Q commutes with signed row and column "
    "permutations (`Transform.invariant_response`): J = j I, j = E<Q(N), N> / (m n v), at every finite size for "
    f"bounded measurable Q ({INVARIANT_SUSCEPTIBILITY.name}), j's sign in the transform's declaration. Under another "
    "Sigma (batch noise of per-example outer products) J need not be a multiple of the identity and, for a map that "
    "is not monotone, can be indefinite: its refutation is stated beside this. Assumed: the filtered state is "
    "stationary (the run outlasts the filter's memory) at a parameter frozen over that memory.",
)
NONDEGENERATE_INNOVATIONS = Stated(
    "nondegenerate Gaussian innovations",
    "The gradient innovations are iid Gaussian with covariance Sigma, lambda_min(Sigma) > 0, and the mean gradient is "
    "Lipschitz in the parameters (not verified): the readout's susceptibility and covariance certificates read this "
    "law. Gaussianity is what they read: positive covariance with every moment finite gives neither a positive nor a "
    "finite nonzero susceptibility (on paper: a centred three-point law makes Adam's negative, a lattice law makes "
    "sign's vanish or jump).",
)
SIGN_SUSCEPTIBILITY = Stated(
    "sign susceptibility closed form",
    "The readout is the sign, the l-infinity ball's LMO, read under Gaussian innovations only: its response has a "
    "finite positive slope iff the filtered state's law has a positive density at 0 (on paper; findings 2026-11-10). "
    "A Gaussian state of marginal sd s_i has E sign(mu_i + R_i) = 2 Phi(mu_i / s_i) - 1 (stated; claim "
    "post_filter_sign_response proves only its derivative 2 phi(0) / s_i at mu = 0); each entry reads its own state, "
    "so the mean susceptibility diag(2 phi(0) / s_i) is positive definite.",
)
NORM_GRADIENT_SUSCEPTIBILITY = Stated(
    "norm-gradient susceptibility",
    "The readout is its unit ball's LMO, the gradient of the convex dual norm N (a damped line norm: its convex "
    "smoothing), so its mean susceptibility E Hess N(R) is positive definite under a nondegenerate Gaussian R (derived "
    "here, unreviewed: docs/research/optimizer_calculus.md; for the exact polar factor, not verified).",
)
MEAN_STATE_NOISE_RESPONSE = Stated(
    "mean-state noise response",
    "Mean-dominated, the readout's first-order response to its states' noise has a nonzero DC gain chi at the mean "
    "state, so its integrated covariance attains the law's (`CENTRED_RESPONSE_LAW`) and drift and diffusion match "
    "jointly. Not decided by the step's grade: a positive co-scaled eps gives it (Adam: chi = eps / (A + eps)^2, on "
    "paper; it fails at eps = 0 and can vanish at one eps / A for other damped steps), a readout across entries of "
    "grade 0 has it transversally (a norm ball's g / |g|; not derived for others).",
)
COVARIANCE_BOUND = Stated(
    "mean-state covariance bound",
    "Mean-dominated, the entrywise readout of total grade 0 has no first-order response to its states' noise (Euler: "
    "chi = (p_a + p_b) phi / A = 0), so its integrated covariance is below the law's (`CENTRED_RESPONSE_LAW`) and "
    "the lr matches the drift alone: diffusion^2 / drift^2 <= c (sigma / (A sqrt(D)))^2 over the stated ranges, a "
    "bounded error, not a limit, with c undetermined.",
)
FORGETTING_CONDITION = Stated(
    "first-moment forgetting condition",
    "Across a regime change, kappa1 * Delta_s >= 1/2 log D + log(|m0|/sigma).",
)


class StationaryResponse(Choice):
    CENTRED = "centred"
    SKEWED = "skewed"
    UNDETERMINED = "undetermined"


class Innovations(Choice):
    """The law of the iid gradient innovations of a fixed-memory step: Gaussian (the response claims need it; it
    implies the sign symmetry the offset claims need), or sign-symmetric only."""
    GAUSSIAN = "gaussian"
    SIGN_SYMMETRIC = "sign_symmetric"


class SkewBatchRegime(Choice):
    ABOVE = "above_sqrt_duration"
    CRITICAL = "sqrt_duration"
    BELOW = "below_sqrt_duration"


class EpsilonResponse(Choice):
    """`TrainingScale.epsilon_response`: eps co-scaled with what it is added to, fixed and dominant, or open."""
    CO_SCALED = "co_scaled"
    FIXED_DOMINANT = "fixed_dominant"
    UNDETERMINED = "undetermined"


class CorrectorStatus(Choice):
    ZERO = "zero"
    COMPUTED = "computed"
    NOT_CERTIFIED = "not_certified"


class CertificateStatus(Choice):
    PASSED = "passed"
    FAILED = "failed"
    UNCHECKED = "unchecked"


@dataclass(frozen=True)
class TrainingScale:
    """Inputs for batch/duration scaling and its certificates.

    ``stationary_mean_response`` and ``integrated_covariance`` give the executed transform's response before lr
    in global rule units, including exposure and the objective's batch reduction.
    """
    mean_gradient: Mono = Mono()   # A; `schedule` reads it at each parameter's own batch and tokens (exposure)
    token_noise: Mono = Mono()
    displacement: Mono = Mono()    # Delta, the distance the run moves the parameter, read like A (exposure)
    axis_ranges: tuple[tuple[str, float, float], ...] = ()
    regime_change: bool = False
    stationary_response: StationaryResponse | None = None
    stationary_mean_response: Mono | None = None
    integrated_covariance: Mono | None = None
    skew_batch_regime: SkewBatchRegime | None = None
    epsilon_response: EpsilonResponse | None = None
    corrector_status: CorrectorStatus = CorrectorStatus.NOT_CERTIFIED
    eps_bias: float | None = None
    rho3: float | None = None
    mean_noise_ratio: float | None = None   # A / sigma where every scaled axis is 1 (absolute units): a convention
    innovations: Innovations | None = Innovations.GAUSSIAN      # None: no law, every read law stated instead
    duration_exponent: Fraction | None = None   # gamma_D (`asserted_duration_exponent`); None: not asserted
    signal_rank: Mono | None = None     # the mean gradient's stable-rank exponent (`UnitBall.noise_floor`)
    force_response: bool = False        # states J g != 0, descending, at the run's noise (`INVARIANT_LINEAR_RESPONSE`)

    @classmethod
    def noise_dominated(cls, *axes: str, duration_exponent: Fraction | None) -> "TrainingScale":
        """The user's assertion that the base and transferred runs are noise-dominated (B < B_simple) at both ends,
        read on the iso-horizon family: sigma fixed, A ~ sigma D^-1/2 (at each parameter's own tokens), Delta =
        Theta(1), A/sigma = 1/2 at the base point of batch, tokens and ``axes`` (the axes a parameter's exposure moves
        its effective batch along, `parameter_exposures`); the transferred end's dominance is asserted, not checked.
        ``duration_exponent``: gamma_D, or None to leave the duration factors undetermined."""
        return cls(Mono.of(tokens="-1/2"), axis_ranges=tuple((axis, 1, 1) for axis in ("batch", "tokens", *axes)),
                   mean_noise_ratio=0.5, duration_exponent=duration_exponent)

    def __post_init__(self):
        if self.signal_rank is not None and any(power < 0 for _, power in self.signal_rank.powers):
            raise ValueError(f"signal_rank {self.signal_rank}: a rank exponent is nonnegative")
        for name, choice in (("stationary_response", StationaryResponse),
                             ("skew_batch_regime", SkewBatchRegime),
                             ("epsilon_response", EpsilonResponse),
                             ("corrector_status", CorrectorStatus),
                             ("innovations", Innovations)):
            value = getattr(self, name)
            if value is not None:
                try:
                    object.__setattr__(self, name, choice(value))
                except ValueError:
                    raise ValueError(f"unknown {name.replace('_', ' ')}") from None
        seen = set()
        for axis, low, high in self.axis_ranges:
            if axis in seen or low <= 0 or high < low:
                raise ValueError(f"invalid axis range {axis}={low}..{high}")
            seen.add(axis)
        if self.duration_exponent is not None:
            if isinstance(self.duration_exponent, bool) or not isinstance(self.duration_exponent, (int, Fraction)):
                raise ValueError("duration_exponent must be an exact rational")
            object.__setattr__(self, "duration_exponent", Fraction(self.duration_exponent))
        if self.mean_noise_ratio is not None and self.mean_noise_ratio <= 0:
            raise ValueError("mean_noise_ratio must be positive")
        if self.rho3 is not None and self.rho3 < 0:
            raise ValueError("rho3 must be nonnegative")
        if self.eps_bias is not None and self.eps_bias < 0:
            raise ValueError("eps_bias must be nonnegative")
        if self.innovations is not None and (self.rho3 is not None or self.eps_bias is not None
                                             or self.stationary_response is StationaryResponse.SKEWED):
            raise ValueError("innovations are a symmetric law; the skew certificate inputs (rho3, eps_bias) and a "
                             "skewed stationary response describe a skewed one: pass innovations=None")

    def _dominant(self, label: str, axis: Mono):
        reply = core.dominant(self, self.token_noise, axis)
        equal = next(reply) == "true"
        tag = next(reply)
        if tag == "ok":
            return core.read_mono(reply), None, equal
        error = _REASONS[tag] if tag != "missing" else _REASONS[tag].format(axes=core.read_names(reply))
        return None, f"{label}: {error}", equal

    def moments(self, *, batch: Mono = B, tokens: Mono = D,
                require_first: bool = True) -> tuple[Mono | None, Mono | None, Stated, str | None]:
        a, error_a, _ = self._dominant("first moment a", tokens)
        b, error_b, equal = self._dominant("root second moment b", batch)
        assumption = self.dominance(equal)
        return a, b, assumption, (error_a if require_first else None) or error_b

    def dominance(self, equal: bool) -> Stated:
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "no axis range"
        relative = "unstated" if self.mean_noise_ratio is None else f"{self.mean_noise_ratio:g}"
        if equal:
            ends = "not compared (A and the step's noise share an exponent)"
        elif self.mean_noise_ratio is None or not self.axis_ranges:
            ends = "not checked (no ratio or no range stated)"
        elif all(low == high for _, low, high in self.axis_ranges):
            ends = "the ranges are one point, so only the base is checked and the transferred run's side is asserted"
        else:
            ends = "checked at the corners of the ranges, which suffice under the stated power laws"
        assumption = Stated("two-moment dominance", f"A/sigma = {relative} where every scaled axis equals 1 (absolute "
                            f"units) stays on one side of 1 over the corners of {ranges} (exact; "
                            f"near A = sigma neither regime holds, and a regime change's "
                            f"log D forgetting time is stated only under regime_change), A scaling as "
                            f"{self.mean_gradient} and one use's gradient noise sigma as {self.token_noise}; the "
                            "step's noise sigma / sqrt(P_noise) is read as sigma B^-1/2, so P_noise / B is fixed along the "
                            "scaled axes (not derived along width and depth). In run terms (the root second moment's "
                            "comparison): B on one side of B_simple = Sigma / G^2 per entry (below it: noise dominant) "
                            "on the base and the transferred run alike; "
                            f"{ends}.")
        return assumption


@dataclass(frozen=True)
class Undetermined:
    reason: str
    matched_horizon: Fraction | None = None    # an unasserted joint match's own gamma_D (`_unasserted_duration`)

    def __str__(self):
        return f"undetermined ({self.reason})"


def row_premises(d: Derivation, name: str, per_step: bool = False) -> tuple[Stated, ...]:
    """What the minibatch-mean law rests on for parameter ``name`` where a use its gradient reaches looks it up at ids:
    a read row's gradient sums the batch's hits of its id, so its statistics follow the law on `ROW_MEMORY` and its
    per-step gradient (``per_step``, admitted only on declared full or column support) on `ROW_STEP_HITS`. Nothing
    otherwise (a position table's rows are read by every example)."""
    r = d.params[name]
    ids = any(op.param is r.param and op.output.name in d.gradient_uses and is_lookup_input(op.inputs[0])
              and op.inputs[0].encoding == ONE_HOT for op in d.graph.ops)
    if per_step:
        return (ROW_STEP_HITS,) if ids and r.geometry.gradient_support in ("full", "columns") else ()
    return (ROW_MEMORY,) if ids else ()


def entrywise_batch_law(d: Derivation, name: str, b: Mono, error: str | None) -> tuple[Mono | Undetermined,
                                                                                      tuple[Stated, ...]]:
    """Parameter ``name``'s per-step gradient batch law, the minibatch-mean law ``b`` (`TrainingScale.moments`';
    ``error``: why it is not derived), and what it rests on (`row_premises`); refused without primitive-declared full
    or column support."""
    if error:
        return Undetermined(error), ()
    if d.params[name].geometry.gradient_support not in ("full", "columns"):
        return Undetermined(f"{name}: no primitive-declared full or column gradient support; its entrywise batch law "
                            "is not derived"), ()
    return b, row_premises(d, name, per_step=True)


@dataclass(frozen=True)
class ScheduleExponents:
    """Gain is the step filter's raw first-moment scale over a bias-corrected EMA (one if unused).
    The assertion on lr uses gain raised to the output's first grade: no gain for a degree-zero readout."""
    steps: Mono | Undetermined
    lr: Mono | Undetermined
    update: Mono | Undetermined    # one step's entry RMS (claim SDE_STEP_RMS), not the mean response
    gain: Mono | Undetermined
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined
    weight_decay_decoupled: Mono | Undetermined
    weight_decay_gradient_coupled: Mono | Undetermined | None
    one_minus_beta1: Mono | Undetermined
    one_minus_beta2: Mono | Undetermined
    exposure: Exposure
    # Internal conversion shared with `step_root_moment`, omitted from the rendered coefficients.
    unit: Mono | Undetermined = field(repr=False)
    step_diffusion: Mono | Undetermined   # RMS lifetime displacement of one step's batch noise (SDE_STEP_DIFFUSION)
    assumes: tuple[Stated, ...] = field(repr=False)
    decided: tuple[Decided, ...] = field(default=(), repr=False)    # obligations decided at this use, under a guard
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    offset_certificate_status: CertificateStatus = field(default=CertificateStatus.UNCHECKED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)

    @property
    def axes(self) -> frozenset[str]:
        """The axes its exponents move along: batch, tokens and the exposure's."""
        return frozenset({"batch", "tokens"} | self.exposure.scale.axes)


def _filter_power_sums(transform: Transform | TransformRuleData, betas) -> tuple[Fraction, Fraction] | None:
    """(S3, S2), S_p = sum_k |h_k|^p exactly for the filter returned by a transform; None where not closed form."""
    filt = transform.momentum_filter(betas)
    sums = filt.exact_power_sum(3), filt.exact_power_sum(2)
    return None if None in sums else sums


def _claim_names(claims) -> str:
    return ", ".join(claim.name for claim in claims)


def _gaussian_response_assumption(data: TransformRuleData, scope: ResponseScope, betas, joint: str) -> Stated:
    """What the transform's response claims prove under iid Gaussian innovations at a frozen parameter, and what stays
    assumed (``joint``: the memory class's moving-parameter limit)."""
    checked = "betas not given, so not checked" if betas is None else f"checked at betas {betas}"
    return Stated("iid Gaussian innovations, frozen parameter",
                  f"Proved in Lean for the executed step under iid Gaussian innovations: {scope.proved} "
                  f"({_claim_names(data.response_claims)}). Uniform over the window when {scope.window} "
                  f"({checked}): {scope.window_why}. {scope.gaps}{joint}")


_OFFSET = {"exactOffset", "cumulants", "noBetas", "noInputs", "noRanges", "noSums", "badSums", "openOffset",
           "passed", "failed"}


def _offset_text(data, scale, tag, reply):
    if tag == "exactOffset":
        return (Stated("independent sign-symmetric innovations",
                       "The gradient innovations are independent across steps and across the entries the step's second "
                       "moment pools, each with a sign-symmetric law and E|xi| < infinity (the laws need not be "
                       "identical: pooled entries may differ in scale or shape), so, for constant betas and a frozen "
                       "parameter, the offset of the fixed-memory step is exactly zero at every batch size, with no B "
                       f"versus sqrt(D) condition ({_claim_names(data.centring_claims)})."),
                CertificateStatus.PASSED)
    base = "Centred limit requires b_B=o(sqrt(h));"
    if tag == "cumulants":
        return (Stated("fixed-memory offset condition", base + " control of joint third cumulants is required."),
                CertificateStatus.UNCHECKED)
    certificate = CertificateStatus.UNCHECKED
    if tag == "noBetas":
        status = "unchecked because the executed filter is not known"
    elif tag == "noInputs":
        missing = ", ".join(name for name, value in (("rho3", scale.rho3), ("eps_bias", scale.eps_bias))
                            if value is None)
        status = f"unchecked because {missing} is not stated"
    elif tag == "noRanges":
        status = f"unchecked because ranges are not stated for {core.read_names(reply)}"
    elif tag == "noSums":
        status = "unchecked because the executed filter's power sums are not closed form"
    elif tag == "badSums":
        status = "unchecked because the power sums require S2 > 0 and S3 >= 0"
    elif tag == "openOffset":
        status = "unchecked because the product comparison is undecided"
    else:
        certificate = CertificateStatus(tag)
        terms = [(Fraction(next(reply)), Fraction(next(reply))) for _ in range(int(next(reply)))]
        lhs = certified.product(terms) if terms else 0
        status = (f"{'passes' if tag == 'passed' else 'fails'} over the stated ranges "
                  f"({lhs:.6g} <= {scale.eps_bias:g})")
    return (Stated("fixed-memory offset condition",
                   base + " sufficient scalar condition 2*rho3*tau_w*sqrt(D)/B <= eps_bias " + status + "."),
            certificate)


def _mehler_covariance(taps: str) -> Stated:
    return Stated(
        "Mehler covariance sandwich",
        f"For a non-constant readout T of a Gaussian filtered state with nonnegative filter taps (checked {taps}), "
        "rho_j^k0 ||J_k0 T||^2 <= Cov(T(R_0), T(R_j)) <= rho_j Var T (k0 its lowest nonzero chaos), so its accumulated "
        "covariance has its filter's exponent (derived here, unreviewed: docs/research/optimizer_calculus.md; sign's "
        "arcsine law not verified).")


def spectral_dominance(data: TransformRuleData, scale: TrainingScale, betas, floor: Mono | str, fans) -> Stated:
    """The dominance premise of a readout that saturates on its unit ball's scale (`UnitBall.noise_floor`)."""
    sums = None
    if data.memory_class is MemoryClass.FIXED:
        filt = data.momentum_filter(betas)
        sums = filt.exact_power_sum(1), filt.exact_power_sum(2)
    gain = ("S1^2 / S2 not read (no fixed executed filter at given betas)" if sums is None or None in sums else
            f"S1^2 / S2 = {float(sums[0] ** 2 / sums[1]):.6g} from the executed taps")  # boundary: float — text
    if isinstance(floor, str):
        read = f"not given ({floor})"
    elif fans is None:
        read = "0 (no fans given: one fixed shape, read at full rank)"
    else:
        read = f"{floor} at fans {fans[0]}, {fans[1]} and stated signal rank {scale.signal_rank}"
    return Stated(
        "spectral dominance",
        "Stated, under the law it names (iid noise entries, whose filtered singular values are sqrt(max(m, n)) per "
        "unit entry deviation), and not a derived exponent. The readout saturates where the filtered mean's singular "
        "values reach the filtered noise's, not entry by entry: its regime variable is theta_i = j S1 g_i sqrt(B) / "
        "(sigma sqrt(S2)), about S1 g_i sqrt(B) / (sigma sqrt(S2 max(m, n))) (g_i the mean gradient's singular values, "
        f"S1 and S2 the executed filter's tap sums, j the isotropic susceptibility; {gain}). At the top singular "
        "value, for a mean of stable rank k (`TrainingScale.signal_rank`), theta_max is sqrt(min(m, n) / k) times the "
        f"entrywise ratio: noise floor exponent {read}. Checked with `two-moment dominance`'s constants: the mean "
        "over the step noise sigma B^(-1/2) (an averaging window is refused), times the floor, is on the entries' "
        "side of 1 over the stated ranges, or "
        "meets it as an exponent identity (the filter constant is O(1) and not in the check). The rule issued is "
        "theta << 1's; theta >> 1 has the drift-only lr ~ B/D (not issued) and theta ~ 1 no power law (refused where "
        "the ranges cross). Assumed, a random-matrix premise and no theorem: the linear response holds uniformly in "
        "size up to theta = O(1) as a function of theta alone, for k << min(m, n); and a Newton-Schulz readout is "
        "read as the polar factor it approximates (its stated saturated branch).")


def _long_run_covariance(taps: str | None) -> Stated:
    found = f"has a negative part {taps}" if taps else "has a part whose sign is not certified"
    return Stated("nonzero long-run covariance",
                  f"The readout's fixed filter {found}, so Mehler's lower bound is not available: the long-run "
                  "covariance of its readout is stated to be nonzero.")


def _rule_data(transform: Transform | TransformRuleData) -> TransformRuleData:
    if isinstance(transform, TransformRuleData):
        return transform
    return transform_rule_data(transform)


FILTER_BASE = Stated(
    "filter reading",
    "The filter's orders and signs are valid at the group's base betas. A reading outside the uniform "
    "open-box guarantee binds the rule to the base at which it was decided.")


def filter_record(betas) -> Decided:
    # Preserve the exact rational values even if a caller supplied non-float reals.
    pair = ", ".join(str(Fraction(b)) for b in betas)
    return Decided(FILTER_BASE.name, Decision.DERIVED, f"filter read at base betas ({pair})")


def clock_bound_record(betas: tuple[float, float]) -> Decided:
    """`schedule`'s decision of `MOVING_BETA_STEP_BOUND` for a bias-corrected EMA over an EMA (claim `adam_clock_bound`
    (d)), which `torch_bridge.param_groups` requires its rendered base betas to match and eps to be positive."""
    return Decided(MOVING_BETA_STEP_BOUND.name, Decision.DERIVED,
                   f"{ADAM_CLOCK_BOUND.name} (d): the corrected EMA over an EMA on one clock from base betas "
                   f"{betas[0]}, {betas[1]} and eps > 0, bounded over every gradient history while the gaps stay at most "
                   "the base's, in the base's ratio (renders below the base are covered by the box h <= h0 only)")


def _symbolic(data, orders, betas):
    # On the zero-beta boundary the core binds the reading to these betas. Substitute fixed zeros before
    # convolution: shifting a geometric tail by m taps would otherwise introduce a spurious beta^(-m) pole.
    symbols = Gaps.betas()
    if betas is not None and len(betas) == len(symbols):
        symbols = tuple(as_gaps(0) if order is GapOrder.FIXED and beta == 0 else symbol
                        for symbol, order, beta in zip(symbols, orders, betas))

    def read(make):
        try:
            return core.encode_filter(make(symbols)), None
        except UnsupportedMeasurementError:
            return "_", "no executed filter is declared"
        except NotEvaluated as reason:
            return "_", f"not evaluated at symbolic betas ({reason})"

    return tuple(zip(read(data.momentum_filter), read(data.step_scale_filter)))


OWN_BATCH = Stated(
    "own batch domain",
    "Filter orders hold as K = D/B grows with the parameter's own batch B (after exposure) at least one.")
CUSTOM_LIMIT = Stated(
    "joint limit on nonstandard clocks",
    "The joint limit is assumed on the declared clocks, not covered by the cases proved on paper. States faster than "
    "the run are averaged, those outlasting it hold the run's own average, with the filter's certified orders. A "
    "crossing requires this limit on both sides and at the crossing.")

_PREMISES = {
    "convergence": Stated(
        "declared response convergence",
        "Normalised coefficients, covariance and corrector drift converge under the declared response. "
        "The response supplies its own matching law, not the gradient iso-horizon restriction."),
    "hybridGeneral": Stated(
        "general hybrid limit",
        "The parameters and moving second moment converge jointly with the fixed-memory readout averaged "
        "at the declared scales. With mean dominance only the drift is matched. Assumed, not the positive-eps "
        "linear hybrid theorem."),
    "units": EXPOSURE_UNITS, "ownBatch": OWN_BATCH, "customLimit": CUSTOM_LIMIT,
    "iso": ISO_HORIZON, "forgetting": FORGETTING_CONDITION, "displacement": DISPLACEMENT_READING,
    "kept": BETA_CLOCK_KEPT, "moving": MOVING_BETA_STEP_BOUND,
    "representable": REPRESENTABLE_SECOND_MOMENT, "filter": DECLARED_MOMENTUM_FILTER,
    "fixed": FIXED_MEMORY_RESPONSE, "declared": DECLARED_RESPONSE, "slow": SLOW_MEMORY_RESPONSE,
    "hybrid": HYBRID_LIMIT, "fast": FAST_STATE_DIFFUSION_LIMIT, "law": CENTRED_RESPONSE_LAW,
    "susceptibility": CENTRED_RESPONSE_SUSCEPTIBILITY, "innovations": NONDEGENERATE_INNOVATIONS,
    "sign": SIGN_SUSCEPTIBILITY, "norm": NORM_GRADIENT_SUSCEPTIBILITY, "response": INVARIANT_LINEAR_RESPONSE,
    "rms": FILTERED_RMS,
    "diffusion": STEP_DIFFUSION_RESPONSE, "shared": SHARED_DAMPING, "balance": COUPLED_L2_BALANCE,
    "noiseResponse": MEAN_STATE_NOISE_RESPONSE, "covarianceBound": COVARIANCE_BOUND,
    "centred": Stated("centred stationary response",
                      "The user states that the fixed-memory stationary response is centred."),
}
BASE_RECORDS = {
    MOVING_BETA_STEP_BOUND.name: {"clock": clock_bound_record},
    FILTER_BASE.name: {"filterBase": filter_record},
}
_DECISIONS = {tag: record for choices in BASE_RECORDS.values() for tag, record in choices.items()}
_MOMENTS = {"first": "first moment a", "second": "root second moment b", "rms": "step RMS: filtered first moment"}
_REASONS = {
    "missing": "A and noise have different exponents but no range is stated for {axes}",
    "boundary": "A and noise meet at a boundary of the stated axis ranges",
    "crossing": "A and noise cross inside the stated axis ranges",
    "missingRatio": "A/sigma at the base point is not stated",
    "undecided": "the exact product comparison is undecided",
    "off": NO_ISO_HORIZON_FAMILY, "rows": NO_JOINT_DRIFT_DIFFUSION_SCALING, "unread": UNREAD_DURATION_EXPONENT,
    "uncertain": "J/sqrt(Gamma) response ratio is not fixed",
    "skew": "skewed response below sqrt(duration) has no scalar transfer rule",
    "incomplete": "fixed-memory stationary response and integrated covariance are underived",
    "coupled": "gradient-coupled L2: the force balance is stated for slow and hybrid memory, not for a fixed, "
               "fast-clock or declared response",
    "gain": "sum over the run is not positive",
    "batchClock": "transform {name}: a batch-only gap does not shrink as the run grows at fixed batch",
    "zeroDominant": "zero eps cannot dominate a damped quantity",
    "tokenExposure": "token-dependent exposure does not preserve the schedule's own duration coordinate",
    "separateDamping": "transform {name}: a damped first moment has no common step-scale filter and correction",
    "movement": "a tail's memory moves with batch alone, not uniformly with the run",
    "ignored": "does not follow its declared first-moment clock {first}",
    "beyond": (
        "transform {name}: its uncorrected running second moment under a clock outlasting the run "
        "(gap smaller than B/D) is set by its zero init (not proved)"),
    "custom": (
        "transform {name}: nonstandard memory clocks off the weak force require a declared "
        "response and covariance"),
    "stationary": "transform {name} fixed-beta stationary response is explicitly undetermined",
    "carrier": (
        "a run-long tail may carry its DC gain while its "
        "squared-weight ratio is faster, so a parameter-only diffusion is not established (it "
        "fails for Lion's argument at p2 = 1, 0 < p1 < 1/2; unproved elsewhere)"),
    "ball": (
        "transform {name}: its readout is monotone but no unit ball's LMO, so its "
        "mean susceptibility is only positive semidefinite"),
    "relative": (
        "transform {name}: its weight-relative step reads RMS(W) at the init's scale, but the "
        "displacement {delta} may outgrow it (`RELATIVE_WEIGHT_SCALE`)"),
    "init": (
        "decay: the displacement {delta} moves, and whether the parameter starts "
        "at zero (its trained scale) is not given"),
    "trained": "decay: the displacement {delta} and the init's scale cross",
    "nonlinear": "step diffusion: transform {name} is not linear in its filtered first moment",
    "averaged": "transform {name}: its readout's noise floor is read against the step noise, which its moving "
                "window averages: the floor of an averaged noise is not derived",
    "split": "transform {name}: its readout and its entries are on opposite sides of their noise floors (a batch "
             "between the spectral and the entrywise crossover): the readout's drift-only law lr ~ B/D there is not "
             "issued",
    "bounded": "step diffusion: only its bound is derived (`COVARIANCE_BOUND`: the readout's noise response vanishes "
               "to first order at the mean state)",
}
_STATED = {
    "outside": "the response claims hold uniformly over the window only when {scope.window} ({scope.window_why}), "
               "and the betas {betas} violate it",
    "statedInputs": "the declared response and covariance win",
    "statedCentred": "the user states the response as centred, which wins (the offset is still certified)",
    "symmetric": "the response claims need Gaussian innovations, and only a sign-symmetric law is stated",
    "fixedEps": "the response claims are for an eps co-scaled with the noise, not a fixed one",
    "notWeak": "the scale is not noise-dominated on the iso-horizon family, so the proved weak-force class does not "
               "apply",
}


@dataclass(frozen=True)
class _Text:
    data: TransformRuleData
    scale: TrainingScale
    betas: tuple | None
    clocks: MemoryClocks
    labels: list[str]
    errors: tuple
    output: Expression
    unit: Mono | Undetermined
    floor: Mono | str | None    # the readout ball's noise floor (`UnitBall.noise_floor`), or why it is not given
    fans: tuple[Mono, Mono] | None

    def taps(self):
        if self.data.memory_class is MemoryClass.FIXED:
            return (f"at the executed base betas {self.betas}" if self.betas else
                    "certified on (0, 1)^n for every base beta")
        return ("as exact leading parts on the declared clocks"
                + (f", at base betas {self.betas} where a sign depends on them" if self.betas else ""))

    def reason(self, tag, tokens):
        name = self.data.transform.name
        if tag == "unit":
            return self.unit.reason
        if tag in _REASONS:
            return _REASONS[tag].format(name=name, first=self.clocks.first, delta=self.scale.displacement,
                                        axes=core.read_names(tokens) if tag == "missing" else "")
        if tag in _MOMENTS:
            return f"{_MOMENTS[tag]}: {self.reason(next(tokens), tokens)}"
        first = self.clocks.first
        memory = self.data.memory_class
        match tag:
            case "rank":
                return f"transform {name}: {self.floor}"
            case "floor":
                why = self.reason(next(tokens), tokens)
                return f"transform {name}: its readout against its ball's noise floor: {why}"
            case "scale" | "readout":
                which = "step-scale" if tag == "scale" else "readout"
                return f"transform {name}: {which} filter: {self.reason(next(tokens), tokens)}"
            case "filter" | "total" | "squares":
                why = core.filter_reply(tokens, (first, self.clocks.second))
                prefix = {"filter": "", "total": "sum over the run: ", "squares": "squared-weight ratio: "}
                return prefix[tag] + (why.removeprefix("the sum ") if tag == "total" else why)
            case "noStep" | "noMomentum":
                return self.errors[tag == "noStep"]
            case "cancel":
                return f"terms of the sum at order {core.read_mono(tokens)} may cancel"
            case "growing":
                return f"the squared-weight ratio {core.read_mono(tokens)} grows on some ray"
            case "mismatch":
                clock = "a moving memory clock" if first == Mono() else "memory clock 1"
                return (f"a tail has {clock}, but the declared "
                        f"{memory.value} first-moment clock is {first}")
            case "heterogeneous":
                return f"transform {name}: its step is {self.output.spread}"
            case "underived":
                clock = ("fixed-beta" if memory is MemoryClass.FIXED else "fixed-beta1" if first == Mono()
                         else "fast-clock")
                route = ("" if self.data.invariant_response is None or self.scale.force_response else
                         "; its invariant response derives them where the response along the force is stated "
                         "(`TrainingScale.force_response`)")
                return f"transform {name} {clock} stationary response and integrated covariance are underived{route}"
            case "law":
                law = "no law is declared" if self.scale.innovations is None else "only a sign-symmetric law is stated"
                return (f"transform {name}: its readout's susceptibility certificate needs Gaussian innovations, "
                        f"and {law}")
            case "unbounded":
                return f"transform {name}: its readout of grade {self.output.grade} is not bounded (degree 0)"
            case "negative" | "unknown":
                found = ("a negative part" if tag == "negative" else
                         "a part whose sign is not certified")
                return (f"transform {name}: its readout filter has {found} ({self.taps()}) on a clock between fixed "
                        "and the run, where Mehler's lower bound on its accumulated covariance fails")
            case "damping":
                scales = [core.read_mono(tokens) for _ in range(int(next(tokens)))]
                return (f"transform {name}: its one eps is added to quantities whose scales cross "
                        f"({', '.join(map(str, scales))})")
            case "clip" | "clipUnknown":
                if tag == "clip":
                    rms = core.read_mono(tokens)
                    axes = ", ".join(a for a, q in rms.powers if q > 0)
                    why = f"grows like {rms} along {axes}"
                else:
                    why = f"is not derived ({self.reason(next(tokens), tokens)})"
                cap = self.data.transform.clip_premise
                return f"transform {name}: its step RMS {why}, so its clip may bind (`{cap.name}`)"
        raise KeyError(f"time.schedule: unknown refusal {tag}")

    def premise(self, tag, tokens):
        if tag in _PREMISES:
            return _PREMISES[tag]
        data, scale, betas = self.data, self.scale, self.betas
        memory, scope = data.memory_class, data.response_scope
        match tag:
            case "dominance" | "sameOrders":
                return scale.dominance(tag == "sameOrders")
            case "memory":
                return Stated("optimizer memory class",
                              f"The transform declares {memory.value} memory; its clocks' gap orders in D/B are first "
                              f"{self.labels[0]}, second {self.labels[1]} (not verified).")
            case "exponents":
                return Stated("declared fixed-memory response exponents",
                              f"The stationary mean response m={scale.stationary_mean_response} and integrated "
                              f"covariance Gamma={scale.integrated_covariance} are stated before lr "
                              "in global rule units, including exposure and the objective's batch reduction. "
                              "The offset R(0) = O(sqrt(B/D)) has a limit.")
            case "degree":
                grade = self.output.grade
                return Stated("transform response degree",
                              f"The executed step's grade {grade} is read as its centred response degree "
                              f"{grade.gradient}: assumed, homogeneity alone does not fix it (`CENTRED_RESPONSE_LAW`).")
            case "gaussian":
                if memory is MemoryClass.FIXED:
                    joint = (" The moving-parameter limit (`FIXED_MEMORY_RESPONSE`) stays assumed: sign "
                             "symmetry does not remove its corrector drift.")
                elif any(o not in (GapOrder.FIXED, GapOrder.SLOW) for o in self.clocks.orders):
                    joint = " The joint limit on the declared clocks stays assumed."
                else:
                    joint = (f" The {memory.value}-memory limit stated above (the joint, moving-parameter "
                             "limit of its filter state with the parameters) stays assumed (on paper under "
                             "fourth moments).")
                return _gaussian_response_assumption(data, scope, betas, joint)
            case "monotonicity":
                return data.monotonicity.why
            case "equivariant":
                why = data.invariant_response.why
                if scope is None:
                    return Stated(why.name, f"{why.statement} No response claim covers this memory class.")
                return Stated(why.name, f"{why.statement} Lean ({_claim_names(data.response_claims)}): {scope.proved}. "
                                        f"{scope.gaps}")
            case "spectral":
                return spectral_dominance(data, scale, betas, self.floor, self.fans)
            case "mehler":
                return _mehler_covariance(self.taps())
            case "negative" | "unknown":
                return _long_run_covariance(self.taps() if tag == "negative" else None)
            case "clip":
                return data.transform.clip_premise
            case "dominant" | "coscaled":
                return eps_premise(data, tag == "dominant")
            case "duration":
                return asserted_duration_exponent(scale.duration_exponent, Fraction(next(tokens)))
        why = _STATED[tag].format(scope=scope, betas=betas)
        return Stated("Gaussian response not derived",
                      f"The response claims under iid Gaussian innovations are not used: {why}.")


def schedule(transform: Transform | TransformRuleData, scale: TrainingScale, *,
             betas: tuple[float, float] | None = None, eps: float | None = None, exposure: Exposure = Exposure(),
             unit_error: str | None = None, summed: bool = False, parameter_scale: Mono | None = None,
             zero_init: bool | None = None, fans: tuple[Mono, Mono] | None = None) -> ScheduleExponents:
    """Match drift and diffusion in units of Delta at the weak force. The user may set the matched lr's duration
    power; otherwise it stays open. Mean dominance matches the drift alone on moving clocks and where a
    fixed-memory readout's noise response vanishes; fixed memory otherwise matches jointly. Off the iso-horizon
    family a declared response is required. ``betas`` and ``eps`` are the group's base values; ``summed`` marks a
    batch sum instead of a mean. ``zero_init`` tells decay whether the displacement alone sets the trained size.
    ``unit_error`` blocks a selected-token gradient conversion, not a response already stated in the rule's units.
    ``fans``: the parameter's (fan_in, fan_out) exponents, which its readout ball's noise floor reads (None: one fixed
    shape)."""
    if not isinstance(exposure, Exposure):
        raise ValueError("exposure must be an Exposure")
    if not core.available():
        u = Undetermined(core.UNAVAILABLE.statement)
        return ScheduleExponents(u, u, u, u, u, u, u, u, u, u, exposure, u, u, assumes=(core.UNAVAILABLE,),
                                 response_source="underived", corrector_status=scale.corrector_status)
    betas = None if betas is None else tuple(betas)
    if betas is not None and len(betas) != 2:
        raise ValueError("base betas must contain two values")
    data = _rule_data(transform)
    memory = checked_memory_class(data.transform.name, data.memory_class, data.keeps_second_moment)
    clocks = data.memory_clocks or MemoryClocks.default(memory)
    for moment, clock in (("first", clocks.first), ("second", clocks.second)):
        if clock.axes - {"batch", "tokens"}:
            raise ValueError(f"memory_clocks: {moment}-moment clock {clock} may scale only with batch and tokens")
    orders = clocks.orders
    labels = [core.clock_reading(clock)[1] if order is GapOrder.CROSSING else order.value
              for clock, order in zip((clocks.first, clocks.second), orders)]
    if scale.displacement.axes - {"batch", "tokens"}:
        raise ValueError(f"displacement {scale.displacement} may scale only with batch and tokens")
    stationary = scale.stationary_response
    biased_drift = None
    if stationary is StationaryResponse.SKEWED:
        stationary = scale.skew_batch_regime
        if memory is MemoryClass.FIXED:
            if stationary is None:
                raise ValueError("fixed-beta skewed response requires the stated B versus sqrt(D) regime")
            biased_drift = {SkewBatchRegime.BELOW: "diverging skew-induced stationary drift",
                            SkewBatchRegime.CRITICAL: "finite skew-induced stationary drift"}.get(stationary)
    unit = exposure_unit(exposure) if unit_error is None else Undetermined(unit_error)
    scale = seen_scale(scale, exposure, summed, unit)
    batch, tokens = exposure.seen(B), exposure.seen(D)
    dominant = (None if scale.epsilon_response is EpsilonResponse.UNDETERMINED else
                scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT)
    output = data.output.without(data.damping) if dominant and data.damping is not None else data.output
    gaussian = None if scale.innovations is None else scale.innovations is Innovations.GAUSSIAN
    scope = data.response_scope
    window = None if scope is None else betas is None or scope.window_holds(betas)
    try:
        ball = data.transform.unit_ball()
    except DerivationError:
        ball = None
    filters, errors = _symbolic(data, orders, betas)
    sums = None
    if betas is not None and scale.rho3 is not None and scale.eps_bias is not None and data.entrywise:
        sums = _filter_power_sums(data, betas)
    entries = None if ball is None else ball.blocks == "entries"
    floor = None
    if ball is not None and data.transform.rules_read_lmo:
        try:
            floor = ball.noise_floor(*(fans or (Mono(), Mono())), scale.signal_rank)
        except DerivationError as error:
            floor = str(error)
    try:
        reply = core.schedule(data, scale, batch, tokens, exposure, None if unit_error is not None else unit,
                              clocks, betas, eps, parameter_scale, zero_init,
                              output, filters, dominant, stationary, entries, gaussian, window, sums, floor)
    except core.CoreError as error:
        if str(error).startswith("time.schedule: memory_clocks:"):
            raise ValueError(str(error)) from error
        raise
    text = _Text(data, scale, betas, clocks, labels, errors, output, unit, floor, fans)
    steps, beta1, beta2 = (core.read_mono(reply) for _ in range(3))
    source = next(reply)

    def quantity():
        tag = next(reply)
        if tag == "ok":
            return core.read_mono(reply)
        if tag == "_":
            return None
        if tag == "unasserted":
            return _unasserted_duration(core.read_mono(reply), tokens)
        return Undetermined(text.reason(tag, reply))

    lr, gain, damping, decay, per_step, coupled, update, diffusion = (quantity() for _ in range(8))
    assumptions, decided = [AT_LEAST_ONE_STEP, PER_SAMPLE_NOISE], []       # every answer reads K = D/B and the noise
    offset = CertificateStatus.UNCHECKED
    for tag in reply:
        if tag in _DECISIONS:
            decided.append(_DECISIONS[tag](betas))
        elif tag in _OFFSET:
            premise, offset = _offset_text(data, scale, tag, reply)
            assumptions.append(premise)
        else:
            assumptions.append(text.premise(tag, reply))
    return ScheduleExponents(steps=steps, lr=lr, update=update, gain=gain,
                             eps=damping, weight_decay=decay, weight_decay_decoupled=per_step,
                             weight_decay_gradient_coupled=coupled,
                             one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure, unit=unit,
                             step_diffusion=diffusion, assumes=tuple(assumptions), decided=tuple(decided),
                             response_source="moment dominance" if source == "dominance" else source,
                             corrector_status=scale.corrector_status, offset_certificate_status=offset,
                             biased_drift=biased_drift, augmented_state="integrated Ornstein-Uhlenbeck first moment"
                             if orders[0] is GapOrder.SLOW else None)
