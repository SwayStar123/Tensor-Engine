"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import itertools
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from typing import TYPE_CHECKING

from .assumptions import Choice, Stated
from .calculus import MemoryClass, MemoryClocks, Optimizer, Transform, TransformRuleData, transform_rule_data
from .claims import (ANYTIME_RULE, SDE_FILTERED_NOISE, SDE_FIXED_INTEGRATED_COVARIANCE, SDE_FIXED_MATCHING,
                     SDE_FIXED_MEAN_RESPONSE, SDE_HORIZON_RESPONSE, SDE_MOMENT_CANDIDATE, SDE_STEP_DIFFUSION,
                     SDE_STEP_RMS, SDE_STEPS, SDE_TRANSFORM_RESPONSE)
from .exponents import Mono
from .graph import Graph

if TYPE_CHECKING:
    from .solve import Derivation

B = Mono.of(batch=1)
D = Mono.of(tokens=1)
H = B - D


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


def parameter_exposures(graph: Graph) -> dict[str, Exposure]:
    """Per-parameter data factors read by batch/duration clocks from routed supports."""
    uses: dict[str, list[tuple[str, Exposure]]] = {name: [] for name in graph.params}
    for op in graph.ops:
        if op.param is None or op.attrs.get("parameter_detached"):
            continue
        over = op.attrs.get("support_over")
        exposure = Exposure()
        if over is not None:
            exposure = Exposure(op.attrs["exposure_scale"], op.attrs["exposure_constant"])
        uses[op.param.name].append((op.output.name, exposure))
    result = {}
    for name, entries in uses.items():
        distinct = {exposure for _, exposure in entries}
        if len(distinct) > 1:
            details = ", ".join(f"{op}={exposure}" for op, exposure in entries)
            raise ValueError(f"{name}: parameter uses have different data exposures: {details}")
        result[name] = next(iter(distinct), Exposure())
    return result


def parameter_schedules(d: Derivation, optimizer: Optimizer, training: TrainingScale | Mapping[str, TrainingScale],
                        parameter_scales: Mapping[str, Mono] | None = None) -> dict[str, ScheduleExponents]:
    """Each trainable parameter's `schedule` at its exposure, under ``training`` (one scale, or one per parameter);
    ``parameter_scales``: the stored scales gradient-coupled L2 holds (`schedule`'s ``parameter_scale``)."""
    exposures = parameter_exposures(d.graph)
    result = {}
    for name, r in d.params.items():
        if not r.param.trainable:
            continue
        if isinstance(training, Mapping) and name not in training:
            raise ValueError(f"{name}: missing batch/duration assumptions")
        group = training[name] if isinstance(training, Mapping) else training
        data = optimizer.rule_data_for(r.param, r.geometry)
        try:
            result[name] = schedule(data, group, exposure=exposures[name],
                                    parameter_scale=(parameter_scales or {}).get(name))
        except ValueError as error:
            raise ValueError(f"{name}: transform {optimizer.transform_for(r.param, r.geometry)}: {error}") from error
    return result


LOG_RATIO_BOUNDARY_TOL = 1e-12

NO_JOINT_DRIFT_DIFFUSION_SCALING = (
    "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states; "
    "relaxation clocks and decay are fixed in normalised time. The constant decay horizon is a trajectory-matching "
    "choice; it is not by itself a claim of final-loss optimality.",
)
FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the transform has a stationary averaged response and integrated covariance under its fixed memory recurrence.",
)
DECLARED_RESPONSE = Stated(
    "declared transform response",
    "The stationary mean response and integrated covariance are stated for the declared memory clocks.",
)
COUPLED_L2_BALANCE = Stated(
    "coupled L2 force balance",
    "Gradient-coupled L2 balances the mean force at the parameter scale, taken as the init scale (width only, no batch or duration dependence), so lambda * theta scales as the first-moment scale.",
)
SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter relaxation clock scales with the training horizon and its state converges jointly with the parameters.",
)
CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The declared transform response has finite, nonzero linear susceptibility and the stated covariance bound.",
)
CENTRED_RESPONSE_LAW = Stated(
    "centred fixed-memory response law",
    "Stated, not proved: m = A + (q - 1)b, Gamma = 2qb, and matching requires 2m - Gamma = h.",
)
HYBRID_LIMIT = Stated(
    "hybrid two-moment limit",
    "The first-moment filter has fixed memory, the running second moment has a B/D clock, and their joint limit exists.",
)
STEP_DIFFUSION_RESPONSE = Stated(
    "linear step-diffusion response",
    "One step's batch noise moves the parameter, over the rest of the run, by lr times the update's response to it "
    "times its filter's lifetime weight (claim sde_step_diffusion, truncated at the run's end as in _filter_gain). "
    "For an update linear in its first moment (slow or hybrid memory) the response is the batch noise times the "
    "second moment's factor; a bias-corrected EMA counts weight one (its correction adds at most a log factor for steps "
    "inside the first filter memory). A fixed or declared response carries the noise through the square root of "
    "its integrated covariance, whose per-step covariance already sums the filter.",
)
FILTERED_RMS = Stated(
    "filtered step RMS",
    "One step's RMS is lr times the transform output at its states' RMS. The bias-corrected first moment's RMS^2 is "
    "its mean^2 plus independent per-step noise times the EMA's squared-weight sum over the run, constants dropped "
    "(so only a clock that is a power of B/D compares with 1/steps), mean and noise compared at the dominance's base "
    "A/sigma; an uncorrected filter multiplies it by its partial sum (heavy ball: min(steps, 1/(1 - beta))).",
)
FORGETTING_CONDITION = Stated(
    "first-moment forgetting condition",
    "Across a regime change, kappa1 * Delta_s >= 1/2 log D + log(|m0|/sigma).",
)


class StationaryResponse(Choice):
    CENTRED = "centred"
    SKEWED = "skewed"
    UNDETERMINED = "undetermined"


class SkewBatchRegime(Choice):
    ABOVE = "above_sqrt_duration"
    CRITICAL = "sqrt_duration"
    BELOW = "below_sqrt_duration"


class EpsilonResponse(Choice):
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
    """Inputs for batch/duration scaling and its certificates."""
    mean_gradient: Mono = Mono()
    token_noise: Mono = Mono()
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
    mean_noise_ratio: float | None = None

    @classmethod
    def weak_force(cls, *axes: str) -> "TrainingScale":
        """The execution convention sigma fixed, A ~ sigma D^-1/2, with noise dominant at the base point (a convention
        asserted there, not derived) of batch, tokens and ``axes``: the axes a parameter's exposure moves its effective
        batch along (`parameter_exposures`)."""
        return cls(Mono.of(tokens="-1/2"), axis_ranges=tuple((axis, 1, 1) for axis in ("batch", "tokens", *axes)),
                   mean_noise_ratio=0.5)

    def __post_init__(self):
        for name, choice in (("stationary_response", StationaryResponse),
                             ("skew_batch_regime", SkewBatchRegime),
                             ("epsilon_response", EpsilonResponse),
                             ("corrector_status", CorrectorStatus)):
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
        if self.mean_noise_ratio is not None and self.mean_noise_ratio <= 0:
            raise ValueError("mean_noise_ratio must be positive")
        if self.rho3 is not None and self.rho3 < 0:
            raise ValueError("rho3 must be nonnegative")
        if self.eps_bias is not None and self.eps_bias < 0:
            raise ValueError("eps_bias must be nonnegative")

    def _dominant(self, label: str, noise: Mono) -> tuple[Mono | None, str | None]:
        if self.mean_gradient == noise:
            if self.mean_noise_ratio is None:
                return noise, None
            return self.mean_gradient, None
        if self.mean_noise_ratio is None:
            return None, f"{label}: A/sigma at the base point is not stated"
        ratio = self.mean_gradient - noise
        ranges = dict((axis, (low, high)) for axis, low, high in self.axis_ranges)
        missing = sorted(axis for axis, power in ratio.powers if power and axis not in ranges)
        if missing:
            return None, f"{label}: A and noise have different exponents but no range is stated for {', '.join(missing)}"
        axes = sorted(ranges)
        log_ratios = [math.log(self.mean_noise_ratio) + sum(
            float(power) * math.log(dict(zip(axes, point))[axis]) for axis, power in ratio.powers
        ) for point in itertools.product(*(ranges[a] for a in axes))]
        if any(abs(value) <= LOG_RATIO_BOUNDARY_TOL for value in log_ratios):
            return None, f"{label}: A and noise meet at a boundary of the stated axis ranges"
        if min(log_ratios) < -LOG_RATIO_BOUNDARY_TOL and max(log_ratios) > LOG_RATIO_BOUNDARY_TOL:
            return None, f"{label}: A and noise cross inside the stated axis ranges"
        return (self.mean_gradient if min(log_ratios) > LOG_RATIO_BOUNDARY_TOL else noise), None

    def moments(self, *, batch: Mono = B, tokens: Mono = D,
                require_first: bool = True) -> tuple[Mono | None, Mono | None, Stated, str | None]:
        noise_a = SDE_MOMENT_CANDIDATE.exponent(source=self.token_noise, axis=tokens)[0]
        noise_b = SDE_MOMENT_CANDIDATE.exponent(source=self.token_noise, axis=batch)[0]
        a, error_a = self._dominant("first moment a", noise_a)
        b, error_b = self._dominant("root second moment b", noise_b)
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "no axis range"
        relative = "unstated" if self.mean_noise_ratio is None else f"{self.mean_noise_ratio:g}"
        assumption = Stated("two-moment dominance", f"A/sigma={relative} at the base point is compared in log space "
                            f"at corners of {ranges}, with boundary tolerance {LOG_RATIO_BOUNDARY_TOL:g}; "
                            f"A scales as {self.mean_gradient} and sigma as {self.token_noise}.")
        return a, b, assumption, (error_a if require_first else None) or error_b


@dataclass(frozen=True)
class Undetermined:
    reason: str

    def __str__(self):
        return f"undetermined ({self.reason})"


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono | Undetermined
    update: Mono | Undetermined    # one step's entry RMS (claim SDE_STEP_RMS), not the mean response
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined
    weight_decay_decoupled: Mono | Undetermined
    weight_decay_gradient_coupled: Mono | Undetermined | None
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    exposure: Exposure
    step_diffusion: Mono | Undetermined   # RMS lifetime displacement of one step's batch noise (SDE_STEP_DIFFUSION)
    assumes: tuple[Stated, ...] = field(repr=False)
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    offset_certificate_status: CertificateStatus = field(default=CertificateStatus.UNCHECKED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)

    @property
    def axes(self) -> frozenset[str]:
        """The axes its exponents move along: batch, tokens and the exposure's."""
        return frozenset({"batch", "tokens"} | self.exposure.scale.axes)


def momentum_filter_tau(transform: Transform | TransformRuleData, betas) -> float:
    """S3/S2^(3/2) for the exact geometric filter returned by a transform."""
    a, c, r = transform.momentum_filter(betas)
    if abs(r) >= 1:
        raise ValueError(f"transform {transform}: momentum filter is not summable")
    s2 = a * a + c * c * r * r / (1 - r * r)
    s3 = abs(a) ** 3 + abs(c) ** 3 * abs(r) ** 3 / (1 - abs(r) ** 3)
    return s3 / s2 ** 1.5


def _fixed_offset_assumption(data: TransformRuleData, scale: TrainingScale, betas,
                             exposure: Exposure) -> tuple[Stated, CertificateStatus]:
    base = "Centred limit requires b_B=o(sqrt(h));"
    if not data.entrywise:
        return (Stated("fixed-memory offset condition", base + " control of joint third cumulants is required."),
                CertificateStatus.UNCHECKED)
    if betas is None:
        status = "unchecked because the executed filter is not known"
    elif scale.rho3 is None or scale.eps_bias is None:
        missing = ", ".join(name for name, value in (("rho3", scale.rho3), ("eps_bias", scale.eps_bias))
                            if value is None)
        status = f"unchecked because {missing} is not stated"
    else:
        ranges = dict((axis, (low, high)) for axis, low, high in scale.axis_ranges)
        batch_scale = B + exposure.scale
        token_scale = D + exposure.scale
        required = sorted(batch_scale.axes | token_scale.axes)
        missing = [axis for axis in required if axis not in ranges]
        if missing:
            status = f"unchecked because ranges are not stated for {', '.join(missing)}"
        else:
            lhs = max(
                2 * scale.rho3 * momentum_filter_tau(data, betas)
                * (float(exposure.constant) * token_scale.value(dict(zip(required, point)))) ** 0.5
                / (float(exposure.constant) * batch_scale.value(dict(zip(required, point))))
                for point in itertools.product(*(ranges[axis] for axis in required))
            )
            status = f"{'passes' if lhs <= scale.eps_bias else 'fails'} over the stated ranges ({lhs:.6g} <= {scale.eps_bias:g})"
    certificate = (CertificateStatus.PASSED if status.startswith("passes") else
                   CertificateStatus.FAILED if status.startswith("fails") else CertificateStatus.UNCHECKED)
    return (Stated("fixed-memory offset condition",
                   base + " sufficient scalar condition 2*rho3*tau_w*sqrt(D)/B <= eps_bias " + status + "."),
            certificate)


def _filter_moment_scales(memory: MemoryClass, a: Mono, b: Mono) -> tuple[Mono, Mono]:
    # With fixed memory, the first-moment filter averages O(1) steps (adam_clock_rule.md). This is the drift's linear
    # response under each memory class's law, not the step RMS (`_filter_rms`), so it keeps its own choice.
    return (b, b) if memory is MemoryClass.FIXED else (a, b)


def _averaging(clock: Mono) -> tuple[Mono | None, str | None]:
    """Exponent of max(1 - beta, 1 / steps), 1 / steps = B/D (claim SDE_FILTERED_NOISE). A clock (B/D)^p is the larger
    for p <= 1 (many steps); any other clock is only comparable up to the constants dropped (FILTERED_RMS)."""
    p = clock.get("batch")
    if clock != H * p:
        return None, f"EMA clock {clock} is not a power of B/D, so it is not comparable with 1/steps"
    return (clock if p <= 1 else H), None


def _filter_gain(data: TransformRuleData, clock: Mono) -> tuple[Mono | None, str | None]:
    """Exponent of the executed first moment over the bias-corrected EMA: its filter's partial sum over the run unless
    the transform divides it out. A geometric filter h_j = c r^j with r = beta1 sums to c (1 - r^k) / (1 - r),
    Theta(c / averaging), with c = 1 (heavy ball) or 1 - r (an EMA); any filter's gain is O(1) on a fixed clock."""
    if data.bias_corrected or clock == Mono():
        return Mono(), None
    probes = ((0.9, 0.99), (0.5, 0.99))
    try:
        filters = [(*data.step_scale_filter(betas), betas[0]) for betas in probes]
    except NotImplementedError:
        return None, f"transform {data} declares no executed momentum filter"
    geometric = all(math.isclose(a, c) and math.isclose(r, beta1) for a, c, r, beta1 in filters)
    heavy_ball = geometric and all(math.isclose(c, 1.0) for _, c, _, _ in filters)
    ema = geometric and all(math.isclose(c, 1 - r) for _, c, r, _ in filters)
    if not (heavy_ball or ema):
        return None, f"transform {data}: first-moment filter {filters[0][:3]} is neither an EMA nor heavy ball in beta1"
    averaging, error = _averaging(clock)
    if error:
        return None, error
    return (-averaging if heavy_ball else clock - averaging), None


def _filter_rms(scale: TrainingScale, first_clock: Mono, step_noise: Mono,
                gain: Mono) -> tuple[Mono | None, str | None]:
    """RMS scale of the executed first moment, or why it is unresolved: the larger of the mean and the per-step noise
    ``step_noise`` averaged over the EMA's effective count (`_averaging`), times the filter's gain (`_filter_gain`)."""
    averaging, error = _averaging(first_clock)
    if error:
        return None, error
    first, error = scale._dominant("filtered first moment", SDE_FILTERED_NOISE.exponent(noise=step_noise,
                                                                                       averaging=averaging)[0])
    return (None, error) if error else (first + gain, None)


def _rule_data(transform: Transform | TransformRuleData) -> TransformRuleData:
    if isinstance(transform, TransformRuleData):
        return transform
    return transform_rule_data(transform)


def schedule(transform: Transform | TransformRuleData, scale: TrainingScale = TrainingScale(), *,
             betas: tuple[float, float] | None = None, exposure: Exposure = Exposure(),
             parameter_scale: Mono | None = None) -> ScheduleExponents:
    """Derive one schedule from declared response and memory data.

    A failed offset certificate is reported in ``offset_certificate_status`` but does not discard
    otherwise determined exponents.
    """
    if not isinstance(exposure, Exposure):
        raise ValueError("exposure must be an Exposure")
    data = _rule_data(transform)
    memory = data.memory_class
    default_clocks = MemoryClocks(H if memory is MemoryClass.SLOW else Mono(),
                                  Mono() if memory is MemoryClass.FIXED else H)
    clocks = data.memory_clocks or default_clocks
    custom_clocks = clocks != default_clocks
    declared_response = scale.stationary_mean_response is not None or scale.integrated_covariance is not None
    for moment, declared, default in (("first", clocks.first, default_clocks.first),
                                      ("second", clocks.second, default_clocks.second)):
        if declared.axes - {"batch", "tokens"}:
            raise ValueError(f"memory_clocks: {moment}-moment clock {declared} may scale only with batch and tokens")
        if (declared == Mono()) != (default == Mono()):
            raise ValueError(f"memory_clocks: {moment}-moment clock {declared} contradicts {memory.value} memory "
                             f"(a fixed clock is exactly O(1), a slow or hybrid one scales)")
    if memory is MemoryClass.HYBRID and not data.second_moment_normalised:
        raise ValueError(f"second_moment_normalised: transform {transform} has no running second moment")
    batch = B + exposure.scale
    tokens = D + exposure.scale
    horizon = batch - tokens
    # each clock is read at this parameter's effective batch and duration
    beta1, beta2 = (clock + exposure.scale * (clock.get("batch") + clock.get("tokens"))
                    for clock in (clocks.first, clocks.second))
    steps = SDE_STEPS.exponent(tokens=tokens, batch=batch)[0]
    step_noise = SDE_MOMENT_CANDIDATE.exponent(source=scale.token_noise, axis=batch)[0]
    a, b, dominance, moment_error = scale.moments(
        batch=batch, tokens=tokens, require_first=memory is not MemoryClass.FIXED)
    assumptions = [ISO_HORIZON, dominance,
                   Stated("optimizer memory class", f"The transform declares {memory.value} memory.")]
    if scale.regime_change:
        assumptions.append(FORGETTING_CONDITION)
    eps_response = scale.epsilon_response or EpsilonResponse.CO_SCALED
    if eps_response is EpsilonResponse.UNDETERMINED:
        moment_error = "J/sqrt(Gamma) response ratio is not fixed"
    if custom_clocks and not declared_response and not moment_error:
        moment_error = f"transform {transform}: nonstandard memory clocks require a declared response and covariance"
    biased_drift = None
    explicitly_undetermined = (memory is MemoryClass.FIXED and
                               scale.stationary_response is StationaryResponse.UNDETERMINED)
    if explicitly_undetermined:
        moment_error = f"transform {transform} fixed-beta stationary response is explicitly undetermined"
    if memory is MemoryClass.FIXED and scale.stationary_response is StationaryResponse.SKEWED:
        if scale.skew_batch_regime is None:
            raise ValueError("fixed-beta skewed response requires the stated B versus sqrt(D) regime")
        if scale.skew_batch_regime is SkewBatchRegime.BELOW:
            moment_error = "skewed response below sqrt(duration) has no scalar transfer rule"
            biased_drift = "diverging skew-induced stationary drift"
        elif scale.skew_batch_regime is SkewBatchRegime.CRITICAL:
            biased_drift = "finite skew-induced stationary drift"
    response_source = "transform"
    offset_certificate_status = CertificateStatus.UNCHECKED

    if moment_error:
        unknown = Undetermined(moment_error)
        return ScheduleExponents(steps=steps, lr=unknown, update=unknown,
                                 eps=unknown if data.damping_homogeneity else None, weight_decay=unknown,
                                 weight_decay_decoupled=unknown,
                                 weight_decay_gradient_coupled=(unknown if parameter_scale is not None else None),
                                 one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                                 step_diffusion=unknown, assumes=tuple(assumptions),
                                 response_source=("underived" if explicitly_undetermined
                                                  else "moment dominance"),
                                 corrector_status=scale.corrector_status,
                                 offset_certificate_status=offset_certificate_status, biased_drift=biased_drift, augmented_state=
                                 "integrated Ornstein-Uhlenbeck first moment" if memory is MemoryClass.SLOW else None)

    if b is None or (a is None and memory is not MemoryClass.FIXED):
        raise ValueError(f"transform {transform}: required moment scale was not resolved")
    output = data.output_homogeneity
    damping = data.damping_homogeneity
    degree = data.stationary_response_degree
    if eps_response is EpsilonResponse.FIXED_DOMINANT:
        output = (output[0] + (damping[0] if damping else 0),
                  output[1] + (damping[1] if damping else 0))
        if degree is not None and damping is not None:
            degree += sum(damping)
    filter_a, filter_b = _filter_moment_scales(memory, a, b)
    # the executed first moment carries its filter's gain (heavy ball's partial sum), which lr and decay must absorb
    gain, gain_error = _filter_gain(data, beta1) if output[0] or (damping and damping[0]) else (Mono(), None)
    if gain_error:
        moment_error = moment_error or f"executed first moment: {gain_error}"
        gain = Mono()
    filter_a = filter_a + gain
    u = SDE_TRANSFORM_RESPONSE.exponent(first_contribution=output[0] * filter_a,
                                        second_contribution=output[1] * filter_b)[0]
    eps = None if damping is None else (Mono() if eps_response is EpsilonResponse.FIXED_DOMINANT
                                        else SDE_TRANSFORM_RESPONSE.exponent(
                                            first_contribution=damping[0] * filter_a,
                                            second_contribution=damping[1] * filter_b)[0])

    if memory is MemoryClass.FIXED or declared_response:
        assumptions.append(FIXED_MEMORY_RESPONSE if memory is MemoryClass.FIXED else DECLARED_RESPONSE)
        if declared_response:
            response_source = "stated"
            m, gamma = scale.stationary_mean_response, scale.integrated_covariance
            assumptions.append(Stated(
                "declared fixed-memory response exponents",
                f"The stationary mean response m={m} and integrated covariance Gamma={gamma} are stated inputs.",
            ))
            if m is None or gamma is None:
                moment_error = (moment_error
                                or "fixed-memory stationary response and integrated covariance are underived")
        elif degree is not None or scale.stationary_response is StationaryResponse.CENTRED:
            if degree is None:
                degree = sum(output)
                assumptions.append(Stated(
                    "transform response degree",
                    f"The executed homogeneity {output} gives centred response degree {degree}.",
                ))
            if scale.stationary_response is StationaryResponse.CENTRED:
                response_source = "stated"
                assumptions.append(Stated(
                    "centred stationary response",
                    "The user states that the fixed-memory stationary response is centred.",
                ))
            else:
                response_source = "transform_declared"
            m = SDE_FIXED_MEAN_RESPONSE.exponent(
                mean_gradient=scale.mean_gradient, response_adjustment=(degree - 1) * b)[0]
            gamma = SDE_FIXED_INTEGRATED_COVARIANCE.exponent(degree_root=degree * b)[0]
            assumptions.append(CENTRED_RESPONSE_LAW)
            offset_assumption, offset_certificate_status = _fixed_offset_assumption(data, scale, betas, exposure)
            assumptions.extend((CENTRED_RESPONSE_SUSCEPTIBILITY, offset_assumption))
        else:
            m = gamma = None
            response_source = "underived"
            moment_error = moment_error or (f"transform {transform} fixed-beta stationary response and integrated "
                                            "covariance are underived")
        matching = None if moment_error else SDE_FIXED_MATCHING.exponent(
            mean_response=m, integrated_covariance=gamma)[0]
        if not moment_error and matching != horizon:
            moment_error = NO_JOINT_DRIFT_DIFFUSION_SCALING
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=m)[0] if not moment_error else Mono()
        decay = m if not moment_error else Mono()
        response = gamma / 2 if not moment_error else Mono()
    else:
        assumptions.append(SLOW_MEMORY_RESPONSE if memory is MemoryClass.SLOW else HYBRID_LIMIT)
        lr = SDE_HORIZON_RESPONSE.exponent(horizon=horizon, response=u)[0]
        decay = u
        response = (output[1] * b + step_noise if output[0] == 1 else
                    Undetermined(f"step diffusion: transform {transform} is not linear in its filtered first moment"))
    if moment_error:
        unknown = Undetermined(moment_error)
        lr = decay = unknown
        eps = unknown if damping is not None else None
        decoupled = unknown
        coupled_l2 = unknown if parameter_scale is not None else None
    else:
        decoupled = horizon
        coupled_l2 = None
        if parameter_scale is not None:
            if memory is MemoryClass.FIXED or declared_response:
                coupled_l2 = Undetermined("gradient-coupled L2: the force balance is stated for slow and hybrid "
                                          "memory, not for a fixed or declared response")
            else:
                assumptions.append(COUPLED_L2_BALANCE)
                coupled_l2 = a - parameter_scale
    if isinstance(lr, Undetermined):
        update = step_diffusion = lr
    else:
        first, error = _filter_rms(scale, beta1, step_noise, gain) if output[0] else (Mono(), None)
        if error:
            update = Undetermined(f"step RMS: {error}")
        else:
            if output[0]:
                assumptions.append(FILTERED_RMS)
            update = SDE_STEP_RMS.exponent(lr=lr, first_contribution=output[0] * first,
                                           second_contribution=output[1] * b)[0]
        # the noise passes through the same filter gain lr absorbs; an integrated covariance already sums it
        lifetime = Mono() if memory is MemoryClass.FIXED or declared_response else gain
        if isinstance(response, Undetermined):
            step_diffusion = response
        else:
            assumptions.append(STEP_DIFFUSION_RESPONSE)
            step_diffusion = SDE_STEP_DIFFUSION.exponent(lr=lr, response=response, gain=lifetime)[0]
    return ScheduleExponents(steps=steps, lr=lr, update=update, eps=eps, weight_decay=decay,
                             weight_decay_decoupled=decoupled, weight_decay_gradient_coupled=coupled_l2,
                             one_minus_beta1=beta1, one_minus_beta2=beta2, exposure=exposure,
                             step_diffusion=step_diffusion,
                             assumes=tuple(assumptions), response_source=response_source,
                             corrector_status=scale.corrector_status,
                             offset_certificate_status=offset_certificate_status, biased_drift=biased_drift,
                             augmented_state="integrated Ornstein-Uhlenbeck first moment"
                             if memory is MemoryClass.SLOW else None)


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float, *,
            coefficients=("lr", "eps", "weight_decay", "one_minus_beta1", "one_minus_beta2")):
    unresolved = {name: str(getattr(exps, name)) for name in coefficients
                  if isinstance(getattr(exps, name), Undetermined)}
    if unresolved:
        raise ValueError(f"no anytime factors for an undetermined schedule: {unresolved}")
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start
    return {name: 1.0 if getattr(exps, name) is None else
            float(ratio ** (ANYTIME_RULE.coef(0, "tokens") * getattr(exps, name).get("tokens")))
            for name in coefficients}
