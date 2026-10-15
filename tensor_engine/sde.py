"""Batch and duration exponents derived from training scales and transform data."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

from .assumptions import Choice, Stated
from .calculus import MemoryClass, Transform
from .claims import ANYTIME_RULE, SDE_STEPS
from .exponents import Mono

B = Mono.of(batch=1)
D = Mono.of(tokens=1)
H = B - D

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states; "
    "relaxation clocks and decay are fixed in normalised time.",
)
FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the transform has a stationary averaged response and integrated covariance under its fixed memory recurrence.",
)
SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter relaxation clock scales with the training horizon and its state converges jointly with the parameters.",
)
CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The declared transform response has finite, nonzero linear susceptibility and the stated covariance bound.",
)
HYBRID_LIMIT = Stated(
    "hybrid two-moment limit",
    "The first-moment filter has fixed memory, the running second moment has a B/D clock, and their joint limit exists.",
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


@dataclass(frozen=True)
class TrainingScale:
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

    def _dominant(self, label: str, noise: Mono) -> tuple[Mono | None, str | None]:
        if self.mean_gradient == noise:
            return noise, None
        ratio = self.mean_gradient - noise
        ranges = dict((axis, (low, high)) for axis, low, high in self.axis_ranges)
        missing = sorted(axis for axis, power in ratio.powers if power and axis not in ranges)
        if missing:
            return None, f"{label}: A and noise have different exponents but no range is stated for {', '.join(missing)}"
        axes = sorted(ranges)
        values = [ratio.value(dict(zip(axes, point))) for point in itertools.product(*(ranges[a] for a in axes))]
        if min(values) < 1 < max(values):
            return None, f"{label}: A and noise cross inside the stated axis ranges"
        return (self.mean_gradient if min(values) >= 1 else noise), None

    def moments(self) -> tuple[Mono | None, Mono | None, Stated, str | None]:
        a, error_a = self._dominant("first moment a", self.token_noise - D * Fraction(1, 2))
        b, error_b = self._dominant("root second moment b", self.token_noise - B * Fraction(1, 2))
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "no axis range"
        assumption = Stated("two-moment dominance", f"Unit-relative constants are compared at corners of {ranges}; "
                            f"A scales as {self.mean_gradient} and sigma as {self.token_noise}.")
        return a, b, assumption, error_a or error_b


@dataclass(frozen=True)
class Undetermined:
    reason: str

    def __str__(self):
        return f"undetermined ({self.reason})"


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono | Undetermined
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined
    weight_decay_decoupled: Mono | Undetermined
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    assumes: tuple[Stated, ...] = field(repr=False)
    response_source: str = "transform"
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)


def momentum_filter_tau(transform: Transform, betas=(0.9, 0.99)) -> float:
    """S3/S2^(3/2) for the exact geometric filter returned by a transform."""
    a, c, r = transform.momentum_filter(betas)
    if abs(r) >= 1:
        raise ValueError(f"transform {transform}: momentum filter is not summable")
    s2 = a * a + c * c * r * r / (1 - r * r)
    s3 = abs(a) ** 3 + abs(c) ** 3 * abs(r) ** 3 / (1 - abs(r) ** 3)
    return s3 / s2 ** 1.5


def _fixed_offset_assumption(transform: Transform, scale: TrainingScale) -> Stated:
    base = "The stationary update offset b_B is O(sqrt(h)); the centred limit requires o(sqrt(h))."
    if transform.entrywise:
        tau = momentum_filter_tau(transform)
        certificate = f" Scalar certificate: 2 rho3 tau_w sqrt(D)/B <= eps_bias, with tau_w={tau:.12g}."
    else:
        certificate = " Control of joint third cumulants is required; no scalar certificate applies."
    return Stated("fixed-memory offset condition", base + certificate)


def schedule(transform: Transform, scale: TrainingScale = TrainingScale()) -> ScheduleExponents:
    """Derive one schedule from a transform's declared response and memory data."""
    memory = MemoryClass(transform.memory_class)
    if memory is MemoryClass.HYBRID and not transform.second_moment_normalised:
        raise ValueError(f"second_moment_normalised: transform {transform} has no running second moment")
    steps = SDE_STEPS.exponent(tokens=D, batch=B)[0]
    a, b, dominance, moment_error = scale.moments()
    assumptions = [ISO_HORIZON, dominance,
                   Stated("optimizer memory class", f"The transform declares {memory.value} memory.")]
    if scale.regime_change:
        assumptions.append(FORGETTING_CONDITION)
    eps_response = scale.epsilon_response or EpsilonResponse.CO_SCALED
    if eps_response is EpsilonResponse.UNDETERMINED:
        moment_error = "J/sqrt(Gamma) response ratio is not fixed"
    biased_drift = None
    if memory is MemoryClass.FIXED and scale.stationary_response is StationaryResponse.SKEWED:
        if scale.skew_batch_regime is None:
            raise ValueError("fixed-beta skewed response requires the stated B versus sqrt(D) regime")
        if scale.skew_batch_regime is SkewBatchRegime.BELOW:
            moment_error = "skewed response below sqrt(duration) has no scalar transfer rule"
            biased_drift = "diverging skew-induced stationary drift"
        elif scale.skew_batch_regime is SkewBatchRegime.CRITICAL:
            biased_drift = "finite skew-induced stationary drift"
    response_source = "transform"

    if moment_error:
        unknown = Undetermined(moment_error)
        beta1 = H if memory is MemoryClass.SLOW else Mono()
        beta2 = Mono() if memory is MemoryClass.FIXED else H
        return ScheduleExponents(steps, unknown, unknown if transform.damping_homogeneity else None,
                                 unknown, unknown, beta1, beta2, tuple(assumptions), "underived",
                                 scale.corrector_status, biased_drift=biased_drift, augmented_state=
                                 "integrated Ornstein-Uhlenbeck first moment" if memory is MemoryClass.SLOW else None)

    assert a is not None and b is not None
    output = transform.output_homogeneity
    damping = transform.damping_homogeneity
    degree = getattr(transform, "stationary_response_degree", None)
    if eps_response is EpsilonResponse.FIXED_DOMINANT:
        output = (output[0] + (damping[0] if damping else 0),
                  output[1] + (damping[1] if damping else 0))
        if degree is not None and damping is not None:
            degree += sum(damping)
    u = output[0] * a + output[1] * b
    eps = None if damping is None else (Mono() if eps_response is EpsilonResponse.FIXED_DOMINANT
                                        else damping[0] * a + damping[1] * b)

    if memory is MemoryClass.FIXED:
        assumptions.extend((FIXED_MEMORY_RESPONSE, _fixed_offset_assumption(transform, scale)))
        if scale.stationary_mean_response is not None or scale.integrated_covariance is not None:
            response_source = "stated"
            m, gamma = scale.stationary_mean_response, scale.integrated_covariance
            if m is None or gamma is None:
                moment_error = "fixed-memory stationary response and integrated covariance are underived"
        elif degree is not None or scale.stationary_response is StationaryResponse.CENTRED:
            if degree is None:
                degree = output[0] + output[1]
            m = a + (degree - 1) * b
            gamma = 2 * degree * b
            if scale.stationary_response is StationaryResponse.CENTRED:
                assumptions.append(CENTRED_RESPONSE_SUSCEPTIBILITY)
        else:
            m = gamma = None
            response_source = "underived"
            moment_error = f"transform {transform} fixed-beta stationary response and integrated covariance are underived"
        if not moment_error and 2 * m - gamma != H:
            moment_error = "fixed-memory response scalings violate 2 * mean_response - integrated_covariance = batch/tokens"
        lr = H - m if not moment_error else Mono()
        decay = m if not moment_error else Mono()
        beta1 = beta2 = Mono()
    else:
        assumptions.append(SLOW_MEMORY_RESPONSE if memory is MemoryClass.SLOW else HYBRID_LIMIT)
        lr, decay = H - u, u
        beta1 = H if memory is MemoryClass.SLOW else Mono()
        beta2 = H
    if moment_error:
        unknown = Undetermined(moment_error)
        lr = decay = unknown
        eps = unknown if damping is not None else None
        decoupled = unknown
    else:
        decoupled = H
    return ScheduleExponents(steps, lr, eps, decay, decoupled, beta1, beta2, tuple(assumptions),
                             response_source, scale.corrector_status, biased_drift,
                             "integrated Ornstein-Uhlenbeck first moment" if memory is MemoryClass.SLOW else None)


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
