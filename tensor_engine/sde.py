"""Batch and duration exponents from a transform's response and memory assumptions (multiplying width / depth rules)."""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

from .assumptions import Choice, Stated
from .calculus import MemoryClass, POST_FILTER_NORMALISATION_MEMORY
from .claims import (ANYTIME_RULE, SDE_EMA_COMPLEMENT, SDE_EPS, SDE_GRADIENT_NOISE, SDE_INJECTED_VARIANCE,
                     SDE_LEARNING_RATE, SDE_NORMALISER, SDE_STEPS, SDE_WEIGHT_DECAY, SDE_WEIGHT_DECAY_DECOUPLED)
from .exponents import Mono

B = Mono.of(batch=1)
D = Mono.of(tokens=1)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "The normalised force, joint noise covariance and second-moment forcing converge on the visited states; "
    "relaxation clocks and decay are fixed in normalised time.",
)

FIXED_MEMORY_RESPONSE = Stated(
    "fixed-memory stationary response",
    "At each scale the transform has a stationary averaged response and integrated covariance under its fixed "
    "memory recurrence.",
)

SLOW_MEMORY_RESPONSE = Stated(
    "slow-memory OU limit",
    "The filter relaxation clock scales with the training horizon and its state converges jointly with the parameters.",
)

CENTRED_RESPONSE_SUSCEPTIBILITY = Stated(
    "centred response with nonzero susceptibility",
    "The running-second-moment transform's stationary averaged response is centred at zero force and has finite, "
    "nonzero linear susceptibility there.",
)

HYBRID_LIMIT = Stated(
    "weak-force hybrid limit",
    "The force is weak relative to minibatch noise, beta1 stays fixed, and the beta2 relaxation clock has a "
    "well-defined limit when scaled with B/D.",
)


class Dominance(Choice):
    NOISE = "noise"
    SIGNAL = "signal"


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
    """Assumed moment scaling and dominance over the requested batch/duration range."""
    mean_gradient: Mono = Mono()
    token_noise: Mono = Mono()
    first_moment: Dominance = Dominance.NOISE
    second_moment: Dominance = Dominance.NOISE
    axis_ranges: tuple[tuple[str, float, float], ...] = ()
    regime_change: bool = False
    stationary_response: StationaryResponse | None = None
    stationary_mean_response: Mono | None = None
    integrated_covariance: Mono | None = None
    fixed_dominant_mean_response: Mono | None = None
    fixed_dominant_integrated_covariance: Mono | None = None
    skew_batch_regime: SkewBatchRegime | None = None
    epsilon_response: EpsilonResponse | None = None
    corrector_status: CorrectorStatus = CorrectorStatus.NOT_CERTIFIED

    def __post_init__(self):
        try:
            object.__setattr__(self, "first_moment", Dominance(self.first_moment))
            object.__setattr__(self, "second_moment", Dominance(self.second_moment))
        except ValueError:
            raise ValueError("unknown moment dominance") from None
        for field_name, choice in (("stationary_response", StationaryResponse),
                                   ("epsilon_response", EpsilonResponse),
                                   ("corrector_status", CorrectorStatus)):
            if getattr(self, field_name) is None:
                continue
            try:
                object.__setattr__(self, field_name, choice(getattr(self, field_name)))
            except ValueError:
                raise ValueError(f"unknown {field_name.replace('_', ' ')}") from None
        if self.skew_batch_regime is not None:
            try:
                object.__setattr__(self, "skew_batch_regime", SkewBatchRegime(self.skew_batch_regime))
            except ValueError:
                raise ValueError("unknown skew batch regime") from None
        seen = set()
        for axis, low, high in self.axis_ranges:
            if axis in seen or low <= 0 or high < low:
                raise ValueError(f"invalid axis range {axis}={low}..{high}")
            seen.add(axis)

    def moments(self) -> tuple[Mono, Mono, Stated]:
        noise_a = self.token_noise - D * Fraction(1, 2)
        noise_b = self.token_noise - B * Fraction(1, 2)
        a = self.mean_gradient if self.first_moment == Dominance.SIGNAL else noise_a
        b = self.mean_gradient if self.second_moment == Dominance.SIGNAL else noise_b
        ranges_dict = {name: (low, high) for name, low, high in self.axis_ranges}
        for label, noise, selected in (("first moment a", noise_a, self.first_moment),
                                       ("root second moment b", noise_b, self.second_moment)):
            ratio = self.mean_gradient - noise
            axes = sorted(ranges_dict)
            values = [ratio.value({**{axis: 1.0 for axis, _ in ratio.powers}, **dict(zip(axes, point))})
                      for point in itertools.product(
                *(ranges_dict[axis] for axis in axes))] if axes else [1.0]
            if min(values) < 1 < max(values):
                raise ValueError(f"{label}: A and noise cross inside the requested axis range")
            if selected == Dominance.SIGNAL and min(values) < 1:
                raise ValueError(f"{label}: stated signal dominance is invalid over the requested axis range")
            if selected == Dominance.NOISE and max(values) > 1:
                raise ValueError(f"{label}: stated noise dominance is invalid over the requested axis range")
        ranges = ", ".join(f"{n} in [{lo:g},{hi:g}]" for n, lo, hi in self.axis_ranges) or "the requested axes"
        statement = Stated(
            "two-moment dominance",
            f"A scales as {self.mean_gradient}, sigma as {self.token_noise}; "
            f"{self.first_moment} dominates a=max(A,sigma/sqrt(D)) and "
            f"{self.second_moment} dominates b=max(A,sigma/sqrt(B)) throughout {ranges}.",
        )
        return a, b, statement


FORGETTING_CONDITION = Stated(
    "first-moment forgetting condition",
    "Across a regime change, the post-transition relaxation count must satisfy "
    "kappa1 * Delta_s >= 1/2 log D + log(|m0|/sigma).",
)


@dataclass(frozen=True)
class Undetermined:
    reason: str

    def __str__(self) -> str:
        return f"undetermined ({self.reason})"


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono | Undetermined
    eps: Mono | Undetermined | None
    weight_decay: Mono | Undetermined               # PyTorch-coupled
    weight_decay_decoupled: Mono | Undetermined
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    assumes: tuple[Stated, ...] = field(repr=False)
    corrector_status: CorrectorStatus = field(default=CorrectorStatus.NOT_CERTIFIED, repr=False)
    biased_drift: str | None = field(default=None, repr=False)
    augmented_state: str | None = field(default=None, repr=False)


def _matching_rule(mean_response: Mono | None, covariance: Mono | None, horizon: Mono,
                   regime: str) -> tuple[Mono, Mono, str | None]:
    if mean_response is None or covariance is None:
        return Mono(), Mono(), f"{regime} response and integrated covariance scalings are unstated"
    if 2 * mean_response - covariance != horizon:
        return Mono(), Mono(), (
            f"{regime} response scalings violate "
            "2 * mean_response - integrated_covariance = batch/tokens"
        )
    lr = horizon - mean_response
    return lr, horizon - lr, None


def schedule(normalises_gradient: bool | None = None, scale: TrainingScale = TrainingScale(), *,
             update_power=None, damping_homogeneity=(0, 1), normalises_after_filter: bool = False,
             second_moment_normalised: bool | None = None, memory_class: MemoryClass | str | None = None,
             output_homogeneity: tuple[int, int] | None = None) -> ScheduleExponents:
    """Return batch/duration exponents for the stated transform response and memory regime."""
    e = update_power if update_power is not None else (0 if normalises_gradient else 1)
    memory = MemoryClass(memory_class or
                         (MemoryClass.FIXED if normalises_after_filter else MemoryClass.SLOW))
    if (memory == MemoryClass.HYBRID and
            (scale.first_moment != Dominance.NOISE or scale.second_moment != Dominance.NOISE)):
        regime = f"{scale.first_moment.value}/{scale.second_moment.value}"
        raise ValueError(
            f"hybrid memory class supports only the weak-force noise/noise regime, got {regime} regime")
    biased_drift = None
    undetermined_reason = ("J/sqrt(Gamma) response ratio is not fixed" if
                           scale.epsilon_response is EpsilonResponse.UNDETERMINED else None)
    if memory is MemoryClass.FIXED:
        if scale.stationary_response is None or scale.stationary_response is StationaryResponse.UNDETERMINED:
            undetermined_reason = "fixed-beta stationary response centring is undetermined"
        if scale.stationary_response is StationaryResponse.SKEWED:
            if scale.skew_batch_regime is None:
                raise ValueError("fixed-beta skewed response requires the stated B versus sqrt(D) regime")
            if scale.skew_batch_regime is SkewBatchRegime.BELOW:
                undetermined_reason = "skewed response below sqrt(duration) has no scalar transfer rule"
                biased_drift = "diverging skew-induced stationary drift"
            if scale.skew_batch_regime is SkewBatchRegime.CRITICAL:
                biased_drift = "finite skew-induced stationary drift"
    regime = "unstated" if scale.stationary_response is None else scale.stationary_response.value
    if scale.skew_batch_regime is not None:
        regime += f", B is {scale.skew_batch_regime.value}"
    stationary_assumption = Stated(
        "stationary response regime",
        f"The fixed-memory stationary response is stated {regime}.",
    )
    # every step below is a claim (tensor_engine/claims/schedules.py), proved in formal/
    steps = SDE_STEPS.exponent(tokens=D, batch=B)[0]
    sigma = SDE_GRADIENT_NOISE.exponent(batch=B)[0]
    two_moment = normalises_gradient if second_moment_normalised is None else second_moment_normalised
    if normalises_after_filter:
        h = B - D
        if memory is MemoryClass.FIXED:
            if scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT:
                mean_response = scale.fixed_dominant_mean_response
                covariance = scale.fixed_dominant_integrated_covariance
                matching_regime = "fixed-dominant"
            else:
                mean_response = scale.stationary_mean_response
                covariance = scale.integrated_covariance
                matching_regime = "fixed-filter"
            lr, decay, matching_error = _matching_rule(mean_response, covariance, h, matching_regime)
            undetermined_reason = matching_error or undetermined_reason
        else:
            fixed_dominant = scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT
            mean_response = scale.fixed_dominant_mean_response if fixed_dominant else Mono()
            covariance = scale.fixed_dominant_integrated_covariance if fixed_dominant else -h
            matching_regime = "fixed-dominant" if fixed_dominant else "co-scaled"
            lr, decay, matching_error = _matching_rule(mean_response, covariance, h, matching_regime)
            undetermined_reason = matching_error or undetermined_reason
        if scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT:
            eps = Mono()
        else:
            eps = None if damping_homogeneity is None else scale.token_noise - B * Fraction(1, 2)
        if undetermined_reason:
            undetermined = Undetermined(undetermined_reason)
            lr = eps = decay = undetermined
            decoupled = undetermined
        else:
            decoupled = h
        response = FIXED_MEMORY_RESPONSE if memory is MemoryClass.FIXED else SLOW_MEMORY_RESPONSE
        assumptions = (ISO_HORIZON, response) + ((stationary_assumption,) if
                                                  memory is MemoryClass.FIXED else ()) + (
                       POST_FILTER_NORMALISATION_MEMORY,
                       Stated("optimizer memory class", f"This parameter group declares {memory.value} optimizer memory."))
        return ScheduleExponents(
            steps=steps, lr=lr, eps=eps, weight_decay=decay,
            weight_decay_decoupled=decoupled, one_minus_beta1=Mono() if memory is MemoryClass.FIXED else h,
            one_minus_beta2=Mono() if memory is MemoryClass.FIXED else h, assumes=assumptions,
            corrector_status=scale.corrector_status,
            biased_drift=biased_drift,
            augmented_state="integrated Ornstein-Uhlenbeck filter state" if memory is MemoryClass.SLOW else None)
    if two_moment or memory == MemoryClass.HYBRID:
        a, b, dominance = scale.moments()
        h = B - D
        u = a * output_homogeneity[0] + b * output_homogeneity[1] if output_homogeneity else a - b
        assumptions = (ISO_HORIZON, dominance, Stated(
            "optimizer memory class", f"This parameter group declares {memory.value} optimizer memory."))
        if memory == MemoryClass.FIXED:
            assumptions += (FIXED_MEMORY_RESPONSE, stationary_assumption)
            if scale.stationary_response is StationaryResponse.CENTRED:
                assumptions += (CENTRED_RESPONSE_SUSCEPTIBILITY,)
        elif memory == MemoryClass.HYBRID:
            assumptions += (HYBRID_LIMIT,)
        if normalises_after_filter:
            assumptions += (POST_FILTER_NORMALISATION_MEMORY,)
        if scale.regime_change:
            assumptions += (FORGETTING_CONDITION,)
        mean_response = u
        covariance = 2 * mean_response - h
        matching_regime = "co-scaled"
        if scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT:
            mean_response = scale.fixed_dominant_mean_response
            covariance = scale.fixed_dominant_integrated_covariance
            matching_regime = "fixed-dominant"
        lr, decay, matching_error = _matching_rule(mean_response, covariance, h, matching_regime)
        undetermined_reason = matching_error or undetermined_reason
        eps = None if damping_homogeneity is None else (
            a * damping_homogeneity[0] + b * damping_homogeneity[1])
        if scale.epsilon_response is EpsilonResponse.FIXED_DOMINANT:
            eps = Mono()
        if undetermined_reason:
            undetermined = Undetermined(undetermined_reason)
            lr = eps = decay = undetermined
            decoupled = undetermined
        else:
            decoupled = h
        return ScheduleExponents(steps=steps, lr=lr,
                                 eps=eps, weight_decay=decay, weight_decay_decoupled=decoupled,
                                 one_minus_beta1=Mono() if memory != MemoryClass.SLOW else h,
                                 one_minus_beta2=Mono() if memory == MemoryClass.FIXED else h,
                                 assumes=assumptions, corrector_status=scale.corrector_status,
                                 biased_drift=biased_drift,
                                 augmented_state="integrated Ornstein-Uhlenbeck first moment" if
                                 memory is MemoryClass.SLOW else None)
    noise = sigma
    s = SDE_NORMALISER.exponent(gradient=noise, update_gain=noise * e)[0]   # update ~ g / s = g^e

    # K * tau = const with tau = (eta sigma / s)^2
    lr = SDE_LEARNING_RATE.exponent(steps=steps, sigma=sigma, normaliser=s)[0]
    tau = SDE_INJECTED_VARIANCE.exponent(lr=lr, sigma=sigma, normaliser=s)[0]
    fixed = memory == MemoryClass.FIXED
    assumptions = (ISO_HORIZON,)
    if fixed:
        assumptions += (FIXED_MEMORY_RESPONSE,)
        if normalises_after_filter:
            assumptions += (POST_FILTER_NORMALISATION_MEMORY,)
    assumptions += (Stated("optimizer memory class",
                           f"This parameter group declares {memory.value} optimizer memory."),)
    return ScheduleExponents(
        steps=steps,
        lr=lr,
        eps=None if damping_homogeneity is None or (update_power is None and not normalises_gradient)
        else SDE_EPS.exponent(damped=noise * sum(damping_homogeneity))[0],
        weight_decay=SDE_WEIGHT_DECAY.exponent(tau=tau, lr=lr)[0],   # lr * wd per unit SDE time fixed
        weight_decay_decoupled=SDE_WEIGHT_DECAY_DECOUPLED.exponent(tau=tau)[0],
        one_minus_beta1=Mono() if fixed else SDE_EMA_COMPLEMENT.exponent(tau=tau)[0],
        one_minus_beta2=Mono() if fixed else SDE_EMA_COMPLEMENT.exponent(tau=tau)[0],
        assumes=assumptions,
        corrector_status=scale.corrector_status,
    )


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float, *,
            coefficients: tuple[str, ...] = ("lr", "eps", "weight_decay", "one_minus_beta1",
                                             "one_minus_beta2")) -> dict[str, float]:
    """Render the adiabatic planned-duration factors at the current token count (clamped at ``tokens_at_start``)."""
    unresolved = {name: str(getattr(exps, name)) for name in coefficients
                  if isinstance(getattr(exps, name), Undetermined)}
    if unresolved:
        raise ValueError(f"no anytime factors for an undetermined schedule: {unresolved}")
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start

    def factor(m: Mono | Undetermined | None) -> float:
        if isinstance(m, Undetermined):
            raise ValueError(f"cannot render {m}")
        return 1.0 if m is None else float(ratio ** (ANYTIME_RULE.coef(0, "tokens") * m.get("tokens")))

    return {name: factor(getattr(exps, name)) for name in coefficients}
