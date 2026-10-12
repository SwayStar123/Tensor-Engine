"""Batch-size and training-duration exponent rules.

Running-second-moment transforms use the exact two-moment clock change with
``a=max(A, sigma/sqrt(D))`` and ``b=max(A, sigma/sqrt(B))``.  Other transforms retain the
SDE injected-noise rule.  Results multiply the width/depth rules.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from fractions import Fraction

from .assumptions import Choice, Stated
from .calculus import MemoryClass, POST_FILTER_NORMALISATION_FIXED_BETA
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
    """The stated dominant term of a moment scale."""
    NOISE = "noise"
    SIGNAL = "signal"


@dataclass(frozen=True)
class TrainingScale:
    """Batch/duration assumptions for a parameter group's two moment scales.

    ``mean_gradient`` and ``token_noise`` are the B,D exponents of A and sigma.  The
    two dominance statements select terms of ``a=max(A,sigma/sqrt(D))`` and
    ``b=max(A,sigma/sqrt(B))``.  ``axis_ranges`` gives requested scale-factor
    intervals; a selected term must dominate throughout that box.
    """
    mean_gradient: Mono = Mono()
    token_noise: Mono = Mono()
    first_moment: Dominance = Dominance.NOISE
    second_moment: Dominance = Dominance.NOISE
    axis_ranges: tuple[tuple[str, float, float], ...] = ()
    regime_change: bool = False

    def __post_init__(self):
        try:
            object.__setattr__(self, "first_moment", Dominance(self.first_moment))
            object.__setattr__(self, "second_moment", Dominance(self.second_moment))
        except ValueError:
            raise ValueError("unknown moment dominance") from None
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
class ScheduleExponents:
    steps: Mono
    lr: Mono
    eps: Mono | None
    weight_decay: Mono               # PyTorch-coupled: step includes -lr * weight_decay * theta
    weight_decay_decoupled: Mono     # original AdamW / "AdamLH": step includes -weight_decay * theta
    one_minus_beta1: Mono
    one_minus_beta2: Mono
    assumes: tuple[Stated, ...] = field(repr=False)


def schedule(normalises_gradient: bool | None = None, scale: TrainingScale = TrainingScale(), *,
             update_power=None, eps_power=1, normalises_after_filter: bool = False,
             second_moment_normalised: bool | None = None, memory_class: MemoryClass | str | None = None,
             output_homogeneity: tuple[int, int] | None = None) -> ScheduleExponents:
    """``update_power`` e: the update's size goes as (gradient size)^e (SGD 1, Adam / Muon / Shampoo 0,
    Shampoo^2 -1; from the optimizer calculus, `Optimizer.noise_powers`); ``normalises_gradient`` is the
    shorthand e = 0 (True) or 1 (False). ``eps_power`` p: the damping is added to a quantity ~ g^p
    (Adam's sqrt(v), Muon's ||G||: 1; Adafactor's v, Shampoo's eigenvalues: 2; None: no damping).
    ``normalises_after_filter`` holds beta fixed because its joint small-step scaling has no diffusion limit."""
    e = update_power if update_power is not None else (0 if normalises_gradient else 1)
    memory = MemoryClass(memory_class or
                         (MemoryClass.FIXED if normalises_after_filter else MemoryClass.SLOW))
    if (memory == MemoryClass.HYBRID and
            (scale.first_moment != Dominance.NOISE or scale.second_moment != Dominance.NOISE)):
        regime = f"{scale.first_moment.value}/{scale.second_moment.value}"
        raise ValueError(
            f"hybrid memory class supports only the weak-force noise/noise regime, got {regime} regime")
    # every step below is a claim (tensor_engine/claims/schedules.py), proved in formal/
    steps = SDE_STEPS.exponent(tokens=D, batch=B)[0]
    sigma = SDE_GRADIENT_NOISE.exponent(batch=B)[0]
    two_moment = normalises_gradient if second_moment_normalised is None else second_moment_normalised
    if two_moment or memory == MemoryClass.HYBRID:
        a, b, dominance = scale.moments()
        h = B - D
        u = a * output_homogeneity[0] + b * output_homogeneity[1] if output_homogeneity else a - b
        assumptions = (ISO_HORIZON, dominance, Stated(
            "optimizer memory class", f"This parameter group declares {memory.value} optimizer memory."))
        if memory == MemoryClass.FIXED:
            assumptions += (FIXED_MEMORY_RESPONSE, CENTRED_RESPONSE_SUSCEPTIBILITY)
        elif memory == MemoryClass.HYBRID:
            assumptions += (HYBRID_LIMIT,)
        if normalises_after_filter:
            assumptions += (POST_FILTER_NORMALISATION_FIXED_BETA,)
        if scale.regime_change:
            assumptions += (FORGETTING_CONDITION,)
        return ScheduleExponents(steps=steps, lr=h - u,
                                 eps=None if eps_power is None else b * eps_power,
                                 weight_decay=u, weight_decay_decoupled=h,
                                 one_minus_beta1=Mono() if memory != MemoryClass.SLOW else h,
                                 one_minus_beta2=Mono() if memory == MemoryClass.FIXED else h,
                                 assumes=assumptions)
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
            assumptions += (POST_FILTER_NORMALISATION_FIXED_BETA,)
    assumptions += (Stated("optimizer memory class",
                           f"This parameter group declares {memory.value} optimizer memory."),)
    return ScheduleExponents(
        steps=steps,
        lr=lr,
        eps=None if eps_power is None or (update_power is None and not normalises_gradient)
        else SDE_EPS.exponent(damped=noise * eps_power)[0],   # eps tracks the damped quantity ~ g^p
        weight_decay=SDE_WEIGHT_DECAY.exponent(tau=tau, lr=lr)[0],   # lr * wd per unit SDE time fixed
        weight_decay_decoupled=SDE_WEIGHT_DECAY_DECOUPLED.exponent(tau=tau)[0],
        one_minus_beta1=Mono() if fixed else SDE_EMA_COMPLEMENT.exponent(tau=tau)[0],
        one_minus_beta2=Mono() if fixed else SDE_EMA_COMPLEMENT.exponent(tau=tau)[0],
        assumes=assumptions,
    )


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float) -> dict[str, float]:
    """Render planned-duration exponents at the current token count, relative to
    ``tokens_at_start``; ratios before the start are clamped to one. This is the adiabatic anytime
    approximation described in ``docs/research/adam_clock_rule.md``.

    Returns the multipliers of lr, eps, weight_decay and both beta complements relative to their values at
    ``tokens_at_start``.
    """
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start

    def factor(m: Mono | None) -> float:
        return 1.0 if m is None else float(ratio ** (ANYTIME_RULE.coef(0, "tokens") * m.get("tokens")))

    return {"lr": factor(exps.lr), "eps": factor(exps.eps), "weight_decay": factor(exps.weight_decay),
            "one_minus_beta1": factor(exps.one_minus_beta1),
            "one_minus_beta2": factor(exps.one_minus_beta2)}
