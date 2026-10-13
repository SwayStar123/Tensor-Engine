"""Batch-size and training-duration rules from an SDE-matching principle.

Model of one step: stochastic gradient g_hat = g + sigma * xi with sigma ~ B^-1/2 (B = tokens
per batch), update -eta * g_hat / s, where the optimizer's normaliser s is
  * 1 for gradient-proportional optimizers (SGD);
  * ~ sigma for normalising optimizers (Adam, sign, Muon) while gradient noise dominates;
  * ~ |g| for normalising optimizers once the signal dominates (B >> gradient noise scale).
Each step injects noise variance tau = (eta * sigma / s)^2, which defines SDE time.
Steps K = D / B for a budget of D training tokens.

Principle ("iso-horizon"): keep the total injected noise K * tau fixed, and keep every other
timescale fixed in SDE time:
  * weight decay (PyTorch-coupled, step -eta*lambda*theta): decay per unit SDE time fixed;
  * momentum / second-moment EMAs: horizon 1/(1-beta) steps spans a fixed SDE time;
  * Adam epsilon: fixed ratio to sqrt(v), which tracks the per-step gradient noise.
If a transform normalises after its momentum filter, scaling 1-beta destroys the small-step limit:
the normalised directions' correlation sum grows as 1/(1-beta). Such transforms hold beta fixed;
``normalises_after_filter`` is supplied by their calculus descriptor.
At fixed D, Malladi et al.'s SDE invariance covers the learning rate, epsilon, betas and
steps. The weight-decay clause is the engine's extension (decay per unit SDE time), matching
Complete(d)P's rule. For growing D at fixed B the drift (signal) horizon grows while the noise
horizon stays fixed (Complete(d)P's iso-horizon rule).

In the signal-dominated regime the noise constraint no longer binds and the learning rate
is set by curvature, not by B: it is bounded by the stability limit 2/lambda_max, with the
optimum potentially below that limit. Larger batches then stop reducing the number of steps
needed. The curvature-controlled rate is outside this model, so the regime is an input: stated
(`TrainingScale("noise" | "signal")`), or derived from a measured gradient noise
scale B_noise (`regime`, `TrainingScale.measured`). The boundary is McCandlish et al.'s quadratic-model result, formalized independently as
claim `gradient_noise_scale`: for SGD on a local quadratic the best
step is eps_max / (1 + B_noise / B), so the noise regime (eps* ~ B, this module's SGD rule at
fixed tokens) is where B_noise / B dominates the denominator, B < B_noise.

Returns exponents over the axes "batch" (B) and "tokens" (D); they multiply the width/depth
rules.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .assumptions import Choice, Stated
from .calculus import POST_FILTER_NORMALISATION_FIXED_BETA
from .claims import (ANYTIME_RULE, GRADIENT_NOISE_SCALE, SDE_EMA_COMPLEMENT, SDE_EPS, SDE_GRADIENT_NOISE, SDE_INJECTED_VARIANCE,
                     SDE_LEARNING_RATE, SDE_NORMALISER, SDE_STEPS, SDE_WEIGHT_DECAY, SDE_WEIGHT_DECAY_DECOUPLED)
from .exponents import Mono

B = Mono.of(batch=1)
D = Mono.of(tokens=1)

ISO_HORIZON = Stated(
    "iso-horizon training dynamics",
    "Changing batch or token budget fixes total injected noise and every relaxation timescale, including weight "
    "decay, in SDE time, except momentum for updates normalised after their momentum filter, whose beta stays fixed. "
    "A sufficient condition for preserving the update process is that the rescaled drift field sqrt(D) * G(theta) "
    "and the effective batch covariance Sigma_B(theta) = B Cov(minibatch gradient | theta) converge locally uniformly "
    "on a common neighbourhood of the visited states (with the regularity an SDE limit needs); a nonzero, "
    "D-independent G makes the drift diverge. A sufficient condition for transfer of an optimal base constant is, "
    "in addition, uniform convergence of the objective over a compact constant domain with a unique, well-separated "
    "limiting minimizer. This treats the update norm and correlations in weight_decay_equilibrium as "
    "stationary after rescaling.",
)


class Regime(Choice):
    """Which part of the batch-size range training is in (a measured input, not derivable here)."""
    NOISE = "noise"     # B << gradient noise scale
    SIGNAL = "signal"   # B >> it


@dataclass(frozen=True)
class TrainingScale:
    regime: Regime = Regime.NOISE   # strings "noise" / "signal" are accepted

    def __post_init__(self):
        try:
            object.__setattr__(self, "regime", Regime(self.regime))
        except ValueError:
            raise ValueError(f"unknown regime {self.regime!r}") from None

    @classmethod
    def measured(cls, batch: float, noise_scale: float) -> "TrainingScale":
        """The training scale of a run at batch ``batch`` whose gradient noise scale was measured as
        ``noise_scale`` (same units, e.g. tokens or sequences): the regime from `regime`. The underlying claim is
        proved for SGD on a local quadratic; a metric-weighted B_noise supplied for Adam is an unproved extension."""
        return cls(regime(batch, noise_scale))


def regime(batch: float, noise_scale: float) -> Regime:
    """The regime from a measured gradient noise scale B_noise = tr(H Sigma) / (G^T H G) at batch B.

    Claim `gradient_noise_scale` is proved for SGD on a local quadratic; using a metric-weighted B_noise for Adam is an
    unproved extension. For SGD the best step is eps_max / (1 + B_noise / B), whose denominator is within a factor 2
    of the max of the claim's two terms: the constant 1 and the term that reads the batch, B_noise / B. Training is in
    the NOISE regime when the batch-reading term dominates (B < B_noise: eps* grows with B) and in the SIGNAL regime
    when the constant does (B >= B_noise: eps* saturates at eps_max). At B = B_noise the terms are equal and the
    constant one is taken. B_noise moves during training (it grows as the loss falls), so the regime is a statement
    about the current point, not the whole run."""
    if math.isnan(batch) or math.isnan(noise_scale) or not (batch > 0 and noise_scale > 0):
        raise ValueError(f"batch and noise scale must be positive, got {batch}, {noise_scale}")
    # the claim's one term that reads the batch, noise_scale^a batch^b, is the noise term; it equals the constant term 1
    # (the boundary) where batch = noise_scale^(-a / b)
    terms = range(len(GRADIENT_NOISE_SCALE.terms))
    batch_terms = [(GRADIENT_NOISE_SCALE.coef(i, "noise_scale"), GRADIENT_NOISE_SCALE.coef(i, "batch"))
                   for i in terms if GRADIENT_NOISE_SCALE.coef(i, "batch") != 0]
    if len(batch_terms) != 1:
        raise ValueError(f"gradient_noise_scale claim must have exactly one batch-reading term, got {len(batch_terms)}")
    noise_power, batch_power = batch_terms[0]
    boundary = noise_scale ** float(-noise_power / batch_power)
    return Regime.SIGNAL if batch >= boundary else Regime.NOISE


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono
    eps: Mono | None
    weight_decay: Mono               # PyTorch-coupled: step includes -lr * weight_decay * theta
    weight_decay_decoupled: Mono     # original AdamW / "AdamLH": step includes -weight_decay * theta
    one_minus_beta: Mono
    assumes: tuple[Stated, ...] = field(repr=False)


def schedule(normalises_gradient: bool | None = None, scale: TrainingScale = TrainingScale(), *,
             update_power=None, eps_power=1, normalises_after_filter: bool = False) -> ScheduleExponents:
    """``update_power`` e: the update's size goes as (gradient size)^e (SGD 1, Adam / Muon / Shampoo 0,
    Shampoo^2 -1; from the optimizer calculus, `Optimizer.noise_powers`); ``normalises_gradient`` is the
    shorthand e = 0 (True) or 1 (False). ``eps_power`` p: the damping is added to a quantity ~ g^p
    (Adam's sqrt(v), Muon's ||G||: 1; Adafactor's v, Shampoo's eigenvalues: 2; None: no damping).
    ``normalises_after_filter`` holds beta fixed because its joint small-step scaling has no diffusion limit."""
    e = update_power if update_power is not None else (0 if normalises_gradient else 1)
    # every step below is a claim (tensor_engine/claims/schedules.py), proved in formal/
    steps = SDE_STEPS.exponent(tokens=D, batch=B)[0]
    sigma = SDE_GRADIENT_NOISE.exponent(batch=B)[0]
    noise = sigma if scale.regime == Regime.NOISE else Mono()   # the gradient scale per step; |g| ~ B^0 in the signal regime
    s = SDE_NORMALISER.exponent(gradient=noise, update_gain=noise * e)[0]   # update ~ g / s = g^e

    if scale.regime == Regime.SIGNAL:
        # Deterministic regime: the learning rate is set by curvature (bounded by the stability limit), and all
        # timescales are per step; nothing depends on B or D except the step count.
        one = Mono()
        return ScheduleExponents(steps=steps, lr=one, eps=one, weight_decay=one,
                                 weight_decay_decoupled=one, one_minus_beta=one, assumes=())
    # K * tau = const with tau = (eta sigma / s)^2
    lr = SDE_LEARNING_RATE.exponent(steps=steps, sigma=sigma, normaliser=s)[0]
    tau = SDE_INJECTED_VARIANCE.exponent(lr=lr, sigma=sigma, normaliser=s)[0]
    return ScheduleExponents(
        steps=steps,
        lr=lr,
        eps=None if eps_power is None or (update_power is None and not normalises_gradient)
        else SDE_EPS.exponent(damped=noise * eps_power)[0],   # eps tracks the damped quantity ~ g^p
        weight_decay=SDE_WEIGHT_DECAY.exponent(tau=tau, lr=lr)[0],   # lr * wd per unit SDE time fixed
        weight_decay_decoupled=SDE_WEIGHT_DECAY_DECOUPLED.exponent(tau=tau)[0],
        one_minus_beta=Mono() if normalises_after_filter else SDE_EMA_COMPLEMENT.exponent(tau=tau)[0],
        assumes=(ISO_HORIZON, POST_FILTER_NORMALISATION_FIXED_BETA) if normalises_after_filter else (ISO_HORIZON,),
    )


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float) -> dict[str, float]:
    """The same rules for a run with no planned length (anytime training).

    The schedule h(t) = h(t0) (t / t0)^p, with p each rule's "tokens" exponent: lr ~ t^-1/2 for
    normalising optimizers in the noise regime, 1 - beta ~ 1/t, coupled weight decay ~ t^-1/2. It
    applies from where the noise regime starts (``tokens_at_start``); before that, in the signal regime,
    nothing depends on duration. Which regime holds is not derivable here; it is a measured input (the
    windowed coherence of the weights' motion, `EngineOptimizer(anytime=True)`).

    What this rests on (an assumption, stated; audit item 8):
    * It is *not* the iso-horizon invariant: under lr ~ t^-1/2 the injected noise sum_s tau_s ~
      sum_s eta_s^2 grows as log(t / t0), not held fixed.
    * It reads "a run stopped at t should use the hyperparameters of a length-t run" adiabatically: the
      iterate's relaxation time ~ 1/(eta h) ~ t^1/2 << t, so only the noise of the last relaxation window
      matters and the iterate tracks the constant-eta(t) noise floor. Optimal short-horizon schedules are
      not prefixes of longer ones (Complete(d)P), so this is an approximation of the best per-length run.
    * Stochastic approximation: t^-1/2 is right only with iterate averaging (Polyak-Ruppert); the last
      iterate is suboptimal (measured: 0.02-0.05 worse than the average).
    * The 1 - beta ~ 1/t rule is derived for the optimizer's EMAs (momentum, second moments).
      `EngineOptimizer(anytime=True)` applies it to a separate iterate average and keeps momentum and
      beta2 fixed; whether those should follow it too is untested.
    Returns the multipliers of lr, eps, weight_decay and one_minus_beta relative to their values at
    ``tokens_at_start``.
    """
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start

    def factor(m: Mono | None) -> float:
        return 1.0 if m is None else float(ratio ** (ANYTIME_RULE.coef(0, "tokens") * m.get("tokens")))

    return {"lr": factor(exps.lr), "eps": factor(exps.eps), "weight_decay": factor(exps.weight_decay),
            "one_minus_beta": factor(exps.one_minus_beta)}
