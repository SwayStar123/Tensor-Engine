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
At fixed D this is full SDE invariance (Malladi et al.); for growing D at fixed B the drift
(signal) horizon grows while the noise horizon stays fixed (Complete(d)P's iso-horizon rule).

In the signal-dominated regime the noise constraint no longer binds and the learning rate
sits at its curvature stability limit, which does not depend on B: larger batches then stop
reducing the number of steps needed. That limit is outside this model, so the regime is an
explicit input.

Returns exponents over the axes "batch" (B) and "tokens" (D); they multiply the width/depth
rules.
"""
from __future__ import annotations

from dataclasses import dataclass

from .exponents import Mono

B = Mono.of(batch=1)
D = Mono.of(tokens=1)


@dataclass(frozen=True)
class TrainingScale:
    regime: str = "noise"   # "noise" (B << gradient noise scale) or "signal" (B >> it)

    def __post_init__(self):
        if self.regime not in ("noise", "signal"):
            raise ValueError(f"unknown regime {self.regime!r}")


@dataclass(frozen=True)
class ScheduleExponents:
    steps: Mono
    lr: Mono
    eps: Mono | None
    weight_decay: Mono               # PyTorch-coupled: step includes -lr * weight_decay * theta
    weight_decay_decoupled: Mono     # original AdamW / "AdamLH": step includes -weight_decay * theta
    one_minus_beta: Mono


def schedule(normalises_gradient: bool | None = None, scale: TrainingScale = TrainingScale(), *,
             update_power=None, eps_power=1) -> ScheduleExponents:
    """``update_power`` e: the update's size goes as (gradient size)^e (SGD 1, Adam / Muon / Shampoo 0,
    Shampoo^2 -1; from the optimizer calculus, `Optimizer.noise_powers`); ``normalises_gradient`` is the
    shorthand e = 0 (True) or 1 (False). ``eps_power`` p: the damping is added to a quantity ~ g^p
    (Adam's sqrt(v), Muon's ||G||: 1; Adafactor's v, Shampoo's eigenvalues: 2; None: no damping)."""
    e = update_power if update_power is not None else (0 if normalises_gradient else 1)
    steps = D - B
    sigma = B * (-1) / 2
    noise = sigma if scale.regime == "noise" else Mono()   # the gradient scale per step; |g| ~ B^0 in the signal regime
    s = noise * (1 - e)                                    # the optimizer's normaliser: update ~ g / s, g^e = g / g^(1-e)

    if scale.regime == "signal":
        # Deterministic regime: the learning rate sits at its stability limit and all
        # timescales are per step; nothing depends on B or D except the step count.
        one = Mono()
        return ScheduleExponents(steps=steps, lr=one, eps=one, weight_decay=one,
                                 weight_decay_decoupled=one, one_minus_beta=one)
    # K * tau = const with tau = (eta sigma / s)^2  =>  eta = -(K/2) - sigma + s
    lr = steps * (-1) / 2 - sigma + s
    tau = (lr + sigma - s) * 2
    return ScheduleExponents(
        steps=steps,
        lr=lr,
        eps=None if eps_power is None or (update_power is None and not normalises_gradient)
        else noise * eps_power,                              # eps tracks the damped quantity ~ g^p
        weight_decay=tau - lr,                               # lr * wd per unit SDE time fixed
        weight_decay_decoupled=tau,
        one_minus_beta=tau,
    )


def anytime(exps: ScheduleExponents, tokens_seen: float, tokens_at_start: float) -> dict[str, float]:
    """The same rules for a run with no planned length (anytime training).

    A run that may stop at any point can only use, after t tokens, the hyperparameters of a run of
    length t. The power laws above are self-similar under that reading, so the schedule
    h(t) = h(t0) (t / t0)^p, with p each rule's "tokens" exponent, is the fixed point of the duration
    rules: lr ~ t^-1/2 for normalising optimizers in the noise regime, 1 - beta ~ 1/t (a running
    average whose window grows with t, i.e. polynomial iterate averaging), coupled weight decay
    ~ t^-1/2. It applies from where the noise regime starts (``tokens_at_start``); before that, in the
    signal regime, nothing depends on duration. Which regime holds is not derivable here; it is a
    measured input (e.g. the windowed coherence of the weights' motion, `experiments/anytime.py`).
    Returns the multipliers of lr, eps, weight_decay and one_minus_beta relative to their values at
    ``tokens_at_start``.
    """
    ratio = max(tokens_seen, tokens_at_start) / tokens_at_start

    def factor(m: Mono | None) -> float:
        return 1.0 if m is None else float(ratio ** m.get("tokens"))

    return {"lr": factor(exps.lr), "eps": factor(exps.eps), "weight_decay": factor(exps.weight_decay),
            "one_minus_beta": factor(exps.one_minus_beta)}
