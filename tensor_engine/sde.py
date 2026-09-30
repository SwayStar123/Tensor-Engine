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


def schedule(normalises_gradient: bool, scale: TrainingScale = TrainingScale()) -> ScheduleExponents:
    steps = D - B
    sigma = B * (-1) / 2
    if not normalises_gradient:
        s = Mono()
    else:
        s = sigma if scale.regime == "noise" else Mono()   # |g| does not depend on B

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
        eps=s if normalises_gradient else None,              # eps tracks sqrt(v) ~ s
        weight_decay=tau - lr,                               # lr * wd per unit SDE time fixed
        weight_decay_decoupled=tau,
        one_minus_beta=tau,
    )
