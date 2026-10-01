"""Prodigy (Mishchenko & Defazio) run in engine-normalised coordinates.

Prodigy estimates a single step size d (it plays the role of Adam's learning rate) for the
whole model from  d_hat = sum <g, x0 - x> / ||s||_1,  s an EMA of d-weighted gradients.
Deep nets have groups whose natural learning rates differ by powers of width and depth, so
one d is a compromise between them.

Here each parameter group g carries the engine's learning-rate ratio rho_g at the current
shape (1 at the base shape). Prodigy runs unchanged in coordinates u = x / rho_g, where every
group's natural step is the same. In the original coordinates:
  * numerator  <g_u, u0 - u> = <g, x0 - x>          (unchanged)
  * denominator ||s_u||_1 = sum_g rho_g ||s_g||_1
  * step        rho_g * (Prodigy's Adam step), with eps -> eps / rho_g
With every rho_g = 1 this is exactly the reference implementation (single device, no weight
decay, slice_p = 1), which is how the plain baseline is run. d then estimates the O(1) base
learning rate, which should not depend on width or depth.
"""
from __future__ import annotations

import math

import torch


class ScaledProdigy(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1.0, betas=(0.9, 0.999), beta3: float | None = None,
                 eps: float = 1e-8, d0: float = 1e-6, d_coef: float = 1.0, growth_rate: float = float("inf"),
                 use_bias_correction: bool = False, safeguard_warmup: bool = False,
                 pooling: str = "gradient"):
        """``pooling``: "gradient" is the reference estimator (groups weighted by gradient
        mass); "coordinates" averages per-tensor estimates with equal weight per coordinate;
        "engine" divides each group's gradients by its engine-predicted gradient-entry scale
        (group key ``grad_scale``, 1 at the base shape) before pooling, so the weighting does not
        move with the model's shape."""
        if pooling not in ("gradient", "coordinates", "engine"):
            raise ValueError(f"unknown pooling {pooling!r}")
        defaults = dict(lr=lr, betas=betas, beta3=beta3, eps=eps, scale=1.0, grad_scale=1.0)
        super().__init__(params, defaults)
        self.pooling = pooling
        self.d, self.d_max, self.d0 = d0, d0, d0
        self.d_numerator = 0.0
        self.d_coef, self.growth_rate = d_coef, growth_rate
        self.use_bias_correction, self.safeguard_warmup = use_bias_correction, safeguard_warmup
        self.k = 0

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        group0 = self.param_groups[0]
        beta1, beta2 = group0["betas"]
        beta3 = group0["beta3"] if group0["beta3"] is not None else math.sqrt(beta2)
        lr = group0["lr"]
        d, d0 = self.d, self.d0
        bias_correction = ((1 - beta2 ** (self.k + 1)) ** 0.5) / (1 - beta1 ** (self.k + 1)) \
            if self.use_bias_correction else 1.0
        dlr = d * lr * bias_correction

        numerator = self.d_numerator * beta3
        denominator = 0.0
        pooled, count = 0.0, 0
        for group in self.param_groups:
            rho = group["scale"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if not state:
                    state["s"] = torch.zeros_like(p).flatten()
                    state["p0"] = p.detach().flatten().clone()
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                    state["num"] = 0.0
                flat = grad.flatten()
                contribution = (d / d0) * dlr * torch.dot(flat, state["p0"] - p.flatten()).item()
                if self.pooling == "engine":
                    contribution /= group["grad_scale"]
                numerator += contribution
                state["num"] = state["num"] * beta3 + contribution
                state["exp_avg"].mul_(beta1).add_(grad, alpha=d * (1 - beta1))
                state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=d * d * (1 - beta2))
                weight = (d / d0) * (d if self.safeguard_warmup else dlr)
                state["s"].mul_(beta3).add_(flat, alpha=weight)
                mass = state["s"].abs().sum().item()
                if self.pooling == "engine":
                    mass /= group["grad_scale"]
                denominator += rho * mass
                if mass > 0:
                    pooled += p.numel() * state["num"] / (rho * mass)
                    count += p.numel()

        if denominator == 0:
            return loss
        if self.pooling == "coordinates":
            # Each tensor's own estimate num_p / (rho_p |s_p|_1), averaged with equal weight per
            # coordinate: raw gradient magnitudes differ between groups by powers of width and
            # depth, so weighting by them (the reference estimator) shifts with the model's shape.
            d_hat = self.d_coef * pooled / count
        else:
            d_hat = self.d_coef * numerator / denominator
        if d == d0:
            d = max(d, d_hat)
        self.d_max = max(self.d_max, d_hat)
        d = min(self.d_max, d * self.growth_rate)
        self.d, self.d_numerator, self.d_hat = d, numerator, d_hat

        for group in self.param_groups:
            rho, eps = group["scale"], group["eps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                denom = state["exp_avg_sq"].sqrt().add_(d * eps / rho)
                p.addcdiv_(state["exp_avg"], denom, value=-dlr * rho)
        self.k += 1
        return loss
