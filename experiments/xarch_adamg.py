"""AdamG (Pang, Yu, Hoang, Zhou 2024, "Towards Reliability of Parameter-free Optimization", arXiv:2405.04376).

No reference implementation is available locally (references/ has none, and this project does not
fetch code), so this is written from the paper's Algorithm 2 (checked against the PDF, p. 6):

    v_{k+1} = b2 v_k + (1 - b2) g^2            v_hat = v_{k+1} / (1 - b2^k)
    r_{k+1} = b3 r_k + (1 - b3) s(v_{k+1}),    s(x) = p x^q  (uncorrected v, per coordinate)
    m_{k+1} = b1 m_k + (1 - b1) r_{k+1} g       m_hat = m_{k+1} / (1 - b1^k)
    x_{k+1} = x_k - min(eta_k, 1 / sqrt(k)) m_hat / (sqrt(v_hat) + eps)

Defaults as the paper: b1 = 0.95, b2 = 0.999, b3 = 0.95, eps = 1e-8, p = 0.2, q = 0.24 (the values
its experiments use for every task); eta_k is the group's ``lr`` (1, cosine-annealed in the paper's
experiments: set it from a scheduler). Decoupled weight decay is not part of the algorithm and is not
implemented.
"""
from __future__ import annotations

import math

import torch


class AdamG(torch.optim.Optimizer):
    def __init__(self, params, lr: float = 1.0, betas=(0.95, 0.999), beta3: float = 0.95, eps: float = 1e-8,
                 p: float = 0.2, q: float = 0.24):
        super().__init__(params, dict(lr=lr, betas=betas, beta3=beta3, eps=eps, p=p, q=q))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            b1, b2 = group["betas"]
            b3, eps, p_coef, q = group["beta3"], group["eps"], group["p"], group["q"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if not state:
                    state["k"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                    state["r"] = torch.zeros_like(p)
                state["k"] += 1
                k = state["k"]
                v, r, m = state["v"], state["r"], state["m"]
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                r.mul_(b3).add_(v.pow(q), alpha=(1 - b3) * p_coef)
                m.mul_(b1).add_(r * g, alpha=1 - b1)
                v_hat = v / (1 - b2 ** k)
                m_hat = m / (1 - b1 ** k)
                step = min(group["lr"], 1 / math.sqrt(k))
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-step)
        return loss
