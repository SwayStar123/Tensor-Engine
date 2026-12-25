"""Optimizers written by hand, as a user writes them: no torch.optim step is called. Each docstring names its law."""
import torch
from torch.optim import Optimizer


class _Stepped(Optimizer):
    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    self.update(p, p.grad, self.state[p], group)


class HandAdamW(_Stepped):
    """Adam's bias-corrected moments with decoupled decay; a Python int step count."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
        state["step"] += 1
        m, v = state["m"], state["v"]
        m.mul_(b1).add_(g, alpha=1 - b1)
        v.mul_(b2).addcmul_(g, g, value=1 - b2)
        m_hat, v_hat = m / (1 - b1 ** state["step"]), v / (1 - b2 ** state["step"])
        p.mul_(1 - group["lr"] * group["weight_decay"])
        p.addcdiv_(m_hat, v_hat.sqrt() + group["eps"], value=-group["lr"])


class HandMomentum(_Stepped):
    """Heavy ball from M_1 = G, written out of place."""

    def __init__(self, params, lr=1e-2, momentum=0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    def update(self, p, g, state, group):
        state["buf"] = g.clone() if "buf" not in state else group["momentum"] * state["buf"] + g
        p.sub_(group["lr"] * state["buf"])


class HandLion(_Stepped):
    """Lion: the sign of b1 m + (1 - b1) g, then m <- b2 m + (1 - b2) g."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99)):
        super().__init__(params, dict(lr=lr, betas=betas))

    def update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state["m"] = torch.zeros_like(p)
        p.add_(torch.sign(state["m"] * b1 + g * (1 - b1)), alpha=-group["lr"])
        state["m"].mul_(b2).add_(g, alpha=1 - b2)


class HandLARS(_Stepped):
    """1904.00962 Algorithm 1 without decay: m <- b m + (1 - b) g, the step lr ||w|| m / ||m||."""

    def __init__(self, params, lr=1e-2, momentum=0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    def update(self, p, g, state, group):
        if not state:
            state["m"] = torch.zeros_like(p)
        m = state["m"].mul_(group["momentum"]).add_(g, alpha=1 - group["momentum"])
        p.sub_(group["lr"] * p.norm() / m.norm() * m)


class HandLAMB(_Stepped):
    """1904.00962 Algorithm 2 without decay: Adam's ratio r, the step lr ||w|| r / ||r||."""

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-6):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    def update(self, p, g, state, group):
        b1, b2 = group["betas"]
        if not state:
            state.update(step=0, m=torch.zeros_like(p), v=torch.zeros_like(p))
        state["step"] += 1
        m = state["m"].mul_(b1).add_(g, alpha=1 - b1)
        v = state["v"].mul_(b2).addcmul_(g, g, value=1 - b2)
        r = (m / (1 - b1 ** state["step"])) / ((v / (1 - b2 ** state["step"])).sqrt() + group["eps"])
        p.sub_(group["lr"] * p.norm() / r.norm() * r)
