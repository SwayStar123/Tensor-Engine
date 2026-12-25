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


class _Plain(_Stepped):
    def __init__(self, params, lr=0.1, **settings):
        super().__init__(params, dict(lr=lr) | settings)


class TwiceThroughViews(_Plain):
    """lr g twice, each write through its own view of the parameter: 2 lr g."""

    def update(self, p, g, state, group):
        first, second = p.data, p.data
        first.add_(g, alpha=-group["lr"])
        second.add_(g, alpha=-group["lr"])


class StaleView(_Plain):
    """A row read through a view taken before the parameter's write."""

    def update(self, p, g, state, group):
        row = p[0]
        p.add_(g, alpha=-group["lr"])
        p.add_(row.sum() * g, alpha=-group["lr"])


class ReversedScaled(_Plain):
    """rsub's alpha scales its first operand: 0 - c (-g)."""

    def update(self, p, g, state, group):
        p.add_(torch.rsub(-g, torch.zeros_like(p), alpha=group["c"]), alpha=-group["lr"])


class NormBranch(_Plain):
    """Normalises the gradient where its norm passes a threshold: a Python branch on the gradient."""

    def update(self, p, g, state, group):
        norm = g.norm()
        p.add_(g / norm if norm > group["max_norm"] else g, alpha=-group["lr"])


class GroupCounter(_Plain):
    """lr / sqrt(k) with k kept in the param group."""

    def update(self, p, g, state, group):
        group["k"] = group.get("k", 0) + 1
        p.add_(g, alpha=-group["lr"] / group["k"] ** 0.5)


class SelfCounter(_Plain):
    """Switches to the sign after 100 steps counted on the optimizer."""

    def update(self, p, g, state, group):
        self.k = getattr(self, "k", 0) + 1
        p.add_(g if self.k < 100 else g.sign(), alpha=-group["lr"])


class SharedState(_Plain):
    """lr / sqrt(k) with k in a state entry no parameter keys."""

    def update(self, p, g, state, group):
        shared = self.state["shared"]
        shared["k"] = shared.get("k", 0) + 1
        p.add_(g, alpha=-group["lr"] / shared["k"] ** 0.5)


class GroupTrust(_Plain):
    """A trust ratio over the whole group's norms."""

    def update(self, p, g, state, group):
        weight = sum(q.pow(2).sum() for q in group["params"]).sqrt()
        grad = sum(q.grad.pow(2).sum() for q in group["params"]).sqrt()
        p.add_(g * weight / grad, alpha=-group["lr"])


class ForeachDecay(_Plain):
    """A decay written by an op that returns nothing."""

    def update(self, p, g, state, group):
        p.add_(g, alpha=-group["lr"])
        torch._foreach_mul_([p], 1 - group["lr"] * group["wd"])


class AssignedData(_Plain):
    """A decay assigned to ``.data``."""

    def update(self, p, g, state, group):
        p.data.add_(g, alpha=-group["lr"])
        p.data = p.data * (1 - group["lr"] * group["wd"])


class ScratchOut(_Plain):
    """Plain SGD beside a Nesterov look-ahead written with out= to a scratch tensor it never reads."""

    def update(self, p, g, state, group):
        if not state:
            state["b"] = torch.zeros_like(p)
        b = state["b"].mul_(group["mu"]).add_(g)
        torch.add(g, b, alpha=group["mu"], out=torch.zeros_like(p))
        p.add_(g, alpha=-group["lr"])


class DictCounter(_Plain):
    """Switches to the sign after 1000 steps counted in a dict it holds."""

    def __init__(self, params):
        super().__init__(params)
        self.count = {"k": 0}

    def update(self, p, g, state, group):
        self.count["k"] += 1
        p.add_(g if self.count["k"] < 1000 else g.sign(), alpha=-group["lr"])


class RunningShare(_Plain):
    """Each parameter's gradient weighted by its share of the squared norms of those stepped so far."""

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            total = 0
            for p in group["params"]:
                own = p.grad.pow(2).sum()
                total = total + own
                p.add_(p.grad * (own / total), alpha=-group["lr"])


class _HeavyBall(_Plain):
    """Heavy ball whose buffer `buffer` keeps outside the optimizer's state."""

    def __init__(self, params, lr=0.1, mu=0.9):
        super().__init__(params, lr, mu=mu)

    def update(self, p, g, state, group):
        buffer = self.buffer(p)
        buffer.mul_(group["mu"]).add_(g)
        p.add_(buffer, alpha=-group["lr"])


class BufferOnParameter(_HeavyBall):
    def buffer(self, p):
        if not hasattr(p, "buffer"):
            p.buffer = torch.zeros_like(p)
        return p.buffer


class BufferInClass(_HeavyBall):
    buffers: dict = {}

    def buffer(self, p):
        return self.buffers.setdefault(p, torch.zeros_like(p))


_TOTAL = torch.zeros(())


class GlobalAccumulator(_Plain):
    """lr k g, k a module-global tensor counted in place."""

    def update(self, p, g, state, group):
        _TOTAL.add_(1.0)
        p.add_(g * _TOTAL, alpha=-group["lr"])


class DataBranch(_Plain):
    """Skips the step where ``test(g)``, a Python value of the gradient's data, holds."""

    def __init__(self, params, test):
        super().__init__(params)
        self.test = test

    def update(self, p, g, state, group):
        if not self.test(g):
            p.add_(g, alpha=-group["lr"])


class LaterGroupsTripled(_Plain):
    """lr g in the first param group, 3 lr g in the others."""

    @torch.no_grad()
    def step(self):
        for index, group in enumerate(self.param_groups):
            for p in group["params"]:
                p.add_(p.grad, alpha=-group["lr"] * (3.0 if index else 1.0))


class CoupledLARS(HandLARS):
    """`HandLARS` on g + weight_decay p."""

    def __init__(self, params, lr=1e-2, momentum=0.9, weight_decay=0.01):
        Optimizer.__init__(self, params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))

    def update(self, p, g, state, group):
        super().update(p, g + group["weight_decay"] * p, state, group)
