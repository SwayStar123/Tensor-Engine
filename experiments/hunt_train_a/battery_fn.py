"""Gradient-only changes the forward does not show: custom autograd Functions, detach algebra, width-dependent
gradient scales that are 1 at the traced base width, compiled submodules reading extents."""
import torch
from torch import nn

from battery_state import Base, net

BASE = 8


class GradScale(torch.autograd.Function):
    """Identity forward; the cotangent is scaled by ``k``."""
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g * ctx.k, None


class GradBlock(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g * 0.0


class GradSign(torch.autograd.Function):
    """Identity forward; backward passes the cotangent's sign (a normalised backward)."""
    @staticmethod
    def forward(ctx, x):
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g.sign()


class GradNorm(torch.autograd.Function):
    """Identity forward; backward normalises the cotangent per row."""
    @staticmethod
    def forward(ctx, x):
        return x * 1.0

    @staticmethod
    def backward(ctx, g):
        return g / g.norm(dim=-1, keepdim=True)


class SurrogateSpike(torch.autograd.Function):
    """Heaviside forward, fast-sigmoid surrogate backward (spiking networks)."""
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return g / (1 + x.abs()) ** 2


class ClampSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.clamp(-1, 1)

    @staticmethod
    def backward(ctx, g):
        return g


def scaled(k):
    return lambda self, x: self.out(GradScale.apply(torch.relu(self.a(x)), k(self)))


def detach_scale(k):
    def forward(self, x):
        h = torch.relu(self.a(x))
        return self.out(h.detach() + (h - h.detach()) * k(self))
    return forward


def _compiled_batch_init(m, width):
    class Sub(nn.Module):
        def forward(self, h):
            return torch.relu(h) * h.shape[0]
    m.sub = torch.compile(Sub())


def _compiled_const_init(m, width):
    class Sub(nn.Module):
        def forward(self, h):
            return torch.relu(h) * 2.0
    m.sub = torch.compile(Sub())


def _compiled_fn_init(m, width):
    m.fn = torch.compile(lambda h: torch.relu(h) / h.shape[1])


n = lambda self: self.out.in_features  # noqa: E731
CASES = {
    "fn_scale_2": net(scaled(lambda self: 2.0)),
    "fn_scale_1": net(scaled(lambda self: 1.0)),
    "fn_scale_n_over_base": net(scaled(lambda self: n(self) / BASE)),
    "fn_scale_base_over_n": net(scaled(lambda self: BASE / n(self))),
    "fn_scale_sqrt": net(scaled(lambda self: (BASE / n(self)) ** 0.5)),
    "fn_block": net(lambda self, x: self.out(GradBlock.apply(torch.relu(self.a(x))))),
    "fn_sign": net(lambda self, x: self.out(GradSign.apply(torch.relu(self.a(x))))),
    "fn_norm": net(lambda self, x: self.out(GradNorm.apply(torch.relu(self.a(x))))),
    "fn_spike": net(lambda self, x: self.out(SurrogateSpike.apply(self.a(x)))),
    "fn_clamp_ste": net(lambda self, x: self.out(ClampSTE.apply(self.a(x)))),
    "detach_scale_2": net(detach_scale(lambda self: 2.0)),
    "detach_scale_n": net(detach_scale(lambda self: float(n(self)))),
    "detach_scale_n_over_base": net(detach_scale(lambda self: n(self) / BASE)),
    "detach_scale_inv_n": net(detach_scale(lambda self: 1.0 / n(self))),
    "detach_zero_grad": net(lambda self, x: self.out(torch.relu(self.a(x)).detach())),
    "detach_half": net(lambda self, x: self.out((lambda h: 0.5 * h + 0.5 * h.detach())(torch.relu(self.a(x))))),
    "detach_cancel": net(lambda self, x: self.out((lambda h: h + h.detach() - h)(torch.relu(self.a(x))))),
    "detach_mul": net(lambda self, x: self.out((lambda h: h * h.detach())(torch.relu(self.a(x))))),
    "detach_norm": net(lambda self, x: self.out((lambda h: h / h.detach().pow(2).mean(-1, keepdim=True).add(1e-6).sqrt())(self.a(x)))),
    "detach_sum_n": net(lambda self, x: self.out((lambda h: h + h.detach().sum(-1, keepdim=True) - h.detach().sum(-1, keepdim=True) + (h - h.detach()).sum(-1, keepdim=True))(self.a(x)))),
    "data_attr": net(lambda self, x: self.out(torch.relu(self.a(x)).data)),
    "requires_grad_false": net(lambda self, x: self.out(torch.relu(self.a(x)).requires_grad_(False))),
    "compiled_batch": net(lambda self, x: self.out(self.sub(self.a(x))), _compiled_batch_init),
    "compiled_const": net(lambda self, x: self.out(self.sub(self.a(x))), _compiled_const_init),
    "compiled_fn_pos": net(lambda self, x: self.out(self.fn(self.a(x))), _compiled_fn_init),
}
