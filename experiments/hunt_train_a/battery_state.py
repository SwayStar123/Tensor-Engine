"""Whole modules: input content read as a constant, state mutated in forward, custom autograd Functions, no_grad
regions, compiled submodules, in-place writes and aliasing."""
import torch
import torch.nn.functional as F
from torch import nn


class Base(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a, self.out = nn.Linear(8, width), nn.Linear(width, 4)


def net(forward, init=None):
    """A build of `Base` with ``forward(self, x)`` and optional extra ``init(self, width)``."""
    def build(width):
        m = type("Probe", (Base,), {"forward": forward})(width)
        if init:
            init(m, width)
        return m
    return dict(build=build)


class Scale(torch.autograd.Function):
    """Identity forward; backward scales the cotangent by ``k``."""
    @staticmethod
    def forward(ctx, x, k):
        ctx.k = k
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return g * ctx.k, None


class Block(torch.autograd.Function):
    """Identity forward, zero backward: a stop-gradient the forward does not show."""
    @staticmethod
    def forward(ctx, x):
        return x.clone()

    @staticmethod
    def backward(ctx, g):
        return torch.zeros_like(g)


class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)

    @staticmethod
    def backward(ctx, g):
        return g


class Swish(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(x)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        s = torch.sigmoid(x)
        return g * (s + x * s * (1 - s))


def _counter_init(m, width):
    m.register_buffer("steps", torch.zeros(()))
    m.register_buffer("ema", torch.ones(width))


def _counter(self, x):
    self.steps += 1
    return self.out(torch.relu(self.a(x)) * self.steps)


def _ema(self, x):
    h = torch.relu(self.a(x))
    with torch.no_grad():
        self.ema.mul_(0.9).add_(0.1 * h.pow(2).mean((0, 1)))
    return self.out(h / self.ema.sqrt())


def _ema_read_only(self, x):
    return self.out(torch.relu(self.a(x)) / self.ema.sqrt())


def _cache_init(m, width):
    m.cache = None


def _cache(self, x):
    h = torch.relu(self.a(x))
    if self.cache is None:
        self.cache = h.detach()
    return self.out(h * self.cache)


def _data_init_init(m, width):
    m.gain = nn.Parameter(torch.ones(width))
    m.initialised = False


def _data_init(self, x):
    h = torch.relu(self.a(x))
    if not self.initialised:
        with torch.no_grad():
            self.gain.copy_(1 / (h.std((0, 1)) + 1e-3))
        self.initialised = True
    return self.out(h * self.gain)


def _compiled_init(m, width):
    m.sub = torch.compile(nn.Sequential(nn.Linear(width, width), nn.ReLU()))


def _sub_init(m, width):
    m.sub = nn.Sequential(nn.Linear(width, width), nn.ReLU())


def _scripted_init(m, width):
    m.sub = torch.jit.script(nn.Sequential(nn.Linear(width, width), nn.ReLU()))


def _traced_init(m, width):
    m.sub = torch.jit.trace(nn.Sequential(nn.Linear(width, width), nn.ReLU()), torch.randn(3, 5, width))


def _no_grad_norm(self, x):
    h = torch.relu(self.a(x))
    with torch.no_grad():
        s = h.pow(2).mean(-1, keepdim=True).sqrt()
    return self.out(h / s)


def _no_grad_branch(self, x):
    h = self.a(x)
    with torch.no_grad():
        g = torch.relu(h)
    return self.out(h + g)


@torch.no_grad()
def _gate(h):
    return torch.sigmoid(h)


def _setitem(self, x):
    h = torch.relu(self.a(x))
    h[:, 0] = 0
    return self.out(h)


def _setitem_feature(self, x):
    h = torch.relu(self.a(x))
    h[..., 0] = 0
    return self.out(h)


def _setitem_mask(self, x):
    h = self.a(x)
    h[h < 0] = 0
    return self.out(h)


def _alias(self, x):
    h = self.a(x)
    g = h
    h.relu_()
    return self.out(h + g)


def _alias_view(self, x):
    h = self.a(x)
    g = h.view(h.shape)
    g.mul_(0.0)
    return self.out(torch.relu(h) + x.sum(-1, keepdim=True))


def _inplace_input(self, x):
    x = x.clone()
    x.mul_(x.shape[-1])
    return self.out(torch.relu(self.a(x)))


def _weight_norm_like(self, x):
    w = self.a.weight / self.a.weight.norm(dim=1, keepdim=True)
    return self.out(torch.relu(F.linear(x, w, self.a.bias)))


def _weight_mutation(self, x):
    with torch.no_grad():
        self.a.weight.mul_(1.0)
        self.a.weight.clamp_(-0.05, 0.05)
    return self.out(torch.relu(self.a(x)))


def _weight_data_scale(self, x):
    return self.out(torch.relu(self.a(x)) * self.out.weight.data.abs().mean() * self.out.weight.shape[1])


def _param_detach_stat(self, x):
    return self.out(torch.relu(self.a(x)) / self.a.weight.detach().std())


def _param_item(self, x):
    return self.out(torch.relu(self.a(x)) * self.a.weight.std().item())


def _input_item(self, x):
    return self.out(torch.relu(self.a(x)) * x.abs().mean().item())


def _input_float(self, x):
    return self.out(torch.relu(self.a(x)) * float(x.std()))


def _input_tolist(self, x):
    return self.out(torch.relu(self.a(x)) * x[0, 0].tolist()[0])


def _input_numpy(self, x):
    return self.out(torch.relu(self.a(x)) * torch.from_numpy(x.detach().numpy().mean(-1, keepdims=True)))


def _input_branch(self, x):
    h = torch.relu(self.a(x))
    if x.sum() > 0:
        h = h * 2
    return self.out(h)


def _input_stat(self, x):
    return self.out(torch.relu(self.a(x)) * x.mean())


def _input_std_norm(self, x):
    return self.out(torch.relu(self.a(x / x.std())))


def _input_row_norm(self, x):
    return self.out(torch.relu(self.a(x / x.norm(dim=-1, keepdim=True))))


def _input_max(self, x):
    return self.out(torch.relu(self.a(x)) * x.detach().abs().amax(-1, keepdim=True))


def _input_first_entry(self, x):
    return self.out(torch.relu(self.a(x)) * x[0, 0, 0])


def _input_sign_mask(self, x):
    return self.out(torch.relu(self.a(x)) * (x[..., :1] > 0))


def _input_pad_mask(self, x):
    mask = (x.abs().sum(-1, keepdim=True) > 0).float()
    h = torch.relu(self.a(x)) * mask
    return self.out(h.sum(1) / mask.sum(1))


def _input_feature_as_scale(self, x):
    return self.out(torch.relu(self.a(x)) * x[..., :1] * x.shape[-1])


def _input_requires_grad(self, x):
    return self.out(torch.relu(self.a(x.requires_grad_(False))))


def _dummy(g):
    return g * 2.0


def _tensor_hook(self, x):
    h = self.a(x)
    if h.requires_grad:
        h.register_hook(_dummy)
    return self.out(torch.relu(h))


def _training_flag(self, x):
    h = torch.relu(self.a(x))
    return self.out(h * 3.0 if self.training else h)


def _grad_enabled_flag(self, x):
    h = torch.relu(self.a(x))
    return self.out(h * (2.0 if torch.is_grad_enabled() else 1.0))


def _checkpoint(self, x):
    from torch.utils.checkpoint import checkpoint
    return self.out(checkpoint(lambda t: torch.relu(self.a(t)), x, use_reentrant=False))


def _vmap(self, x):
    return self.out(torch.vmap(lambda row: torch.relu(self.a(row)) * row.shape[0])(x))


def _functional_call(self, x):
    w = {"weight": self.a.weight * 2.0, "bias": self.a.bias}
    return self.out(torch.relu(torch.func.functional_call(self.a, w, (x,))))


def _autograd_grad(self, x):
    h = self.a(x)
    g, = torch.autograd.grad(torch.relu(h).sum(), h, create_graph=True)
    return self.out(h * g)


CASES = {
    "fn_scale_width": net(lambda self, x: self.out(Scale.apply(torch.relu(self.a(x)), float(self.out.in_features)))),
    "fn_scale_2": net(lambda self, x: self.out(Scale.apply(torch.relu(self.a(x)), 2.0))),
    "fn_block": net(lambda self, x: self.out(Block.apply(torch.relu(self.a(x))))),
    "fn_round_ste": net(lambda self, x: self.out(RoundSTE.apply(self.a(x)))),
    "fn_swish": net(lambda self, x: self.out(Swish.apply(self.a(x)))),
    "buffer_counter": net(_counter, _counter_init),
    "buffer_ema": net(_ema, _counter_init),
    "buffer_ema_read": net(_ema_read_only, _counter_init),
    "first_call_cache": net(_cache, _cache_init),
    "data_dependent_init": net(_data_init, _data_init_init),
    "compiled_sub": net(lambda self, x: self.out(self.sub(self.a(x))), _compiled_init),
    "plain_sub": net(lambda self, x: self.out(self.sub(self.a(x))), _sub_init),
    "scripted_sub": net(lambda self, x: self.out(self.sub(self.a(x))), _scripted_init),
    "jit_traced_sub": net(lambda self, x: self.out(self.sub(self.a(x))), _traced_init),
    "no_grad_norm": net(_no_grad_norm),
    "no_grad_branch": net(_no_grad_branch),
    "no_grad_decorated": net(lambda self, x: self.out(self.a(x) * _gate(self.a(x)))),
    "setitem_pos": net(_setitem),
    "setitem_feature": net(_setitem_feature),
    "setitem_mask": net(_setitem_mask),
    "alias_relu_": net(_alias),
    "alias_view_mul_": net(_alias_view),
    "inplace_input": net(_inplace_input),
    "weight_norm_like": net(_weight_norm_like),
    "weight_mutation": net(_weight_mutation),
    "weight_data_scale": net(_weight_data_scale),
    "param_detach_stat": net(_param_detach_stat),
    "param_item": net(_param_item),
    "input_item": net(_input_item),
    "input_float": net(_input_float),
    "input_tolist": net(_input_tolist),
    "input_numpy": net(_input_numpy),
    "input_branch": net(_input_branch),
    "input_stat": net(_input_stat),
    "input_std_norm": net(_input_std_norm),
    "input_row_norm": net(_input_row_norm),
    "input_max": net(_input_max),
    "input_first_entry": net(_input_first_entry),
    "input_sign_mask": net(_input_sign_mask),
    "input_pad_mask": net(_input_pad_mask),
    "input_feature_as_scale": net(_input_feature_as_scale),
    "input_requires_grad": net(_input_requires_grad),
    "tensor_hook": net(_tensor_hook),
    "training_flag": net(_training_flag),
    "grad_enabled_flag": net(_grad_enabled_flag),
    "checkpoint": net(_checkpoint),
    "vmap": net(_vmap),
    "functional_call": net(_functional_call),
    "autograd_grad": net(_autograd_grad),
}
