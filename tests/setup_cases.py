"""Models the setup-path tests share (`test_setup_path`, `test_setup_oracle`, `test_forward_state`): each exercises one
thing setup must apply (a free module, a marker, a parent / child tie, a depth-scaled numeric constant)."""
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, CROSS_ENTROPY, derive_for, parameterize, trace
from tensor_engine.frontend import multiplier
from tensor_engine.model_zoo.torch_models import GPT, MLP
from tensor_engine.primitives.mix import mix
from tensor_engine.torch_ops import hyper_residual, sinkhorn
from tests.cached import cache

TOKENS = lambda m: (torch.randint(0, 64, (2, 8)),)  # noqa: E731
STREAMS, VOCAB = 2, 16


class MarkerGPT(GPT):
    """A tied one-layer GPT whose logits carry a `multiplier` marker."""

    def forward(self, idx):
        return multiplier(super().forward(idx), "logits")


class TiedTop(nn.Module):
    """A parent's own weight tied to a child's: parametrizing the parent's moves it after the child's in
    `named_parameters`."""

    def __init__(self, width):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(width, width) / width ** 0.5)
        self.b = nn.Linear(width, width, bias=False)
        self.b.weight = self.weight

    def forward(self, x):
        return self.b(torch.relu(F.linear(x, self.weight)))


class Block(nn.Module):
    """An mHC block: n streams mixed by a Sinkhorn matrix whose eps the derivation scales with depth (L^-1); this one
    inlines its eps, a literal setup cannot reach."""

    def __init__(self, d, n=STREAMS, eps=1e-6):
        super().__init__()
        self.n, self.eps = n, eps
        self.norm = nn.RMSNorm(d, elementwise_affine=False)
        self.ln = nn.RMSNorm(d, elementwise_affine=False)
        self.pre, self.post, self.res = nn.Linear(n * d, n), nn.Linear(n * d, n), nn.Linear(n * d, n * n)
        self.up, self.down = nn.Linear(d, 2 * d, bias=False), nn.Linear(2 * d, d, bias=False)

    def forward(self, X):
        return self.mixed(X, self.mixing_eps())

    def mixed(self, X, eps):
        xh = self.norm(X).flatten(-2)
        B = sinkhorn(self.res(xh).unflatten(-1, (self.n, self.n)), 20, eps)
        h = self.normed(mix(torch.sigmoid(self.pre(xh)), X))
        return hyper_residual(X, B, torch.sigmoid(self.post(xh)), self.down(torch.relu(self.up(h))))

    def mixing_eps(self):
        return 1e-6

    def normed(self, h):
        return self.ln(h)


class HeldBlock(Block):
    """Reads its Sinkhorn eps from its ``eps`` setting (as DeepSeek V4's hyper-connection), which setup writes."""

    def mixing_eps(self):
        return self.eps


class MHC(nn.Module):
    """An mHC stack; ``block``: its block class; ``eps(width, depth)``: each block's eps, computed in the build (the
    constant of the total depth the derivation asks for, or another law)."""

    def __init__(self, width, depth, n=STREAMS, block=Block, eps=lambda width, depth: 1e-6):
        super().__init__()
        self.n = n
        self.embed = nn.Embedding(VOCAB, width)
        self.blocks = nn.ModuleList(block(width, n, eps(width, depth)) for _ in range(depth))
        self.norm = nn.RMSNorm(width, elementwise_affine=False)
        self.pre = nn.Linear(n * width, n)
        self.ln_f = nn.RMSNorm(width, elementwise_affine=False)
        self.head = nn.Linear(width, VOCAB, bias=False)

    def forward(self, idx):
        X = self.embed(idx).unsqueeze(2).expand(-1, -1, self.n, -1)
        for block in self.blocks:
            X = block(X)
        return self.head(self.ln_f(mix(torch.sigmoid(self.pre(self.norm(X).flatten(-2))), X)))


# name -> (build(scale), example, trace kwargs, target scale, objective)
CASES = {
    "mlp": (lambda s: MLP(s["width"]), lambda m: (torch.randn(4, 32),),
            dict(widths=(32, 64), layouts={"x": "BF"}), {"width": 128}),
    "free": (lambda s: GPT(s["width"], n_layer=1, tied=True), TOKENS,
             dict(widths=(32, 64), layouts={"idx": "BT"}, free={"lm_head": ("width",)}), {"width": 128}),
    "marker": (lambda s: MarkerGPT(s["width"], n_layer=1, tied=True), TOKENS,
               dict(widths=(32, 64), layouts={"idx": "BT"}), {"width": 128}),
    "tied": (lambda s: TiedTop(s["width"]), lambda m: (torch.randn(2, m.weight.shape[1]),),
             dict(widths=(32, 64), layouts={"x": "BF"}, objective=CROSS_ENTROPY), {"width": 128}),
    "numeric": (lambda s: MHC(s["width"], s["depth"]), lambda m: (torch.randint(0, VOCAB, (2, 4)),),
                dict(widths=None, layouts={"idx": "BT"}, axes={"width": (8, 16), "depth": (1, 2)}),
                {"width": 32, "depth": 1}),
    "held": (lambda s: MHC(s["width"], s["depth"], block=HeldBlock), lambda m: (torch.randint(0, VOCAB, (2, 4)),),
             dict(widths=None, layouts={"idx": "BT"}, axes={"width": (8, 16), "depth": (1, 2)}),
             {"width": 32, "depth": 3}),
    "computed": (lambda s: MHC(s["width"], s["depth"], block=HeldBlock, eps=lambda width, depth: 1e-6 / depth),
                 lambda m: (torch.randint(0, VOCAB, (2, 4)),),
                 dict(widths=None, layouts={"idx": "BT"}, axes={"width": (8, 16), "depth": (1, 2)}),
                 {"width": 32, "depth": 3}),
}


# a unit gauge's op constants' seq_len
SEQ = {"mlp": 1, "free": 8, "marker": 8, "tied": 1, "numeric": 4, "held": 4, "computed": 4}


@cache
def traced_case(name):
    build, example, kwargs, _ = CASES[name]
    kwargs = dict(kwargs)
    widths, layouts = kwargs.pop("widths"), kwargs.pop("layouts")
    keyword = "axes" in kwargs
    return trace((lambda **s: build(s)) if keyword else (lambda width: build({"width": width})), example, widths,
                 layouts, **kwargs)


@cache
def derived_case(name, optimizer=ADAM):
    return derive_for(traced_case(name).graph, optimizer)


def rules_case(name, optimizer=ADAM, gauge=None):
    d = derived_case(name, optimizer)
    return parameterize(d, optimizer) if gauge is None else parameterize(d, optimizer, gauge=gauge)
