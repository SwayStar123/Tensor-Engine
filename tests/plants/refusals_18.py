"""Planted faults of the frontend's refusals of draws, a score mask, a layout regroup and an inserted head."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import frontend, trace
from tensor_engine.errors import FrontendError
from tests.frontend_cases_layout import AXES as MASK_AXES, MaskedAttention, attention_example
from tests.frontend_cases_params import AXES as FUSED_AXES, STATE, FusedProjection, tokens_example
from tests.frontend_cases_split import conv_example
from tests.plants import Plant
from tests.test_frontend_cases_misc import AXES as NOISE_AXES, DATA, Noisy

WIDTHS = (32, 64)


class _Drawn(nn.Module):
    """A linear map whose forward draws as ``form`` says (``clean``: noise like its input; ``fresh``: written over a
    fresh zero tensor)."""
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.a = nn.Linear(DATA, width)
        self.b = nn.Linear(width, DATA)

    def forward(self, x):
        h = self.a(x)
        if self.form == "clean":
            h = h + torch.randn_like(h)
        elif self.form == "fresh":
            h = h + torch.zeros_like(h).normal_()
        elif self.form == "not_fresh":
            fresh = torch.zeros_like(h)
            h = h + fresh.normal_() + fresh
        elif self.form == "flattened":
            h = (h.reshape(-1, h.shape[-1]) + torch.randn_like(h.reshape(-1, h.shape[-1]))).reshape(h.shape)
        return self.b(h)


def _draw(form: str):
    tokens = form == "flattened"
    return trace(lambda width: _Drawn(width, form), lambda _m: (torch.randn(*(8, 4)[:1 + tokens], DATA),), WIDTHS,
                 {"x": "BTF" if tokens else "BF"})


def _replayed(draws: list[torch.Tensor]):
    """A draw under the replay of ``draws``."""
    with frontend._ReplayedDraws(draws):
        return torch.randn(3)


def _noisy(form: str):
    return trace(lambda width, depth=1: Noisy(width, depth, form), lambda _m: (torch.randn(8, DATA),), None,
                 {"x": "BF"}, axes=NOISE_AXES if form == "stacked" else {"width": WIDTHS})


class _Conv(nn.Module):
    """A conv-layout (batch, channels, positions) tensor reshaped as ``form``: its heads split ("heads"), its positions
    mixed with two fixed channels ("mixed") or a size-1 channel axis dropped."""
    def __init__(self, width, form):
        super().__init__()
        self.form = form
        self.conv_in = nn.Conv2d(3, width, 3, padding=1)
        self.f = nn.Conv1d(width, width, 1)
        self.g = nn.Conv1d(width, 1, 1)
        self.h = nn.Conv1d(width, 2, 1)
        self.out = nn.Conv2d(width, 3, 1)

    def forward(self, x):
        x = self.conv_in(x)
        b, c, height, width = x.shape
        t = self.f(x.reshape(b, c, height * width))
        if self.form == "heads":
            t = t.reshape(b, 2, c // 2, height * width).reshape(b, c, height * width)
        elif self.form == "mixed":
            t = t * self.h(t).reshape(b, 2 * height * width).mean(1, keepdim=True).unsqueeze(1)
        else:
            t = t * self.g(t).reshape(b, height * width).unsqueeze(1)
        return self.out(t.reshape(b, c, height, width))


def _conv(form: str):
    return trace(lambda width: _Conv(width, form), conv_example, None, {"x": "BCHW"}, axes={"width": WIDTHS})


class _Heads(nn.Module):
    """Attention whose q / k / v gain an inserted size-1 axis: after the real heads ("heads"), or alone."""
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.inp = nn.Linear(3, width)
        self.q, self.k, self.v = (nn.Linear(width, width) for _ in range(3))
        self.out = nn.Linear(width, 2)

    def forward(self, u):
        t = self.inp(u)
        b, length, c = t.shape
        if self.heads:
            q, k, v = (f(t).view(b, length, 2, c // 2).transpose(1, 2).unsqueeze(2) for f in (self.q, self.k, self.v))
            a = F.scaled_dot_product_attention(q, k, v).squeeze(2).transpose(1, 2).reshape(b, length, c)
        else:
            q, k, v = (f(t).unsqueeze(1) for f in (self.q, self.k, self.v))
            a = F.scaled_dot_product_attention(q, k, v).reshape(b, length, c)
        return self.out(a)


def _inserted(heads: bool):
    return trace(lambda width: _Heads(width, heads), lambda _m: (torch.randn(2, 4, 3),), WIDTHS, {"u": "BTF"})


def _masked(form: str):
    return trace(lambda width: MaskedAttention(width, form), attention_example, None, {"x": "BTF"}, axes=MASK_AXES)


def _fused(offset: int):
    """A projection to 2 width + STATE + ``offset`` features, its first width read: a power law at -STATE alone."""
    return trace(lambda width: FusedProjection(width, offset=offset, split=False), tokens_example, None, {"u": "BTF"},
                 axes=FUSED_AXES)


PLANTS = {
    "tensor_engine.frontend:_Builder.dim": Plant(
        lambda: _fused(0), lambda: _fused(-STATE), raises=FrontendError),
    "tensor_engine.frontend:_Builder.random_draw": tuple(
        Plant(lambda form=form: _noisy(form), lambda: _draw("clean"), raises=FrontendError)
        for form in ("uniform", "bernoulli", "mean", "stacked")),
    "tensor_engine.frontend:_Builder.drawn_axes": (
        Plant(lambda: _draw("not_fresh"), lambda: _draw("fresh"), raises=FrontendError),
        Plant(lambda: _draw("flattened"), lambda: _draw("clean"), raises=FrontendError),
        Plant(lambda: _noisy("literal"), lambda: _draw("clean"), raises=FrontendError)),
    "tensor_engine.frontend:_ReplayedDraws.__torch_function__": Plant(
        lambda: _replayed([]), lambda: _replayed([torch.zeros(3)]), raises=FrontendError),
    "tensor_engine.frontend:_Builder.score_mask": Plant(
        lambda: _masked("large_negative"), lambda: _masked("masked_fill"), raises=FrontendError),
    "tensor_engine.frontend:_Builder.regroup_features": tuple(
        Plant(lambda form=form: _conv(form), lambda: _conv("heads"), raises=FrontendError)
        for form in ("mixed", "dropped")),
    "tensor_engine.frontend:_Builder.reinserted": Plant(
        lambda: _inserted(True), lambda: _inserted(False), raises=FrontendError),
}
