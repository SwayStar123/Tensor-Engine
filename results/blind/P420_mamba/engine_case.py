"""Mamba blind case: model.py (Mamba with A = -1 fixed; author_notes.md says why). Also traces, for the record
(engine/probe.txt), the conv written as unfold windows, a trainable per-channel A with a sigmoid step, and the
transposed-conv repro."""
import traceback
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

import model as M
from tensor_engine import ADAM, derive_for, parameterize, trace

AXES = {"width": (32, 64), "depth": (1, 2)}
EXAMPLE = lambda m: (torch.randint(0, M.VOCAB, (M.BATCH, M.SEQ)),)  # noqa: E731
PROBE = Path(__file__).parent / "engine" / "probe.txt"


class UnfoldConv(M.Mixer):
    """The depthwise causal conv written on the token layout: left-pad, unfold windows of D_CONV, weighted sum."""

    def __init__(self, width):
        super().__init__(width)
        inner = M.EXPAND * width
        del self.conv
        self.conv_weight = nn.Parameter(torch.empty(inner, M.D_CONV))
        self.conv_bias = nn.Parameter(torch.zeros(inner))
        M.normal_(self.conv_weight, M.D_CONV)

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        windows = F.pad(x, (0, 0, M.D_CONV - 1, 0)).unfold(1, M.D_CONV, 1)
        x = F.silu((windows * self.conv_weight).sum(-1) + self.conv_bias)
        s = self.dt_proj(self.dt_in(x))
        decay = M.states(torch.sigmoid(-s))
        drive = M.states(F.softplus(s) * x) * self.B_proj(x).unsqueeze(2)
        y = (self.scan(decay, drive) * self.C_proj(x).unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


class TransposedConv(nn.Module):
    """Smallest repro: a depthwise conv of a transposed token-layout projection."""

    def __init__(self, width):
        super().__init__()
        self.inp = nn.Linear(3, width, bias=False)
        self.conv = nn.Conv1d(width, width, 3, groups=width, padding=2, bias=False)
        self.out = nn.Linear(width, 5, bias=False)

    def forward(self, x):
        return self.out(self.conv(self.inp(x).transpose(1, 2))[:, :, :x.shape[1]].transpose(1, 2))


class PerChannelA(UnfoldConv):
    """A = -exp(A_log) trainable per channel (shared by the states), Δ = sigmoid(s)."""

    def __init__(self, width):
        super().__init__(width)
        self.A_log = nn.Parameter(torch.zeros(M.EXPAND * width))

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        windows = F.pad(x, (0, 0, M.D_CONV - 1, 0)).unfold(1, M.D_CONV, 1)
        x = F.silu((windows * self.conv_weight).sum(-1) + self.conv_bias)
        delta = torch.sigmoid(self.dt_proj(self.dt_in(x)))
        decay = M.states(torch.exp(delta * -torch.exp(self.A_log)))
        drive = M.states(delta * x) * self.B_proj(x).unsqueeze(2)
        y = (self.scan(decay, drive) * self.C_proj(x).unsqueeze(2)).sum(-1) + x * self.D
        return self.out_proj(y * F.silu(z))


def builder(mixer):
    def build(width, depth):
        model = M.Model(width=width, depth=depth)
        if mixer is not M.Mixer:
            for block in model.blocks:
                block.mixer = mixer(width)
        return model
    return build


VARIANTS = {"model": M.Mixer, "unfold_conv": UnfoldConv, "per_channel_A": PerChannelA}
FREEZABLE = ("model", "unfold_conv")    # the same function as model.py


def freeze():
    log, chosen = [], None
    for name, mixer in VARIANTS.items():
        try:
            traced = trace(builder(mixer), EXAMPLE, None, {"tokens": "BT"}, axes=AXES)
            log.append(f"== {name}: traced\n")
            if name in FREEZABLE:
                chosen = chosen or (name, mixer, traced)
        except Exception:
            log.append(f"== {name}: REFUSED\n{traceback.format_exc()}\n")
    try:
        trace(TransposedConv, lambda m: (torch.randn(2, 4, 3),), None, {"x": "BTF"}, axes={"width": (8, 16)})
        log.append("== transposed_conv_repro: traced\n")
    except Exception:
        log.append(f"== transposed_conv_repro: REFUSED\n{traceback.format_exc()}\n")
    PROBE.write_text("".join(log) + f"chosen: {chosen and chosen[0]}\n")
    if chosen is None:
        raise RuntimeError("model.py refused; see probe.txt")
    name, mixer, traced = chosen
    derivation = derive_for(traced.graph, ADAM)
    return dict(traced=traced, derivation=derivation, rules=parameterize(derivation, ADAM), optimizer=ADAM,
                model=builder(mixer)(32, 1))
