"""Mamba blind case: model.py (Mamba with A = -1 fixed; author_notes.md says why). Also traces, for the record
(engine/probe.txt), the same recurrence in cumprod/cumsum form and a trainable per-channel A with a sigmoid step."""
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


class Prefix(M.Mixer):
    """h_t = P_t * sum_{s <= t} drive_s / P_s with P the prefix product of the decays."""

    def scan(self, decay, drive):
        prefix = decay.cumprod(1)
        return prefix * (drive / prefix).cumsum(1)


class PerChannelA(M.Mixer):
    """A = -exp(A_log) trainable per channel (shared by the states), Δ = sigmoid(s)."""

    def __init__(self, width):
        super().__init__(width)
        self.A_log = nn.Parameter(torch.zeros(M.EXPAND * width))

    def forward(self, u):
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv(x.transpose(1, 2))[:, :, :M.SEQ].transpose(1, 2))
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


VARIANTS = {"model": M.Mixer, "prefix_scan": Prefix, "per_channel_A": PerChannelA}
FREEZABLE = ("model", "prefix_scan")    # the same function as model.py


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
    PROBE.write_text("".join(log) + f"chosen: {chosen and chosen[0]}\n")
    if chosen is None:
        raise RuntimeError("model.py refused; see probe.txt")
    name, mixer, traced = chosen
    derivation = derive_for(traced.graph, ADAM)
    return dict(traced=traced, derivation=derivation, rules=parameterize(derivation, ADAM), optimizer=ADAM,
                model=builder(mixer)(32, 1))
