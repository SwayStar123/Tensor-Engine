"""AX's shadow path (`tensor_engine.axes`): the frontend's trace beside AX's typed program on a clean model (its planted
wrong binding row: `tests/plants/axes.py`), and the core's index maps against torch's."""
from __future__ import annotations

import os
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import axes, trace


class Heads(nn.Module):
    """Heads split by a reshape, a crop of the positions, a concat back, scores and a softmax."""

    def __init__(self, width):
        super().__init__()
        self.qk = nn.Linear(width, 2 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        q, k = self.qk(x).chunk(2, dim=-1)
        q = q.view(b, t, 2, d // 2).transpose(1, 2)
        k = k.view(b, t, 2, d // 2).transpose(1, 2)
        k = torch.cat([k[:, :, :1], k[:, :, 1:]], dim=2)
        scores = (q @ k.transpose(-2, -1)).softmax(-1)
        return self.out((scores @ k).transpose(1, 2).reshape(b, t, d))


def _identity_transpose(prog, n, values):
    """A transpose bound as the identity: the planted wrong binding row (`tests/plants/axes.py`)."""
    rank = values[0].dim()
    prog.ix(n.name, n.args[0].name, [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)


def _shadowed(planted: bool = False) -> dict:
    """AX's verdicts on `Heads`' trace, its transpose row wrong if ``planted``."""
    rows = {"transpose": _identity_transpose} if planted else {}
    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}), mock.patch.dict(axes.BINDINGS, rows):
        os.environ.pop("TE_AXES_LOG", None)
        return trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"}).axes


def test_the_shadow_types_every_extent_of_a_clean_model_and_agrees_with_execution():
    verdict = _shadowed()
    assert verdict["disagreements"] == [] and verdict["opaque"] == {} and verdict["untyped"] == {}
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"} and verdict["verdicts"]["proved"] > 0


class Images(nn.Module):
    """A convolution stem, one op on the feature map (`mid`, a module or a function), and a 1x1 head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.out, self.mid = nn.Conv2d(3, width, 3, padding=1), nn.Conv2d(width, width, 1), mid

    def forward(self, x):
        return self.out(self.mid(torch.relu(self.inp(x))))


class Tokens(nn.Module):
    """A linear embedding, one op on the token sequence (`mid`), and a linear head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.out, self.mid = nn.Linear(6, width), nn.Linear(width, width), mid

    def forward(self, x):
        return self.out(self.mid(self.inp(x)))


class Unfolded(nn.Module):
    """A convolution stem followed by `mid`, an unfold whose output has no head."""

    def __init__(self, width, mid):
        super().__init__()
        self.inp, self.mid = nn.Conv2d(3, width, 3, padding=1), mid

    def forward(self, x):
        return self.mid(self.inp(x))


def _conv(width, **kwargs):
    return nn.Conv2d(width, width, 3, **{"padding": 1, **kwargs})


IMAGE_OPS = {        # the op `Images` applies to a (B, C, H, W) feature map
    "stride": lambda w: _conv(w, stride=2),
    "dilation": lambda w: _conv(w, dilation=2, padding=2),
    "groups": lambda w: _conv(w, groups=2),
    "depthwise": lambda w: _conv(w, groups=w),
    "same": lambda w: _conv(w, padding="same"),
    "reflect": lambda w: _conv(w, padding_mode="reflect"),
    "circular": lambda w: _conv(w, padding_mode="circular"),
    "replicate": lambda w: _conv(w, padding_mode="replicate"),
    "avg_pool": lambda w: lambda h: F.avg_pool2d(h, 2),
    "max_pool_ceil": lambda w: nn.MaxPool2d(3, 2, ceil_mode=True),
    "adaptive_1": lambda w: nn.AdaptiveAvgPool2d((1, 1)),
    "adaptive_3": lambda w: nn.AdaptiveAvgPool2d((3, 3)),
    "upsample": lambda w: nn.Upsample(scale_factor=2),
    "interpolate": lambda w: lambda h: F.interpolate(h, scale_factor=2),
}
TOKEN_OPS = {        # the op `Tokens` applies to a (B, T, W) sequence
    "negative_int": lambda h: h[:, -1][:, None] + h,
    "zeros_like": lambda h: h + torch.zeros_like(h),
    "roll": lambda h: torch.roll(h, 1, 1) + h,
    "negative_slice": lambda h: h[:, -3:],
    "tensor_index": lambda h: h[:, torch.arange(0, 5, 2)],
}
UNFOLD_OPS = {"module": lambda w: nn.Unfold(2), "functional": lambda w: lambda h: F.unfold(h, 2)}


def _clean(model, example, layout):
    with mock.patch.dict(os.environ, {"TE_AXES_SHADOW": "1"}):
        os.environ.pop("TE_AXES_LOG", None)
        return trace(model, example, (8, 16), {"x": layout}).axes


@pytest.mark.parametrize("op", [*IMAGE_OPS, *TOKEN_OPS, *UNFOLD_OPS])
def test_the_shadow_types_the_conv_pool_resample_unfold_and_index_rows(op):
    if op in IMAGE_OPS:
        model, shape, layout = lambda w: Images(w, IMAGE_OPS[op](w)), (2, 3, 8, 8), "BCHW"
    elif op in TOKEN_OPS:
        model, shape, layout = lambda w: Tokens(w, TOKEN_OPS[op]), (2, 5, 6), "BTF"
    else:
        model, shape, layout = lambda w: Unfolded(w, UNFOLD_OPS[op](w)), (2, 3, 8, 8), "BCHW"
    verdict = _clean(model, lambda m: (torch.randn(*shape),), layout)
    assert verdict["disagreements"] == [] and verdict["opaque"] == {} and verdict["untyped"] == {}
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"} and verdict["verdicts"]["proved"] > 0


@pytest.mark.parametrize("flag", ["0", None])
def test_without_the_flag_the_trace_carries_no_shadow(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("TE_AXES_SHADOW", raising=False)
    else:
        monkeypatch.setenv("TE_AXES_SHADOW", flag)
    assert trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"}).axes is None


def _witnessed(shapes, instructions, ids=()):
    """`axes.eval`'s index map on operands holding 1 + their flat index (operand k offset by 1000k; 0 a fill)."""
    operands = [1000 * k + 1 + torch.arange(torch.Size(s).numel()) for k, s in enumerate(shapes)]
    request = " ".join(["axes.eval", str(len(shapes)), *(f"{len(s)} " + " ".join(f"c {e}" for e in s) for s in shapes),
                        str(len(ids)), *map(str, ids), str(len(instructions)), *instructions])
    reply = axes.ask(request).split()
    reads = [(int(k), int(i)) for k, i in (r.split(":") for r in reply[1:] if r != "-1")]
    assert len(reply) - 1 == int(reply[0])
    values = iter(operands[k][i] for k, i in reads)
    return [0 if r == "-1" else int(next(values)) for r in reply[1:]], \
        [(1000 * k + 1 + torch.arange(torch.Size(s).numel())).reshape(s) for k, s in enumerate(shapes)]


WITNESSES = {        # torch op on the operands, its AX instructions, operand shapes, gather ids
    "permute": (lambda x: x.permute(2, 0, 1), ["perm 3 2 0 1"], [(2, 3, 4)], ()),
    "view": (lambda x: x.view(3, 4), ["radix 2 c 3 c 4"], [(2, 6)], ()),
    "expand": (lambda x: x.unsqueeze(1).expand(2, 5, 3), ["bc 1 c 5"], [(2, 3)], ()),
    "slice": (lambda x: x[:, 1:3], ["aff 1 c -1 c -2 1 1 1", "drop 2"], [(2, 5)], ()),
    "pad": (lambda x: torch.nn.functional.pad(x, (1, 2)), ["aff 1 c 1 c 2 1 1 1", "drop 2"], [(2, 3)], ()),
    "unfold": (lambda x: x.unfold(1, 3, 2), ["aff 1 c 0 c 0 2 1 3"], [(2, 7)], ()),
    "dilated": (lambda x: x[:, torch.arange(3)[:, None] * 2 + torch.arange(2)[None] * 3],
                ["aff 1 c 0 c 0 2 3 2"], [(1, 8)], ()),
    "repeat": (lambda x: x.repeat(1, 3), ["mod 1 c 12 0"], [(2, 4)], ()),
    "roll": (lambda x: torch.roll(x, 2, 1), ["mod 1 c 4 2"], [(2, 4)], ()),
    "index_select": (lambda x: x.index_select(1, torch.tensor([3, 0, 3])), ["gat 1 c 3"], [(2, 4)], (3, 0, 3)),
    "cat": (lambda a, b: torch.cat([a, b], 1), ["cat 1"], [(2, 3), (2, 2)], ()),
}


@pytest.mark.parametrize("op", sorted(WITNESSES))
def test_the_core_index_maps_read_what_torch_reads(op):
    """Lean-vs-torch boundary of `Ix.eval` (whose reads `typed_reads` proves in bounds): one case per instruction."""
    run, instructions, shapes, ids = WITNESSES[op]
    got, operands = _witnessed(shapes, instructions, ids)
    assert got == run(*operands).flatten().tolist()
