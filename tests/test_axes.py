"""AX's shadow path (`tensor_engine.axes`): the frontend's trace beside AX's typed program, on a clean model and on a
planted wrong binding row it must catch."""
from __future__ import annotations

import pytest
import torch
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


def _traced(monkeypatch):
    monkeypatch.setenv("TE_AXES_SHADOW", "1")
    monkeypatch.delenv("TE_AXES_LOG", raising=False)
    return trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"})


def test_the_shadow_types_every_extent_of_a_clean_model_and_agrees_with_execution(monkeypatch):
    verdict = _traced(monkeypatch).axes
    assert verdict["disagreements"] == [] and verdict["opaque"] == {} and verdict["untyped"] == {}
    assert set(verdict["verdicts"]) <= {"proved", "checked", "leaf"} and verdict["verdicts"]["proved"] > 0


def test_the_shadow_catches_a_wrong_binding_row(monkeypatch):
    def swapped_back(prog, n, values):      # a transpose bound as the identity: the planted fault
        rank = values[0].dim()
        prog.ix(n.name, n.args[0].name, [f"perm {rank} {' '.join(map(str, range(rank)))}"], values)
    monkeypatch.setitem(axes.BINDINGS, "transpose", swapped_back)
    verdict = _traced(monkeypatch).axes
    assert {d[0].split("[")[0] for d in verdict["disagreements"] if d[1] == "execution"} >= {"transpose"}, verdict


@pytest.mark.parametrize("flag", ["0", None])
def test_without_the_flag_the_trace_carries_no_shadow(monkeypatch, flag):
    if flag is None:
        monkeypatch.delenv("TE_AXES_SHADOW", raising=False)
    else:
        monkeypatch.setenv("TE_AXES_SHADOW", flag)
    assert trace(Heads, lambda m: (torch.randn(2, 5, m.out.in_features),), (8, 16), {"x": "BTF"}).axes is None
