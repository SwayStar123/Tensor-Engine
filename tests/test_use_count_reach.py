"""The executed use counts `module_conformance` verifies for SOAP and Shampoo (`validate.counted_uses`): windowed (conv)
uses counted on their output positions, a planted wrong declared count fired, a routed class's count left unverified."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import SHAMPOO, SOAP, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import counted_uses, module_conformance
from tests.test_frontend_moe import TOKENS, _MoE

OPTIMIZERS = [pytest.param(SOAP, id="soap"), pytest.param(SHAMPOO, id="shampoo")]


class BiasedMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.a = nn.Linear(16, width)
        self.b = nn.Linear(width, 8)

    def forward(self, x):
        return self.b(torch.relu(self.a(x)))


class EmbeddedMLP(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.e = nn.Embedding(32, width)
        self.b = nn.Linear(width, 8)

    def forward(self, idx):
        return self.b(torch.relu(self.e(idx)))


class Conv1dStem(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(3, width, 3, padding=1)
        self.out = nn.Linear(width, 8)

    def forward(self, x):
        return self.out(torch.relu(self.conv(x)).transpose(1, 2))


class StridedConv2d(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, stride=2, padding=1)
        self.out = nn.Linear(width, 8)

    def forward(self, x):
        return self.out(torch.relu(self.conv(x)).mean((2, 3)))


class GroupedConv1d(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(4, width, 3, padding=1, groups=2)
        self.out = nn.Linear(width, 8)

    def forward(self, x):
        return self.out(torch.relu(self.conv(x)).transpose(1, 2))


CASES = {
    "mlp": (BiasedMLP, lambda m: (torch.randn(8, 16),), {"x": "BF"}, "a.weight"),
    "embedding": (EmbeddedMLP, lambda m: (torch.randint(0, 32, (2, 8)),), {"idx": "BT"}, "e.weight"),
    "conv1d": (Conv1dStem, lambda m: (torch.randn(2, 3, 8),), {"x": "BCT"}, "conv.weight"),
    "conv2d": (StridedConv2d, lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"}, "conv.weight"),
    "grouped": (GroupedConv1d, lambda m: (torch.randn(2, 4, 8),), {"x": "BCT"}, "conv.weight"),
}


def _run(case, optimizer, plant=None):
    cls, example, axes, weight = CASES[case]
    traced = trace(cls, example, (16, 32), axes)
    derivation = derive_for(traced.graph, optimizer)
    if plant:
        geometry = derivation.params[weight].geometry
        derivation.params[weight] = replace(derivation.params[weight],
                                            geometry=replace(geometry, base_uses=geometry.base_uses + 1))
    rules = parameterize(derivation, optimizer)
    return derivation, module_conformance(cls, example, traced, derivation, rules, optimizer, seeds=1)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("case", CASES)
def test_counted_uses_run_without_refusal(case, optimizer):
    derivation, result = _run(case, optimizer)
    assert CASES[case][3] in counted_uses(derivation, optimizer, {})[0]
    assert any(q == "delta" for q, _ in {(c.quantity, c.name) for c in result["width"]})
    assert any(c.quantity == "own" for c in result["width"])


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("case", ["mlp", "embedding", "conv1d", "conv2d"])
def test_a_wrong_declared_count_fires(case, optimizer):
    with pytest.raises(ValueError, match="use-count: executed .* declares"):
        _run(case, optimizer, plant=True)


def test_a_routed_class_is_left_unchecked_not_refused():
    traced = trace(lambda width: _MoE(width), TOKENS, (8, 16), {"tokens": "BT"})
    derivation = derive_for(traced.graph, SOAP)
    counted, unverified = counted_uses(derivation, SOAP, {})
    assert unverified and not set(unverified) & set(counted)
    result = module_conformance(lambda width: _MoE(width), TOKENS, traced, derivation, parameterize(derivation, SOAP),
                                SOAP, seeds=1)
    why = result.unchecked["width"]
    for name in unverified:
        assert "routing share" in why["own", name]
        assert ("own", name) not in {(c.quantity, c.name) for c in result["width"]}
    quantities = {c.quantity for c in result["width"]}
    assert {"forward", "grad", "init", "param"} <= quantities
