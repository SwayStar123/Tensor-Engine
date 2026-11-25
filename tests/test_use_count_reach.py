"""The executed use counts `module_conformance` verifies for SOAP and Shampoo (`validate.counted_uses`): windowed (conv)
uses counted on their output positions, a planted wrong declared count fired, a routed class's count left unverified."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import SHAMPOO, SOAP, derive_for, parameterize
from tensor_engine.frontend import trace
from tensor_engine.validate import SMALL_SIZES, _unverified_rows, counted_uses, fired, module_conformance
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


class DilatedConv1d(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv = nn.Conv1d(3, width, 3, padding=2, dilation=2)
        self.out = nn.Linear(width, 8)

    def forward(self, x):
        return self.out(torch.relu(self.conv(x)).transpose(1, 2))


class MoEBlock(nn.Module):
    """A top-k routed expert block with a residual (a stream block)."""
    expert, evaluate, batched, gated = _MoE.expert, _MoE.evaluate, _MoE.batched, True

    def __init__(self, width, members=4, k=2):
        super().__init__()
        self.router = nn.Linear(width, members, bias=False)
        self.up = nn.Parameter(torch.randn(members, 2 * width, width) / width ** 0.5)
        self.down = nn.Parameter(torch.randn(members, width, width) / width ** 0.5)
        self.k = k

    def forward(self, x):
        b, t, d = x.shape
        flat = x.reshape(-1, d)
        weights, members = torch.topk(torch.sigmoid(self.router(flat)), self.k, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        return x + self.batched(flat, members, weights).reshape(b, t, d)


class MoEStack(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.embed = nn.Embedding(32, width)
        self.blocks = nn.ModuleList(MoEBlock(width) for _ in range(depth))
        self.head = nn.Linear(width, 32, bias=False)

    def forward(self, tokens):
        h = self.embed(tokens)
        for block in self.blocks:
            h = block(h)
        return self.head(h)


CASES = {
    "mlp": (BiasedMLP, lambda m: (torch.randn(8, 16),), {"x": "BF"}, "a.weight"),
    "embedding": (EmbeddedMLP, lambda m: (torch.randint(0, 32, (2, 8)),), {"idx": "BT"}, "e.weight"),
    "conv1d": (Conv1dStem, lambda m: (torch.randn(2, 3, 8),), {"x": "BCT"}, "conv.weight"),
    # widths clear of the conv's fan-in 27, so its rank (min of fans and uses) does not cross over in the measured sizes
    "conv2d": (StridedConv2d, lambda m: (torch.randn(2, 3, 8, 8),), {"x": "BCHW"}, "conv.weight", (32, 64)),
    "grouped": (GroupedConv1d, lambda m: (torch.randn(2, 4, 8),), {"x": "BCT"}, "conv.weight"),
    "dilated": (DilatedConv1d, lambda m: (torch.randn(2, 3, 8),), {"x": "BCT"}, "conv.weight"),
}


def _run(case, optimizer, plant=None):
    cls, example, axes, weight, *sizes = CASES[case]
    traced = trace(cls, example, sizes[0] if sizes else (16, 32), axes)
    derivation = derive_for(traced.graph, optimizer)
    if plant:
        geometry = derivation.params[weight].geometry
        derivation.params[weight] = replace(derivation.params[weight],
                                            geometry=replace(geometry, base_uses=geometry.base_uses + 1))
    rules = parameterize(derivation, optimizer)
    return derivation, module_conformance(cls, example, traced, derivation, rules, optimizer, seeds=2)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("case", CASES)
def test_counted_uses_run_without_refusal(case, optimizer):
    derivation, result = _run(case, optimizer)
    assert CASES[case][3] in counted_uses(derivation, optimizer, {})[0]
    quantities = {c.quantity for c in result["width"]}
    assert {"delta", "own"} <= quantities
    assert fired(result["width"], SMALL_SIZES) == []


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("case", ["mlp", "embedding", "conv1d", "conv2d", "grouped", "dilated"])
def test_a_wrong_declared_count_fires(case, optimizer):
    with pytest.raises(ValueError, match="use-count: executed .* declares"):
        _run(case, optimizer, plant=True)


def _routed(build, example, layouts, axes, ratios):
    traced = trace(build, example, None, layouts, axes=axes)
    derivation = derive_for(traced.graph, SOAP)
    result = module_conformance(build, example, traced, derivation, parameterize(derivation, SOAP), SOAP, seeds=2,
                                ratios=ratios)
    unverified = counted_uses(derivation, SOAP, {})[1]
    return traced, derivation, result, unverified


@pytest.mark.parametrize("stacked", [False, True])
def test_a_routed_class_is_left_unchecked_not_refused(stacked):
    if stacked:
        args = (MoEStack, TOKENS, {"tokens": "BT"}, {"width": (8, 16), "depth": (1, 2)}, {"depth": (2, 4, 8)})
    else:
        args = (lambda width: _MoE(width), TOKENS, {"tokens": "BT"}, {"width": (8, 16)}, (1, 2, 4))
    traced, derivation, result, unverified = _routed(*args)
    axis = "depth" if stacked else "width"
    assert unverified
    rows = _unverified_rows(derivation, unverified)
    assert set(result.unchecked[axis]) >= set(rows)
    measured = {(c.quantity, c.name) for c in result[axis]}
    assert not measured & set(rows)
    assert fired(result[axis], SMALL_SIZES) == []
    quantities = {c.quantity for c in result[axis]}
    assert {"forward", "grad", "init", "param"} <= quantities
    assert ("delta", "embed.weight") in measured        # upstream of the experts: no routed update reaches it
    assert all("not verified" in rows[key] for key in rows)
    if stacked:         # the stream's change accumulates the blocks': it and what reads it are unchecked
        assert ("delta", "blocks.stream") in rows and ("step", "head.weight") in rows
