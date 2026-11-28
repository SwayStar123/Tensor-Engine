"""The executed use counts `module_conformance` verifies for SOAP and Shampoo (`validate.counted_uses`): windowed (conv)
uses counted on their output positions, a planted wrong declared count fired, a routed class's count left unverified
(its rows undetermined, as `measure`'s; under Muon too, whose first step alone reads it)."""
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import MUON, SHAMPOO, SOAP, derive_for, parameterize
from tensor_engine.coverage import coverage
from tensor_engine.frontend import trace
from tensor_engine.validate import SMALL_SIZES, counted_uses, fired, module_conformance
from tensor_engine.verification import Outcome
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


class PositionTable(nn.Module):
    """Token and learned position embeddings: the position ids recorded are the 1-D arange(T)."""

    def __init__(self, width):
        super().__init__()
        self.tok = nn.Embedding(32, width)
        self.pos = nn.Embedding(8, width)
        self.out = nn.Linear(width, 16, bias=False)

    def forward(self, idx):
        return self.out(self.tok(idx) + self.pos(torch.arange(idx.shape[1])))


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
    "position": (PositionTable, lambda m: (torch.randint(0, 32, (2, 8)),), {"idx": "BT"}, "pos.weight"),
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
    assert CASES[case][3] in counted_uses(derivation, optimizer, {}, first=False)[0]
    quantities = {c.quantity for c in result["width"]}
    assert {"delta", "own"} <= quantities
    assert fired(result["width"], SMALL_SIZES) == []


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
@pytest.mark.parametrize("case", ["mlp", "embedding", "position", "conv1d", "conv2d", "grouped", "dilated"])
def test_a_wrong_declared_count_fires(case, optimizer):
    """A derivation declaring one use more than the module executes is refused: by the optimizer contract where the
    optimizer's rank reading reads the count (its contract records the reading), else by the use-count check."""
    cls, example, axes, weight, *sizes = CASES[case]
    r = derive_for(trace(cls, example, sizes[0] if sizes else (16, 32), axes).graph, optimizer).params[weight]
    reads = optimizer.rank_reading(r.param, r.geometry) is not None
    with pytest.raises(ValueError, match="whose rank reading: " if reads else "use-count: executed .* declares"):
        _run(case, optimizer, plant=True)


def _routed(build, example, axes, ratios, optimizer=SOAP):
    traced = trace(build, example, None, {"tokens": "BT"}, axes=axes)
    derivation = derive_for(traced.graph, optimizer)
    rules = parameterize(derivation, optimizer)
    result = module_conformance(build, example, traced, derivation, rules, optimizer, seeds=2, ratios=ratios)
    return counted_uses(derivation, optimizer, {}, first=True)[1], result, coverage(derivation, rules, result, axes)


UNVERIFIED_ROW = "is not verified"
PLAIN_DELTAS = {"silu_1", "getitem_11", "getitem_12", "mul_2", "route", "add", "head.weight"}


def _undetermined(checks) -> dict:
    return {(c.quantity, c.name): c.undetermined for c in checks if c.undetermined is not None}


@pytest.mark.parametrize("optimizer", [SOAP, MUON], ids=lambda o: o.name)
def test_a_routed_class_is_left_undetermined_not_refused(optimizer):
    """SOAP's rules read the routed count; default Muon's first step alone does (its rank): either way the rows its
    update reaches are undetermined, the rest gated, and its lr cell is undetermined."""
    unverified, result, cells = _routed(lambda width: _MoE(width), TOKENS, {"width": (8, 16)}, (1, 2, 4), optimizer)
    assert set(unverified) == {"up", "down"}
    undetermined = _undetermined(result["width"])
    classes = ("embed.weight", "router.weight", "head.weight", *unverified)     # the loss is downstream: all of them
    assert undetermined.keys() == {*((q, n) for q in ("own", "update") for n in unverified),
                                   *(("delta", t) for t in (*unverified, *PLAIN_DELTAS)),
                                   *((q, cls) for q in ("step", "decay") for cls in classes)}
    assert all(UNVERIFIED_ROW in why for why in undetermined.values())
    assert not undetermined.keys() & result.unchecked["width"].keys()
    determined = [c for c in result["width"] if c.undetermined is None]
    assert {("delta", "embed.weight"), ("forward", "up"), ("init", "up"), ("param", "up")} <= {
        (c.quantity, c.name) for c in determined}
    assert fired(determined, SMALL_SIZES) == []
    assert all(cells[name]["lr"]["width"].status is Outcome.UNDETERMINED for name in unverified)


def test_a_routed_class_in_a_stack_leaves_the_streams_accumulated_change_undetermined():
    unverified, result, _ = _routed(MoEStack, TOKENS, {"width": (8, 16), "depth": (1, 2)}, {"depth": (2, 4, 8)})
    assert set(unverified) == {"blocks.0.up", "blocks.0.down"}
    undetermined = _undetermined(result["depth"])
    # a block's write reaches the stream (its change accumulates every block's), then everything that reads the stream
    stream = {("delta", t) for t in ("blocks.stream", "sigmoid", "blocks.0.router.weight", *unverified, *PLAIN_DELTAS)}
    stepped = {(q, cls) for q in ("step", "decay") for cls in ("head.weight", "embed.weight", "blocks.0.router.weight",
                                                                 *unverified)}
    assert undetermined.keys() == stream | stepped | {(q, n) for q in ("own", "update") for n in unverified}
    determined = [c for c in result["depth"] if c.undetermined is None]
    assert ("delta", "embed.weight") in {(c.quantity, c.name) for c in determined}
    assert fired(determined, SMALL_SIZES) == []


@pytest.mark.slow
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_the_zoo_gpt_with_its_position_table_runs(optimizer):
    from experiments.conformance_coverage import zoo_cases
    from tensor_engine.validate import STACK_RATIOS
    case = next(c for c in zoo_cases() if c.name == "zoo_gpt")
    traced = case.freeze()[0]
    derivation = derive_for(traced.graph, optimizer)
    result = module_conformance(case.build, case.example, traced, derivation, parameterize(derivation, optimizer),
                                optimizer, {"depth": STACK_RATIOS}, seeds=2, allow_unobservable=True)
    assert result["depth"] and fired(result["depth"], SMALL_SIZES) == []
