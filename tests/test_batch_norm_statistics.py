"""Statistics over the batch (BatchNorm in training, an l2 norm over the batch): the derivation states the examples'
coupling exactly where a norm's statistic sums over the batch, the batch rules carry it, the constants that read the
statistic refuse, and the width exponents hold on the user's module (`validate.module_conformance`)."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from tensor_engine import ADAM, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import BATCH_COUPLED_STATISTICS
from tensor_engine.exponents import Mono
from tensor_engine.frontend import trace
from tensor_engine.graph import Reduction
from tensor_engine.primitives import of
from tensor_engine.primitives.base import Primitive
from tensor_engine.step_constants import step_constants
from tensor_engine.torch_model import GraphModel, Shape
from tensor_engine.torch_ops import norm
from tests.slope_null import band, lowered, slopes


class MLP(nn.Module):
    def __init__(self, width, norm=nn.BatchNorm1d):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.bn = norm(width)
        self.mid = nn.Linear(width, width, bias=False)
        self.bn2 = norm(width)
        self.down = nn.Linear(width, 8, bias=False)

    def forward(self, x):
        return self.down(torch.relu(self.bn2(self.mid(torch.relu(self.bn(self.up(x)))))))


class BatchL2(MLP):
    def forward(self, x):
        return self.down(F.normalize(self.up(x), dim=0))


class CNN(nn.Module):
    def __init__(self, width, norm=nn.BatchNorm2d):
        super().__init__()
        self.conv = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn = norm(width)
        self.mid = nn.Conv2d(width, width, 3, padding=1, bias=False)
        self.bn2 = norm(width)
        self.fc = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        return self.fc(torch.relu(self.bn2(self.mid(torch.relu(self.bn(self.conv(x)))))).mean((2, 3)))


def _rows(batch):
    return lambda model: (torch.randn(batch, 16, generator=torch.Generator().manual_seed(0)),)


def _images(batch):
    return lambda model: (torch.randn(batch, 3, 4, 4, generator=torch.Generator().manual_seed(0)),)


CASES = {
    "batch_norm_1d": (MLP, _rows(8), "BF", True),
    "batch_norm_2d": (CNN, _images(2), "BCHW", True),
    "l2_over_batch": (BatchL2, _rows(8), "BF", True),
    "batch_norm_eval": (lambda width: MLP(width).eval(), _rows(8), "BF", False),
    "layer_norm": (lambda width: MLP(width, nn.LayerNorm), _rows(8), "BF", False),
    "group_norm": (lambda width: CNN(width, lambda c: nn.GroupNorm(2, c)), _images(2), "BCHW", False),
}
"""name -> (build, example, layout, whether a statistic sums over the batch)."""


def _derived(build, example, layout, widths=(16, 32)):
    traced = trace(build, example, widths, {"x": layout})
    return traced, derive_for(traced.graph, ADAM)


@pytest.mark.parametrize("case", CASES)
def test_coupling_is_stated_exactly_for_statistics_over_the_batch(case):
    """The statement is in `Derivation.stated`, on a batch-statistics norm's gains and on every batch rule exactly when
    a norm's statistic sums over the batch: BatchNorm in training, an l2 norm over the batch; not eval BatchNorm (a
    loaded affine map), LayerNorm or GroupNorm (statistics within one example)."""
    build, example, layout, coupled = CASES[case]
    traced, d = _derived(build, example, layout)
    assert (BATCH_COUPLED_STATISTICS in d.stated) is coupled
    gains = [op.param.name for op in traced.graph.ops if op.kind == "norm" and op.param is not None]
    assert all((BATCH_COUPLED_STATISTICS in d.param_stated[name]) is coupled for name in gains)
    rules = parameterize(d, ADAM, training=TrainingScale.weak_force())
    assert rules and all((BATCH_COUPLED_STATISTICS in rule.assumes) is coupled for rule in rules.values())
    without = {name for name, rule in parameterize(d, ADAM).items() if BATCH_COUPLED_STATISTICS in rule.assumes}
    assert without == (set(gains) if coupled else set())       # without batch rules: the gains its rules read


@pytest.mark.parametrize("case", CASES)
def test_coupling_is_stated_by_the_base_primitive_from_any_batch_reduction(case):
    """The base `Primitive.stated`, which every primitive inherits, states the coupling for an op exactly when one of
    its attributes is a `Reduction` over the batch, whatever the op's kind."""
    traced, _ = _derived(*CASES[case][:3])
    for op in traced.graph.ops:
        coupled = any(isinstance(v, Reduction) and v.couples_examples for v in op.attrs.values())
        assert (BATCH_COUPLED_STATISTICS in Primitive.stated(of(op), op)) is coupled, op.output.name
        assert (BATCH_COUPLED_STATISTICS in of(op).stated(op)) is coupled, op.output.name
    assert any(BATCH_COUPLED_STATISTICS in of(op).stated(op) for op in traced.graph.ops) is CASES[case][3]


def test_constants_reading_a_batch_statistic_refuse():
    """The init moment prediction and the first-step constants read a norm's statistic as one over its trailing
    features: over the batch they refuse."""
    traced, d = _derived(*CASES["batch_norm_1d"][:3])
    rules = parameterize(d, ADAM)
    base = {name: size for name, size in traced.base_sizes.items() if name in traced.graph.dims}
    model = GraphModel(traced.graph, d, rules, Shape(base, traced.ratios({"width": 32}), {}), {}).double()
    with pytest.raises(NotImplementedError, match="reduces executed axes"):
        model.predicted_rms(1)
    with pytest.raises(NotImplementedError, match="reduces executed axes"):
        step_constants(model, ADAM, batch=8, seq_len=1)


def test_single_group_norm_executes_as_group_norm():
    """One group (a channel axis inside the reduction) is GroupNorm's statistic with a per-channel gain, not
    BatchNorm's: `torch_ops.norm` matches `F.group_norm`, and a `GroupNorm(1, C)` module traces (its graph check)."""
    x, gain = torch.randn(2, 6, 3, 3, dtype=torch.float64), torch.randn(6, dtype=torch.float64)
    assert torch.allclose(norm(x, (1, 2, 3), gain, eps=1e-5, kind="layer", channel_axis=1),
                          F.group_norm(x, 1, gain, eps=1e-5))
    _derived(lambda width: CNN(width, lambda c: nn.GroupNorm(1, c)), _images(2), "BCHW")


@pytest.mark.parametrize("case", ["batch_norm_1d", "batch_norm_eval"])
def test_measurement_holds_the_traced_mode(case):
    """A module whose mode selects its traced function keeps that mode whatever mode the measurement sets."""
    build, example, layout, coupled = CASES[case]
    traced, _ = _derived(build, example, layout)
    for mode in (True, False):
        model = build(16).train(mode)
        traced.hold_modes(model)
        assert (model.bn.training, model.bn2.training, model.up.training) == (coupled, coupled, mode)


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.f, self.bn = nn.Linear(width, width, bias=False), nn.BatchNorm1d(width)

    def forward(self, x):
        return x + self.bn(self.f(x))


class Stack(nn.Module):
    """A depth stack of BatchNorm residual blocks."""
    def __init__(self, width, depth):
        super().__init__()
        self.up, self.down = nn.Linear(16, width, bias=False), nn.Linear(width, 8, bias=False)
        self.blocks = nn.ModuleList(Residual(width) for _ in range(depth))

    def forward(self, x):
        x = self.up(x)
        for block in self.blocks:
            x = block(x)
        return self.down(x)


def test_a_depth_stack_states_the_coupling_and_holds_every_block():
    """Stacked blocks (traced along width and depth): the coupling is stated on the stacked gains, and every block of
    a deeper build, not only the traced one, is held in the traced mode."""
    traced = trace(Stack, _rows(8), None, {"x": "BF"}, axes={"width": (16, 32), "depth": (1, 2)})
    d = derive_for(traced.graph, ADAM)
    gains = [op.param.name for op in traced.graph.ops if op.kind == "norm" and op.param is not None]
    assert gains and all(BATCH_COUPLED_STATISTICS in d.param_stated[name] for name in gains)
    model = Stack(16, 3).eval()
    traced.hold_modes(model)
    assert [block.bn.training for block in model.blocks] == [True] * 3 and not model.up.training


def _slopes(case, base, *, wrong=None):
    """`slopes` at ratios (1, 2, 4) of ``base`` in float64; ``wrong``: a parameter whose lr is n times the rule's."""
    build, example, layout, _ = CASES[case]
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        traced, d = _derived(build, example, layout, (base, 2 * base))
        rules = parameterize(d, ADAM)
        if wrong is not None:
            rules[wrong] = replace(rules[wrong], lr=rules[wrong].lr + Mono.of(width=1))
        found, hidden = slopes(build, example, traced, d, rules, ADAM, seeds=1, sets=6, allow_unobservable=True)
        assert hidden == lowered("bn.weight", "bn2.weight")
        return traced, found
    finally:
        torch.set_default_dtype(previous)


def _offsets(measured, keys=None) -> dict:
    """{(quantity, tensor): (measured slope - engine exponent, its band)} of the derived (non-input) tensors."""
    return {key: (values.mean() - float(engine), band(values)) for key, (engine, values) in measured.items()
            if keys is None or key in keys}


@pytest.mark.parametrize("case, base", [("batch_norm_1d", 512), ("batch_norm_2d", 64)])
def test_width_slopes_match_the_engine_under_batch_statistics(case, base):
    """Forward, gradient and one-step change slopes along width of every derived tensor (the norms' and weights'
    outputs, the weights' gradients) lie in the calibrated null band of the engine's exponents. A slope outside it
    must be a finite-width bias: its offset shrinks from a quarter of the widths and stays below 1/4, half the
    nearest competing exponent (the MLP readout's change: its W dh part, init n^-1, is a relative n^-1/2 term)."""
    traced, measured = _slopes(case, base)
    inputs = {t.name for t in traced.graph.tensors.values() if t.producer is None}
    offsets = _offsets({key: value for key, value in measured.items() if key[1] not in inputs})
    assert {("delta", "bn.bias"), ("grad", "bn2.bias"), ("param", "mid.weight"),
            ("delta", "mid.weight")} <= set(offsets)
    misses = {key: value for key, value in offsets.items() if abs(value[0]) > value[1]}
    if misses:
        smaller = _offsets(_slopes(case, base // 4)[1], misses)
        assert all(abs(smaller[key][0]) > abs(offset) and abs(offset) + spread < 1 / 4
                   for key, (offset, spread) in misses.items()), (misses, smaller)


@pytest.mark.parametrize("case, base", [("batch_norm_1d", 32), ("batch_norm_2d", 16)])
def test_a_wrong_lr_exponent_is_detected(case, base):
    """The hidden weight stepped at n^0 instead of its n^-1 moves its output with slope near 1, outside the band."""
    _, measured = _slopes(case, base, wrong="mid.weight")
    engine, values = measured["delta", "mid.weight"]
    # outside the band, and past halfway to the wrong exponent (engine + 1): the detector reads the error, not noise
    assert values.mean() - float(engine) > 0.5 > band(values)
