"""A first step's changes read every update at its step-1 order (`validate.first_updates`, findings 2026-11-25): a
fixed-rank bottleneck's SGD step is sized by its init-scale gradient (a CLT backward sum over the fixed fan-in up's
transpose), below the training-scale one its lr is set for. The random-architecture fuzzer's fixed-rank bottleneck
buckets (#464, seeds 557 and 591), shrunk."""
from dataclasses import replace
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

import pytest

from tensor_engine import ADAFACTOR, ADAM, LION, SGD, derive, derive_for, parameterize, trace
from tensor_engine.exponents import mono_max
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, engine_slope, first_step_reading, first_updates,
                                    module_conformance, n_tests)

SEEDS = 32
RATIOS = (1, 2, 4, 8)
RANK = 4


class Bottleneck(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed, self.head = nn.Linear(12, width, bias=False), nn.Linear(width, 8, bias=False)
        self.down, self.up = nn.Linear(width, RANK, bias=False), nn.Linear(RANK, width, bias=False)

    def forward(self, x):
        x = self.embed(x)
        return self.head(x + self.up(F.silu(self.down(F.rms_norm(x, (x.shape[-1],))))))


EXAMPLE = lambda model: (torch.randn(4, 12),)  # noqa: E731


@cache
def _traced():
    return trace(Bottleneck, EXAMPLE, (16, 32), {"x": "BF"})


@cache
def _measured(steps=1, seeds=SEEDS):
    derivation = derive_for(_traced().graph, SGD)
    result = module_conformance(Bottleneck, EXAMPLE, _traced(), derivation, parameterize(derivation, SGD), SGD,
                                ratios=RATIOS, seeds=seeds, steps=steps)
    return derivation, result


def test_a_first_step_reads_the_bottlenecks_changes_at_their_step_one_updates():
    """The rank-4 code's change (down's output, silu) is read at the step-1 updates and conforms; read at the
    training-scale updates it fails. A class row reads the loss inputs' step-1 changes."""
    derivation, result = _measured()
    first = first_step_reading(derivation, SGD)[1]
    checks = {(c.quantity, c.name): c for c in result["width"]}
    level = ERROR_RATE / n_tests(result["width"])
    ratios = result.ratios["width"]
    for name in ("down.weight", "silu"):
        check = checks["delta", name]
        step_one, trained = (engine_slope(d.delta[name], "width", ratios) for d in (first, derivation))
        assert check.engine == step_one < trained, check
        assert check.failure(SMALL_SIZES, level) is None, check
        assert replace(check, engine=trained, bound=None, floor=None).failure(SMALL_SIZES, level) is not None, check
    for check in (c for c in result["width"] if c.quantity == "step"):
        loss = mono_max([first.delta[t.name] for t in derivation.graph.loss_inputs])
        assert check.engine == engine_slope(loss, "width", ratios), check


def test_a_later_step_reads_the_trained_changes():
    """Past the first step (a cumulative change over two) the change rows are the derivation's."""
    derivation, result = _measured(steps=2, seeds=2)
    checks = {(c.quantity, c.name): c for c in result["width"]}
    for name in ("down.weight", "silu"):
        assert checks["delta", name].engine == engine_slope(derivation.delta[name], "width", result.ratios["width"])


@pytest.mark.parametrize("optimizer", [ADAM, LION], ids=["adam", "lion"])
def test_a_scale_invariant_first_step_is_its_trained_step(optimizer):
    """A step that does not read the gradient's scale moves at its trained order from step one."""
    derivation = derive_for(_traced().graph, optimizer)
    assert first_updates(derivation, optimizer) == derivation.scales


class TokenGate(nn.Module):
    """A per-token gate: its map's gradient at init sits below its trained one (n^-1/2 against 1)."""

    def __init__(self, width):
        super().__init__()
        self.fc, self.gate = nn.Linear(16, width, bias=False), nn.Linear(width, 1, bias=False)
        self.head = nn.Linear(width, 4, bias=False)

    def forward(self, x):
        h = torch.tanh(self.fc(x))
        return self.head(h * torch.sigmoid(self.gate(h)))


@pytest.mark.parametrize("optimizer", [ADAM, ADAFACTOR], ids=["adam", "adafactor"])
def test_a_first_step_is_damped_by_the_executed_eps_on_a_derivation_sized_for_none(optimizer):
    """Derived without an optimizer, the eps are unsized (onset would read the training gradient, damping the gate's
    step to n^-3/2); the executed rules size them for the optimizer (`parameterize`), below the init gradient, so the
    scale-invariant first step stays undamped (a no-op)."""
    derivation = derive(trace(TokenGate, lambda model: (torch.randn(4, 6, 16),), (32, 64), {"x": "BTF"}).graph)
    assert first_updates(derivation, optimizer) == derivation.scales
