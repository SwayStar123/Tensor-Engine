"""A first step's changes read every update at its step-1 order (`validate.first_updates`, findings 2026-11-25): a
fixed-rank bottleneck's SGD step is sized by its init-scale gradient (a CLT backward sum over the fixed fan-in up's
transpose), below the training-scale one its lr is set for. The random-architecture fuzzer's fixed-rank bottleneck
buckets (#464, seeds 557 and 591), shrunk."""
from dataclasses import replace
from fractions import Fraction
from functools import cache

import torch
import torch.nn.functional as F
from torch import nn

import pytest

from tensor_engine import ADAFACTOR, ADAM, LION, SGD, Mono, crossover, derive, derive_for, parameterize, trace
from tensor_engine.exponents import mono_max
from tensor_engine.readings import reading
from tensor_engine.validate import (ERROR_RATE, SMALL_SIZES, engine_slope, first_step_reading, first_updates,
                                    module_conformance, n_tests, own_change, param_uses)
from tests.test_conformance import _TokenGate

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


def test_a_later_step_reads_the_trained_changes_and_its_class_probes_step_one():
    """Past the first step (a cumulative change over two) the change rows are the derivation's; the class probes,
    measured at step 1 in every run, read the step-1 updates (down's own change n^-1/2 below the trained one)."""
    derivation, result = _measured(steps=2, seeds=2)
    checks = {(c.quantity, c.name): c for c in result["width"]}
    ratios = result.ratios["width"]
    for name in ("down.weight", "silu"):
        assert checks["delta", name].engine == engine_slope(derivation.delta[name], "width", ratios)
    first = first_step_reading(derivation, SGD)[0]
    uses = [op.output.name for op in param_uses(derivation.graph, "down.weight")]
    step_one, trained = (engine_slope(own_change(derivation, "down.weight", "width", uses, scales), "width", ratios)
                         for scales in (first, None))
    assert checks["own", "down.weight"].engine == step_one < trained, checks["own", "down.weight"]


@pytest.mark.parametrize("optimizer", [ADAM, LION], ids=["adam", "lion"])
def test_a_scale_invariant_first_step_is_its_trained_step(optimizer):
    """A step that does not read the gradient's scale moves at its trained order from step one."""
    derivation = derive_for(_traced().graph, optimizer)
    assert first_updates(derivation, optimizer) == derivation.scales


@pytest.mark.parametrize("optimizer", [ADAM, ADAFACTOR], ids=["adam", "adafactor"])
def test_a_first_step_is_damped_by_the_executed_eps_on_a_derivation_sized_for_none(optimizer):
    """Derived without an optimizer, the eps are unsized (onset would read the training gradient, damping the gate's
    step to n^-3/2); the executed rules size them for the optimizer (`parameterize`), below the init gradient, so the
    scale-invariant first step stays undamped (a no-op)."""
    derivation = derive(trace(_TokenGate, lambda model: (torch.randn(4, 6, 16),), (32, 64), {"x": "BTF"}).graph)
    assert first_updates(derivation, optimizer) == derivation.scales


def test_a_step_one_readings_reach_probes_the_step_one_evaluation():
    """The step-1 reading's change rows come from an evaluation at the step-1 updates, whose built share of down's
    change (n^-1/2) is not the trained one: the reading carries that evaluation's assumptions and scales, so its reach
    (`Derivation.crossover_reach`) re-runs and probes that evaluation's sweep, as the evaluation's own reach does."""
    derivation = derive_for(_traced().graph, SGD)
    scales, first = first_step_reading(derivation, SGD)
    evaluated = reading(derivation, scales)
    reached = first.crossover_reach("width")
    assert reached and reached == evaluated.crossover_reach("width")
    assert all(r.direction != crossover.MIXED for found in reached.values() for r in found), reached
    assert evaluated.assumptions.propagation != derivation.assumptions.propagation
    assert (first.assumptions, first.scales, first.evaluated_factors) == (
        evaluated.assumptions, evaluated.scales, evaluated.evaluated_factors)


def _zero_up(width):
    model = Bottleneck(width)
    nn.init.zeros_(model.up.weight)
    return model


def test_a_step_one_reading_whose_forward_rows_are_not_its_evaluations_probes_its_change_rows_on_it():
    """A zero-init up is read at its grown size: the derivation's (n^-1/2) in the reading's forward rows, its step-1
    update (n^-1) in the evaluation its change rows come from. The change rows' reach is the evaluation's own (probed
    on its sweep, `Derivation.reach_on`); a row the evaluation does not give is left mixed."""
    derivation = derive_for(trace(_zero_up, EXAMPLE, (16, 32), {"x": "BF"}).graph, SGD)
    scales, first = first_step_reading(derivation, SGD)
    evaluated = reading(derivation, scales)
    assert first.forward["up.weight"] != evaluated.forward["up.weight"]
    reached = first.crossover_reach("width")
    expected = evaluated.crossover_reach("width")
    changes = {k: v for k, v in reached.items() if k[0] == "delta"}
    assert changes and changes == {k: v for k, v in expected.items() if k[0] == "delta"}
    assert any(r.direction != crossover.MIXED for found in changes.values() for r in found), changes
    # a row the evaluation does not give (planted: head's change moved) is left mixed, not read off its sweep
    moved = replace(first, delta={**first.delta, "head.weight": Mono.of(width=Fraction(5))}, reach={})
    planted = moved.crossover_reach("width")["delta", "head.weight"]
    assert planted and all(r.direction == crossover.MIXED and "not that of the evaluation probed" in r.why
                           for r in planted), planted
    # so is a row whose crossovers are not the evaluation's (planted: head's forward row given its change's crossover)
    assert first.forward["head.weight"] == evaluated.forward["head.weight"]
    claim = changes["delta", "head.weight"][0].crossover
    other = replace(first, crossovers={**first.crossovers, ("forward", "head.weight"): (claim,)}, reach={})
    planted = other.crossover_reach("width")["forward", "head.weight"]
    assert planted and all(r.direction == crossover.MIXED for r in planted), planted
