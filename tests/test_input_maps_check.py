"""`validate.regular_parameter_map` reads the traced value-changing parameter maps exactly at init on the base build:
it confirms a map regular at the held constant, on the module and on the shipped model, and refutes exactly the map
whose f' vanishes at the constant its graph holds the parameter at (`ParameterMap.constant`)."""
import copy
import math
from dataclasses import replace

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, MultiplierFree, UnitInit, derive_for, parameterize
from tensor_engine.assumptions import Rung, Unverifiable
from tensor_engine.frontend import trace
from tensor_engine.primitives.base import init_value
from tensor_engine.validate import ShippedModel, UserModule, regular_parameter_map

MAP = regular_parameter_map.checks[0]


class Mapped(nn.Module):
    """A gain read through ``f``, from a fixed init ``init``."""
    def __init__(self, width, f, init):
        super().__init__()
        self.up = nn.Linear(16, width, bias=False)
        self.gain = nn.Parameter(torch.full((width,), init))
        self.down = nn.Linear(width, 8, bias=False)
        self.f = f

    def forward(self, x):
        return self.down(self.up(x) * self.f(self.gain))


def _example(model):
    return (torch.randn(8, 16),)


def mapped(f, init: float):
    """(the module traced and its rules, the shipped model of its derivation)."""
    traced = trace(lambda width: Mapped(width, f, init), _example, (32, 64), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    module = UserModule(lambda width: Mapped(width, f, init), _example, traced, d, parameterize(d, ADAM))
    return module, ShippedModel(d, ADAM)


def held_at(f, constant: float):
    """The shipped model of `mapped`'s graph (traced at 0) holding its mapped parameter at ``constant``: a graph the
    trace refuses where f' vanishes there, which `Graph` accepts."""
    graph = copy.deepcopy(mapped(f, 0.0)[0].derivation.graph)
    for op in graph.ops:
        if op.value_mapped:
            op.attrs["parameter_map"] = replace(op.attrs["parameter_map"], constant=constant)
    return ShippedModel(derive_for(graph, ADAM), ADAM)


def test_the_checked_part_carries_its_check_and_its_remainder():
    module, _ = mapped(lambda g: 1 + g, 0.0)
    stated = next(s for s in module.derivation.stated if s.name == MAP)
    assert stated.rung is Rung.CHECKABLE and stated.remainder.unverifiable is Unverifiable.TRAINING
    assert stated.remainder in module.derivation.stated


def test_a_regular_map_confirms_on_the_module_and_the_shipped_model():
    for model in mapped(lambda g: 1 + g, 0.0):
        found = regular_parameter_map(model)
        assert found.margins == {"mul": (float("inf"),)} and found.confirmed


def test_a_map_flat_at_its_held_constant_refutes_there_only():
    """cos(g - 1) traced at g = 0 (f' = sin 1) confirms on the module and the shipped model; held at one, where
    f' = 0, it refutes."""
    assert all(regular_parameter_map(model).confirmed for model in mapped(lambda g: torch.cos(g - 1), 0.0))
    found = regular_parameter_map(held_at(lambda g: torch.cos(g - 1), 1.0))
    assert found.refuted == ("mul",) and found.failures["mul"] == "f = 1, f' = 0 at its constant 1"


@pytest.mark.parametrize("gauge", [MultiplierFree(), UnitInit()], ids=["multiplier-free", "unit"])
def test_the_module_and_the_shipped_model_hold_a_mapped_constant_at_its_traced_value(gauge):
    """cos(g - 1) traced at g = 1/2: the rules' init, the shipped executor and the derivation's reads (`init_value`)
    all hold g at 1/2, under a unit gauge too (no multiplier can carry a mapped constant), so nothing reads it as
    kept by the module alone."""
    build = lambda width: Mapped(width, lambda g: torch.cos(g - 1), 0.5)      # noqa: E731
    traced = trace(build, _example, (32, 64), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    rules = parameterize(d, ADAM, gauge)
    module = build(traced.bases["width"])
    traced.init_(module, rules, dict(traced.bases))
    (op,) = [op for op in d.graph.ops if op.value_mapped]
    held = [stored for stored, _ in ShippedModel(d, ADAM).parameters([op], 0)[op]] + [module.gain.detach()]
    assert [sorted(set(stored.reshape(-1).tolist())) for stored in held] == [[0.5]] * len(held)
    executed = traced.engine_model(dict(traced.bases), rules, d, seq_len=1)
    assert init_value(op, executed.ctx) == pytest.approx(math.cos(-0.5)) and "gain" not in traced.kept_init()


def test_a_graph_without_a_value_changing_map_reads_nothing():
    module, _ = mapped(lambda g: g, 1.0)
    assert MAP not in {s.name for s in module.derivation.stated}
    found = regular_parameter_map(module)
    assert not found.margins and not found.unmeasured
