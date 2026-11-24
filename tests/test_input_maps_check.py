"""`premise_checks.regular_parameter_map` reads the traced value-changing parameter maps exactly at init on the base
build: it confirms a map regular at the held constant, on the module and on the shipped model, and refutes exactly the
map whose f' vanishes at the constant the shipped executor holds (one), which is not the traced one."""
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import Rung, Unverifiable
from tensor_engine.frontend import trace
from tensor_engine.frontend import REGULAR_PARAMETER_MAP
from tensor_engine.premise_checks import regular_parameter_map
from tensor_engine.validate import ShippedModel, UserModule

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


def test_the_checked_part_carries_its_check_and_its_remainder():
    module, _ = mapped(lambda g: 1 + g, 0.0)
    assert regular_parameter_map.check == REGULAR_PARAMETER_MAP
    stated = next(s for s in module.derivation.stated if s.check == REGULAR_PARAMETER_MAP)
    assert stated.rung is Rung.CHECKABLE and stated.remainder.unverifiable is Unverifiable.TRAINING
    assert stated.remainder in module.derivation.stated


def test_a_regular_map_confirms_on_the_module_and_the_shipped_model():
    for model in mapped(lambda g: 1 + g, 0.0):
        found = regular_parameter_map(model)
        assert found.margins == {"mul": (float("inf"),)} and found.confirmed


def test_a_map_flat_at_the_executed_constant_refutes_there_only():
    """cos(g - 1) traced at g = 0 (f' = sin 1): the module holds the traced constant and confirms; the shipped
    executor holds the fixed init at one, where f' = 0, and refutes."""
    module, shipped = mapped(lambda g: torch.cos(g - 1), 0.0)
    assert regular_parameter_map(module).confirmed
    found = regular_parameter_map(shipped)
    assert found.refuted == ("mul",) and "f' = 0" in found.failures["mul"]


def test_a_graph_without_a_value_changing_map_reads_nothing():
    module, _ = mapped(lambda g: g, 1.0)
    assert REGULAR_PARAMETER_MAP not in {s.check for s in module.derivation.stated}
    found = regular_parameter_map(module)
    assert not found.margins and not found.unmeasured
