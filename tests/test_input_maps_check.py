"""A parameter read through a value-changing map executes at its traced constant (`Param.constant`): the shipped model
agrees with the module on its stored value, forward, gradient and first step. `premise_checks.regular_parameter_map`
reads the maps exactly at init on the base build: it confirms a regular map on the module and the shipped model and
refutes a graph whose recorded constant is where the map is flat."""
import math

import pytest
import torch
from torch import nn

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import Rung, Unverifiable
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import trace
from tensor_engine.frontend import REGULAR_PARAMETER_MAP
from tensor_engine.premise_checks import regular_parameter_map
from tensor_engine.primitives.base import init_start, init_value, mapped_parameter
from tensor_engine.torch_model import param_groups
from tensor_engine.torch_optim import EngineOptimizer
from tensor_engine.validate import ShippedModel, UserModule

LR, EPS, BETAS = 1e-2, 1e-8, (0.9, 0.999)
# (f, the module's init): cos(g - 1) at g = 0 has f' = sin 1, but f' = 0 at one, a gain's base constant
MAPS = {"cos(g - 1)": (lambda g: torch.cos(g - 1), 0.0), "1 + g": (lambda g: 1 + g, 0.0),
        "exp": (torch.exp, math.log(1 / 0.07)), "sigmoid": (torch.sigmoid, -0.5)}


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


def mapped(f, init: float, constant: float | None = None):
    """(the module traced and its rules, the shipped model of its derivation); ``constant``: the graph's recorded
    constant, replaced before deriving."""
    traced = trace(lambda width: Mapped(width, f, init), _example, (32, 64), {"x": "BF"})
    if constant is not None:
        traced.graph.params["gain"].constant = constant
    d = derive_for(traced.graph, ADAM)
    module = UserModule(lambda width: Mapped(width, f, init), _example, traced, d, parameterize(d, ADAM))
    return module, ShippedModel(d, ADAM)


@pytest.mark.parametrize("f, init", MAPS.values(), ids=MAPS)
def test_the_shipped_model_agrees_with_the_module(f, init):
    """The module at its rules' init and the engine model given the module's matrices: the gain's stored value, the f
    and f' the theory reads, the output, every gradient and every parameter after one `EngineOptimizer` step agree."""
    torch.manual_seed(0)
    module, _ = mapped(f, init)
    traced, rules, base = module.traced, module.rules, dict(module.traced.bases)
    user = Mapped(base["width"], f, init).double()
    traced.init_(user, rules, base)
    shipped = traced.engine_model(base, rules, module.derivation)
    user_params = dict(user.named_parameters())
    keys = {name: shipped.key(traced.engine_name(name), 0) for name in user_params}
    with torch.no_grad():
        for name, p in user_params.items():
            if name != "gain":
                shipped.params[keys[name]].copy_(p)
    assert torch.equal(shipped.params[keys["gain"]], user.gain)
    op = next(op for op in traced.graph.ops if op.value_mapped)
    g = user.gain.detach()[0].clone().requires_grad_()
    value = f(g)
    value.backward()
    read = mapped_parameter(op.attrs["parameter_map"], init_start(op, shipped.ctx))
    assert init_value(op, shipped.ctx) == read[0]
    torch.testing.assert_close(read, (value.item(), g.grad.item()), rtol=1e-12, atol=0)
    x = torch.randn(8, 16, dtype=torch.float64)
    (out,), _ = shipped(None, inputs={"x": x})
    expected = user(x)
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=0)
    (out ** 2).sum().backward()
    (expected ** 2).sum().backward()
    for name, key in keys.items():
        torch.testing.assert_close(shipped.params[key].grad, user_params[name].grad, rtol=1e-12, atol=0)
    EngineOptimizer(param_groups(shipped, LR, EPS, optimizer=ADAM, base_betas=BETAS)).step()
    EngineOptimizer(traced.param_groups(user, rules, base, LR, EPS, optimizer=ADAM, base_betas=BETAS)).step()
    for name, key in keys.items():
        torch.testing.assert_close(shipped.params[key], user_params[name], rtol=1e-12, atol=0)


def test_the_checked_part_carries_its_check_and_its_remainder():
    module, _ = mapped(lambda g: 1 + g, 0.0)
    assert regular_parameter_map.check == REGULAR_PARAMETER_MAP
    stated = next(s for s in module.derivation.stated if s.check == REGULAR_PARAMETER_MAP)
    assert stated.rung is Rung.CHECKABLE and stated.remainder.unverifiable is Unverifiable.TRAINING
    assert stated.remainder in module.derivation.stated


@pytest.mark.parametrize("f, init", MAPS.values(), ids=MAPS)
def test_a_regular_map_confirms_on_the_module_and_the_shipped_model(f, init):
    for model in mapped(f, init):
        found = regular_parameter_map(model)
        assert found.margins == {"mul": (float("inf"),)} and found.confirmed


def test_a_map_flat_at_the_recorded_constant_refutes():
    """cos(g - 1) recorded at g = 1, where f' = 0: the shipped executor holds that constant and refutes."""
    _, shipped = mapped(lambda g: torch.cos(g - 1), 0.0, constant=1.0)
    found = regular_parameter_map(shipped)
    assert found.refuted == ("mul",) and "f' = 0" in found.failures["mul"]


def test_a_map_flat_at_its_traced_constant_is_refused():
    with pytest.raises(FrontendError, match="cos of parameter 'gain' requires a nonzero f' at its initial constant"):
        mapped(torch.cos, 0.0)


def test_a_graph_without_a_value_changing_map_reads_nothing():
    module, _ = mapped(lambda g: g, 1.0)
    assert REGULAR_PARAMETER_MAP not in {s.check for s in module.derivation.stated}
    found = regular_parameter_map(module)
    assert not found.margins and not found.unmeasured
