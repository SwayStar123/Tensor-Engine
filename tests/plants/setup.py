"""Planted faults of the setup path: the runtime (`setup_runtime`), its plan (`setup_plan`), Traced's refusal of moved
numeric constants, the stock optimizer class, a crossover's axes and a setting read back per build."""
from __future__ import annotations

from fractions import Fraction

import torch
from torch import nn
from torch.nn.utils import parametrize

from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.assumptions import DECAY_EQUILIBRIUM
from tensor_engine.calculus import LION, SGD
from tensor_engine.errors import FrontendError, UnsupportedMeasurementError
from tensor_engine.parameterization import PastCrossover, coefficient_premises
from tensor_engine.read_log import Reads
from tensor_engine.setup_runtime import apply_multipliers, init_, orthogonal_, parameters
from tensor_engine.setup_runtime import param_groups as param_groups_of
from tensor_engine.torch_bridge import param_groups
from tests.plants import Plant, guards
from tests.plants.render import _alias_generated, _generated, _marked
from tests.setup_cases import CASES, rules_case, traced_case


def _initialised(value: float):
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    return init_(model, [("weight", "rescaled", 1.0)])


class _Split(nn.Module):
    """A parametrization with two originals (`right_inverse` returns two tensors)."""

    def forward(self, a, b):
        return a + b

    def right_inverse(self, x):
        return x / 2, x / 2


def _listed(split: bool):
    model = nn.Linear(2, 2)
    if split:
        parametrize.register_parametrization(model, "weight", _Split())
    return parameters(model)


def _applied(case: str):
    """``case``: "twice" (set up once already), "ghost" (a factor naming no module), "foreign" (a parametrization of
    the user's own registered), or "clean"."""
    model = nn.Sequential(nn.Linear(2, 2))
    if case == "twice":
        apply_multipliers(model, {"0.weight": 2.0}, {})
    if case == "foreign":
        parametrize.register_parametrization(model[0], "weight", nn.Identity())
    return apply_multipliers(model, {"0.weight": 2.0}, {"ghost": 2.0} if case == "ghost" else {})


def _numeric(depth: int):
    """Traced setup of the mHC model at ``depth`` (its Sinkhorn eps moves with depth)."""
    scale = {"width": 32, "depth": depth}
    return traced_case("numeric").init_(CASES["numeric"][0](scale), rules_case("numeric"), scale)


def _stock(optimizer, decay=None):
    d = derive_for(traced_case("mlp").graph, optimizer)
    traced, scale = traced_case("mlp"), CASES["mlp"][3]
    return param_groups(dict(CASES["mlp"][0](scale).named_parameters()), parameterize(d, optimizer),
                        traced.ratios(scale), 1e-2, 1e-8, base_betas=(0.9, 0.99), base_weight_decay=decay,
                        engine_name=traced.engine_name)


CROSSOVER = PastCrossover(("lr",), "t", "width", "past", 4.0, "eps-free", Fraction(0),
                          (("width", Fraction(1)), ("depth", Fraction(1))))


class _Held(nn.Module):
    eps = property(lambda self: 1e-5)       # behind a property: no value the read log can hold to its law


def _read_back(module: nn.Module):
    """The base build's reading ``m.eps`` read back in a build holding ``module`` at ``m``."""
    return Reads().value("setting", "m", "eps", 0, [{"m": module}])


PLANTS = {
    "tensor_engine.setup_runtime:init_": guards(_initialised, (1.0,), [(0.0,)]),
    "tensor_engine.setup_runtime:parameters": guards(_listed, (False,), [(True,)]),
    "tensor_engine.setup_runtime:_named": guards(lambda name: param_groups_of(nn.Linear(2, 2), [{"name": name}]),
                                                 ("weight",), [("ghost",)]),
    "tensor_engine.setup_runtime:orthogonal_": guards(lambda members: orthogonal_(torch.zeros(3, 4), 1.0, members, 1),
                                                      (1,), [(5,)]),
    "tensor_engine.setup_runtime:apply_multipliers": guards(_applied, ("clean",), [("twice",), ("ghost",),
                                                                                    ("foreign",)]),
    "tensor_engine.setup_plan:_owners": (
        Plant(lambda: _generated(premises={}), _generated, raises=ValueError),
        Plant(lambda: _generated(premises=coefficient_premises(_marked()[1]) | {"wte.weight": (DECAY_EQUILIBRIUM,)}),
              _generated, raises=ValueError),
        Plant(lambda: _alias_generated((DECAY_EQUILIBRIUM,)), _alias_generated, raises=ValueError)),
    "tensor_engine.frontend:Traced._plan": guards(_numeric, (1,), [(3,)], raises=FrontendError),
    "tensor_engine.torch_bridge:_stock": guards(_stock, (ADAM, 0.1), [(LION,), (SGD, 0.1)],
                                                raises=UnsupportedMeasurementError),
    "tensor_engine.parameterization:PastCrossover.excludes": guards(CROSSOVER.excludes, ({"width": 8, "depth": 1},),
                                                                     [({"width": 8},)]),
    "tensor_engine.read_log:Reads.value": guards(_read_back, (nn.LayerNorm(4),), [(_Held(),)], raises=FrontendError),
}
