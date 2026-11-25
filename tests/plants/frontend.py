"""Planted faults of the frontend's checks: the traced graph against the model and builds it was traced from."""
from __future__ import annotations

import functools
import threading
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from tensor_engine import ADAM, Mono, derive, parameterize
from tensor_engine.errors import FrontendError
from tensor_engine.frontend import Axis, _Builder, _data_dependent_branch, checked_key_count, trace
from tensor_engine.model_zoo.torch_models import MLP
from tensor_engine.parameterization import UnitInit
from tensor_engine.torch_model import GraphModel
from tests.plants import Plant
from tests.test_codegen import FrozenHidden, MappedGain, mapped_setup
from tests.test_embedding_max_norm import TOKENS as TABLE_TOKENS, Table, _trace as _table_trace
from tests.test_frontend import SCENARIOS, MaybeUnused, _tabled
from tests.test_frontend_refusals import TOKENS, _Stacked
from tests.test_frontend_third_build import _trace as _hidden_trace
from tests.test_generality_audit_frontend import TOKENS as PAIRED_TOKENS, _TiedNorms


class _Unconvertible(MLP):
    """An MLP holding what the float64 graph check cannot copy or convert (``what``), read by no op."""
    def __init__(self, width, what=None):
        super().__init__(width)
        if what == "lock":
            self.lock = threading.Lock()
        elif what == "integer parameter":
            self.count = nn.Parameter(torch.zeros(3, dtype=torch.long), requires_grad=False)
        elif what == "complex buffer":
            self.register_buffer("phase", torch.zeros(3, dtype=torch.complex64))



class _TwoInputs(MLP):
    def forward(self, x, z):
        return super().forward(x)


def _mlp(what=None):
    return trace(lambda width: _Unconvertible(width, what), lambda m: (torch.randn(2, 32),), (16, 32), {"x": "BF"})


def _complex_input():
    """A second input, complex, that the forward does not read."""
    return trace(_TwoInputs, lambda m: (torch.randn(2, 32), torch.zeros(2, dtype=torch.complex64)), (16, 32),
                 {"x": "BF", "z": "B"})


def _doubled_executor():
    """The trace with the engine executor's output doubled (`GraphModel.forward`)."""
    original = GraphModel.forward

    def doubled(self, *args, **kwargs):
        outputs, recorded = original(self, *args, **kwargs)
        return [outputs[0] * 2], recorded

    with mock.patch.object(GraphModel, "forward", doubled):
        return _mlp()


GRAPH_CHECK_FAULTS = (_doubled_executor, lambda: _mlp("lock"), lambda: _mlp("integer parameter"),
                      lambda: _mlp("complex buffer"), _complex_input)


def _forward_without_inputs():
    """An example with one more input than the module's forward takes."""
    return trace(MLP, lambda m: (torch.randn(2, 32), torch.randn(2, 32)), (16, 32), {"x": "BF"})


@functools.cache
def _unused_rules():
    traced = trace(MaybeUnused, lambda m: (torch.randn(4, 16),), (32, 64), {"x": "BF"}, check=False)
    return traced, parameterize(derive(traced.graph), ADAM)


def _unused_plan(build):
    traced, rules = _unused_rules()
    return traced.init_plan(build(), rules, {"width": 128})


@functools.cache
def _stacked_rules():
    traced = _stacked(1)
    return traced, parameterize(derive(traced.graph), ADAM)


def _stacked_plan(blocks: int):
    traced, rules = _stacked_rules()
    return traced.init_plan(_Stacked(8, blocks), rules, {"width": 8, "depth": 1})


@functools.cache
def _frozen(pretrained: bool):
    traced = trace(FrozenHidden, lambda m: (torch.randn(2, 8),), (16, 32), {"x": "BF"}, pretrained=pretrained,
                   check=False)
    d = derive(traced.graph)
    return traced, d, parameterize(d, ADAM, gauge=UnitInit())


def _multipliers(pretrained: bool):
    traced, d, rules = _frozen(pretrained)
    return traced.parameter_multipliers(FrozenHidden(64), rules, traced.ratios({"width": 64}), d, 1)


def _mapped_multipliers():
    """A non-unit multiplier on ``g``, read through exp (a value-changing map)."""
    traced, _, rules = mapped_setup()
    rules = {**rules, "g": replace(rules["g"], multiplier=Mono.of(width=-1))}
    return traced.parameter_multipliers(MappedGain(64), rules, traced.ratios({"width": 64}))


def _balled_multipliers():
    """A unit gauge's multiplier on a max_norm table."""
    traced, _ = _table_trace(max_norm=0.5)
    d = derive(traced.graph, init={"embed.weight": Mono.of(width=Fraction(-1, 2))})
    return traced.parameter_multipliers(Table(64, max_norm=0.5), parameterize(d, ADAM, gauge=UnitInit()),
                                        traced.ratios({"width": 64}), d, TABLE_TOKENS.shape[1])


def _families(keys: list[str]):
    return trace(_tabled(keys), lambda _: (torch.randn(2, 3, 4),), (8, 16), {"x": "BTF"}, check=False)


def _tied(tied):
    return trace(lambda width: _TiedNorms(width, tied), PAIRED_TOKENS, (16, 32), {"x": "BTF"}, check=False)


def _stacked(n: int, stacks=None, inner: int = 0):
    return trace(lambda width: _Stacked(width, n, inner), TOKENS, (8, 16), {"x": "BTF"},
                 stacks=stacks or {"blocks": "depth"}, check=False)


class _Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 3)

    def forward(self, x):
        return x + self.proj(x)


# how a build of residual blocks returns: sequential stacking, and faults of it
RETURNS = {
    "sequential": lambda m, x: m.blocks(x),
    "scaled by the depth": lambda m, x: m.blocks(x) * len(m.blocks),
    "only the first block": lambda m, x: m.blocks[0](x),
    "every block on the input": lambda m, x: [block(x) for block in m.blocks][-1],
    "branching on the input's shape": lambda m, x: m.blocks(x) if x.shape[1] > 1 else x,
}


class _Sequential(nn.Module):
    def __init__(self, depth, how):
        super().__init__()
        self.blocks = nn.Sequential(*(_Residual() for _ in range(depth)))
        self.how = how

    def forward(self, x):
        return RETURNS[self.how](self, x)


def _connected(how: str):
    return trace(lambda depth: _Sequential(depth, how), lambda _: (torch.randn(2, 3, 3),), None, {"x": "BTF"},
                 axes={"depth": (1, 2)}, check=False)


def _key_count(key_sizes: tuple):
    """Query and key position axes without an input lineage, at query extents (4, 4, 4)."""
    return checked_key_count(SimpleNamespace(name="scores"), Axis("pos"), Axis("pos"), (4, 4, 4), key_sizes)


def _drift(rms: list[float]):
    """A feature map's RMS measured in the base build and one built along the width, on the same data."""
    return _Builder.rms_exponent_drift(SimpleNamespace(build_axes=["width"]), rms)


class _Branch(MLP):
    """An MLP whose forward branches on its input's values."""
    def forward(self, x):
        return super().forward(x) if x.sum() > 0 else x


@functools.cache
def _export_error(module) -> Exception:
    """What Dynamo's export of ``module`` at width 16 raised (an MLP's two-input forward called with one input is not a
    branch)."""
    try:
        torch._dynamo.export(module(16), aten_graph=False)(torch.randn(2, 32))
    except Exception as error:      # the export's failure is the case
        return error
    raise AssertionError(f"{module.__name__} exported")


PLANTS = {
    "tensor_engine.frontend:_check_graph": tuple(Plant(fault=fault, clean=_mlp, raises=FrontendError)
                                                 for fault in (*GRAPH_CHECK_FAULTS, _forward_without_inputs)),
    "tensor_engine.frontend:_Builder._check_third_build": Plant(
        fault=lambda: _hidden_trace(lambda width: max(width, 128), (64, 128)),
        clean=lambda: _hidden_trace(lambda width: 2 * width, (64, 128)), raises=FrontendError),
    "tensor_engine.frontend:Traced._check_built_at": (
        *(Plant(fault=lambda build=build: _unused_plan(build), clean=lambda: _unused_plan(lambda: MaybeUnused(128)),
                raises=error) for build, _, error in SCENARIOS.values()),
        Plant(fault=lambda: _stacked_plan(2), clean=lambda: _stacked_plan(1), raises=ValueError)),
    "tensor_engine.frontend:Traced.check_multiplier": tuple(
        Plant(fault=fault, clean=lambda: _multipliers(False), raises=FrontendError)
        for fault in (lambda: _multipliers(True), _mapped_multipliers, _balled_multipliers)),
    "tensor_engine.frontend:_check_families_consumed": Plant(
        fault=lambda: _families(["table", "ghost"]), clean=lambda: _families(["table"]), raises=FrontendError),
    "tensor_engine.frontend:_check_parameter_sharing": Plant(
        fault=lambda: _tied(lambda width: width == 16), clean=lambda: _tied(lambda width: False),
        raises=FrontendError),
    "tensor_engine.frontend:_check_stacks": tuple(
        Plant(fault=fault, clean=lambda: _stacked(1), raises=FrontendError)
        for fault in (lambda: _stacked(2), lambda: _stacked(1, {"blocks": "depth", "blocks.0.inner": "depth_inner"}, 1),
                      lambda: _stacked(1, {"block": "depth"}))),
    "tensor_engine.frontend:_check_stack_connections": tuple(
        Plant(fault=lambda how=how: _connected(how), clean=lambda: _connected("sequential"), raises=FrontendError)
        for how in RETURNS if how != "sequential"),
    "tensor_engine.frontend:checked_key_count": Plant(
        fault=lambda: _key_count((6, 6, 6)), clean=lambda: _key_count((4, 4, 4)), raises=FrontendError),
    "tensor_engine.frontend:_Builder.rms_exponent_drift": (
        Plant(fault=lambda: _drift([1.0, 1.015]), clean=lambda: _drift([1.0, 1 + 1e-8])),
        Plant(fault=lambda: _drift([0.0, 1.0]), clean=lambda: _drift([0.0, 0.0]))),
    "tensor_engine.frontend:_data_dependent_branch": Plant(
        fault=lambda: _data_dependent_branch(_export_error(_Branch)),
        clean=lambda: _data_dependent_branch(_export_error(_TwoInputs))),
}
