"""Planted faults of the module measurement: block layouts, null blocks, eps checks, the confirmation and `verify`."""
from __future__ import annotations

import math
from unittest import mock
from dataclasses import replace
from fractions import Fraction
from functools import cache
from types import SimpleNamespace

import torch
from torch import nn

from tensor_engine import ADAM, derive, derive_for, parameterize
from tensor_engine import validate as V
from tensor_engine.assumptions import GradientScale
from tensor_engine.errors import UnsupportedMeasurementError
from tensor_engine.exponents import Mono
from tensor_engine.frontend import _symbolic_trace, trace
from tensor_engine.sde import Exposure
from tensor_engine.validate import DEFAULT_RATIOS, DEPARTURE, SMALL_SIZES, UPPER, Check, Finding
from tensor_engine.verification import Outcome
from tests.plants import Plant, guards, raiser
from tests.plants.validate import AT
from tests.test_module_conformance import EXAMPLE, MODULE_SEEDS, MODULE_SIZES, BiaslessMLP
from tests.tp_models import mlp_zero_readout

U = UnsupportedMeasurementError
STACKS = {"blocks": frozenset()}
X = torch.ones(2, 3, 4)


class _Residual(nn.Module):
    def __init__(self, act=None):
        super().__init__()
        self.lin, self.act = nn.Linear(4, 4), act

    def forward(self, x):
        y = self.lin(x)
        return x + (y if self.act is None else self.act(y))


class _Stack(nn.Module):
    """A stack of residual blocks, the i-th applying ``acts[i]`` (None: none) to its branch."""

    def __init__(self, *acts):
        super().__init__()
        self.blocks = nn.ModuleList([_Residual(act) for act in acts])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


def _gm(*acts):
    return _symbolic_trace(_Stack(*acts), (X,))


def _layout_agrees(*acts) -> bool:
    """Whether `_node_layout` takes the stack's blocks to agree (it refuses where `agree` does not)."""
    try:
        V._node_layout(_gm(*acts), STACKS)
    except U:
        return False
    return True


def _corresponds(base: tuple, built: tuple) -> None:
    V._corresponds(_gm(*built), STACKS, V._node_layout(_gm(*base), STACKS)[1], "the plant's build")


KEY = ("param", "W")


def _cancelled(dtype: torch.dtype, residue: float, rerun=raiser(RuntimeError("a module fixing a float32 dtype"))):
    """`_cancellations` of one null block's ``residue`` under default ``dtype`` (restored after)."""
    before = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        return V._cancellations({(*KEY, 0): residue}, (0,), ("width", (1.0, 2.0), 1), rerun, None)
    finally:
        torch.set_default_dtype(before)


@cache
def _zero_readout():
    return derive(mlp_zero_readout())


def _init_unread(name: str, base_init: dict | None = None):
    return V._init_unread(_zero_readout(), SimpleNamespace(base_init=base_init or {}), name)


def _states(drawn: bool) -> bool:
    """Whether the generators' state is the same before and after a draw (``drawn``) or none; the state restored."""
    before = V._rng_state()
    if drawn:
        torch.rand(1)
    after = V._rng_state()
    V._set_rng_state(before)
    return V._same_rng_state(before, after)


@cache
def _mlp(build=BiaslessMLP):
    traced = trace(build, EXAMPLE, (16, 32), {"x": "BF"})
    d = derive_for(traced.graph, ADAM)
    return traced, d, parameterize(d, ADAM)


NAME = "up.weight"
ROUTED, HALF = Exposure(Mono.of(width=-1)), Fraction(-1, 2)
BATCH_EPS = Mono.of(batch=HALF)


def _eps_run(exponent: int, exposure: Exposure = Exposure(), factor: Mono = Mono()):
    """`_eps_checks` of up.weight's gradient measured exactly at module conformance's default (init) reading, its eps
    off by width^``exponent``, its data ``exposure`` and its eps times a batch / duration ``factor``."""
    _, d, rules = _mlp()
    rules = {**rules, NAME: replace(rules[NAME], eps=rules[NAME].eps + Mono.of(width=exponent) + factor,
                                    exposure=exposure)}
    compared = V.gradient_reading(d, GradientScale.INIT, True)[0].params
    slope = V.engine_slope(rules[NAME].multiplier + compared[NAME].grad, "width", DEFAULT_RATIOS)
    return V._eps_checks(d, rules, ADAM, "width", DEFAULT_RATIOS, [Check("param", NAME, slope, slope, 0.01, 8)],
                         compared)


@cache
def _closed() -> int:
    """A width exponent off in up.weight's eps that its check's gate closes against (an UPPER one is open below)."""
    (check,), _ = _eps_run(0)
    return -1 if check.side == UPPER else 1


def _eps_fired(found) -> bool:
    return bool(V.fired(found[0], SMALL_SIZES))


def _wrong(rules: dict) -> dict:
    """``rules`` with ``up.weight``'s init std raised by width: a rendering bug."""
    return {**rules, NAME: replace(rules[NAME], init_std=rules[NAME].init_std + Mono.of(width=1))}


def _confirmed(wrong: bool = False, **options):
    """`confirmed` of `BiaslessMLP`, its rules `_wrong` with ``wrong``."""
    traced, d, rules = _mlp()
    if wrong:
        rules = _wrong(rules)
    return V.confirmed(BiaslessMLP, EXAMPLE, traced, d, rules, ADAM, DEFAULT_RATIOS,
                       **{"pilot_seeds": 2, "max_seeds": MODULE_SEEDS, **options})


def _gated(found) -> bool:
    """Whether a confirmation's checks fail at `MODULE_SIZES` and the pilot's level."""
    result = found[0]
    return any(V.gate(checks, MODULE_SIZES, result.level)[0] for checks in result.values())


def _powered(found) -> bool:
    """A confirmation measuring every expected quantity on every traced axis, each gated without a miss or an
    underpowered test at the pilot's level: a clean run with evidence, not an empty one."""
    traced, d, _ = _mlp()
    result = found[0]
    return set(result) == set(traced.build_axes) and all(
        V.expected_quantities(d.graph) <= V.measured(checks) and V.gate(checks, MODULE_SIZES, result.level) == ([], [])
        for checks in result.values())


def _unverified(verified) -> bool:
    return bool(verified.refused) or any(cell.status is Outcome.FAILED for by_coefficient in verified.cells.values()
                                         for by_axis in by_coefficient.values() for cell in by_axis.values())


def _verified_clean(verified) -> bool:
    """Not `_unverified`, and the coefficient `_wrong` perturbs measured and passed on every axis."""
    return not _unverified(verified) and all(cell.status is Outcome.PASSED
                                             for cell in verified.cells[NAME]["init_std"].values())


def _rendered(wrong: bool):
    """The renderer, `_wrong` with ``wrong``."""
    return lambda d, optimizer: _wrong(parameterize(d, optimizer)) if wrong else parameterize(d, optimizer)


def _verified_traced(wrong: bool):
    traced, d, _ = _mlp()
    return V.verify_traced(BiaslessMLP, EXAMPLE, traced, d, _rendered(wrong)(d, ADAM), ADAM, pilot_seeds=2,
                           max_seeds=MODULE_SEEDS)


def _verified(wrong: bool):
    """`verify` of `BiaslessMLP`, the renderer it calls `_rendered`."""
    with mock.patch.object(V, "parameterize", _rendered(wrong)):
        return V.verify(BiaslessMLP, EXAMPLE, {"x": "BF"}, ADAM, {"width": (16, 32)}, pilot_seeds=2,
                        max_seeds=MODULE_SEEDS)


PLANTS = {
    "tensor_engine.validate:Check.power": guards(lambda c: c.power(DEPARTURE, 0.05), (AT,), [
        (replace(AT, seeds=1),), (replace(AT, se=math.nan),)]),
    "tensor_engine.validate:Finding.failure": Plant(
        lambda: Finding("signal", "W", "RMS ratio 1e-9", "rounding residue").failure(MODULE_SIZES, 0.05),
        lambda: Finding("signal", "W", "RMS ratio 1").failure(MODULE_SIZES, 0.05)),
    "tensor_engine.validate:_node_layout": guards(lambda *acts: V._node_layout(_gm(*acts), STACKS), (None, None),
                                                  [(None, torch.relu)], U),
    "tensor_engine.validate:_node_layout.<locals>.agree": Plant(lambda: _layout_agrees(None, torch.relu),
                                                                lambda: _layout_agrees(None, None)),
    "tensor_engine.validate:_corresponds": guards(_corresponds, ((None, None), (None, None, None)), [
        ((None, None), (torch.relu, torch.relu)), ((torch.relu, torch.relu), (torch.tanh, torch.tanh))], U),
    "tensor_engine.validate:_live_blocks": guards(
        lambda by_block, null: V._live_blocks(KEY, by_block, {KEY: null}, {}), ({0: 1.0, 1: 4.0}, (True, False)),
        [({0: math.nan, 1: 4.0}, (True, False)), ({0: 1.0, 1: 4.0}, (True, True))], (U, ValueError)),
    "tensor_engine.validate:_cancellations": guards(_cancelled, (torch.float64, 0.0), {
        (torch.float64, 1.0): ValueError, (torch.float32, 1.0): U}),
    "tensor_engine.validate:_init_unread": (
        Plant(lambda: _init_unread("ghost"), lambda: _init_unread("W_in")),
        Plant(lambda: _init_unread("W_out"), lambda: _init_unread("W_in")),
        Plant(lambda: _init_unread("W_in", {"W_in": ("const", 1.0)}), lambda: _init_unread("W_in"))),
    "tensor_engine.validate:_same_rng_state": Plant(lambda: _states(True), lambda: _states(False)),
    "tensor_engine.validate:_eps_checks": (
        Plant(lambda: _eps_run(_closed()), lambda: _eps_run(0), fired=_eps_fired,
              silent=lambda found: bool(found[0]) and not _eps_fired(found)),
        # a routed member's eps: its batch factor B^(-1/2) read at its exposure B E (E = width^-1), or with E dropped
        Plant(lambda: _eps_run(0, ROUTED, BATCH_EPS), lambda: _eps_run(0, ROUTED, BATCH_EPS + ROUTED.scale * HALF),
              fired=_eps_fired, silent=lambda found: bool(found[0]) and not _eps_fired(found))),
    "tensor_engine.validate:confirmed": (
        Plant(lambda: _confirmed(True), _confirmed, fired=_gated, silent=_powered),
        Plant(lambda: _confirmed(pilot_seeds=1), lambda: _confirmed(max_seeds=2), raises=ValueError)),
    "tensor_engine.validate:verify_traced": Plant(lambda: _verified_traced(True),
                                                  lambda: _verified_traced(False), fired=_unverified,
                                                  silent=_verified_clean),
    "tensor_engine.validate:verify": Plant(lambda: _verified(True), lambda: _verified(False),
                                           fired=_unverified, silent=_verified_clean),
}
