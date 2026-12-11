"""Plants of the kink check (`kinks.check_kinks`, its `_step` and `_jumps`): undeclared jumps of phi' and phi, a
non-finite phi', a jump just above the band, a kink past an off-grid domain edge, no domain, a declared kink at the
domain's edge or where nothing jumps."""
from __future__ import annotations

import torch

from tensor_engine import kinks
from tests.plants import Plant


def _shifted(x):
    return torch.relu(x - 1 / 3)            # off the grid


def _slight(x):
    return torch.where(x > 0.5, x, (1 - 2.5e-3) * x)       # a slope change of 2.5 BAND


def _signed_sqrt(x):
    return torch.sign(x) * x.abs().sqrt()


def _edged(x):
    return torch.log(x - 0.2) + torch.relu(x - 1)       # a domain edge off the grid, then a kink


def _nowhere(x):
    return x * float("nan")


# (x, phi, phi') points: the line phi = x (clean), and pairs / spans where phi' or phi jumps
_LINE = ((0.0, 0.0, 1.0), (0.5, 0.5, 1.0), (1.0, 1.0, 1.0))
_SLOPE_JUMP = ((0.0, 0.0, 0.0), (1e-3, 0.0, 1.0))
_VALUE_JUMP = ((0.0, 0.0, 1.0), (1e-3, 1.0, 1.0))
_SLOPE_PEAK = ((0.0, 0.0, 0.0), (0.5, 0.25, 1.0), (1.0, 0.0, 0.0))
_VALUE_STEP = ((0.0, 0.0, 1.0), (0.5, 0.5, 1.0), (1.0, 2.0, 1.0))


PLANTS = {
    "tensor_engine.kinks:check_kinks": (
        Plant(lambda: kinks.check_kinks(torch.relu, ()), lambda: kinks.check_kinks(torch.relu, (0.0,))),
        Plant(lambda: kinks.check_kinks(_shifted, ()), lambda: kinks.check_kinks(_shifted, (1 / 3,))),
        Plant(lambda: kinks.check_kinks(_slight, ()), lambda: kinks.check_kinks(_slight, (0.5,))),
        Plant(lambda: kinks.check_kinks(torch.sign, ()), lambda: kinks.check_kinks(torch.sign, (0.0,))),  # phi jumps
        Plant(lambda: kinks.check_kinks(_signed_sqrt, ()), lambda: kinks.check_kinks(torch.sqrt, ())),  # a domain edge
        Plant(lambda: kinks.check_kinks(_edged, ()), lambda: kinks.check_kinks(_edged, (1.0,))),
        Plant(lambda: kinks.check_kinks(_nowhere, ()), lambda: kinks.check_kinks(torch.tanh, ())),
        Plant(lambda: kinks.check_kinks(torch.sqrt, (0.0,)), lambda: kinks.check_kinks(torch.sqrt, ())),  # its edge
        Plant(lambda: kinks.check_kinks(torch.tanh, (0.0,)), lambda: kinks.check_kinks(torch.tanh, ()))),
    "tensor_engine.kinks:_step": (
        Plant(lambda: kinks._step(*_SLOPE_JUMP), lambda: kinks._step(*_LINE[:2])),
        Plant(lambda: kinks._step(*_VALUE_JUMP), lambda: kinks._step(*_LINE[:2]))),
    "tensor_engine.kinks:_jumps": (
        Plant(lambda: kinks._jumps(_SLOPE_PEAK), lambda: kinks._jumps(_LINE)),
        Plant(lambda: kinks._jumps(_VALUE_STEP), lambda: kinks._jumps(_LINE))),
}
