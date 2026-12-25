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
    return torch.where(x > 0.5, x, 0.5 + (1 - 2.5e-3) * (x - 0.5))       # a slope change of 2.5 BAND, phi continuous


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


def _kinks(fault: tuple, clean: tuple, issue: str) -> Plant:
    """`check_kinks` of (fn, declared): the fault's every finding starts with ``issue``, the clean case finds none."""
    return Plant(lambda: kinks.check_kinks(*fault), lambda: kinks.check_kinks(*clean),
                 fired=lambda found: bool(found) and all(f.startswith(issue) for f in found),
                 silent=lambda found: found == [])


PLANTS = {
    "tensor_engine.kinks:check_kinks": (
        _kinks((torch.relu, ()), (torch.relu, (0.0,)), "phi' jumps at "),
        _kinks((_shifted, ()), (_shifted, (1 / 3,)), "phi' jumps at 0.333333, not declared"),
        _kinks((_slight, ()), (_slight, (0.5,)), "phi' jumps at 0.5, not declared"),
        _kinks((torch.sign, ()), (torch.sign, (0.0,)), "phi jumps at "),
        _kinks((_signed_sqrt, ()), (torch.sqrt, ()), "phi' not finite at 0, inside phi's domain"),
        _kinks((_edged, ()), (_edged, (1.0,)), "phi' jumps at 1, not declared"),
        _kinks((_nowhere, ()), (torch.tanh, ()), "no scanned point in phi's domain"),
        _kinks((torch.sqrt, (0.0,)), (torch.sqrt, ()), "declared kink at 0: phi or phi' not finite there"),
        _kinks((torch.tanh, (0.0,)), (torch.tanh, ()), "declared kink at 0: nothing jumps")),
    "tensor_engine.kinks:_step": (
        Plant(lambda: kinks._step(*_SLOPE_JUMP), lambda: kinks._step(*_LINE[:2])),
        Plant(lambda: kinks._step(*_VALUE_JUMP), lambda: kinks._step(*_LINE[:2]))),
    "tensor_engine.kinks:_jumps": (
        Plant(lambda: kinks._jumps(_SLOPE_PEAK), lambda: kinks._jumps(_LINE)),
        Plant(lambda: kinks._jumps(_VALUE_STEP), lambda: kinks._jumps(_LINE))),
}
