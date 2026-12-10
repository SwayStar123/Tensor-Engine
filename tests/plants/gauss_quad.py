"""Planted faults of the certified Gaussian expectations' refusals (`tensor_engine.gauss_quad`)."""
from __future__ import annotations

from unittest import mock

from tensor_engine import gauss_quad
from tensor_engine.errors import DerivationError
from tensor_engine.gauss_quad import Program, act_corr_bound, expectation
from tests.plants import Plant


def _tanh(slot: str = "0") -> tuple[tuple[str, ...], int]:
    """tanh(var) as instructions and its slot; ``slot`` the argument tanh reads (past the program: malformed)."""
    return ("x", f"tanh {slot}"), 1


def _fresh_request(slot: str):
    """`_request` of tanh(var) on a coarse grid, computed afresh."""
    gauss_quad._request.cache_clear()
    instructions, out = _tanh(slot)
    return gauss_quad._request(instructions, out, 4, gauss_quad._points(12.0, 4))


def _tanh_program(slot: int = 0) -> Program:
    """tanh(var); ``slot`` the argument tanh reads (past the program: malformed, refused by the core)."""
    b = Program()
    b.var()
    b._push("tanh", slot)
    return b


def _without_core():
    with mock.patch.object(gauss_quad.core, "available", lambda: False):
        return expectation(_tanh_program(), 1)


PLANTS = {
    "tensor_engine.gauss_quad:_request": Plant(lambda: _fresh_request("5"), lambda: _fresh_request("0"),
                                               raises=gauss_quad.core.CoreError, core=True),
    "tensor_engine.gauss_quad:expectation": (
        Plant(_without_core, lambda: expectation(_tanh_program(), 1), raises=DerivationError, core=True),
        Plant(lambda: expectation(_tanh_program(5), 1), lambda: expectation(_tanh_program(), 1),
              raises=DerivationError, core=True)),
    "tensor_engine.gauss_quad:_activation": Plant(lambda: gauss_quad._activation("softplus", Program(), 0),
                                                  lambda: gauss_quad._activation("tanh", Program(), 0),
                                                  raises=DerivationError),
    "tensor_engine.gauss_quad:act_corr_bound": (
        Plant(lambda: act_corr_bound("tanh", 1.0, 1.5), lambda: act_corr_bound("tanh", 1.0, 0.5), raises=ValueError,
              slow=True, core=True),
        Plant(lambda: act_corr_bound("identity", 0, 0.5), lambda: act_corr_bound("tanh", 1.0, 0.5),
              raises=DerivationError, slow=True, core=True)),
}
