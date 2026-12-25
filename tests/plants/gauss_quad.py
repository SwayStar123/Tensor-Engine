"""Planted faults of the certified Gaussian expectations' refusals (`tensor_engine.gauss_quad`, `quad_table`) and of
the engine's activation moments and correlations read from them (`constants.checked`, `constants._kurtosis`,
`constants.correlation_midpoint`)."""
from __future__ import annotations

from fractions import Fraction
from types import SimpleNamespace
from unittest import mock

from tensor_engine import constants, gauss_quad, quad_table
from tensor_engine.errors import DerivationError
from tensor_engine.gauss_quad import Program, act_corr_bound, act_moment_bound, expectations, hermite_coefficients
from tests.plants import Plant


def _tanh_program(slot: int = 0) -> Program:
    """tanh(var); ``slot`` the argument tanh reads (past the program: malformed, refused by the core)."""
    b = Program()
    b.var()
    b._push("tanh", slot)
    return b


def _fresh_request():
    """`_request` of tanh(var) on a coarse grid, computed afresh."""
    gauss_quad._request.cache_clear()
    return gauss_quad._request(tuple(_tanh_program().instructions), (1,), 4, 0, 12.0)


def _answered(reply: str, run):
    """``run()`` with the core's reply replaced by ``reply`` (a fresh request: the caches cleared)."""
    gauss_quad._request.cache_clear()
    gauss_quad.parities.__wrapped__.cache_clear()
    try:
        with mock.patch.object(gauss_quad.core, "request", lambda text: reply):
            return run()
    finally:
        gauss_quad._request.cache_clear()
        gauss_quad.parities.__wrapped__.cache_clear()


def _fresh_grid(scale):
    """`translated_grid` at level 0, computed afresh."""
    gauss_quad.translated_grid.cache_clear()
    return gauss_quad.translated_grid(scale, 0)


def _parities():
    """`parities` of tanh(var), computed afresh."""
    gauss_quad.parities.__wrapped__.cache_clear()
    return gauss_quad.parities(tuple(_tanh_program().instructions), (1,))


def _certified(low, high):
    """`constants.correlation_midpoint` of an enclosure [low, high] in place of tanh's."""
    with mock.patch.object(gauss_quad, "act_corr_bound", lambda *a, **k: (Fraction(low), Fraction(high))):
        return constants._certified_correlation("tanh", 1.0, 0.5, False)


def _hermite(rms, refused: str = ""):
    """tanh's Hermite coefficients computed afresh by a core refusing ``refused`` of its `quad` requests: "all", or
    "first" (the request with every total's instructions; the next, without the last total's, is answered)."""
    real, asked = gauss_quad.core.request, []

    def request(text: str) -> str:
        if not text.startswith("quad "):
            return real(text)
        asked.append(text)
        return "error planted" if refused == "all" or (refused == "first" and len(asked) == 1) else real(text)
    gauss_quad._hermite.cache_clear()
    gauss_quad._request.cache_clear()
    try:
        with mock.patch.object(gauss_quad.core, "request", request):
            return hermite_coefficients("tanh", rms, 1)
    finally:
        gauss_quad._hermite.cache_clear()
        gauss_quad._request.cache_clear()


def _table_without_core():
    with mock.patch.object(quad_table.core, "available", lambda: False):
        return quad_table.generate([], 1)


def _without_core():
    with mock.patch.object(gauss_quad.core, "available", lambda: False):
        return expectations(_tanh_program(), [1])


def _sign_slope(varying: bool):
    """`Program.derivative` wrt var of sign(var), or of sign(1)."""
    b = Program()
    x = b.var()
    return b.derivative(b.sign(x if varying else b.rat(1)), x)


def _wide_range():
    with mock.patch.object(gauss_quad, "act_moment_bound", lambda *a, **k: (Fraction(0), Fraction(1))):
        return constants.act_moment_range("tanh", 2, 1.0)


def _kurtosis(m2, enclosure=None):
    """`constants._kurtosis` of tanh with its closed-form second moment ``m2`` (fourth 1), or, without, with the core's
    second-moment enclosure replaced by ``enclosure``."""
    if enclosure is None:
        forms = SimpleNamespace(moment=lambda p, v: m2 if p == 2 else 1.0)
        with mock.patch.object(constants, "_forms", return_value=forms):
            return constants._kurtosis("tanh", 1.0, False)
    real = constants._moment_bound
    with mock.patch.object(constants, "_moment_bound", lambda fn, p, *rest: (
            tuple(map(Fraction, enclosure)) if p == 2 else real(fn, p, *rest))):
        return constants._kurtosis("tanh", 1.0, False)


def _nested(*, stop=1):
    b = Program()
    x = b.var()
    slot = b.exp(b.sub(x, b.exp(x)))
    return gauss_quad.nested([], b, slot, left=0, right=2, grid=0, z_grid=0, start=-1,
                             blocks=[([], [stop])])


def _missing_core():
    with mock.patch.object(gauss_quad.core, "available", lambda: False):
        return _nested()


PLANTS = {
    "tensor_engine.gauss_quad:translated_grid": Plant(lambda: _fresh_grid(0), lambda: _fresh_grid(1.),
                                                      raises=DerivationError),
    "tensor_engine.gauss_quad:nested": (
        Plant(_missing_core, _nested, raises=DerivationError, core=True),
        Plant(lambda: _nested(stop=-1), _nested, raises=DerivationError, core=True),
        Plant(lambda: _answered("ok broken", _nested), _nested, raises=gauss_quad.core.CoreError, core=True)),
    "tensor_engine.constants:checked": Plant(_wide_range, lambda: constants.act_moment_range("tanh", 2, 1.0),
                                              raises=DerivationError, core=True),
    "tensor_engine.constants:_kurtosis": (
        Plant(lambda: _kurtosis(0.0), lambda: _kurtosis(0.5), raises=DerivationError),
        Plant(lambda: _kurtosis(None, ("-1/10", "1/2")), lambda: _kurtosis(None, ("197/500", "197/500")),
              raises=DerivationError, core=True)),
    "tensor_engine.gauss_quad:_request": Plant(
        lambda: _answered("ok 1 1 1 1 1 1", _fresh_request), lambda: _answered("ok 1 1 1 1", _fresh_request),
        raises=gauss_quad.core.CoreError),
    "tensor_engine.gauss_quad:parities": (
        Plant(lambda: _answered("ok odd odd", _parities), lambda: _answered("ok odd", _parities),
              raises=gauss_quad.core.CoreError, core=True),
        Plant(lambda: _answered("ok oddish", _parities), lambda: _answered("ok odd", _parities),
              raises=gauss_quad.core.CoreError, core=True)),
    "tensor_engine.constants:correlation_midpoint": (
        Plant(lambda: _certified("-1/10", "1/10"), lambda: _certified(0, 0), raises=DerivationError),
        Plant(lambda: _certified("9/10", "95/100"), lambda: _certified("1/2", "50001/100000"), raises=DerivationError),
        Plant(lambda: _certified("99995/100000", "99999/100000"), lambda: _certified("1/2", "50001/100000"),
              raises=DerivationError)),
    "tensor_engine.gauss_quad:expectations": (
        Plant(_without_core, lambda: expectations(_tanh_program(), [1]), raises=DerivationError, core=True),
        Plant(lambda: expectations(_tanh_program(5), [1]), lambda: expectations(_tanh_program(), [1]),
              raises=DerivationError, core=True),
        Plant(lambda: expectations(_tanh_program(), [1], 2.0 ** 13),
              lambda: expectations(_tanh_program(), [1], 2.0 ** 12), raises=DerivationError, core=True)),
    "tensor_engine.gauss_quad:_function": Plant(
        lambda: act_moment_bound("tanh", 2, 2.0 ** -40), lambda: act_moment_bound("tanh", 2, 2.0 ** -20),
        raises=DerivationError, core=True),
    "tensor_engine.gauss_quad:Program._tangent": Plant(lambda: _sign_slope(True), lambda: _sign_slope(False),
                                                       raises=gauss_quad.NoWeakDerivative),
    "tensor_engine.gauss_quad:_activation": Plant(lambda: gauss_quad._activation("sqrt", Program(), 0),
                                                  lambda: gauss_quad._activation("tanh", Program(), 0),
                                                  raises=DerivationError),
    "tensor_engine.gauss_quad:_hermite": (
        Plant(lambda: _hermite(Fraction(1, 2 ** 40)), lambda: _hermite(Fraction(1, 2 ** 20)), raises=DerivationError,
              core=True),
        Plant(lambda: _hermite(Fraction(6, 7), "all"), lambda: _hermite(Fraction(6, 7), "first"),
              raises=DerivationError, core=True)),
    "tensor_engine.quad_table:generate": Plant(_table_without_core, lambda: quad_table.generate([], 1),
                                               raises=gauss_quad.core.CoreError, core=True),
    "tensor_engine.gauss_quad:act_corr_bound": (
        Plant(lambda: act_corr_bound("tanh", 1.0, 1.5), lambda: act_corr_bound("tanh", 1.0, 0.5), raises=ValueError,
              core=True),
        Plant(lambda: act_corr_bound("identity", 0, 0.5), lambda: act_corr_bound("tanh", 1.0, 0.5),
              raises=DerivationError, core=True)),
}
