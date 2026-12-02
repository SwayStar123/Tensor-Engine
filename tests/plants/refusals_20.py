"""Planted faults of the spectral law's, the Gaussian moments', the quadratic forms' and the uses' width limit's
refusals."""
from __future__ import annotations

from fractions import Fraction
from unittest import mock

import mpmath
import numpy as np

from tensor_engine import gaussian_moments as GM
from tensor_engine import quadratic_forms as QF
from tensor_engine import spectral_law as SL
from tensor_engine import use_limit as UL
from tensor_engine.errors import FirstStepRefused
from tensor_engine.quadratic_forms import QuadratureError
from tests.plants import Plant, guards

ONE = Fraction(1)
FLAT = ((4, ((1.0,),), ((1.0,),)),)      # four uncorrelated uses
COHERENT = ((1, ((1.0,),), ((1.0,),)),)  # one use
UNIT = (np.ones(16), np.ones(16))
# the moments m1..m4 of a measure of mass 1 with atoms 1 and 3 of mass 1/2 each
MOMENTS = [2.0, 5.0, 14.0, 41.0]


def _flat(size: float) -> SL.Spectrum:
    return SL.Spectrum.of([1.0], [size])


def _cleared_pairing_counts(k: int):
    GM.pairing_counts.cache_clear()
    return GM.pairing_counts(k)


def _rule(alphas, betas, size: int, radau: bool):
    with mpmath.workdps(GM._DPS):
        return GM._quadrature(alphas, betas, size, ONE, radau)


def _radau_with_shifted_nodes():
    """The Radau rule of a measure with an atom at 0 whose eigensolver returns its nodes moved off 0."""
    real = mpmath.eigsy

    def shifted(matrix):
        nodes, vectors = real(matrix)
        return mpmath.matrix([node + 1 for node in nodes]), vectors
    with mock.patch.object(mpmath, "eigsy", shifted):
        return _rule([ONE], [ONE, ONE], 1, True)


def _law(base: SL.Spectrum, factors, **patched):
    """The law of the ensemble with the module's constants or functions in ``patched`` replaced (cache cleared)."""
    SL.spectral_law.cache_clear()
    with mock.patch.multiple(SL, **{"PASSES": SL.PASSES, **patched}):
        return SL.spectral_law(base, factors)


def _law_with_response(factor: float):
    """The law of a non-flat-rows ensemble whose solved rows' response is scaled by ``factor``."""
    real = SL._Equations.response
    SL.spectral_law.cache_clear()
    with mock.patch.object(SL._Equations, "response", lambda self, x, y: factor * real(self, x, y)):
        return SL.spectral_law(_flat(4), (SL.Spectrum.of([0.3, 1.0], [6, 9]), _flat(8)))


_MOMENTS = SL._moments


def _moments_off_by_a_thousandth(base, factors):
    mean, second = _MOMENTS(base, factors)
    return 1.001 * mean, second


def _quadrature_with(**patched):
    with mock.patch.multiple(QF, **{"NODE_CAP": QF.NODE_CAP, **patched}):
        return QF._quadrature(QF._ROOT, np.array([1.0, 2.0]), np.array([3.0, 4.0]), np.zeros(1))


PLANTS = {
    "tensor_engine.gaussian_moments:pairing_counts": Plant(
        lambda: _cleared_pairing_counts(0), lambda: _cleared_pairing_counts(2), raises=ValueError),
    "tensor_engine.gaussian_moments:_power_sums": guards(
        GM._power_sums, ([1.0, 2.0], 2), [([-1.0, 2.0], 2), (([1.0, 2.0], [1.0]), 2)]),
    "tensor_engine.gaussian_moments:_recurrence": guards(
        GM._recurrence, ([ONE, ONE, 2 * ONE],), [([ONE, 0 * ONE, -ONE],)]),
    "tensor_engine.gaussian_moments:_quadrature": (
        Plant(_radau_with_shifted_nodes, lambda: _rule([ONE], [ONE, ONE], 1, True), raises=ValueError),
        Plant(lambda: _rule([-ONE], [ONE], 1, False), lambda: _rule([ONE], [ONE], 1, False), raises=ValueError)),
    "tensor_engine.gaussian_moments:power_bounds": guards(
        GM.power_bounds, (0.5, 1.0, MOMENTS), [(0.0, 1.0, MOMENTS), (0.5, 0.0, [1.0, 2.0]),
                                                   (5.0, 1.0, [1.0, 2.0]), (0.5, 1.0, [1.0])]),
    "tensor_engine.quadratic_forms:_evaluate": guards(
        QF._evaluate, (QF._ROOT, [1.0, 2.0], [1.0, 1.0], np.zeros(1)), [
            (QF._ROOT, [1.0, 2.0], [1.0], np.zeros(1)), (QF._ROOT, [-1.0, 2.0], [1.0, 1.0], np.zeros(1))]),
    "tensor_engine.quadratic_forms:_quadrature": (
        Plant(lambda: _quadrature_with(NODE_CAP=1), lambda: _quadrature_with(), raises=QuadratureError),
        Plant(lambda: _quadrature_with(RELATIVE_TOLERANCE=0.0), lambda: _quadrature_with(),
              raises=QuadratureError)),
    "tensor_engine.use_limit:coordinates": guards(
        UL.coordinates, (FLAT,), [([(4, [[1.0]], np.eye(2))],), ([(0, [[1.0]], [[1.0]])],)]),
    "tensor_engine.use_limit:_vector": guards(
        UL._vector, (np.ones(3), "rows"), [(np.ones((3, 3)), "rows"), (np.zeros(0), "rows"), (-np.ones(3), "rows")]),
    "tensor_engine.use_limit:_rank_limit": guards(UL._rank_limit, (4.0, 16, 16), [(17.0, 16, 32)], FirstStepRefused),
    "tensor_engine.use_limit:normalised_step": guards(
        lambda block: UL.normalised_step(FLAT, *UNIT, block), ("rows",), [("diagonal",)]),
    "tensor_engine.use_limit:normalised_action": guards(
        lambda spaces, block: UL.normalised_action(spaces, *UNIT, block), (FLAT, "rows"),
        {(FLAT, "diagonal"): ValueError, (None, "rows"): FirstStepRefused}),
    "tensor_engine.use_limit:factored_action": guards(
        lambda spaces: UL.factored_action(spaces, np.ones(16)), (FLAT,), [(None,)], FirstStepRefused),
    "tensor_engine.use_limit:balanced_step": guards(
        lambda spaces, iterations, size: UL.balanced_step(spaces, np.ones(size), np.ones(size), iterations, 1e-3),
        (FLAT, 11, 64), {(FLAT, 10, 64): ValueError, (COHERENT, 11, 4096): FirstStepRefused}),
    "tensor_engine.spectral_law:_norm_rule": guards(SL._norm_rule, (0.5,), [(0.49,)], FirstStepRefused),
    "tensor_engine.spectral_law:Spectrum.of": guards(
        SL.Spectrum.of, ([1.0, 2.0],), [([1.0, 2.0], [1.0]), ([1.0, float("nan")],), ([1.0, 2.0], [1.0, -1.0])]),
    "tensor_engine.spectral_law:spectral_law": (
        Plant(lambda: _law(SL.Spectrum.of([]), (_flat(5),)), lambda: _law(_flat(30), (_flat(60),)),
              raises=ValueError),
        Plant(lambda: _law(_flat(30), (_flat(60),), PASSES=1), lambda: _law(_flat(30), (_flat(60),)),
              raises=FirstStepRefused),
        Plant(lambda: _law(_flat(30), (_flat(60),), _moments=_moments_off_by_a_thousandth),
              lambda: _law(_flat(30), (_flat(60),)), raises=FirstStepRefused),
        Plant(lambda: _law_with_response(1.01), lambda: _law_with_response(1.0), raises=FirstStepRefused)),
}
