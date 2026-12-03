"""Planted faults of the exact scalar constants' refusals (`gaussian_forms`, `scalar_integrals`, the norm readings) and
of the enclosures' independent references (`tests/constant_references.py`)."""
from __future__ import annotations

import json
from fractions import Fraction as F
from pathlib import Path
from unittest import mock

from flint import arb

from tensor_engine import constants, gaussian_forms
from tensor_engine.activations import ACTIVATIONS
from tensor_engine.errors import DerivationError
from tensor_engine.gaussian_forms import Analytic, Piecewise
from tensor_engine.scalar_integrals import GaussianImage, determined, interpolation_root, laplace_root
from tensor_engine.step_constants import Column
from tests.constant_references import enclosure_misses
from tests.plants import Plant, guards

REFERENCES = json.loads(Path(__file__).parents[1].joinpath("constant_references.json").read_text())
TANH = (ACTIVATIONS["tanh"].gaussian_form, ACTIVATIONS["tanh"].magnitude)
RELU = (ACTIVATIONS["relu"].gaussian_form, ACTIVATIONS["relu"].magnitude)
GELU = (ACTIVATIONS["gelu"].gaussian_form, ACTIVATIONS["gelu"].magnitude)
SILU_SLOPE = (ACTIVATIONS["silu"].gaussian_form.derivative(), (ACTIVATIONS["silu"].lipschitz, 0.0,
                                                               ACTIVATIONS["silu"].lipschitz))


class _Overstated(GaussianImage):
    """relu's law declaring an atom of 3/4 at 0 (its own is 1/2)."""
    def zero(self):
        return arb(3) / 4


def _laplace_root(law, k):
    """`laplace_root` uncached, so that each case runs its checks."""
    laplace_root.cache_clear()
    return laplace_root(law, k)


def _fresh():
    for cached in (gaussian_forms.moment, gaussian_forms.correlation):
        cached.cache_clear()


def _correlation(rho):
    """`gaussian_forms.correlation` uncached, so that each case runs its check."""
    _fresh()
    return gaussian_forms.correlation(*TANH, 1.0, rho)


def _absolute_slope(honest: bool):
    """E |silu'(Z)| with |.| honouring acb.integral's analytic flag, or (the fault) ignoring it."""
    _fresh()
    h = (lambda y, analytic: y.real_abs(analytic=analytic if honest else False), 1)
    reference = REFERENCES["moments"]["silu"]["d 1.0"]["absolute"]
    return enclosure_misses(gaussian_forms.moment(*SILU_SLOPE, 1.0, h), reference, 1e-38)


def _square_cut_at_one(tail: bool):
    """E tanh(Z)^2 integrated over |Z| <= 1 only, its Gaussian tail bound kept or (the fault) dropped."""
    _fresh()
    with mock.patch.object(gaussian_forms, "HALF_WIDTH", 1), \
            mock.patch.object(gaussian_forms, "_tail", wraps=gaussian_forms._tail) as bound:
        if not tail:
            bound.side_effect = lambda *args: arb(0)
        ball = gaussian_forms.moment(*TANH, 1.0, gaussian_forms.SQUARE)
    _fresh()
    return enclosure_misses(ball, REFERENCES["moments"]["tanh"]["f 1.0"]["square"], 1e-38)


def _conditioned_at_one(tail: bool):
    """tanh's C(0.5) at r = 1 with the outer and inner integrals (`gaussian_forms._smoothed`) cut at one standard
    deviation, their Gaussian tail bounds kept or (the fault) dropped."""
    _fresh()
    with mock.patch.object(gaussian_forms, "HALF_WIDTH", 1), \
            mock.patch.object(gaussian_forms, "_least_tail", wraps=gaussian_forms._least_tail) as bound:
        if not tail:
            bound.side_effect = lambda *args: arb(0)
        ball = gaussian_forms.correlation(*TANH, 1.0, 0.5)
    _fresh()
    value, error = REFERENCES["kernels"]["tanh f 1.0 0.5"]
    return enclosure_misses(ball, value, float(error))


def _kurtosis(second):
    """tanh's kurtosis read from planted moment balls: E f^4 = 1 and E f^2 = ``second``."""
    with mock.patch.object(constants, "moment", lambda form, bound, r, h: arb(1) if h is gaussian_forms.FOURTH
                           else arb(second)):
        return constants._kurtosis("tanh", 1.0, False)


PLANTS = {
    "tensor_engine.constants:_value": guards(lambda ball: constants._value(ball, "planted"), (arb(1),),
                                             [(arb("inf"),), (arb(1, 1e-10),), (arb("1e-320"),)], DerivationError),
    "tensor_engine.constants:_kurtosis": guards(_kurtosis, (1,), [(0,)], DerivationError),
    "tensor_engine.gaussian_forms:Analytic.derivative": guards(lambda slopes: Analytic((), (TANH[0].functions[0],),
                                                                                      slopes).derivative(),
                                                               (TANH[0].slopes,), [(None,)]),
    "tensor_engine.gaussian_forms:correlation": guards(_correlation, (0.0,), [(1.0,)]),
    "tests.constant_references:enclosure_misses": (
        Plant(lambda: _absolute_slope(False), lambda: _absolute_slope(True)),
        Plant(lambda: _square_cut_at_one(False), lambda: _square_cut_at_one(True)),
        Plant(lambda: _conditioned_at_one(False), lambda: _conditioned_at_one(True))),
    "tensor_engine.step_constants:Column.root_mean": guards(lambda root: Column(1, 1.0, root).root_mean(), (0.5,),
                                                            [(None,)], DerivationError),
    "tensor_engine.gaussian_forms:Piecewise.__post_init__": guards(
        Piecewise, ((F(0),), ((), (0, 1))), [((F(1), F(0)), ((), (), ())), ((F(0),), ((),))]),
    "tensor_engine.scalar_integrals:determined": guards(
        lambda radius: determined(arb(1.5, radius), "a planted ball"), (2.0 ** -54,), [(2.0 ** -52,)], DerivationError),
    "tensor_engine.scalar_integrals:laplace_root": guards(
        _laplace_root, (GaussianImage(*RELU, 1.0), 2),
        {(GaussianImage(*GELU, 1.0), 2): DerivationError, (GaussianImage(*RELU, 1.0), 0): ValueError,
         (_Overstated(*RELU, 1.0), 2): DerivationError}),
    "tensor_engine.scalar_integrals:interpolation_root": guards(interpolation_root, (0.5, 1.0, 1.0),
                                                                [(-0.5, 1.0, 1.0), (0.5, -1.0, 1.0)]),
}
