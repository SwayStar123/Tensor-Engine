"""Planted faults of the exact scalar constants' refusals (`gaussian_forms`, `scalar_integrals`, the norm readings)."""
from __future__ import annotations

from fractions import Fraction as F
from unittest import mock

from flint import arb

from tensor_engine import constants
from tensor_engine.errors import DerivationError
from tensor_engine.gaussian_forms import ErfForm, Piecewise, _erf_inner, certified_corr
from tensor_engine.scalar_integrals import GaussianImage, determined, interpolation_root, laplace_root
from tensor_engine.step_constants import Column
from tests.plants import guards

RELU = Piecewise((F(0),), ((), (0, 1)))
GELU = ErfForm((), (0, 1), (), F(1))


class _Overstated(GaussianImage):
    """relu's law declaring an atom of 3/4 at 0 (its own is 1/2)."""
    def zero(self):
        return arb(3) / 4


def _moment(error: float):
    """`constants._derivative_moment` of tanh with every SciPy panel reporting ``error`` (0: the real one)."""
    if not error:
        return constants._derivative_moment("tanh", 1.0, 2)
    with mock.patch.object(constants, "quad", return_value=(0.1, error)):
        return constants._derivative_moment("tanh", 1.0, 2)


PLANTS = {
    "tensor_engine.constants:_derivative_moment": guards(_moment, (0.0,), [(1e-3,)], DerivationError),
    "tensor_engine.step_constants:Column.root_mean": guards(lambda root: Column(1, 1.0, root).root_mean(), (0.5,),
                                                            [(None,)], DerivationError),
    "tensor_engine.gaussian_forms:Piecewise.__post_init__": guards(
        Piecewise, ((F(0),), ((), (0, 1))), [((F(1), F(0)), ((), (), ())), ((F(0),), ((),))]),
    "tensor_engine.gaussian_forms:_erf_inner": guards(lambda s: _erf_inner(GELU, ErfForm((), (0, 1), (), s), 1),
                                                      (F(1),), [(F(2),)]),
    "tensor_engine.gaussian_forms:certified_corr": guards(certified_corr, (RELU, 1.0, 0.5), [(RELU, 1.0, 1.5)]),
    "tensor_engine.scalar_integrals:determined": guards(
        lambda radius: determined(arb(1.5, radius), "a planted ball"), (2.0 ** -54,), [(2.0 ** -52,)], DerivationError),
    "tensor_engine.scalar_integrals:laplace_root": guards(
        lambda law, k: laplace_root(law, k), (GaussianImage(RELU, 1.0), 2),
        {(GaussianImage(GELU, 1.0), 2): DerivationError, (GaussianImage(RELU, 1.0), 0): ValueError,
         (_Overstated(RELU, 1.0), 2): DerivationError}),
    "tensor_engine.scalar_integrals:interpolation_root": guards(interpolation_root, (0.5, 1.0, 1.0),
                                                                [(-0.5, 1.0, 1.0), (0.5, -1.0, 1.0)]),
}
