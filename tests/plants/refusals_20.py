"""Planted faults of the spectral law's, the Gaussian moments', the quadratic forms' and the uses' width limit's
refusals, and of the refusals where a law normalised at E ||G||_F^2 meets a step that divides by each one's norm."""
from __future__ import annotations

import dataclasses
from fractions import Fraction
from unittest import mock

import mpmath
import numpy as np

from tensor_engine import gaussian_moments as GM
from tensor_engine import quadratic_forms as QF
from tensor_engine import newton_schulz as NS
from tensor_engine import spectral_law as SL
from tensor_engine import step_constants as SC
from tensor_engine import use_limit as UL
from tensor_engine.calculus import Elementwise, Identity
from tensor_engine.errors import FirstStepRefused
from tensor_engine.quadratic_forms import QuadratureError
from tensor_engine.torch_optim import DEFAULT_BETAS
from tests.plants import Plant, guards

ONE = Fraction(1)
FLAT = ((4, ((1.0,),), ((1.0,),)),)      # four uncorrelated uses
COHERENT = ((1, ((1.0,),), ((1.0,),)),)  # one use
CORRELATED = ((3, ((1.0, 0.0), (0.0, 1.0)), ((1.0, 0.3), (0.3, 1.0))),)  # six uses, the inputs correlated in pairs
SHARED = ((7, ((1.0,),), ((0.5,),)), (1, ((1.0,),), ((4.5,),)))  # eight uses, the inputs sharing a part across sequences
UNIT = (np.ones(16), np.ones(16))
# the moments m1..m4 of a measure of mass 1 with atoms 1 and 3 of mass 1/2 each
MOMENTS = [2.0, 5.0, 14.0, 41.0]
MASS_ONE_RADAU = [ONE, 2 * ONE, 5 * ONE]  # m_0..m_2 of the same measure


def _flat(size: float) -> SL.Spectrum:
    return SL.Spectrum.of([1.0], [size])


def _cleared_pairing_counts(k: int):
    GM.pairing_counts.cache_clear()
    return GM.pairing_counts(k)


def _rule(alphas, betas, size: int, radau: bool, moments, weight=None):
    """The enclosed rule of the measure with these exact moments, with `GM._weight` optionally replaced."""
    with GM._interval_precision(), mock.patch.object(GM, "_weight", weight or GM._weight):
        return GM._rule(alphas, betas, size, radau, moments)


_WEIGHT = GM._weight


def _tilted_weight(node, derivative, below, mass):
    return 1.01 * _WEIGHT(node, derivative, below, mass)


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


def _dense_law(signal_kurt: float, input_kurt: float, atom=None, abs_mean=None):
    """A dense law of 4 uses whose signals and inputs have the given kurtoses (an entry atom and a mean absolute
    value on the inputs)."""
    x = SC.Stat(1.0, kurt=input_kurt, atom=atom, abs_mean=abs_mean)
    return SC.GradientLaw(8, SC.dense_columns(8, 4, x), 1.0, SC.Stat(0.1, kurt=signal_kurt), 4.0, True, x)


def _white_inputs(slope: float, declared: str = "spectrum", features: int = 8):
    """`SC.white_inputs` of a dense law of 4 uses on 8 inputs whose ``declared`` second moments (a probe spectrum
    over ``features``, a profile, or the diagonal of a covariance along a fixed axis) run from 1 - slope to
    1 + slope."""
    from tensor_engine.along import Along
    ms = np.linspace(1.0 - slope, 1.0 + slope, features)
    x = SC.Stat(1.0, **{declared: Along(0.0, np.diag(ms)) if declared == "along" else ms})
    return SC.white_inputs(SC.GradientLaw(8, SC.dense_columns(8, 4, x), 1.0, SC.Stat(0.1), 4.0, True, x), "a reading")


def _rms_scaled_ratio(inner, mass: float = 0.0):
    """The action ratio of ``inner`` over its realised RMS on one dense use of 8 inputs, each zero with probability
    ``mass``."""
    from tensor_engine.update_norms import UnitRMS
    x = SC.Stat(1.0, kurt=1.0, atom=SC.PointMass(mass, zero=True) if mass else None)
    law = SC.GradientLaw(8, SC.dense_columns(8, 1, x), 1.0, SC.Stat(0.1), 1.0, True, x)
    return UnitRMS(inner, by="actual").action_ratio(law, DEFAULT_BETAS)


def _fixed_support(mass: float, side: int = 1):
    """`SC.fixed_support` of one dense use of 8 signals on 8 inputs, each entry of ``side`` (0: the signals, 1: the
    inputs) zero with probability ``mass``."""
    sides = [SC.Stat(0.1), SC.Stat(1.0)]
    sides[side] = dataclasses.replace(sides[side], atom=SC.PointMass(mass, zero=True) if mass else None)
    signals, x = sides
    return SC.fixed_support(SC.GradientLaw(8, SC.dense_columns(8, 1, x), 1.0, signals, 1.0, True, x), "a reading")


def _sign_step(input_kurt: float):
    """The sign step's `ParamStep` on `_dense_law` of Gaussian signals, as `_Entry.step` composes it (its action ratio
    refused off Gaussian inputs)."""
    entry = SC._Entry(None, _dense_law(3.0, input_kurt), Elementwise(), DEFAULT_BETAS, 1.0, False, 1.0, True, 0.0, 1.0,
                      False)
    return entry.step(("w", 0), entry.law, SC.StepContext(None, 1, 1, tracked=frozenset()))


def _reading(name: str, input_kurt: float) -> float:
    """`StepConstants.function_space`'s reading ``name`` of `_sign_step` alone (2 sequences of 2 positions)."""
    constants = SC.StepConstants({("w", 0): _sign_step(input_kurt)}, loss_gradient_ms=1e-3, batch=2, seq_len=2,
                                 classes=4, loss_seed=1.0, law="cross_entropy", betas=DEFAULT_BETAS, loss_rows=4)
    return constants.function_space()[name]


def _probed_norm(kurt: float):
    """`SC.gradient_spectrum` of one use on 8 x 8 whose inputs, of kurtosis ``kurt``, have a sloped probe spectrum."""
    x = SC.Stat(1.0, kurt=kurt, spectrum=np.linspace(0.5, 1.5, 8))
    return SC.gradient_spectrum(SC.GradientLaw(8, SC.dense_columns(8, 1, x), 1.0, SC.Stat(0.1), 1.0, True, x))


def _tied_norm(tied: bool):
    """`SC.gradient_spectrum` of one use on 8 x 8 whose inputs, of kurtosis 2, zero a whole row at once where
    ``tied``."""
    x = SC.Stat(1.0, kurt=2.0, row_atom=SC.PointMass(0.5, zero=True) if tied else None)
    return SC.gradient_spectrum(SC.GradientLaw(8, SC.dense_columns(8, 1, x), 1.0, SC.Stat(0.1), 1.0, True, x))


def _use_laws(*law):
    """`SC.use_law` of both sides of `_dense_law`."""
    law = _dense_law(*law)
    return SC.use_law(law, 0), SC.use_law(law, 1)


def _gain_bounds(exponent: float, uses: int = 4, kurt: float = 3.0):
    """`SC.gain_bounds` on a flat dense gradient of ``uses`` uses over 8 x 8, its inputs of kurtosis ``kurt``."""
    x = SC.Stat(1.0, kurt=kurt)
    law = SC.GradientLaw(8, SC.dense_columns(8, uses, x), 1.0, SC.Stat(0.1), float(uses), True, x)
    return SC.gain_bounds(law, exponent)


def _own_norm(uses: int, rows: int, cols: int) -> None:
    """`SC._own_norm` on a flat dense gradient of ``uses`` uses over rows x cols."""
    x = SC.Stat(1.0)
    law = SC.GradientLaw(rows, SC.dense_columns(cols, uses, x), 1.0, SC.Stat(0.1), float(uses), True, x)
    SC._own_norm(law, SC.gradient_spectrum(law)[0], "Muon's quintic")


PLANTS = {
    "tensor_engine.gaussian_moments:pairing_counts": Plant(
        lambda: _cleared_pairing_counts(0), lambda: _cleared_pairing_counts(2), raises=ValueError),
    "tensor_engine.gaussian_moments:_power_sums": guards(
        GM._power_sums, ([1.0, 2.0], 2), [([-1.0, 2.0], 2), (([1.0, 2.0], [1.0]), 2)]),
    "tensor_engine.gaussian_moments:_recurrence": guards(
        GM._recurrence, ([ONE, ONE, 2 * ONE],), [([ONE, 0 * ONE, -ONE],)]),
    "tensor_engine.gaussian_moments:_ends": guards(
        GM._ends, (mpmath.iv.mpf(1) / 3,), [(mpmath.iv.mpf([1, mpmath.inf]),)]),
    "tensor_engine.gaussian_moments:_isolate": guards(
        GM._isolate, ([Fraction(3), Fraction(-4), ONE], [1.0, 3.0]),
        [([Fraction(3), Fraction(-4), ONE], [1.0, 1.0]), ([Fraction(-1), Fraction(0), ONE], [5.0, 6.0])]),
    "tensor_engine.gaussian_moments:_rule": (
        Plant(lambda: _rule([2 * ONE], [ONE, ONE], 1, True, MASS_ONE_RADAU, _tilted_weight),
              lambda: _rule([2 * ONE], [ONE, ONE], 1, True, MASS_ONE_RADAU), raises=ValueError),
        Plant(lambda: _rule([0 * ONE], [ONE, ONE], 1, True, MASS_ONE_RADAU),
              lambda: _rule([2 * ONE], [ONE, ONE], 1, True, MASS_ONE_RADAU), raises=ValueError)),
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
    "tensor_engine.use_limit:_concentrates": guards(
        UL._concentrates, (np.array([1.0, 1.0, 1.0, 0.0]), "rows"), [(np.array([1.0, 1.0, 0.0, 0.0]), "rows")],
        FirstStepRefused),
    "tensor_engine.use_limit:normalised_step": guards(
        lambda block: UL.normalised_step(FLAT, *UNIT, block), ("rows",), [("diagonal",)]),
    "tensor_engine.use_limit:normalised_action": guards(
        lambda spaces, block: UL.normalised_action(spaces, *UNIT, block), (FLAT, "rows"),
        {(FLAT, "diagonal"): ValueError, (None, "rows"): FirstStepRefused}),
    "tensor_engine.use_limit:factored_action": guards(
        lambda spaces: UL.factored_action(spaces, *UNIT), (FLAT,), [(None,)], FirstStepRefused),
    "tensor_engine.use_limit:balanced_step": guards(
        lambda spaces, iterations, size: UL.balanced_step(spaces, np.ones(size), np.ones(size), iterations, 1e-3),
        (FLAT, 11, 64), {(FLAT, 10, 64): ValueError, (COHERENT, 11, 4096): FirstStepRefused}),
    "tensor_engine.spectral_law:_gamma_shape": (
        *guards(SL._norm_rule, (0.5,), [(0.49,)], FirstStepRefused),
        *guards(SL._gamma_moment, (0.5, 0.5), [(0.49, 0.5)], FirstStepRefused)),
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
    "tensor_engine.step_constants:_uncontradicted": Plant(
        lambda: SC._uncontradicted(SC.Stat(1.0, kurt=6.0)), lambda: SC._uncontradicted(SC.Stat(1.0)),
        fired=lambda taken: taken is None, silent=lambda taken: taken == UL.GAUSSIAN),
    "tensor_engine.step_constants:use_law": guards(
        _use_laws, (1.0, 3.0), [(6.0, 3.0), (3.0, 1.8), (3.0, 3.0, SC.PointMass(2 / 3, zero=True)),
                                (3.0, 3.0, None, 0.5)], FirstStepRefused),
    "tensor_engine.use_limit:_premise": guards(
        UL._premise, (FLAT, (UL.CONSTANT, UL.GAUSSIAN), "a row step", (1,)), {
            (FLAT, (UL.GAUSSIAN, UL.CONSTANT), "a row step", (1,)): FirstStepRefused,
            (CORRELATED, (UL.CONSTANT, UL.GAUSSIAN), "a row step", (1,)): FirstStepRefused,
            (SHARED, (UL.CONSTANT, UL.GAUSSIAN), "a row step", (1,)): FirstStepRefused,
            (FLAT, (UL.GAUSSIAN, "gamma"), "a row step", (1,)): ValueError,
            (FLAT, (UL.GAUSSIAN, None), "a row step", (1,)): ValueError,
            (FLAT, (UL.GAUSSIAN, UL.CONSTANT), "a column step's action", (1,), (1,)): FirstStepRefused}),
    "tensor_engine.use_limit:_taken": guards(UL._taken, (UL.GAUSSIAN,), [(None,), ("gamma",)]),
    "tensor_engine.step_constants:gaussian_sides": guards(
        lambda signals, inputs: SC.gaussian_sides(_dense_law(signals, inputs), "a reading"), (3.0, 3.0),
        [(6.0, 3.0), (3.0, 1.8), (3.0, 1.0)], FirstStepRefused),
    "tensor_engine.step_constants:white_inputs": guards(
        _white_inputs, (0.0,), [(0.5,), (0.5, "spectrum", 4), (0.5, "profile"), (0.5, "along")], FirstStepRefused),
    "tensor_engine.calculus:Wrapper.action_ratio": guards(
        _rms_scaled_ratio, (Elementwise(memory_class="fixed"),),
        [(Elementwise(memory_class="fixed"), 0.5), (Identity(memory_class="fixed"),)], FirstStepRefused),
    "tensor_engine.step_constants:fixed_support": guards(_fixed_support, (0.0,), [(0.5,), (0.5, 0)],
                                                         FirstStepRefused),
    "tensor_engine.step_constants:ParamStep.incoherent": guards(
        lambda kurt: _sign_step(kurt).incoherent(4), (3.0,), [(6.0,), (1.8,)], FirstStepRefused),
    "tensor_engine.step_constants:Readings.__getitem__": guards(
        _reading, ("rms", 3.0), [("rms", 6.0), ("greedy", 1.8)], FirstStepRefused),
    "tensor_engine.step_constants:_single_norms": (
        *guards(_probed_norm, (3.0,), [(6.0,), (1.0,)], FirstStepRefused),
        *guards(_tied_norm, (False,), [(True,)], FirstStepRefused)),
    "tensor_engine.step_constants:gain_bounds": (
        *guards(_gain_bounds, (0.5,), [(7.0,), (6.75,)], FirstStepRefused),
        *guards(_gain_bounds, (0.5, 1, 6.0), [(2.5, 1, 6.0)], FirstStepRefused)),
    "tensor_engine.spectral_law:moment_bounds": guards(SL.moment_bounds, (3.2, 0.5), [(3.2, 2.5), (3.2, -0.5)]),
    "tensor_engine.step_constants:_own_norm": guards(_own_norm, (8, 8, 8), [(2, 2, 2), (8, 2, 64)], FirstStepRefused),
    "tensor_engine.newton_schulz:orthogonal_linear_fraction": guards(
        NS.orthogonal_linear_fraction, (4, 4), [(2, 2), (3, 2)], FirstStepRefused),
}
