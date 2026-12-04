"""Planted faults of the spectral law's, the Gaussian moments', the quadratic forms' and the uses' width limit's
refusals, and of the refusals where a law normalised at E ||G||_F^2 meets a step that divides by each one's norm."""
from __future__ import annotations

import dataclasses
import math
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
    value on the inputs, whose coordinates are i.i.d.: Gaussian rows where nothing declared says otherwise)."""
    gaussian = math.isclose(input_kurt, 3.0) and atom is None and abs_mean is None
    x = SC.Stat(1.0, kurt=input_kurt, atom=atom, abs_mean=abs_mean, row=SC.GAUSSIAN_ROWS if gaussian else SC.IID_ROWS)
    return SC.GradientLaw(8, SC.dense_columns(8, 4, x), 1.0, SC.Stat(0.1, kurt=signal_kurt), 4.0, True, x)


def _inputs_law(x, uses: int = 1, signals=SC.Stat(0.1, row=SC.GAUSSIAN_ROWS)):
    """A dense law of ``uses`` uses of the inputs ``x`` (8 coordinates) under 8 i.i.d. Gaussian signals."""
    return SC.GradientLaw(8, SC.dense_columns(8, uses, x), 1.0, signals, float(uses), True, x)


def _white_inputs(slope: float = 0.0, declared: str = "spectrum", features: int = 8, row=SC.GAUSSIAN_ROWS,
                  mean: float = 0.0):
    """`SC.white_inputs` of 4 uses of 8 inputs of the row law ``row`` and that mean, whose ``declared`` second
    moments (a probe spectrum over ``features``, or a profile) run from 1 - slope to 1 + slope."""
    from tensor_engine.along import Along
    ms = np.linspace(1.0 - slope, 1.0 + slope, features)
    return SC.white_inputs(_inputs_law(SC.Stat(1.0, row=row, along=Along(mean), **{declared: ms}), 4), "a reading")


def _one_use_inputs(read, row=SC.IID_ROWS, slope: float = 0.0, abs_mean: float | None = 0.7):
    """``read`` (`SC.own_fourth`, `SC.own_magnitude`) of one use of 8 inputs of kurtosis 6 with the row law ``row``
    and that declared E|x|, under a probe spectrum of that slope."""
    spectrum = np.linspace(1.0 - slope, 1.0 + slope, 8)
    law = _inputs_law(SC.Stat(1.0, kurt=6.0, abs_mean=abs_mean, row=row, spectrum=spectrum))
    return read(law) if read is SC.own_fourth else read(law, "a reading")


def _sparse(mass: float):
    """Unit i.i.d. entries of one magnitude, or zero with probability ``mass``."""
    if not mass:
        return SC.Stat(1.0, kurt=1.0, row=SC.IID_ROWS)
    return SC.Stat(1.0, kurt=1.0 / (1.0 - mass), atom=SC.PointMass(mass, zero=True), row=SC.IID_ROWS)


def _rms_scaled_ratio(inner, mass: float = 0.0, uses: int = 1):
    """The action ratio of ``inner`` over its realised RMS on ``uses`` dense uses of 8 inputs, each zero with
    probability ``mass``."""
    from tensor_engine.update_norms import UnitRMS
    return UnitRMS(inner, by="actual").action_ratio(_inputs_law(_sparse(mass), uses), DEFAULT_BETAS)


def _clipped_ratio(inner, d: float, signals=_sparse(0.0)):
    """The action ratio of ``inner`` clipped at RMS ``d`` on one dense use of 8 inputs of one magnitude."""
    from tensor_engine.update_norms import Clipped
    return Clipped(inner, d).action_ratio(_inputs_law(_sparse(0.0), signals=signals), DEFAULT_BETAS)


def _muon_ratio(row, uses: int = 1):
    """Muon's action ratio on ``uses`` dense uses of 8 Gaussian inputs whose rows hold the row law ``row``."""
    from tensor_engine.calculus import Orthogonal
    return Orthogonal().action_ratio(_inputs_law(SC.Stat(1.0, row=row), uses), DEFAULT_BETAS)


def _fixed_support(mass: float, side: int = 1, row=SC.IID_ROWS):
    """`SC.fixed_support` of one dense use of 8 signals on 8 inputs, each entry of ``side`` (0: the signals, 1: the
    inputs) zero with probability ``mass`` and holding the row law ``row``."""
    sides = [_sparse(0.0), _sparse(0.0)]
    sides[side] = dataclasses.replace(_sparse(mass), row=row)
    signals, x = sides
    return SC.fixed_support(_inputs_law(x, signals=signals), "a reading")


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


def _norm_shape(row, slope: float = 0.0):
    """`SC.norm_shape` of 8 inputs of kurtosis 2 with the row law ``row`` under a probe spectrum of that slope."""
    spectrum = np.linspace(1.0 - slope, 1.0 + slope, 8)
    return SC.norm_shape(SC.Stat(1.0, kurt=2.0, row=row, spectrum=spectrum), "inputs", spectrum, 4.0)


def _use_laws(*law):
    """`SC.use_law` of both sides of `_dense_law`."""
    law = _dense_law(*law)
    return SC.use_law(law, 0), SC.use_law(law, 1)


def _gain_bounds(exponent: float, uses: int = 4, kurt: float = 3.0):
    """`SC.gain_bounds` on a flat dense gradient of ``uses`` uses over 8 x 8, its inputs i.i.d. of kurtosis
    ``kurt`` and its signals i.i.d. Gaussian."""
    x = SC.Stat(1.0, kurt=kurt, row=SC.IID_ROWS)
    law = SC.GradientLaw(8, SC.dense_columns(8, uses, x), 1.0, SC.Stat(0.1, row=SC.GAUSSIAN_ROWS), float(uses), True, x)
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
    "tensor_engine.step_constants:white_inputs": (
        *guards(_white_inputs, (), [(0.5,), (0.5, "spectrum", 4), (0.5, "profile"), (0.0, "spectrum", 8, None),
                                    (0.0, "spectrum", 8, SC.SCALED_ROWS)], FirstStepRefused),
        *guards(_white_inputs, (0.0, "spectrum", 8, SC.IID_ROWS), [(0.0, "spectrum", 8, SC.IID_ROWS, 0.5)],
                FirstStepRefused)),
    "tensor_engine.step_constants:own_fourth": guards(
        _one_use_inputs, (SC.own_fourth,), [(SC.own_fourth, SC.IID_ROWS, 0.5), (SC.own_fourth, SC.GAUSSIAN_ROWS, 0.5)],
        FirstStepRefused),
    "tensor_engine.step_constants:own_magnitude": guards(
        _one_use_inputs, (SC.own_magnitude,), [(SC.own_magnitude, None), (SC.own_magnitude, SC.FIXED_ROWS),
                                               (SC.own_magnitude, SC.IID_ROWS, 0.5),
                                               (SC.own_magnitude, SC.IID_ROWS, 0.0, None)], FirstStepRefused),
    "tensor_engine.calculus:Wrapper.action_ratio": guards(
        _rms_scaled_ratio, (Elementwise(memory_class="fixed"),),
        [(Elementwise(memory_class="fixed"), 0.5), (Elementwise(memory_class="fixed"), 0.0, 4),
         (Identity(memory_class="fixed"),)], FirstStepRefused),
    "tensor_engine.update_norms:Clipped.action_ratio": guards(
        _clipped_ratio, (Identity(memory_class="fixed"), 0.5),
        [(Identity(memory_class="fixed"), 0.5, SC.Stat(0.1, row=SC.GAUSSIAN_ROWS)),
         (Identity(memory_class="fixed"), 100.0, SC.Stat(0.1, row=SC.GAUSSIAN_ROWS)),
         (Elementwise(memory_class="fixed"), 0.5, _sparse(0.5))], FirstStepRefused),
    "tensor_engine.calculus:Orthogonal.action_ratio": guards(
        _muon_ratio, (SC.GAUSSIAN_ROWS,), [(None,), (SC.SCALED_ROWS,)], FirstStepRefused),
    "tensor_engine.step_constants:fixed_support": guards(
        _fixed_support, (0.0,), [(0.5,), (0.5, 0), (0.0, 1, None), (0.0, 0, None)], FirstStepRefused),
    "tensor_engine.step_constants:ParamStep.incoherent": guards(
        lambda kurt: _sign_step(kurt).incoherent(4), (3.0,), [(6.0,), (1.8,)], FirstStepRefused),
    "tensor_engine.step_constants:Readings.__getitem__": guards(
        _reading, ("rms", 3.0), [("rms", 6.0), ("greedy", 1.8)], FirstStepRefused),
    "tensor_engine.step_constants:norm_shape": guards(
        _norm_shape, (SC.IID_ROWS,), [(None,), (SC.SCALED_ROWS,), (frozenset({"d"}),), (SC.IID_ROWS, 0.5),
                                      (SC.GAUSSIAN_ROWS, 0.5)], FirstStepRefused),
    "tensor_engine.step_constants:gain_bounds": (
        *guards(_gain_bounds, (0.5,), [(7.0,), (6.75,)], FirstStepRefused),
        *guards(_gain_bounds, (0.5, 1, 6.0), [(2.5, 1, 6.0)], FirstStepRefused)),
    "tensor_engine.spectral_law:moment_bounds": guards(SL.moment_bounds, (3.2, 0.5), [(3.2, 2.5), (3.2, -0.5)]),
    "tensor_engine.step_constants:_own_norm": guards(_own_norm, (8, 8, 8), [(2, 2, 2), (8, 2, 64)], FirstStepRefused),
    "tensor_engine.newton_schulz:orthogonal_linear_fraction": guards(
        NS.orthogonal_linear_fraction, (4, 4), [(2, 2), (3, 2)], FirstStepRefused),
}
