"""`response_correction`: P99 (29) against its quadrature and the round-2 Muon referee's predictions, and the rule's
conditions on a TrainingScale (`cl-referee-muon-r2:referee/muon_r2/p99_predict.out`, `delta_nl_summary.out`)."""
import math

import numpy as np
import pytest

from experiments.fuzz.quadratic import Quadratic
from tensor_engine import Mono, derive_for
from tensor_engine.calculus import MUON, Orthogonal
from tensor_engine.cubic_response import cubic_response, purity
from tensor_engine.graph import Graph
from tensor_engine.linear_lag import contraction
from tensor_engine.response_correction import (FIRST_ORDER_CORRECTION, NOT_EVALUATED, exponent_shift, first_order,
                                               response_conditions)
from tensor_engine.sde import TrainingScale, parameter_schedules, schedule
from tensor_engine.torch_optim import DEFAULT_BETAS

Q = MUON.transform.singular_value_rules().singular_value_map
RATIO = 0.1             # the harness's per-entry A / sigma at B = 1
DECIMALS = 1.5e-4       # four printed decimals and the seeded Monte Carlo's j, S


@pytest.fixture(scope="module")
def square8():
    return cubic_response(Q, 8, 8)


def _root(big_r):
    """The z with e^z + z - 1 = R (bisection)."""
    low, high = 0.0, 80.0
    for _ in range(200):
        low, high = ((low + high) / 2, high) if math.exp((low + high) / 2) + (low + high) / 2 - 1 < big_r else \
            (low, (low + high) / 2)
    return low


@pytest.mark.parametrize("kappa, d, nu, big_r, expected", [(0.0082, 64, 0.013, 30.0, 0.00251897),
                                                           (0.04, 8, 0.1, 500.0, 0.00662652),
                                                           (-0.01, 16, 0.05, 5.0, 0.00108000)])
def test_closed_form_is_the_referees_quadrature(kappa, d, nu, big_r, expected):
    """(29) at A = 1 equals (27) by quadrature (the referee's three parameter sets, 8 decimals)."""
    assert first_order(1.0, _root(big_r), kappa, nu, d) == pytest.approx(expected, abs=5e-9)


def _long_run_root(momentum, tokens, square8):
    """The referee's z0: the root of e^z + z - 1 = R with P99's R over the long-run covariance (P116 (40)-(41), its
    A_3 bound), as p99_predict.py computes it."""
    filter_ = Orthogonal(momentum=momentum).momentum_filter(None)
    amplitude, trace = _amplitude(filter_, square8), square8.size * square8.j ** 2
    a3 = 1 + 2 * float(np.sum(filter_.autocorrelation()(np.arange(1, 20_000)) ** 3))
    long_run = filter_.amplification ** 2 * trace + a3 * (square8.noise - trace)
    return _root(4 * square8.j ** 2 * amplitude * tokens / long_run)


def _realised(momentum, tokens):
    """The engine's z0: the exact surrogate's realised contraction."""
    return contraction(Orthogonal(momentum=momentum).momentum_filter(None), RATIO, tokens)


def _amplitude(filter_, square8):
    """A = rho^2 d r^2 at B = 1."""
    return filter_.amplification ** 2 * square8.size * RATIO ** 2


def _predicted(momentum, z0, square8, factors=(1, 2, 4)):
    """The harness's fitted Delta at contraction z0, kappa at the harness offset's purity."""
    kappa = square8.kappa(purity(Quadratic()._unit_offset().numpy()))
    filter_ = Orthogonal(momentum=momentum).momentum_filter(None)
    return exponent_shift(first_order(_amplitude(filter_, square8), z0, kappa, square8.nu, square8.size), factors)


def test_hermite_multiplier_is_the_claims():
    """A_3 = 1 + 2 sum_l r_l^3 from the declared filter's autocorrelation: claim nesterov_hermite_multiplier's 8.11555."""
    rho = Orthogonal(momentum=0.95).momentum_filter(None).autocorrelation()(np.arange(1, 20_000))
    assert 1 + 2 * float(np.sum(rho ** 3)) == pytest.approx(8.11555, abs=5e-6)


@pytest.mark.parametrize("momentum, tokens, referee", [(0.95, 512, 0.1000), (0.95, 2048, 0.0751),
                                                       (0.95, 8192, 0.0571), (0.95, 32768, 0.0457),
                                                       (0.5, 512, 0.0060), (0.5, 2048, 0.0044), (0.5, 8192, 0.0033)])
def test_referees_predictions_from_its_long_run_root(square8, momentum, tokens, referee):
    """The referee's fixed_tokens Delta (p99_predict.out, long-run S_LR with the A_3 bound) is (29) at its z0."""
    assert _predicted(momentum, _long_run_root(momentum, tokens, square8), square8) == pytest.approx(referee, abs=DECIMALS)


def test_referees_fixed_batch_prediction(square8):
    """Along fixed_batch A falls as 1 / D: the referee's D exponent moves by -0.0201 (measured -0.019 +- 0.004)."""
    assert -_predicted(0.95, _long_run_root(0.95, 2048, square8), square8, (1, 1 / 2, 1 / 4)) == pytest.approx(-0.0201, abs=DECIMALS)


@pytest.mark.parametrize("tokens, engine", [(512, 0.0966), (2048, 0.0729), pytest.param(32768, 0.0450,
                                                                                    marks=pytest.mark.slow)])
def test_engine_prediction_at_the_realised_contraction(square8, tokens, engine):
    """The engine reads z0 off the exact surrogate (within 7% of the referee's root: the only difference between
    the two predictions), and `FIRST_ORDER_CORRECTION` quotes its value."""
    realised, root = _realised(0.95, tokens), _long_run_root(0.95, tokens, square8)
    predicted = _predicted(0.95, realised, square8)
    assert abs(realised / root - 1) <= 0.07 and predicted == pytest.approx(engine, abs=DECIMALS)
    assert f"{predicted:+.3f}" in FIRST_ORDER_CORRECTION.statement


@pytest.mark.parametrize("tokens", (512, 2048, 8192))
def test_small_momentum_has_a_negligible_correction(square8, tokens):
    assert 0 < _predicted(0.5, _realised(0.5, tokens), square8) <= 0.006


def test_engine_fixed_batch_correction_has_the_opposite_sign(square8):
    shift = -_predicted(0.95, _realised(0.95, 2048), square8, (1, 1 / 2, 1 / 4))
    assert shift == pytest.approx(-0.0194, abs=DECIMALS)
    assert f"{shift:+.3f} at K0 = 2048 along fixed_batch" in FIRST_ORDER_CORRECTION.statement


def test_conditions_need_a_ratio_and_a_batch_range(square8):
    filter_ = MUON.transform.momentum_filter(None)
    for training in (TrainingScale(), TrainingScale.weak_force()):
        assert [c.holds for c in response_conditions(filter_, square8, training)] == [None]


@pytest.mark.slow
def test_conditions_report_the_correction_outside_the_linear_regime(square8):
    """A / sigma 0.1 per entry at D = 2048, B in [1, 4]: the lag holds, the initial SNR is nonlinear (rank-one kappa,
    kappa A_max > 0.3, so Delta_1 is an upper estimate) and the reading names the derived correction."""
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 4), ("tokens", 2048, 8192)),
                             mean_noise_ratio=RATIO * math.sqrt(2048))
    lag, nonlinear, induced = response_conditions(MUON.transform.momentum_filter(None), square8, training)
    assert lag.holds and nonlinear.holds is False
    assert FIRST_ORDER_CORRECTION in nonlinear.stated.entails
    assert "times the derived correction" in nonlinear.stated.statement
    assert "an upper estimate" in nonlinear.stated.statement
    assert induced.stated.statement.startswith("Diagnostic")



def test_without_a_base_shape_only_the_lag_is_evaluated():
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 4), ("tokens", 2048, 8192)),
                             mean_noise_ratio=RATIO * math.sqrt(2048))
    lag, nonlinear = response_conditions(MUON.transform.momentum_filter(None), None, training)
    assert lag.holds and nonlinear.holds is None and "not evaluated" in nonlinear.stated.statement


@pytest.mark.slow
def test_condition_gates_on_the_derived_shift_not_on_the_leading_proxy(square8):
    """Nesterov 0.5, B in [4, 64], D in [256, 4096], the harness offset's purity: the leading term |kappa| A_max / z0
    exceeds the tolerance, but the derived exponent shift Delta_1 is inside it, so the condition holds."""
    filter_ = Orthogonal(momentum=0.5).momentum_filter(None)
    ratio = 0.0477                                    # per-sample, per-entry A / sigma at D = 256
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 4, 64), ("tokens", 256, 4096)),
                             mean_noise_ratio=ratio * 16)
    tau = purity(Quadratic()._unit_offset().numpy())
    amplitude = filter_.amplification ** 2 * square8.size * ratio ** 2 * 64
    proxy = abs(square8.kappa(tau)) * amplitude / contraction(filter_, ratio * 8, 4)
    nonlinear = response_conditions(filter_, square8, training, tau=tau)[1]
    assert proxy > 0.02 and nonlinear.holds
    assert "Delta_1 = +0.017" in nonlinear.stated.statement


def _scale(batches, tokens, ratio):
    return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", *batches), ("tokens", *tokens)),
                         mean_noise_ratio=ratio)


def test_schedule_states_the_conditions_unevaluated_without_a_batch_range():
    """A batch range 1-1 (the weak-force convention's): the conditions are stated as not evaluated, at no cost; (d)
    and (e) are still attached."""
    assumes = schedule(Orthogonal(), _scale((1, 1), (1, 1), 0.05), betas=DEFAULT_BETAS).assumes
    assert NOT_EVALUATED in assumes
    assert {"susceptibility premise unverified", "fixed beta, co-scaled eps"} <= {a.name for a in assumes}


@pytest.mark.slow
def test_schedule_reads_the_base_shape_from_the_geometry():
    """An 8x8 hidden matrix (base sizes recorded, as a trace records them) at the 0.95 arm's TrainingScale: (a)-(c) evaluated at the base shape its geometry records,
    (b) failing at kappa's rank-one extreme, so the rule reads √(B/D) times the derived correction."""
    g = Graph()
    hidden = g.act(g.linear(g.input("x", g.dim("in", base_size=8)), g.dim("hidden", base_size=8), "W_in"), "relu")
    g.loss(g.linear(hidden, g.dim("out", base_size=8), "W"))
    training = _scale((1, 4), (8192, 32768), 0.025 * math.sqrt(8192))
    schedules = parameter_schedules(derive_for(g, MUON), MUON, training, base_betas=DEFAULT_BETAS)
    stated = {a.name: a.statement for a in schedules["W"].assumes}
    assert "at the base shape 8x8" in stated["initial-SNR nonlinearity"]
    assert "times the derived correction, exponent shift Delta_1 = +0.037" in stated["initial-SNR nonlinearity"]
    assert "self-induced filtered SNR" in stated and "K* = 270" in stated["linear-response duration"]
