"""`response_correction`: P99 (29) against its quadrature and the round-2 Muon referee's predictions, and the rule's
conditions on a TrainingScale (`cl-referee-muon-r2:referee/muon_r2/p99_predict.out`, `delta_nl_summary.out`)."""
import json
import math
import time
import tracemalloc
from fractions import Fraction

import numpy as np
import pytest

from experiments.fuzz.quadratic import Quadratic
from tensor_engine import Mono, derive_for
from tensor_engine.calculus import MUON, Orthogonal, Sphere
from tensor_engine.cubic_response import cubic_response, purity
from tensor_engine.graph import Graph
from tensor_engine.parameterization import parameterize
from tensor_engine.linear_lag import contraction, passing_from
from tensor_engine.response_correction import (FIRST_ORDER_CORRECTION, exponent_shift, first_order,
                                               response_conditions, worst_shift)
from tensor_engine.rules_data import export_rules, load_rules
from tensor_engine.sde import CertificateStatus, Exposure, TrainingScale, parameter_schedules, schedule
from tensor_engine.torch_optim import DEFAULT_BETAS

Q = MUON.transform.singular_value_rules().singular_value_map
RATIO = 0.1             # the harness's per-entry A / sigma at B = 1
DECIMALS = 1.5e-4       # four printed decimals and the seeded Monte Carlo's j, S


@pytest.fixture(scope="module")
def square8():
    return cubic_response(Q, 8, 8, rel_se=0)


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
    predicted = _predicted(momentum, _long_run_root(momentum, tokens, square8), square8)
    assert predicted == pytest.approx(referee, abs=DECIMALS)


def test_referees_fixed_batch_prediction(square8):
    """Along fixed_batch A falls as 1 / D: the referee's D exponent moves by -0.0201 (measured -0.019 +- 0.004)."""
    shift = -_predicted(0.95, _long_run_root(0.95, 2048, square8), square8, (1, 1 / 2, 1 / 4))
    assert shift == pytest.approx(-0.0201, abs=DECIMALS)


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
        assert [c.holds for c in response_conditions(filter_, square8, training, Exposure())] == [None]


@pytest.mark.slow
def test_conditions_report_the_correction_outside_the_linear_regime(square8):
    """A / sigma 0.1 per entry at D = 2048, B in [1, 4]: the lag holds, the initial SNR is nonlinear (rank-one kappa,
    kappa A_max > 0.3, so Delta_1 is an upper estimate) and the reading names the derived correction."""
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 4), ("tokens", 2048, 8192)),
                             mean_noise_ratio=RATIO * math.sqrt(2048))
    lag, nonlinear, induced = response_conditions(MUON.transform.momentum_filter(None), square8, training, Exposure())
    assert lag.holds and nonlinear.holds is False
    assert FIRST_ORDER_CORRECTION in nonlinear.stated.entails
    assert "times the derived correction" in nonlinear.stated.statement
    assert "an upper estimate" in nonlinear.stated.statement
    assert induced.stated.statement.startswith("Diagnostic")



def test_without_a_base_shape_only_the_lag_is_evaluated():
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 4), ("tokens", 2048, 8192)),
                             mean_noise_ratio=RATIO * math.sqrt(2048))
    lag, nonlinear = response_conditions(MUON.transform.momentum_filter(None), None, training, Exposure())
    assert lag.holds and nonlinear.holds is None and "not evaluated" in nonlinear.stated.statement


@pytest.mark.slow
def test_condition_gates_on_the_leading_term_and_reports_the_derived_shift(square8):
    """Nesterov 0.5, B in [4, 64], D in [256, 4096], the harness offset's purity: the leading term |kappa| A_max / z0
    exceeds the tolerance, so (b) fails and the rule reads √(B/D) times the derived correction, its smaller derived
    exponent shift Delta_1 reported beside it."""
    filter_ = Orthogonal(momentum=0.5).momentum_filter(None)
    ratio = 0.0477                                    # per-sample, per-entry A / sigma at D = 256
    training = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 4, 64), ("tokens", 256, 4096)),
                             mean_noise_ratio=ratio * 16)
    tau = purity(Quadratic()._unit_offset().numpy())
    amplitude = filter_.amplification ** 2 * square8.size * ratio ** 2 * 64
    proxy = abs(square8.kappa(tau)) * amplitude / contraction(filter_, ratio * 8, 4)
    nonlinear = response_conditions(filter_, square8, training, Exposure(), tau=tau)[1]
    assert proxy > 0.02 and nonlinear.holds is False
    assert f"|kappa| A_max / z0 = {proxy:.3g}" in nonlinear.stated.statement
    assert "times the derived correction, exponent shift Delta_1 = +0.017" in nonlinear.reading


def test_without_a_purity_the_gate_reads_the_largest_kappa_not_the_worst_shifts_endpoint(square8):
    """Nesterov 0.5, A / sigma 0.01 at D = 4096, B in [1, 64]: z0 < ln 2, so Delta_1's worst endpoint is tau = 1/8
    while |kappa| is largest at rank one; the leading term reads rank one's."""
    filter_ = Orthogonal(momentum=0.5).momentum_filter(None)
    nonlinear = response_conditions(filter_, square8, _scale((1, 64), (4096, 4096), 0.64), Exposure())[1]
    z0 = contraction(filter_, 0.08, 64)
    assert z0 < math.log(2) and worst_shift(square8, filter_.amplification ** 2 * 64 * 0.64e-2, z0,
                                            (1, 8, 64))[1] == 1 / 8
    assert f"|kappa| {abs(square8.kappa(1.0)):.4g}" in nonlinear.stated.statement
    assert "at tau 0.125" in nonlinear.stated.statement


def test_self_induced_snr_fails_outside_the_window_and_its_refusal_keeps_b(square8, monkeypatch):
    """Nesterov 0.95 at A / sigma 0.1, B in [4, 64], D in [256, 4096]: the stationary self-induced SNR leaves the 8x8
    window, so (c) fails (a diagnostic); where its recursion refuses, (c) is unevaluated and (b) keeps its failure."""
    filter_ = Orthogonal(momentum=0.95).momentum_filter(None)
    training = _scale((4, 64), (256, 4096), 0.1)
    _, nonlinear, induced = response_conditions(filter_, square8, training, Exposure())
    assert induced.holds is False and induced.reading == "outside the window (diagnostic)"
    assert nonlinear.holds is False

    def unstable(*_):
        raise ValueError("the recursion is unstable")
    monkeypatch.setattr("tensor_engine.response_correction.stationary_snr", unstable)
    _, kept, refused = response_conditions(filter_, square8, training, Exposure())
    assert (kept.holds, kept.reading) == (False, nonlinear.reading)
    assert refused.holds is None and "unstable" in refused.reading


def _scale(batches, tokens, ratio):
    return TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", *batches), ("tokens", *tokens)),
                         mean_noise_ratio=ratio)


def test_schedule_states_the_conditions_unevaluated_without_a_batch_range():
    """A batch range 1-1 (the weak-force convention's): the conditions are not evaluated, at no cost, and say so in
    the schedule's status; (d) unverified and (e) passed are still attached."""
    scheduled = schedule(Orthogonal(), _scale((1, 1), (1, 1), 0.05), betas=DEFAULT_BETAS)
    status = {c.name: c for c in scheduled.response_status}
    assert status["linear-response duration"].status is CertificateStatus.UNCHECKED
    assert "batch range" in status["linear-response duration"].reading
    assert status["susceptibility premise unverified"].reading == "premise unverified"
    assert status["fixed beta, co-scaled eps"].status is CertificateStatus.PASSED


def _graph(m, n):
    """A hidden m x n matrix W with base sizes recorded, as a trace records them."""
    g = Graph()
    hidden = g.act(g.linear(g.input("x", g.dim("in", base_size=8)), g.dim("hidden", base_size=n), "W_in"), "relu")
    g.loss(g.linear(hidden, g.dim("out", base_size=m), "W"))
    return g


def _status(m, n, training):
    schedules = parameter_schedules(derive_for(_graph(m, n), MUON), MUON, training, base_betas=DEFAULT_BETAS)
    return schedules["W"], {c.name: c for c in schedules["W"].response_status}


def test_a_renormalised_step_is_not_read_as_its_transforms_map():
    """Muon on the sphere (HyperP's step): the linear surrogate and the cubic response model the free readout, so
    (a)-(c) are not evaluated; (d) and (e) stay attached."""
    sphere = Sphere(MUON)
    schedules = parameter_schedules(derive_for(_graph(8, 8), sphere), sphere, _scale((4, 64), (256, 4096), 0.01),
                                    base_betas=DEFAULT_BETAS)
    status = {c.name: c for c in schedules["W"].response_status}
    assert status["linear-response duration"].status is CertificateStatus.UNCHECKED
    assert "renormalises" in status["linear-response duration"].reading
    assert "initial-SNR nonlinearity" not in status and "self-induced filtered SNR" not in status
    assert status["susceptibility premise unverified"].reading == "premise unverified"


def test_degenerate_ranges_are_refused_with_a_reason():
    """Tokens 2-3 at B up to 4: a corner runs under one step; the conditions are not evaluated, the schedule
    completes."""
    _, status = _status(8, 8, _scale((1, 4), (2, 3), 0.01))
    assert status["linear-response duration"].status is CertificateStatus.UNCHECKED
    assert "less than one step" in status["linear-response duration"].reading


def test_a_failed_lag_qualifies_the_rule_in_its_status():
    """Tokens 4-8 at B up to 4 run one or two steps against K* = 320: the lag fails, the exponents stay (as a failed
    offset certificate leaves them) and the status carries the reason."""
    scheduled, status = _status(8, 8, _scale((1, 4), (4, 8), 0.01))
    assert scheduled.lr == Mono.of(batch="1/2", tokens="-1/2")
    assert status["linear-response duration"].status is CertificateStatus.FAILED
    assert "shortest run 1" in status["linear-response duration"].reading


def test_the_status_travels_with_the_exported_rules():
    """The rule and its JSON export carry each condition's status and reading; loading restores them."""
    training = _scale((1, 4), (4, 8), 0.01)
    derivation = derive_for(_graph(8, 8), MUON)
    rules = parameterize(derivation, MUON, training=training, base_betas=DEFAULT_BETAS)
    exported = export_rules(derivation, rules, optimizer=MUON, training=training, base_betas=DEFAULT_BETAS,
                            base_sizes={"width": 1, "batch": 1, "tokens": 4})
    data = json.loads(json.dumps(exported))
    exported = {c["name"]: c for c in data["parameters"]["W"]["diagnostics"]["response_status"]}
    assert exported["linear-response duration"]["status"] == "failed"
    assert load_rules(data).rules["W"].response_status == rules["W"].response_status != ()


def test_a_large_base_shape_is_left_to_validate_in_bounded_time_and_memory():
    """A 256x1024 Muon layer: (b) and (c) are not evaluated at derivation time (cost), the schedule completes in
    seconds and little memory."""
    tracemalloc.start()
    start = time.perf_counter()
    _, status = _status(256, 1024, _scale((1, 4), (8192, 32768), 0.025 * math.sqrt(8192)))
    elapsed, peak = time.perf_counter() - start, tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert status["initial-SNR nonlinearity"].status is CertificateStatus.UNCHECKED
    assert "cost" in status["initial-SNR nonlinearity"].reading and "self-induced filtered SNR" not in status
    assert elapsed < 30 and peak < 2 ** 28


def test_exposure_reads_the_conditions_at_the_parameters_data(square8):
    """An expert seeing a quarter of the data (`Exposure(constant=1/4)`) with A ~ D^-1/4: its per-sample A / sigma is
    read at D / 4 and its batches are B / 4."""
    training = _scale((1, 4), (8192, 32768), 0.05)
    training = TrainingScale(Mono.of(tokens="-1/4"), axis_ranges=training.axis_ranges, mean_noise_ratio=0.05)
    filter_ = MUON.transform.momentum_filter(None)
    whole = response_conditions(filter_, None, training, Exposure())[0].stated.statement
    expert = response_conditions(filter_, None, training, Exposure(constant=Fraction(1, 4)))[0].stated.statement
    assert f"A / sigma {0.05 * 8192 ** -0.25:.3g}," in whole
    assert f"D = 2048: A / sigma {0.05 * 2048 ** -0.25:.3g}," in expert and expert != whole


def test_worst_shift_is_the_worse_endpoint_not_the_largest_kappa(square8):
    """8x8, z0 = 0.5 (below ln 2: Delta_1's kappa coefficient changes sign), A_max = 10: kappa(1) gives -0.018, the
    flat endpoint kappa(1/8) +0.023, and the worse one is taken."""
    rank_one = exponent_shift(first_order(10 / 4, 0.5, square8.kappa(1.0), square8.nu, 64))
    shift, tau = worst_shift(square8, 10.0, 0.5, (1.0, 2.0, 4.0))
    assert (round(rank_one, 3), round(shift, 3), tau) == (-0.018, 0.023, 1 / 8)


@pytest.mark.slow
def test_schedule_reads_the_base_shape_from_the_geometry():
    """An 8x8 hidden matrix (base sizes recorded, as a trace records them) at the 0.95 arm's TrainingScale: (a)-(c)
    evaluated at the base shape its geometry records, (b) failing at kappa's rank-one endpoint, so the rule reads
    √(B/D) times the derived correction."""
    scheduled, status = _status(8, 8, _scale((1, 4), (8192, 32768), 0.025 * math.sqrt(8192)))
    stated = {a.name: a.statement for a in scheduled.assumes}
    assert status["initial-SNR nonlinearity"].status is CertificateStatus.FAILED
    assert "times the derived correction" in status["initial-SNR nonlinearity"].reading
    assert "at the base shape 8x8" in stated["initial-SNR nonlinearity"]
    assert "times the derived correction, exponent shift Delta_1 = +0.037" in stated["initial-SNR nonlinearity"]
    needed = passing_from(MUON.transform.momentum_filter(None), 0.025, (1.0, 4.0))
    assert "self-induced filtered SNR" in stated
    assert f"A / sigma 0.025, K* = {needed} " in stated["linear-response duration"]
