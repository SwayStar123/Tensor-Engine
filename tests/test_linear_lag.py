"""`linear_lag`: the exact linear-response recursion of a declared filter on the frozen isotropic quadratic.

The Nesterov numbers are the P94 referee's (`cl-referee-p94:referee/p94/linear_exact.out`, an independent script for
Muon's filter written out by hand); the general realisation is checked against a direct unrolled convolution."""
import math

import numpy as np
import pytest

from tensor_engine.calculus import MUON, Orthogonal
from tensor_engine.linear_filter import Filter
from tensor_engine.linear_lag import (REACH, _run, contraction, duration_ladder, gain, optimum, passing_from, slope_lin,
                                      snr_path, stationary_snr)

REFEREE = 5e-4          # the referee printed three decimals
SLOPES = {             # (momentum, A / sigma, base tokens K0) -> exact linear slope over B = 1, 2, 4
    (0.95, 0.1, 128): 0.699, (0.95, 0.1, 512): 0.517, (0.95, 0.1, 2048): 0.490,
    (0.95, 0.025, 128): 0.698, (0.95, 0.025, 512): 0.542, (0.95, 0.025, 2048): 0.509,
    (0.5, 0.1, 128): 0.502, (0.5, 0.1, 512): 0.498, (0.5, 0.1, 2048): 0.499,
    (0.5, 0.025, 128): 0.506, (0.5, 0.025, 512): 0.501, (0.5, 0.025, 2048): 0.500,
}


@pytest.mark.parametrize("key", SLOPES)
def test_nesterov_slope_reproduces_the_referee(key):
    momentum, ratio, tokens = key
    transform = MUON.transform if momentum == 0.95 else Orthogonal(momentum=momentum)
    filter_ = transform.momentum_filter(None)
    assert slope_lin(filter_, ratio, tokens) == pytest.approx(SLOPES[key], abs=REFEREE)


@pytest.mark.parametrize("tokens, batch, mean, fluctuation, end, printed", [
    (512, 1, 0.30, 0.16, (0.136, 0.207), (0.1, 0.453, 0.346, 0.248, 0.355)),
    (2048, 4, 0.48, 0.20, (0.132, 0.255), (0.2, 0.78, 0.485, 0.287, 0.545)),
])
def test_snr_split_reproduces_the_referee(tokens, batch, mean, fluctuation, end, printed):
    """Muon's filter at A / sigma 0.1: the run means of the mean path and the self-induced fluctuation (two decimals
    in the report), their end values and the printed totals at t = 0, K/4, K/2, end and the run mean."""
    path = snr_path(MUON.transform.momentum_filter(None), 0.1 * math.sqrt(batch), tokens // batch)
    assert (round(float(path.mean.mean()), 2), round(float(path.fluctuation.mean()), 2)) == (mean, fluctuation)
    assert (path.mean[-1], path.fluctuation[-1]) == pytest.approx(end, abs=REFEREE)
    n = len(path.total)
    assert [*path.total[[0, n // 4, n // 2, -1]], path.run_mean] == pytest.approx(printed, abs=REFEREE)
    assert path.peak >= path.run_mean > 0


def _unrolled(filter_, y0, steps, log2_eta):
    """y_t = m_t + C_t xi by direct convolution with h_k = filter_(k): the expected final y^2 and the filtered SNR's
    mean and fluctuation parts."""
    h = filter_(np.arange(steps))
    m, c = np.zeros(steps + 1), np.zeros((steps + 1, steps))
    m[0] = y0
    mean, fluct = [], []
    for t in range(steps):
        root = math.sqrt(float(np.sum(h[:t + 1] ** 2)))
        fm = sum(h[k] * m[t - k] for k in range(t + 1))
        fc = sum(h[k] * c[t - k] for k in range(t + 1))
        mean.append(abs(fm) / root)
        fluct.append(np.linalg.norm(fc) / root)
        noise = sum(h[k] * np.eye(steps)[t - k] for k in range(t + 1))
        m[t + 1] = m[t] - 2.0 ** log2_eta / root * fm
        c[t + 1] = c[t] - 2.0 ** log2_eta / root * (fc + noise)
    return m[-1] ** 2 + c[-1] @ c[-1], np.array(mean), np.array(fluct)


MIXED = (Filter.ema(0.9) + Filter.ema(0.6).scaled(0.5)).convolved((1.4, -0.4))


def test_mixed_filter_has_leading_taps_and_two_tails():
    assert len(MIXED.taps) == 2 and len(MIXED.tails) == 2


@pytest.mark.parametrize("filter_", [Filter.ema(0.9), Orthogonal(momentum=0.8).momentum_filter(None), MIXED],
                         ids=("ema", "nesterov", "mixed_prefiltered"))
def test_realisation_matches_the_unrolled_convolution(filter_):
    run = _run(filter_, 0.3, 40, np.array([-3.0]), trace=True)
    expected = _unrolled(filter_, 0.3, 40, -3.0)
    assert run.loss[0] == pytest.approx(expected[0], rel=1e-10)
    assert run.mean_snr[:, 0] == pytest.approx(expected[1], rel=1e-10, abs=1e-14)
    assert run.fluct_snr[:, 0] == pytest.approx(expected[2], rel=1e-10, abs=1e-14)


def _rungs_from(filter_, k):
    return [rung for rung in duration_ladder(filter_) if rung >= k]


def _passes(filter_, ratio, k, theta=0.02):
    return abs(slope_lin(filter_, ratio, 4 * k) - 0.5) <= theta


@pytest.mark.slow
def test_ema_slope_tends_to_one_half():
    """An EMA's lag also tilts the slope at short runs, and it fades with K: every rung from K* passes, the one below
    fails."""
    ema = Filter.ema(0.9)
    short, long = (slope_lin(ema, 0.1, tokens) - 0.5 for tokens in (128, 2048))
    assert short > 0.05 and abs(long) < 0.01
    k = passing_from(ema, 0.1)
    ladder = duration_ladder(ema)
    assert all(_passes(ema, 0.1, rung) for rung in _rungs_from(ema, k))
    assert not _passes(ema, 0.1, ladder[ladder.index(k) - 1])


def test_ladder_is_bounded_and_refuses_past_its_top():
    filter_ = Orthogonal(momentum=0.5).momentum_filter(None)
    ladder = duration_ladder(filter_)
    assert (ladder[0], ladder[-1]) == (2, REACH * 2) and list(ladder) == sorted(set(ladder))
    with pytest.raises(ValueError, match="ladder's top"):
        passing_from(filter_, 0.1, theta=1e-6)


def test_optimum_is_the_minimum():
    filter_ = MUON.transform.momentum_filter(None)
    best = optimum(filter_, 0.1, 256)
    near = _run(filter_, 0.1, 256, best + np.array([-1e-3, 0.0, 1e-3])).loss
    assert near[1] <= near[0] and near[1] <= near[2]


@pytest.mark.slow
@pytest.mark.parametrize("ratio, theta, referee", [(0.1, 0.02, 128), (0.1, 0.01, 512), (0.025, 0.02, 256)])
def test_duration_condition_within_the_referees_statement(ratio, theta, referee):
    """The referee: within 0.02 once K_min (1 - beta) >= 6.4 (K = 128) at A / sigma 0.1, 0.01 at >= 25 (512), about
    twice the steps at 0.025 (256). K* is at most the first rung past the referee's K, every rung from it passes and
    the rung below fails."""
    filter_ = MUON.transform.momentum_filter(None)
    k = passing_from(filter_, ratio, theta=theta)
    ladder = duration_ladder(filter_)
    assert k <= min(_rungs_from(filter_, referee)) and _passes(filter_, ratio, referee, theta)
    assert all(_passes(filter_, ratio, rung, theta) for rung in _rungs_from(filter_, k))
    assert not _passes(filter_, ratio, ladder[ladder.index(k) - 1], theta)


@pytest.mark.parametrize("tokens, expected", [(512, 3.00), (2048, 4.40), (8192, 5.79)])
def test_contraction_is_the_referees_surrogate_z(tokens, expected):
    """-2 log(E y_K / y_0) at the optimum, B = 1, A / sigma 0.1: the round-2 referee's surrogate z (p99_predict.out)."""
    assert contraction(MUON.transform.momentum_filter(None), 0.1, tokens) == pytest.approx(expected, abs=0.005)


def test_contraction_matches_the_mean_path():
    filter_ = MUON.transform.momentum_filter(None)
    run = _run(filter_, 0.1, 512, np.array([optimum(filter_, 0.1, 512)]))
    assert contraction(filter_, 0.1, 512) == pytest.approx(-2 * math.log(run.mean[0] / 0.1), rel=1e-12)
    assert gain(filter_, 0.1, 512) == pytest.approx(1.4e-4, rel=0.05)         # the referee's harness optimum


def _p101(a, b):
    """P101 (8)-(10): the stationary self-induced R of Nesterov momentum b at gain a (round-2 referee's closed form)."""
    d, c, k = 1 - b, 1 + b, 1 + 2 * b
    s, l, n = 1 - b * b, 1 + b - b * b, 1 + 2 * b - 2 * b ** 3
    big_k, h, den = d + a * b, 2 * c - a * k, d * d * c + a * b * l
    return 2 * s * (n + a * b * c * k) / (n * big_k * h) - 1 + 2 * a * b * b * l * l / (n * den)


@pytest.mark.parametrize("b", (0.5, 0.9, 0.95))
@pytest.mark.parametrize("a", (1e-4, 1e-3, 0.1, 0.5))
def test_stationary_snr_is_p101s_closed_form(a, b):
    """Claim `self_induced_snr_closed_form`: the Lyapunov solve of `stationary_snr` is P101's closed form."""
    assert stationary_snr(Orthogonal(momentum=b).momentum_filter(None), a) == pytest.approx(_p101(a, b), rel=1e-8)


def test_stationary_snr_refuses_an_unstable_gain():
    with pytest.raises(ValueError, match="unstable"):
        stationary_snr(Filter.ema(0.9), 50.0)


@pytest.mark.parametrize("filter_", [Filter.ema(0.9), MIXED], ids=("ema", "mixed_prefiltered"))
def test_stationary_snr_is_the_runs_long_time_limit(filter_):
    """With no signal the run's fluctuation part relaxes to the Lyapunov solution at its stationary gain."""
    run = _run(filter_, 0.0, 4000, np.array([-4.0]), trace=True)
    a = 2.0 ** -4 / math.sqrt(filter_.power_sum(2))
    assert run.fluct_snr[-1, 0] ** 2 == pytest.approx(stationary_snr(filter_, a), rel=1e-6)
