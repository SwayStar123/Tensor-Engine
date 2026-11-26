"""The numbers of docs/research/cross_arch_constants.md and cross_arch_conversion.md regenerate
(`experiments/cross_arch_toys.py`)."""
import pytest

import numpy as np

from experiments.cross_arch_toys import (adam_alpha, best, duration_alpha, exposure_adam, exposure_conversion,
                                         exposure_law, exposure_ratio, gate_conversion, gate_toy, gated_optimum,
                                         lanczos_quadrature, phi, regret_ratio, spectral_probe)

# the tests taking more than ~10 s, marked `slow` by tests/conftest.py (with parameters: that case only)
SLOW_TESTS = frozenset({"test_gate_search_converges[0.1]"})

# Gate toy (section C2'): `test_gate_search_converges` checks that refining the search from 6 to 12 points per decade
# moves every loss by < 3e-5 and every constant by < 6% (one refined step at 12 points per decade is 4.9%); the pins
# below are held to 1e-4 on losses and 6% on constants.
GATE = {0.1: dict(zero_shot=0.02086, scalar=0.876, scalar_loss=0.02038, c1=0.00205, pergroup_loss=0.00816),
        0.3: dict(zero_shot=0.02679, scalar=0.835, scalar_loss=0.02508, c1=0.00068, pergroup_loss=0.00813)}
C_A, LOSS_A = 0.0707, 0.00918


def test_the_cached_optimum_and_duration_estimate_equal_fresh_ones_and_miss_on_any_input():
    assert best(0.5) == best.__wrapped__(0.5) and duration_alpha(0.5) == duration_alpha.__wrapped__(0.5)
    assert len({best(0.5), best(2.0), best(0.5, B=0.25)}) == 3 and duration_alpha(0.5) != duration_alpha(2.0)


@pytest.mark.parametrize("alpha", [0.5, 9 / 16, 1.0, 2.0])
def test_exposure_law(alpha):
    for frac in (0.5, 1 / 8, 1 / 32):
        assert abs(exposure_ratio(alpha, frac) / exposure_law(alpha, frac) - 1) < 0.015


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_regret_law(alpha):
    for delta in (-1.0, -0.5, 0.5, 1.0):
        assert abs(regret_ratio(alpha, delta) / phi(alpha, delta) - 1) < 0.01
    assert regret_ratio(alpha, 0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("c_g", [0.1, 0.3])
def test_gate_search_converges(c_g):
    coarse, fine = gate_toy(c_g, per_decade=6), gate_toy(c_g)
    assert all(coarse["bracketed"]) and all(fine["bracketed"])
    for key in ("lossA", "zero_shot", "scalar_loss", "pergroup_loss"):
        assert abs(coarse[key] - fine[key]) < 3e-5
    for key in ("cA", "scalar"):
        assert coarse[key] == pytest.approx(fine[key], rel=0.06)
    assert coarse["pergroup"][0] == pytest.approx(fine["pergroup"][0], rel=0.06)


@pytest.mark.parametrize("c_g", [0.1, 0.3])
def test_gate_toy(c_g):
    r, want = gate_toy(c_g), GATE[c_g]
    assert all(r["bracketed"])                                      # every optimum bracketed, not a grid edge
    assert r["cA"] == pytest.approx(C_A, rel=0.06) and r["lossA"] == pytest.approx(LOSS_A, abs=1e-4)
    assert r["pergroup"][1] == r["cA"]
    assert r["pergroup"][0] == pytest.approx(want["c1"], rel=0.06)
    assert r["scalar"] == pytest.approx(want["scalar"], rel=0.06)
    for key in ("zero_shot", "scalar_loss", "pergroup_loss"):
        assert r[key] == pytest.approx(want[key], abs=1e-4)
    zero_regret, scalar_regret = r["zero_shot"] - r["pergroup_loss"], r["scalar_loss"] - r["pergroup_loss"]
    assert 1 - scalar_regret / zero_regret < 0.1                    # the best scalar removes under 10% of the regret


# Conversion toys (cross_arch_conversion.md section 4). The exact-risk ratios are deterministic on fixed grids and are
# pinned at their printed rounding (3 significant digits); Adam-toy constants come from the bracketed search (refined
# step 4.9%, pinned to 6%); losses at fixed constants are deterministic (1e-4).
EXPOSURE = {(0.5, 1 / 8): 0.004982, (0.5, 1 / 32): 0.003702, (2.0, 1 / 8): 0.000838, (2.0, 1 / 32): 0.000676}
GATE_CONVERSION = {0.03: dict(converted=0.0407, c1=0.0062, converted_loss=0.01373, optimum=0.00825, zero_shot=0.00829),
                   0.1: dict(converted=1e-4, c1=0.00205, converted_loss=0.6445, optimum=0.00816, zero_shot=0.01270),
                   0.3: dict(converted=1e-4, c1=0.00068, converted_loss=0.2425, optimum=0.00813, zero_shot=0.01865)}
ADAM_EXPOSURE = {0.25: dict(converted=0.1346, c2=0.1022, zero_shot=0.01315, converted_regret=0.0035),
                 0.125: dict(converted=0.1857, c2=0.1274, zero_shot=0.05905, converted_regret=0.00902)}


@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_exposure_conversion(alpha):
    assert duration_alpha(alpha) == pytest.approx(alpha, rel=0.04)
    for frac in (1 / 8, 1 / 32):
        r = exposure_conversion(alpha, frac)
        assert r["zero_shot"] > 0.025 * r["optimum"]                  # the gap the conversion must close
        assert r["converted"] / r["zero_shot"] == pytest.approx(EXPOSURE[alpha, frac], rel=2e-3)


@pytest.mark.parametrize("f2", [0.25, 0.125])
def test_adam_exposure_conversion(f2):
    r, want = exposure_adam(f2), ADAM_EXPOSURE[f2]
    assert r["bracketed"] and r["exposure"] == f2
    assert adam_alpha() > 10                                           # p close to 1: the estimate is unstable there
    assert r["c2"] == pytest.approx(want["c2"], rel=0.06) and r["converted"] == pytest.approx(want["converted"], rel=0.06)
    assert r["zero_shot"] == pytest.approx(want["zero_shot"], abs=1e-4)
    assert r["converted_regret"] == pytest.approx(want["converted_regret"], abs=3e-4)


@pytest.mark.parametrize("c_g", [0.03, 0.1, 0.3])
def test_gate_sum_rule_fails(c_g):
    r, want = gate_conversion(c_g), GATE_CONVERSION[c_g]
    assert r["bracketed"] and r["converted"] == pytest.approx(want["converted"], rel=1e-3)
    assert r["c1"] == pytest.approx(want["c1"], rel=0.06)
    assert r["converted_loss"] == pytest.approx(want["converted_loss"], abs=1e-3)
    for key in ("optimum", "zero_shot"):
        assert r[key] == pytest.approx(want[key], abs=1e-4)
    assert r["converted_regret"] > 0.6 * r["zero_shot"]                 # the additive rule repairs at most a third
    assert gated_optimum(c_g)[0] * c_g == pytest.approx(2.0e-4, rel=0.1)  # the empirical product law of this toy


def test_gradient_spectral_probe_fails():
    """Pin the documented noisy spectral probe."""
    r = spectral_probe()
    assert r["noiseless"] == pytest.approx(-0.5118, abs=1e-3)
    assert r["single"] == pytest.approx(1011.5, rel=0.02)
    assert r["corrected"] == pytest.approx(-36.68, rel=0.02) and r["corrected_sd"] == pytest.approx(230.3, rel=0.02)
    assert spectral_probe(k=20)["noiseless"] == pytest.approx(-0.9895, abs=1e-3)


def test_lanczos_breakdown():
    v = np.array([3.0, 4.0])
    theta, weights = lanczos_quadrature(lambda x: x, v, k=3)        # one eigenvalue: the Krylov space is 1-dimensional
    assert theta.shape == (1,) and theta[0] == pytest.approx(1.0) and weights[0] == pytest.approx(25.0)
    theta, weights = lanczos_quadrature(lambda x: np.array([1.0, 2.0]) * x, v, k=5)
    order = np.argsort(theta)
    assert np.allclose(theta[order], [1.0, 2.0]) and np.allclose(weights[order], [9.0, 16.0])


@pytest.mark.parametrize("n", [2, 10])
def test_lanczos_bipartite(n):
    """Regression for bipartite Lanczos breakdown."""
    rng = np.random.default_rng(n)
    A = rng.standard_normal((n, n))
    H = np.block([[np.zeros((n, n)), A], [A.T, np.zeros((n, n))]])
    v = np.concatenate([rng.standard_normal(n), np.zeros(n)])
    theta, weights = lanczos_quadrature(lambda x: H @ x, v, k=4 * n)
    assert theta.shape[0] <= 2 * n
    assert np.abs(theta).max() <= np.linalg.norm(A, 2) * (1 + 1e-8)
    assert weights.sum() == pytest.approx(v @ v) and (weights >= -1e-12).all()
    assert np.allclose(np.sort(theta), -np.sort(theta)[::-1])                        # symmetric spectrum: pairs +-sigma
    assert weights @ theta ** 2 == pytest.approx(v @ (H @ (H @ v)))                 # second moment exact
