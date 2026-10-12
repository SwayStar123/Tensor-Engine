import pytest

from experiments.prenorm_depth_alpha import BASE_EPS, BASE_LR, engine_coefficients, run_case


def test_gained_experiment_uses_engine_coefficients_and_exact_split():
    hp = engine_coefficients(0.5, 64, 16)
    assert hp["ln"][1] == pytest.approx(BASE_LR)
    assert hp["ln"][2] == pytest.approx(BASE_EPS / (16 * 64))
    assert hp["W_a"][1] == pytest.approx(BASE_LR / 64)
    assert hp["W_b"][1] == pytest.approx(BASE_LR / (64 * 16 ** 0.5))
    for steps in (1, 2):
        assert run_case(16, 4, 0.5, "engine", 0, steps)["residual"] < 1e-10
