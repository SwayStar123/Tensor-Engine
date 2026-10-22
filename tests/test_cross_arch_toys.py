"""The numbers of docs/research/cross_arch_constants.md regenerate (`experiments/cross_arch_toys.py`)."""
import pytest

from experiments.cross_arch_toys import (duration_alpha, exposure_adam, exposure_conversion, exposure_law, exposure_ratio,
                                         gate_conversion, gate_toy, gated_optimum, phi, regret_ratio)

# Gate toy (section C2'): refining the search from 6 to 12 points per decade moved losses by < 3e-5 and the argmins
# by < 5% (one refined grid step is 4.9%), so losses are held to 1e-4 and constants to 6%.
GATE = {0.1: dict(zero_shot=0.02086, scalar=0.876, scalar_loss=0.02038, c1=0.00205, pergroup_loss=0.00816),
        0.3: dict(zero_shot=0.02679, scalar=0.835, scalar_loss=0.02508, c1=0.00068, pergroup_loss=0.00813)}
C_A, LOSS_A = 0.0707, 0.00918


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
def test_gate_toy(c_g):
    r, want = gate_toy(c_g), GATE[c_g]
    assert all(r["interior"])                                       # every optimum bracketed, not a grid edge
    assert r["cA"] == pytest.approx(C_A, rel=0.06) and r["lossA"] == pytest.approx(LOSS_A, abs=1e-4)
    assert r["pergroup"][1] == r["cA"]
    assert r["pergroup"][0] == pytest.approx(want["c1"], rel=0.06)
    assert r["scalar"] == pytest.approx(want["scalar"], rel=0.06)
    for key in ("zero_shot", "scalar_loss", "pergroup_loss"):
        assert r[key] == pytest.approx(want[key], abs=1e-4)
    zero_regret, scalar_regret = r["zero_shot"] - r["pergroup_loss"], r["scalar_loss"] - r["pergroup_loss"]
    assert 1 - scalar_regret / zero_regret < 0.1                    # the best scalar removes under 10% of the regret


# Conversion toys (cross_arch_conversion.md section 4). Tolerances: alpha-hat and the quadratic regrets are exact-risk
# grid results (grid ratio 1.0046); the Adam-toy constants come from the bracketed search (refined step 4.9%).
@pytest.mark.parametrize("alpha", [0.5, 2.0])
def test_exposure_conversion(alpha):
    assert duration_alpha(alpha) == pytest.approx(alpha, rel=0.04)
    for frac in (1 / 8, 1 / 32):
        r = exposure_conversion(alpha, frac)
        assert r["zero_shot"] > 0.025 * r["optimum"]                  # the gap the conversion must close
        assert r["converted"] < 0.01 * r["zero_shot"]


def test_adam_exposure_conversion():
    r = exposure_adam(0.25)
    assert r["interior"]
    assert r["c2"] == pytest.approx(0.1022, rel=0.06) and r["converted"] == pytest.approx(0.135, rel=0.06)
    assert r["zero_shot"] == pytest.approx(0.01315, abs=1e-4)
    assert 0.2 < r["converted_regret"] / r["zero_shot"] < 0.35          # removes most, not all, of the regret


def test_gate_sum_rule_fails():
    r = gate_conversion(0.03)
    assert r["interior"] and r["c1"] == pytest.approx(0.0062, rel=0.06)
    assert r["converted_regret"] / r["zero_shot"] == pytest.approx(0.66, abs=0.05)
    r = gate_conversion(0.3)
    assert r["converted"] == 1e-4 and r["converted_regret"] > 10 * r["zero_shot"]
    for c_g in (0.03, 0.1, 0.3):                                       # the empirical product law of this toy
        assert gated_optimum(c_g)[0] * c_g == pytest.approx(2.0e-4, rel=0.1)
