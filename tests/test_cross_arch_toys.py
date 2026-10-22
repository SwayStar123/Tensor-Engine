"""The toy numbers of docs/research/cross_arch_constants.md regenerate (`experiments/cross_arch_toys.py`)."""
import pytest

from experiments.cross_arch_toys import GRID, exposure_law, exposure_ratio, gate_toy, phi, regret_ratio


@pytest.mark.parametrize("alpha", [0.5, 9 / 16, 1.0, 2.0])
def test_exposure_law(alpha):
    for frac in (0.5, 1 / 8, 1 / 32):
        assert abs(exposure_ratio(alpha, frac) / exposure_law(alpha, frac) - 1) < 0.015


@pytest.mark.parametrize("alpha", [0.5, 1.0, 2.0])
def test_regret_law(alpha):
    for delta in (-1.0, -0.5, 0.5, 1.0):
        assert abs(regret_ratio(alpha, delta) / phi(alpha, delta) - 1) < 0.01
    assert regret_ratio(alpha, 0.0) == pytest.approx(1.0)


def test_gate_toy():
    r = gate_toy(0.1)
    zero_regret = r["zero_shot"] - r["pergroup_loss"]
    scalar_regret = r["scalar_loss"] - r["pergroup_loss"]
    assert r["pergroup_loss"] <= 1.05 * r["lossA"]               # the gate takes the mode: A's loss is reached
    assert r["pergroup"][0] == GRID[0] and r["pergroup"][1] == r["cA"]   # the gated group's constant falls
    assert zero_regret > 0.8 * r["pergroup_loss"]                 # zero-shot transfer roughly doubles the loss
    assert scalar_regret > 0.7 * zero_regret                      # one global scalar repairs little of it
