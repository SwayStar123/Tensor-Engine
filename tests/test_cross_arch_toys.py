"""The numbers of docs/research/cross_arch_constants.md regenerate (`experiments/cross_arch_toys.py`)."""
import pytest

from experiments.cross_arch_toys import exposure_law, exposure_ratio, gate_toy, phi, regret_ratio

# Gate toy (section C2'): `test_gate_search_converges` checks that refining the search from 6 to 12 points per decade
# moves every loss by < 3e-5 and every constant by < 6% (one refined step at 12 points per decade is 4.9%); the pins
# below are held to 1e-4 on losses and 6% on constants.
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
