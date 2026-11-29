"""Test 12's `local_slope` recovers a cubic loss curve's optimum shift (one Newton step: second-order error), cubic term
and curvatures, gives S = 0 at the true hypothesis, and reads the verdicts and the futility rule as pre-registered."""
import math

import numpy as np
import pytest

from experiments import d6_makeup as d6

P4, P_D6, P_RHO0 = -0.14, 1.55, 1.86
MID = (P_D6 + P_RHO0) / 2


def curve(k, opt, c, a3):
    return 1.3 + c / 2 * (k - opt) ** 2 + a3 * (k - opt) ** 3


def rows(shift, noise=1e-12, seeds=(range(8), range(16)), a3=(4e-4, -6e-4), c=(0.0135, 0.028), opt4=0.1):
    rng = np.random.default_rng(1)
    ks = {4: [P4 + d for d in (-2, -1, 1, 2)], 64: [P_D6 - 1, P_D6 + 1, P_RHO0 - 1, P_RHO0 + 1, MID - 2, MID + 2]}
    opt = {4: opt4, 64: opt4 + shift}
    coef = {4: (c[0], a3[0]), 64: (c[1], a3[1])}
    return [{"depth": L, "k": k, "seed": s, "steps": 9000, "log2_lr": -7, "width": 64, "corpus": d6.PINNED,
             "status": "complete", "val": curve(k, opt[L], *coef[L]) + noise * rng.standard_normal()}
            for L, ss in zip((64, 4), seeds) for k in ks[L] for s in ss]


@pytest.mark.parametrize("shift", (1.69, 2.0, 1.2))
def test_exact_cubic_is_recovered(shift):
    out = d6.local_slope(rows(shift), P4, P_D6, P_RHO0, z=2.829, draws=20)["corrected"]
    def newton(x, opt, c, a3, h=0.0):    # one Newton step from x; h: the half-spread of the points the slope averages
        return x - (c * (x - opt) + 3 * a3 * (x - opt) ** 2 + 4 * a3 * h ** 2) / (c + 6 * a3 * (x - opt))
    expected = newton(MID, 0.1 + shift, 0.028, -6e-4, (P_RHO0 - P_D6) / 2) - newton(P4, 0.1, 0.0135, 4e-4)
    assert out["shift"]["point"] == pytest.approx(expected, abs=1e-8)
    assert out["b_L"]["point"] == pytest.approx(-6e-4 * (1 - ((P_RHO0 - P_D6) / 2) ** 2))
    assert out["b_L0"]["point"] == pytest.approx(4e-4)
    assert out["c_L"]["point"] == pytest.approx(0.028 + 6 * -6e-4 * (MID - 0.1 - shift))
    assert out["c_L0"]["point"] == pytest.approx(0.0135 + 6 * 4e-4 * (P4 - 0.1))


def test_s_vanishes_at_the_true_hypothesis_on_a_quadratic():
    for shift, key in ((P_D6 - P4, "S_d6"), (P_RHO0 - P4, "S_rho0")):
        out = d6.local_slope(rows(shift, a3=(0, 0), opt4=P4), P4, P_D6, P_RHO0, z=2.829, draws=20)["corrected"]
        assert out[key]["point"] == pytest.approx(0, abs=1e-9)


def test_uncorrected_reading_keeps_the_cubic_bias():
    out = d6.local_slope(rows(P_D6 - P4, opt4=P4, a3=(0, -6e-4)), P4, P_D6, P_RHO0, z=2.829, draws=20)
    second_order = 6e-4 * ((P_RHO0 - P_D6) / 2) ** 2       # b's error: F' is quadratic in p, read at the points' mean
    assert out["corrected"]["S_d6"]["point"] == pytest.approx(-second_order, abs=1e-9)
    assert out["uncorrected"]["S_d6"]["point"] == pytest.approx(-6e-4, abs=1e-9)


@pytest.mark.parametrize("shift, verdict", ((P_D6 - P4, "d6"), (P_RHO0 - P4, "rho0"), (P_RHO0 - P4 + 1, "neither"),
                                            (P_D6 - P4 - 1, "neither"), (MID - P4, "neither (between the points)")))
def test_verdicts(shift, verdict):
    many = (range(200), range(400))
    out = d6.local_slope(rows(shift, noise=2e-4, seeds=many, opt4=P4), P4, P_D6, P_RHO0, z=2.829, draws=200)
    assert out["corrected"]["verdict"] == verdict


def test_futility_fires_on_a_flat_or_noisy_curve():
    flat = d6.local_slope(rows(1.69, noise=1e-3, c=(0.0135, -0.02)), P4, P_D6, P_RHO0, z=2.829, draws=200,
                          n_final=50, z_final=1.976)
    assert flat["futility"]["futile"] and flat["corrected"]["verdict"] == "undetermined (no curvature)"
    noisy = d6.local_slope(rows(1.69, noise=0.05), P4, P_D6, P_RHO0, z=2.829, draws=200, n_final=16, z_final=1.976)
    assert noisy["futility"]["futile"] and noisy["futility"]["projected z"] < 1.976
    with pytest.raises(ValueError, match="go together"):
        d6.local_slope(rows(1.69), P4, P_D6, P_RHO0, z=2.829, draws=10, n_final=50)


SIGNS = ("0", "+", "-", "?")
EXPECTED = {("0", "+"): "d6", ("-", "0"): "rho0", ("+", "+"): "neither", ("-", "-"): "neither",
            ("-", "+"): "neither (between the points)", ("+", "0"): "not separated (inconsistent with positive curvature)",
            ("0", "-"): "not separated (inconsistent with positive curvature)",
            ("+", "-"): "not separated (inconsistent with positive curvature)"}


@pytest.mark.parametrize("signs", [(a, b) for a in SIGNS for b in SIGNS])
def test_every_sign_pair_has_its_registered_verdict(signs):
    assert d6.slope_verdict(signs, True) == EXPECTED.get(signs, "not separated")
    assert d6.slope_verdict(signs, False) == "undetermined (no curvature)"


def test_the_band_between_1_96_and_the_boundary_is_unresolved():
    data = rows(P_RHO0 - P4 + 0.3, noise=4e-3, seeds=(range(30), range(60)), opt4=P4)
    out = d6.local_slope(data, P4, P_D6, P_RHO0, z=50.0, draws=200)["corrected"]
    assert "?" in out["signs (d6, rho0)"] and out["verdict"] == "not separated"


def test_futility_reads_projected_separation():
    data = rows(P_D6 - P4, noise=0.01, opt4=P4)
    loose = d6.local_slope(data, P4, P_D6, P_RHO0, z=2.829, draws=200, n_final=10**6, z_final=1.976)["futility"]
    tight = d6.local_slope(data, P4, P_D6, P_RHO0, z=2.829, draws=200, n_final=8, z_final=1.976)["futility"]
    assert loose["projected z"] > tight["projected z"] and not loose["futile"]
    assert tight["futile"] == (tight["projected z"] < 1.976)
    assert loose["projected z"] / tight["projected z"] == pytest.approx(math.sqrt(10**6 / 8))


def test_missing_point_raises():
    data = [r for r in rows(1.69) if not (r["depth"] == 64 and abs(r["k"] - (MID + 2)) < 1e-9)]
    with pytest.raises(ValueError, match="L = 64: no rows at k"):
        d6.local_slope(data, P4, P_D6, P_RHO0, z=2.829, draws=10)
