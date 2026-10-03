"""Derived properties of averaged anytime training in the noisy quadratic (T6 Part B), against the exact recursion."""
import numpy as np

from experiments.anytime_theory import (T0, anytime_level_section, best_alpha, model, parabola_min, peaks_section)


def test_tuned_cosine_peak_exponent_is_the_derived_gamma():
    """gamma = 1 - 1 / (p + nu) for a schedule that anneals to zero (any shape)."""
    for m, target in ((1.0, 0.36), (0.75, 0.36)):
        spec = model(target, m=m)
        assert abs(spec.gamma - target) < 1e-12
        _, local = peaks_section(spec, (1000, 2000, 4000, 8000))
        for _, _, gamma in local:
            assert abs(gamma - spec.gamma) < 0.03, (m, local)


def test_anytime_level_drifts_as_alpha_minus_gamma():
    """The best level of the averaged anytime run goes as T^(alpha - gamma): flat only at alpha = gamma."""
    spec = model(0.36)
    horizons = (4000, 8000, 16000)
    slopes = {}
    for alpha in (0.25, spec.gamma):
        rows = anytime_level_section(spec, alpha, horizons)[8.0]
        slopes[alpha] = np.polyfit(np.log(horizons), np.log([r[1] for r in rows]), 1)[0]
    assert abs(slopes[0.25] - (0.25 - spec.gamma)) < 0.03, slopes
    assert abs(slopes[spec.gamma]) < 0.04, slopes


def test_best_alpha_falls_towards_gamma_when_the_level_is_too_high():
    spec = model(0.36)
    horizons = (1000, 4000, 16000)
    base = anytime_level_section(spec, spec.gamma, horizons)[8.0][0][1]
    alphas = np.array([0.2, 0.3, 0.36, 0.45, 0.55, 0.7, 0.85, 1.0])
    table = best_alpha(spec, np.array([2.0 * base]), alphas, horizons)
    best = [table[(2.0 * base, T)][0] for T in horizons]
    assert best[0] > best[1] > best[2] > spec.gamma, best


def test_parabola_min_recovers_the_minimum():
    x = np.geomspace(0.1, 10, 21)
    y = np.exp(1 + (np.log(x) - 0.3) ** 2)
    xm, ym = parabola_min(x, y)
    assert abs(np.log(xm) - 0.3) < 1e-6 and abs(np.log(ym) - 1) < 1e-6
    assert T0 > 0


def test_loss_over_tuned_loss_is_phi_of_the_level_ratio():
    """L(e) / L(e*) = (p x^-nu + nu x^p) / (p + nu), x = e / e*, from the loss B S^-nu + K N S^p / T."""
    from experiments.anytime_theory import R, anytime_eta, simulate
    spec = model(0.36)
    alpha, horizon = 0.25, 8000
    _, e_star, tuned = anytime_level_section(spec, alpha, (horizon,))[R][0]
    for mult in (0.7, 1.5, 2.0):
        loss = simulate(spec, lambda t: anytime_eta(float(t), np.array([e_star * mult]), T0, alpha), [R],
                        {horizon}, 1)["loss"][0, 0, 1]
        phi = (spec.p * mult ** -spec.nu + spec.nu * mult ** spec.p) / (spec.p + spec.nu)
        assert abs(loss / tuned / phi - 1) < 0.01, (mult, loss / tuned, phi)
