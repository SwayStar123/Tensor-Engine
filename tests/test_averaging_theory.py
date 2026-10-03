"""The noisy-quadratic model behind the averaging-power and anytime-exponent theory (T6).

The per-mode second-moment recursion must be exact (checked against an independent dense computation and
against sampling), and its large-S limit must match the continuum coefficients that the theory uses."""
import numpy as np

from experiments.averaging_theory import (Spectrum, anytime_eta, bias_coefficient, exact_modes, monte_carlo,
                                          noise_coefficient, simulate)


def dense_average_loss(spec: Spectrum, eta0, t0, alpha, r, horizon, n_modes):
    """Loss of the polynomial average at ``horizon`` from the explicit weights, with no recursion on moments:
    a_T = sum_s w_s x_s with w from the claim `polynomial_average_weights`, x_s linear in the noises."""
    i = np.arange(1, n_modes + 1, dtype=float)
    lam, x0, sig = i ** -spec.a, i ** (-spec.b / 2), np.sqrt(spec.sigma2 * i ** (-spec.a * spec.m))
    etas = np.array([anytime_eta(float(t), eta0, t0, alpha) for t in range(1, horizon + 1)])
    c = (r + 1) / (np.arange(1, horizon + 1) + r)
    w = np.array([c[s] * np.prod(1 - c[s + 1:]) for s in range(horizon)])
    assert abs(w.sum() - 1) < 1e-12
    loss = 0.0
    for lm, mu, sg in zip(lam, x0, sig):
        # x_s = mu prod_{u<=s}(1 - eta_u lam) + sum_{u<=s} eta_u sg xi_u prod_{u<v<=s}(1 - eta_v lam)
        k = 1 - etas * lm
        mean = mu * np.cumprod(k)
        # coefficient of xi_u in a_T: eta_u sg sum_{s>=u} w_s prod_{u<v<=s} k_v
        coeff = np.zeros(horizon)
        for u in range(horizon):
            prod, total = 1.0, 0.0
            for s in range(u, horizon):
                if s > u:
                    prod *= k[s]
                total += w[s] * prod
            coeff[u] = etas[u] * sg * total
        loss += 0.5 * lm * ((w @ mean) ** 2 + (coeff ** 2).sum())
    return loss


def test_recursion_equals_dense_computation():
    spec = Spectrum(a=1.5, b=1.2, m=1.0)
    for alpha, t0, r in ((0.5, 5, 2.0), (0.3, 1, 8.0)):
        horizon = 40
        exact = exact_modes(spec, 0.3, t0, alpha, r, (horizon,), n_modes=6)[horizon][1]
        dense = dense_average_loss(spec, 0.3, t0, alpha, r, horizon, 6)
        assert abs(exact - dense) < 1e-12 * max(1.0, abs(dense)), (alpha, t0, r, exact, dense)


def test_recursion_matches_monte_carlo():
    spec = Spectrum(a=1.5, b=1.2, m=1.0)
    cps = (100, 400)
    exact = exact_modes(spec, 0.3, 30, 0.5, 8.0, cps, n_modes=8)
    mc = monte_carlo(spec, 0.3, 30, 0.5, 8.0, cps, paths=6000, seed=0, n_modes=8)
    for t in cps:
        assert abs(mc[t][1] - exact[t][1]) < 4 * mc[t][2], (t, mc[t], exact[t])
        assert abs(mc[t][0] - exact[t][0]) < 0.03 * exact[t][0]


def test_grid_recursion_matches_integer_modes():
    """`simulate` (the log grid) agrees with the explicit integer sum when the grid is the integers."""
    spec = Spectrum(a=1.5, b=1.2, m=1.0, n_int=6, per_decade=1, i_max=6.0001)
    out = simulate(spec, lambda t: np.array([anytime_eta(float(t), 0.3, 30, 0.5)]), [8.0], {200}, 1)["loss"][0, 0]
    ref = exact_modes(spec, 0.3, 30, 0.5, 8.0, (200,), n_modes=6)[200]
    assert abs(out[0] - ref[0]) < 1e-12 and abs(out[1] - ref[1]) < 1e-12


def test_asymptotic_coefficients_match_the_exact_recursion():
    spec, alpha, e, T = Spectrum(a=1.2, b=1.2, m=1.0), 0.3, 0.5, 30000
    r = 8.0
    out = simulate(spec, lambda t: anytime_eta(float(t), np.array([e]), 1.0, alpha), [r], {T}, 1)
    S = e * T ** (1 - alpha) / (1 - alpha)
    noise_exact = out["var"][0, 0, 1]
    bias_exact = out["loss"][0, 0, 1] - noise_exact
    bias = bias_coefficient(r, alpha, spec.nu, spec.a) * S ** -spec.nu
    noise = spec.sigma2 * noise_coefficient(r, alpha, spec) * S ** spec.p / (2 * spec.a * T)
    assert abs(bias / bias_exact - 1) < 0.01
    assert abs(noise / noise_exact - 1) < 0.03


def test_polyak_ruppert_noise_cost_limit():
    """The tail of the noise integral uses sum w^2 T = (r + 1)^2 / (2 r + 1); the weights of the recursion obey it."""
    for r in (0.0, 2.0, 8.0):
        T = 20000
        c = (r + 1) / (np.arange(1, T + 1) + r)
        later = np.log1p(-c[1:])                                    # steps t = 2, ..., T
        tail = np.concatenate([np.cumsum(later[::-1])[::-1], [0.0]])    # sum over u > s of log(1 - c_u)
        weights = np.exp(np.log(c) + tail)
        assert abs(weights.sum() - 1) < 1e-9
        assert abs(T * (weights ** 2).sum() / ((r + 1) ** 2 / (2 * r + 1)) - 1) < 0.01
