"""Stated Gaussian step correlations and the retained spectral quadrature."""

import numpy as np
import pytest
import torch

from tensor_engine import newton_schulz, step_correlation
from tensor_engine.calculus import transform_named
from tensor_engine.linear_filter import Filter
from tensor_engine.torch_optim import DEFAULT_EPS, EngineOptimizer
from tests import bands

pytestmark = pytest.mark.usefixtures("one_thread")

DECAY = 0.98        # the contraction of `decay_correlation_factor` checked: a memory of 50 steps
REPLICATES = 8      # independent simulations a statistic's standard error is read from (>= 8 for a Student-t band)


@pytest.mark.parametrize("filt", [(0.1, 0.1, 0.9), (1.0, 1.0, 0.9), (1.95, 0.95, 0.95), (0.1, 0.0909, 0.99)])
def test_geometric_filter_autocorrelation_is_kappa_r_to_the_lag(filt):
    a, c, r = filt
    h = np.array([a] + [c * r ** k for k in range(1, 5000)])
    rho = Filter.geometric(a, c, r).autocorrelation()
    assert rho.taps == (1.0,) and [ratio for _, ratio in rho.tails] == [r]
    for d in (1, 2, 7, 30):
        assert rho(d) == pytest.approx((h[:-d] * h[d:]).sum() / (h * h).sum(), rel=1e-9)


@pytest.mark.parametrize("filt", [(0.1, 0.1, 0.9), (1.95, 0.95, 0.95), (0.1, 0.0909, 0.99), (1.0, 0.0, 0.0)])
def test_filter_gram_is_the_truncated_filters_correlation(filt):
    a, c, r = filt
    n = 40
    h = np.array([a] + [c * r ** j for j in range(1, n)])
    # step k's input: sum_{j <= k} h_j g_{k-j}; coefficient matrix over the gradients g_0..g_{n-1}
    coef = np.array([[h[k - i] if i <= k else 0.0 for i in range(n)] for k in range(n)])
    cov = coef @ coef.T
    expected = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    geometric = Filter.geometric(a, c, r)
    np.testing.assert_allclose(step_correlation.filter_gram(geometric, 0, n), expected, atol=1e-12)
    np.testing.assert_allclose(step_correlation.filter_gram(geometric, 25, n), expected[25:, 25:], atol=1e-12)
    late = step_correlation.filter_gram(geometric, 10_000, 10_005)
    assert late[0, 3] == pytest.approx(geometric.autocorrelation()(3), abs=1e-12)


@pytest.mark.parametrize("orthogonaliser", list(newton_schulz.Orthogonaliser))
@pytest.mark.parametrize("shape", [(64, 64), (512, 512), (128, 352), (64, 256), (16, 512)])
def test_orthogonal_linear_fraction_matches_simulation(shape, orthogonaliser):
    """The large-matrix MP approximation agrees with finite Gaussian measurements."""
    gen = torch.Generator().manual_seed(0)
    samples = max(REPLICATES, 200_000 // (shape[0] * shape[1]))
    dots, norms = [], []
    for _ in range(samples):
        a = torch.randn(*shape, generator=gen)
        o = orthogonaliser(a)
        dots.append((o * a).sum().item())
        norms.append((o * o).sum().item())
    dots, norms = np.array(dots), np.array(norms)
    measured = dots.mean() ** 2 / (a.numel() * norms.mean())
    # delta method: measured / true - 1 is the mean of the influence 2 dot / E dot - norm / E norm (its own mean is 1)
    influence = 2 * dots / dots.mean() - norms / norms.mean()
    band = measured * bands.mean_rel(influence, 1.0)
    assert newton_schulz.orthogonal_linear_fraction(*shape, orthogonaliser) == pytest.approx(measured, abs=band)


def executed_decay_factor(transform, shape, betas, seed, steps=1000, burn=200, lags=200):
    """1 + 2 sum_d a^d rho_d (a = `DECAY`) with rho_d the lag-d correlation of the shipped optimizer's unit steps on
    i.i.d. Gaussian gradients, after ``burn`` steps. Each FFT lag is checked against explicit products."""
    gen = torch.Generator().manual_seed(seed)
    # a nonzero weight (the weight-relative wrappers' step is a multiple of its RMS); a small lr keeps it near the init
    w = torch.nn.Parameter(torch.randn(*shape, generator=gen, dtype=torch.float64))
    opt = EngineOptimizer([{"params": [w], "lr": 1e-3, "transform": transform, "sphere": False, "step": "raw",
                           "betas": betas, "eps": DEFAULT_EPS}], momentum=None)
    steps_taken = torch.empty((steps - burn, w.numel()), dtype=w.dtype)
    for t in range(steps):
        before = w.detach().clone()
        w.grad = torch.randn(*shape, generator=gen, dtype=torch.float64)
        opt.step()
        if t >= burn:
            u = (before - w.detach()).flatten()
            steps_taken[t - burn] = u / u.norm()
    u = steps_taken.numpy()
    d = np.arange(1, lags + 1)
    # Zero padding excludes wraparound pairs. Sum the coordinate spectra in blocks to bound memory.
    nfft = 1 << (2 * len(u) - 2).bit_length()
    power = np.zeros(nfft // 2 + 1)
    for start in range(0, u.shape[1], 256):
        spectrum = np.fft.rfft(u[:, start:start + 256], n=nfft, axis=0)
        power += (spectrum.real ** 2 + spectrum.imag ** 2).sum(axis=1)
    rho = np.fft.irfft(power, n=nfft)[d] / (len(u) - d)
    direct = np.array([np.einsum("ij,ij->i", u[:-lag], u[lag:]).mean() for lag in d])
    np.testing.assert_allclose(rho, direct, rtol=0, atol=1e-12)
    return 1 + 2 * float(np.sum(DECAY ** d * rho))


CASES = [("adam", (64, 64), (0.9, 0.99)), ("adam", (32, 96), (0.0, 0.99)),
         ("lion", (64, 64), (0.9, 0.99)), ("lion", (32, 96), (0.0, 0.99)),
         ("sgd", (64, 64), (0.9, 0.99)), ("sgd", (32, 96), (0.0, 0.99)),
         ("adam_trust", (64, 64), (0.9, 0.99)), ("adam_trust", (32, 96), (0.0, 0.99)),
         ("sgd_trust", (64, 64), (0.9, 0.99)), ("sgd_trust", (32, 96), (0.0, 0.99))]


@pytest.mark.parametrize("direction,shape,betas", CASES)
def test_decay_correlation_factor_matches_the_executed_steps(direction, shape, betas):
    """The derived K_a (`decay_correlation_factor`: each transform's momentum filter and stated correlation map) is
    what the executed steps' correlations give; b1 = 0 is the memoryless case. Muon's map is not stated."""
    transform = transform_named(direction)
    derived = step_correlation.decay_correlation_factor(transform, betas, DECAY, *shape)
    executed = [executed_decay_factor(transform, shape, betas, seed) for seed in range(REPLICATES)]
    assert np.mean(executed) == pytest.approx(derived, abs=bands.mean(executed))


@pytest.mark.parametrize("a", [0.0, 0.75, -0.75])
@pytest.mark.parametrize("power", [1, 3])
def test_decay_factor_uses_only_the_stated_map(a, power):
    import mpmath as mp

    class StatedDirection:
        def momentum_filter(self, betas):
            return Filter.ema(betas[0])

        def correlation_map(self, rows, cols):
            assert (rows, cols) == (3, 7)
            return lambda rho: np.asarray(rho) ** power

        def stateless_step(self):
            raise AssertionError("the engine must not sample a direction")

    beta = 0.5
    with mp.workdps(60):
        ratio = mp.mpf(a) * mp.mpf(beta) ** power
        expected = float((1 + ratio) / (1 - ratio))
    actual = step_correlation.decay_correlation_factor(StatedDirection(), (beta, 0.99), a, 3, 7)
    assert actual == pytest.approx(expected, rel=1e-14, abs=0)
    assert actual != pytest.approx(expected + 0.01, rel=1e-14, abs=0)


@pytest.mark.parametrize("sign", [False, True])
def test_missing_spectral_map_raises_but_zero_lag_correlations_are_exact(sign):
    from tensor_engine.calculus import Orthogonal
    from tensor_engine.update_norms import SignOrthogonal
    from tensor_engine.errors import UnsupportedMeasurementError

    transform = SignOrthogonal if sign else Orthogonal
    for orthogonaliser in newton_schulz.Orthogonaliser:
        correlated = transform(momentum=0.5, orthogonaliser=orthogonaliser)
        with pytest.raises(UnsupportedMeasurementError, match="no stated correlation map"):
            step_correlation.decay_correlation_factor(correlated, (0.5, 0.99), 0.75, 3, 7)
        independent = transform(momentum=0.0, orthogonaliser=orthogonaliser)
        assert all(assumption.name != "sign_correlation_map" for assumption in independent.assumes)
        actual = step_correlation.decay_correlation_factor(independent, (0.5, 0.99), 0.75, 3, 7)
        assert actual == 1.0
        assert actual != 1.5
        assert step_correlation.decay_correlation_factor(correlated, (0.5, 0.99), 0.0, 3, 7) == 1.0


@pytest.mark.parametrize("a", [-1.0, 1.0])
def test_decay_factor_rejects_nonsummable_contractions(a):
    with pytest.raises(ValueError, match=r"\|a\| < 1"):
        step_correlation.decay_correlation_factor(transform_named("sgd"), (0.5, 0.99), a, 3, 7)
    assert step_correlation.decay_correlation_factor(transform_named("sgd"), (0.0, 0.99), 0.5, 3, 7) == 1.0


@pytest.mark.parametrize("orthogonaliser", list(newton_schulz.Orthogonaliser))
@pytest.mark.parametrize("rows", [16, 64])
def test_retained_mp_quadrature_matches_high_precision_density_integrals(rows, orthogonaliser):
    import mpmath as mp

    with mp.workdps(60):
        q = mp.mpf(1) / 4
        lo, hi = (1 - mp.sqrt(q)) ** 2, (1 + mp.sqrt(q)) ** 2

        def mapped(lam):
            s = mp.sqrt(lam / rows)
            if orthogonaliser == newton_schulz.Orthogonaliser.EXACT_POLAR:
                return mp.mpf(1)
            for _ in range(newton_schulz.NEWTON_SCHULZ_STEPS):
                a, b, c = (mp.mpf(str(value)) for value in newton_schulz.NEWTON_SCHULZ)
                s = a * s + b * s ** 3 + c * s ** 5
            return s

        def density(lam):
            return mp.sqrt((hi - lam) * (lam - lo)) / (2 * mp.pi * q * lam)

        intervals = [lo + (hi - lo) * k / 16 for k in range(17)]
        pairing = mp.quad(lambda lam: density(lam) * mapped(lam) * mp.sqrt(lam / rows), intervals)
        energy = mp.quad(lambda lam: density(lam) * mapped(lam) ** 2, intervals)
        expected = float(rows * pairing ** 2 / energy)
    actual = newton_schulz.orthogonal_linear_fraction(rows, 4 * rows, orthogonaliser)
    assert actual == pytest.approx(expected, rel=1e-12, abs=0)
    assert actual != pytest.approx(expected + 0.01, rel=1e-12, abs=0)
