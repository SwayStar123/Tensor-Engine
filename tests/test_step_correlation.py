"""The optimizers' step correlations (`step_correlation`) against their executed steps on Gaussian gradients."""
import math

import numpy as np
import pytest
import torch

from tensor_engine.torch_optim import DEFAULT_EPS
from tensor_engine import newton_schulz, step_correlation
from tensor_engine.calculus import Chain, transform_named
from tensor_engine.dual import Dual
from tensor_engine.linear_filter import Filter
from tensor_engine.torch_optim import EngineOptimizer
from tests import bands

pytestmark = pytest.mark.usefixtures("one_thread")

DECAY = 0.98        # the contraction of `decay_correlation_factor` checked: a memory of 50 steps
REPLICATES = 8      # independent simulations a statistic's standard error is read from (>= 8 for a Student-t band)
CHUNKS = 10         # independent chunks one orthogonal-map simulation is split into for the same reason
TABLE_SAMPLES = 1500        # the stored higher-chaos tables' draws per rho (`newton_schulz.ORTHOGONAL_HIGHER`)
TABLE_DIGITS = 4        # the stored values' decimals: each is rounded to within half a unit of the last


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
    """c1 = (E<O(A), A>)^2 / (D E|O(A)|^2), derived by quadrature over Marchenko-Pastur from each orthogonaliser's
    singular-value map. It depends on the aspect ratio and, through the quintic's unconverged small singular values,
    on the size."""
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


@pytest.mark.parametrize("orthogonaliser", list(newton_schulz.Orthogonaliser))
def test_orthogonal_table_regenerates(orthogonaliser):
    table = orthogonaliser.rules.higher_chaos
    rhos = [r for r, _ in table if 0 < r < 1]
    chunk = 150 // CHUNKS
    runs = [newton_schulz.orthogonal_map(newton_schulz.ORTHOGONAL_TABLE_SHAPE, rhos, samples=chunk, seed=seed,
                                         orthogonaliser=orthogonaliser) for seed in range(1, CHUNKS + 1)]
    # the stored value carries the noise of TABLE_SAMPLES draws, the regenerated mean that of CHUNKS * chunk
    stored_noise = math.sqrt(1 + CHUNKS * chunk / TABLE_SAMPLES)
    for i, (rho, stored) in enumerate(table[1:-1]):
        draws = [run[i][2] for run in runs]
        band = bands.mean(draws, tests=len(rhos)) * stored_noise + 0.5 * 10 ** -TABLE_DIGITS
        assert np.mean(draws) == pytest.approx(stored, abs=band), rho


def executed_decay_factor(transform, shape, betas, seed, steps=1000, burn=200, lags=200):
    """1 + 2 sum_d a^d rho_d (a = `DECAY`) with rho_d the lag-d correlation of the shipped optimizer's unit steps on
    i.i.d. Gaussian gradients, after ``burn`` steps. Each FFT lag is checked against explicit products."""
    gen = torch.Generator().manual_seed(seed)
    # a nonzero weight (the weight-relative wrappers' step is a multiple of its RMS); a small lr keeps it near the init
    w = torch.nn.Parameter(torch.randn(*shape, generator=gen, dtype=torch.float64))
    opt = EngineOptimizer([{"optimizer": Chain(transform), "params": [w], "lr": 1e-3, "transform": transform, "sphere": False, "step": "raw",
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


CASES = [("muon", (64, 64), (0.9, 0.99)), ("muon", (32, 96), (0.9, 0.99)),
         ("adam", (64, 64), (0.9, 0.99)), ("adam", (32, 96), (0.0, 0.99)),
         ("lion", (64, 64), (0.9, 0.99)), ("lion", (32, 96), (0.0, 0.99)),
         ("sgd", (64, 64), (0.9, 0.99)), ("sgd", (32, 96), (0.0, 0.99)),
         ("muon_rms", (64, 64), (0.9, 0.99)), ("muon_rms", (32, 96), (0.9, 0.99)),
         ("adam_trust", (64, 64), (0.9, 0.99)), ("adam_trust", (32, 96), (0.0, 0.99)),
         ("sgd_trust", (64, 64), (0.9, 0.99)), ("sgd_trust", (32, 96), (0.0, 0.99))]


@pytest.mark.parametrize("direction,shape,betas", CASES)
def test_decay_correlation_factor_matches_the_executed_steps(direction, shape, betas):
    """The derived K_a (`decay_correlation_factor`: each transform's momentum filter and correlation map at the shape)
    is what the executed steps' correlations give; b1 = 0 is the memoryless case (Muon's momentum is its own)."""
    transform = transform_named(direction)
    derived = step_correlation.decay_correlation_factor(transform, betas, DECAY, *shape)
    executed = [executed_decay_factor(transform, shape, betas, seed) for seed in range(REPLICATES)]
    assert np.mean(executed) == pytest.approx(derived, abs=bands.mean(executed))


@pytest.mark.parametrize("shape", [(64, 64)])
def test_dual_spectral_decay_correlation_factor_matches_the_executed_steps(shape):
    transform = Dual(kind="spectral")
    executed = [executed_decay_factor(transform, shape, (0.9, 0.99), seed) for seed in range(REPLICATES)]
    derived = step_correlation.decay_correlation_factor(transform, (0.9, 0.99), DECAY, *shape)
    assert np.mean(executed) == pytest.approx(derived, abs=bands.mean(executed))
