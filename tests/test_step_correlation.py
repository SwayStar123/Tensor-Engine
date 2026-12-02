"""The optimizers' step correlations (`step_correlation`) against their executed steps on Gaussian gradients."""
import math
from itertools import permutations

import numpy as np
import pytest
import torch
from scipy.special import gamma

from tensor_engine.errors import FirstStepRefused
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


def simulated_orthogonal_map(shape, rhos, samples, orthogonaliser=newton_schulz.Orthogonaliser.NEWTON_SCHULZ):
    """The executed orthogonaliser's f(rho) = E<O(A), O(B)> / E|O|^2 on Gaussian pairs of entry correlation rho, and its
    own finite-size c1 = (E<O(A), A>)^2 / (D E|O|^2) from the same pairs: one row (column) per independent chunk of
    ``samples // CHUNKS`` pairs, so a standard error reads off the chunks."""
    chunk = samples // CHUNKS
    rows, c1s = [], []
    for seed in range(1, CHUNKS + 1):
        gen = torch.Generator().manual_seed(seed)
        row, aligned, energy = [], 0.0, 0.0
        for rho in rhos:
            dot = norm = 0.0
            for _ in range(chunk):
                a = torch.randn(*shape, generator=gen)
                b = rho * a + math.sqrt(1 - rho * rho) * torch.randn(*shape, generator=gen)
                oa, ob = orthogonaliser(a), orthogonaliser(b)
                dot += (oa * ob).sum().item()
                norm += 0.5 * ((oa * oa).sum().item() + (ob * ob).sum().item())
                aligned += 0.5 * ((oa * a).sum().item() + (ob * b).sum().item())
            energy += norm
            row.append(dot / norm)
        rows.append(row)
        pairs = chunk * len(rhos)
        c1s.append((aligned / pairs) ** 2 / (math.prod(shape) * energy / pairs))
    return np.array(rows), np.array(c1s)


def simulated_map(shape, rhos, samples, orthogonaliser=newton_schulz.Orthogonaliser.NEWTON_SCHULZ):
    """The map of `simulated_orthogonal_map`, one row per chunk."""
    return simulated_orthogonal_map(shape, rhos, samples, orthogonaliser)[0]


def outside_chaos_bounds(runs, c1s, rhos, c1_lower=None):
    """The rhos at which the simulated map's chunk-paired gap to its own chaos bounds, f - c1 rho >= 0 and
    c1 rho + (1 - c1) rho^3 - f >= 0, has a mean below zero beyond its band (``c1_lower`` replaces c1 in the lower bound)."""
    c1_lower = c1s if c1_lower is None else c1_lower
    out = []
    for i, rho in enumerate(rhos):
        for gap in (runs[:, i] - c1_lower * rho, c1s * rho + (1 - c1s) * rho ** 3 - runs[:, i]):
            if gap.mean() < -bands.mean(gap, tests=2 * len(rhos)):
                out.append(rho)
    return out


@pytest.mark.parametrize("orthogonaliser", list(newton_schulz.Orthogonaliser))
@pytest.mark.parametrize("shape,samples", [((1, 1), 4000), ((2, 3), 4000), ((32, 32), 200), ((64, 64), 200), ((32, 96), 200)])
def test_orthogonal_correlation_map_lies_between_its_chaos_bounds_at_its_own_c1(shape, samples, orthogonaliser):
    """An odd map of Gaussian matrices has f(rho) = sum over odd k of a_k rho^k, a_k >= 0 summing to 1, a_1 its own
    finite-size c1: c1 rho <= f(rho) <= c1 rho + (1 - c1) rho^3 on [0, 1], with c1 measured on the same pairs. Planted
    faults: c1 raised to 1 breaks the lower bound; dropping the non-linear part breaks the upper one (where c1 is below 1)."""
    rhos = np.array([0.3, 0.6, 0.9])
    runs, c1s = simulated_orthogonal_map(shape, rhos, samples, orthogonaliser)
    assert outside_chaos_bounds(runs, c1s, rhos) == []
    assert 0.6 in outside_chaos_bounds(runs, c1s, rhos, c1_lower=np.ones_like(c1s))
    if c1s.mean() < 0.8:
        linear = [(runs[:, i] - c1s * rho) for i, rho in enumerate(rhos)]
        assert any(gap.mean() > bands.mean(gap, tests=2 * len(rhos)) for gap in linear), "the non-linear part is visible"


def test_stated_orthogonal_map_is_an_approximation_not_a_bound_at_two_by_two():
    """The exact polar factor of a 2 x 2 matrix has its own c1 = 0.657 (measured), below the Marchenko-Pastur limit's
    0.7209, so the stated third-chaos closure at the limit lies above the true map (measured at rho 0.2 to 0.6; it is
    within the draws' noise at 0.05): the limit's c1 gives no bound. (At 1 x 1 and on one row or column c1 is exact and
    the closure is the bracket's upper end.)"""
    polar = newton_schulz.Orthogonaliser.EXACT_POLAR
    rhos = np.array([0.2, 0.4, 0.6])
    runs, c1s = simulated_orthogonal_map((2, 2), rhos, 60_000, polar)
    assert newton_schulz.orthogonal_linear_fraction(2, 2, polar) - c1s.mean() > bands.mean(c1s)
    stated = newton_schulz.correlation_map(2, 2, polar)(rhos)
    for i in range(len(rhos)):
        gap = stated[i] - runs[:, i]
        assert gap.mean() > bands.mean(gap, tests=len(rhos))


@pytest.mark.parametrize("orthogonaliser", list(newton_schulz.Orthogonaliser))
@pytest.mark.parametrize("shape", [(1, 1), (1, 8), (8, 1)])
def test_one_row_or_column_linear_fraction_is_exact(shape, orthogonaliser):
    """Its one singular value is |A|_F, so O(A) = p(1) A / |A|_F and c1 = (E|A|_F)^2 / n, E|A|_F = sqrt(2) Gamma((n + 1) /
    2) / Gamma(n / 2) (2 / pi at 1 x 1): the closed form, and the executed orthogonaliser's own c1 within its band."""
    n = max(shape)
    closed = (math.sqrt(2) * gamma((n + 1) / 2) / gamma(n / 2)) ** 2 / n
    c1 = newton_schulz.orthogonal_linear_fraction(*shape, orthogonaliser)
    assert c1 == pytest.approx(closed, rel=1e-12)
    _, c1s = simulated_orthogonal_map(shape, np.array([0.5]), 20_000, orthogonaliser)
    assert c1 == pytest.approx(c1s.mean(), abs=bands.mean(c1s))


@pytest.mark.parametrize("shape", [(2, 2), (2, 3), (3, 2), (3, 3)])
def test_the_quintic_s_linear_fraction_is_refused_where_its_law_holds_values_above_the_norm(shape):
    """On 2 or 3 rows or columns the Marchenko-Pastur top edge exceeds |A|_F ((1 + sqrt(m / n))^2 > m): the quintic reads
    each matrix's own norm, so the law normalised at E |A|_F^2 does not give its map; the exact polar factor is
    invariant to the scale and is not refused."""
    with pytest.raises(FirstStepRefused, match="singular values above"):
        newton_schulz.orthogonal_linear_fraction(*shape)
    assert 0 < newton_schulz.orthogonal_linear_fraction(*shape, newton_schulz.Orthogonaliser.EXACT_POLAR) < 1


@pytest.mark.parametrize("shape", [(4, 4), (2, 64), (64, 3)])
def test_the_quintic_s_linear_fraction_is_accepted_where_the_edge_is_below_the_norm(shape):
    assert 0 < newton_schulz.orthogonal_linear_fraction(*shape) < 1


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


# Dual's vector kinds: length-4 columns and rows, whose stated linear map is off; and a spectral matrix
DUAL_CASES = [(Dual(kind="columns"), (4, 1024)), (Dual(kind="rows"), (1024, 4)), (Dual(kind="spectral"), (64, 64))]


@pytest.mark.parametrize("transform,shape", DUAL_CASES, ids=lambda v: getattr(v, "kind", str(v)))
def test_dual_decay_correlation_factor_matches_the_executed_steps(transform, shape, monkeypatch):
    """The derived K_a matches the executed steps; for the vector kinds only through the map measured from their
    stateless step (`Dual.stateless_step`): the stated linear map alone misses it."""
    executed = [executed_decay_factor(transform, shape, (0.9, 0.99), seed) for seed in range(REPLICATES)]
    derived = step_correlation.decay_correlation_factor(transform, (0.9, 0.99), DECAY, *shape)
    band = bands.mean(executed, tests=2)
    assert np.mean(executed) == pytest.approx(derived, abs=band)
    if transform.kind != "spectral":
        monkeypatch.setattr(step_correlation, "_MEASURED", {})          # the maps are cached per transform and shape
        monkeypatch.setattr(Dual, "stateless_step", lambda self: None)
        stated = step_correlation.decay_correlation_factor(transform, (0.9, 0.99), DECAY, *shape)
        assert abs(np.mean(executed) - stated) > band


def test_orthogonal_map_is_measured_at_the_matrix_shape():
    """The stated map is an approximation (third-chaos closure at the limit c1): at 32 x 96 and rho = 0.9 the measured
    map differs from it by more than its standard error (it lies below), and agrees with a separate simulation of the executed orthogonalisation there. Stated
    maps are used as they are."""
    muon = transform_named("muon")
    error = 1e-3
    measured = step_correlation.shape_map(muon, 32, 96, error=error)
    rhos = (0.5, 0.9)
    runs = simulated_map((32, 96), rhos, 400)
    for i, rho in enumerate(rhos):
        # two independent estimates: the measured map (standard error ``error``) and the simulation (chunk spread)
        band = math.hypot(bands.mean(runs[:, i], tests=2), bands.z(tests=2) * error)
        assert measured(rho) == pytest.approx(runs[:, i].mean(), abs=band), rho
    assert abs(muon.correlation_map(32, 96)(0.9) - measured(0.9)) > bands.z() * error
    assert step_correlation.measured_map(transform_named("adam"), 32, 96) is None
    assert step_correlation.shape_map(transform_named("adam"), 32, 96)(0.5) == 0.5


def test_measured_map_reports_its_interpolation_error():
    """The piecewise-linear map's curvature estimate (noise-subtracted, not a bound): below 5e-4 for Muon at the
    standard error 1e-3, and it fires on a map the linear base misses (sign steps, whose correlation is 2/pi arcsin)."""
    measured = step_correlation.shape_map(transform_named("muon"), 32, 96, error=1e-3)
    assert 0 <= measured.interpolation_error < 5e-4
    sign = step_correlation.MeasuredMap(torch.sign, 16, 16, lambda rho: np.asarray(rho, dtype=float)).refine(5e-3)
    assert sign.interpolation_error > 1e-3


def test_measured_map_prefix_is_partition_independent_and_views_are_immutable():
    muon = transform_named("muon")
    args = (muon.stateless_step(), 8, 8, muon.correlation_map(8, 8))
    at_once, incremental = step_correlation.MeasuredMap(*args), step_correlation.MeasuredMap(*args)
    count = 3 * at_once.chunk_size
    at_once._ensure(count)
    incremental._ensure(2 * incremental.chunk_size)
    incremental._ensure(count)
    np.testing.assert_array_equal(at_once.values[:count], incremental.values[:count])
    view = at_once.refine(2e-2)
    before = (view.values.copy(), view.standard_error, view.shift.copy(), view.interpolation_error)
    at_once.refine(1e-3)
    np.testing.assert_array_equal(view.values, before[0])
    assert (view.standard_error, view.interpolation_error) == (before[1], before[3])
    np.testing.assert_array_equal(view.shift, before[2])


@pytest.mark.parametrize("shape", [(20, 20), (24, 16), (16, 24)])
def test_a_measured_decay_factor_is_stable_when_its_cache_grows(shape):
    """A measured map is an immutable prefix when later callers request more precision."""
    step_correlation._MEASURED.clear()
    transform = transform_named("muon")
    source = step_correlation.measured_map(transform, *shape)
    result = step_correlation.decay_correlation_factor(transform, None, DECAY, *shape)
    count = len(source.values)
    source.refine(step_correlation.MAP_ERROR / 2)
    assert len(source.values) > count
    assert step_correlation.decay_correlation_factor(transform, None, DECAY, *shape) == result


@pytest.mark.parametrize("shape", [(20, 20), (24, 16), (16, 24)])
def test_measured_map_matches_scalar_grid_reference(shape):
    """Each of five grid columns is the corresponding independent scalar-rho calculation."""
    rows, cols = shape
    source = step_correlation.MeasuredMap.__new__(step_correlation.MeasuredMap)
    source.rows, source.cols = rows, cols
    source.batched = torch.func.vmap(transform_named("muon").stateless_step())
    source.grid = np.asarray(step_correlation.MAP_GRID[:5])
    source.chunk_size = 4
    source.batch_size = 4
    source._chunks = []

    actual = source._draw_chunks([0])[0]
    generator = torch.Generator().manual_seed(source._chunk_seed(0))
    batch = torch.randn(source.chunk_size * 2 * rows * cols, generator=generator).reshape(
        source.chunk_size, 2, rows, cols
    )

    def unit(value):
        value = value.double()
        return value / value.norm(dim=(1, 2), keepdim=True)

    a, z = batch[:, 0], batch[:, 1]
    ua = unit(source.batched(a))
    expected = np.stack([
        (ua * unit(source.batched(rho * a + math.sqrt(1 - rho * rho) * z))).sum(dim=(1, 2)).numpy()
        for rho in source.grid
    ], axis=1)
    np.testing.assert_array_equal(actual, expected)


def test_measured_map_is_bitwise_independent_of_shape_call_order():
    """Seeded chunks are independent of global RNG and construction history."""
    shapes = ((1, 2), (2, 1), (2, 2))

    def run(order):
        results = {}
        for rows, cols in order:
            torch.randn(rows * cols + 1)
            source = step_correlation.MeasuredMap(lambda value: value, rows, cols, lambda rho: rho)
            source._ensure(2 * source.chunk_size)
            results[rows, cols] = source.values.copy()
        return results

    torch.manual_seed(0)
    baseline = run(shapes)
    for order in permutations(shapes):
        torch.manual_seed(len(order))
        result = run(order)
        for shape in shapes:
            np.testing.assert_array_equal(result[shape], baseline[shape])


@pytest.mark.parametrize("shape", [(8, 8), (5, 5), (6, 6), (7, 5), (9, 3)])
def test_memory_sub_batches_do_not_change_draws(shape):
    muon = transform_named("muon")
    args = (muon.stateless_step(), *shape, muon.correlation_map(*shape))
    whole, sliced = step_correlation.MeasuredMap(*args), step_correlation.MeasuredMap(*args)
    whole.batch_size = whole.chunk_size
    sliced.batch_size = 3
    np.testing.assert_array_equal(whole._draw_chunks([4])[0], sliced._draw_chunks([4])[0])


@pytest.mark.parametrize("shape", [(8, 8), (5, 5), (7, 5), (9, 3)])
def test_sample_values_are_slice_independent(monkeypatch, shape):
    real_randn = torch.randn
    muon = transform_named("muon")
    args = (muon.stateless_step(), *shape, muon.correlation_map(*shape))
    reference = step_correlation.MeasuredMap(*args)
    sizes = []

    def recorded_randn(size, **kwargs):
        sizes.append(size)
        return real_randn(size, **kwargs)

    monkeypatch.setattr(step_correlation, "RANDN_SLICE", 64)
    monkeypatch.setattr(torch, "randn", recorded_randn)
    bounded = step_correlation.MeasuredMap(*args)
    assert sizes and max(sizes) <= 64
    np.testing.assert_array_equal(reference.values, bounded.values)


def test_cpu_normal_stream_is_identical_at_the_slice_boundary():
    count = step_correlation.RANDN_SLICE + 32
    whole = torch.randn(count, generator=torch.Generator().manual_seed(123))
    generator = torch.Generator().manual_seed(123)
    sliced = torch.cat([torch.randn(step_correlation.RANDN_SLICE, generator=generator),
                        torch.randn(32, generator=generator)])
    assert torch.equal(whole, sliced)
