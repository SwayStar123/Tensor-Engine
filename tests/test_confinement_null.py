"""The anytime confinement detector's null (`walk.window_null`, `EngineOptimizer.confinement_statistic`):
derived exactly for the executed walk on the sphere, checked against simulation and on the shipped path."""
import math

import numpy as np
import pytest
import torch

from tensor_engine import sampled_map, walk
from tensor_engine.calculus import transform_named
from tensor_engine.torch_optim import EngineOptimizer


pytestmark = pytest.mark.usefixtures("one_thread")


@pytest.mark.parametrize("filt", [(0.1, 0.1, 0.9), (1.95, 0.95, 0.95), (0.1, 0.0909, 0.99), (1.0, 0.0, 0.0)])
def test_filter_gram_is_the_truncated_filters_correlation(filt):
    a, c, r = filt
    n = 40
    h = np.array([a] + [c * r ** j for j in range(1, n)])
    # step k's input: sum_{j <= k} h_j g_{k-j}; coefficient matrix over the gradients g_0..g_{n-1}
    coef = np.array([[h[k - i] if i <= k else 0.0 for i in range(n)] for k in range(n)])
    cov = coef @ coef.T
    expected = cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    np.testing.assert_allclose(walk.filter_gram(filt, 0, n), expected, atol=1e-12)
    np.testing.assert_allclose(walk.filter_gram(filt, 25, n), expected[25:, 25:], atol=1e-12)
    kappa, rr = walk.lag_correlation(a, c, r)
    late = walk.filter_gram(filt, 10_000, 10_005)
    assert late[0, 3] == pytest.approx(kappa * rr ** 3, abs=1e-12)


def test_small_angles_recover_the_flat_walk():
    filt = (0.1, 0.1, 0.9)
    angles = np.full(400, 1e-5)
    mean, _, _ = walk.window_null(filt, lambda x: x, angles, 100, 10 ** 6, 10 ** 6)
    group = dict(transform=transform_named("adam"), sphere=True, step="normalized")
    flat = walk.noise_walk(1000, 1000, group, (100,))[100]
    assert math.sqrt(mean) / 1e-5 == pytest.approx(flat, rel=1e-4)


def _simulate(filt, steps, angles, window, dim, reps, seed=0):
    """Normalised, filtered Gaussian steps on the unit sphere of dimension ``dim``: theta^2 over the last
    window, one per replicate."""
    a, c, r = filt
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(reps, dim, generator=gen, dtype=torch.float64)
    x /= x.norm(dim=1, keepdim=True)
    tail = torch.zeros(reps, dim, dtype=torch.float64)          # sum_{j >= 1} c r^j g_{k-j}
    for k in range(steps):
        g = torch.randn(reps, dim, generator=gen, dtype=torch.float64)
        u = a * g + tail
        tail = r * (tail + c * g) if c else tail
        u /= u.norm(dim=1, keepdim=True)
        if k == steps - window:
            start = x.clone()
        x = x - angles[k] * u
        x /= x.norm(dim=1, keepdim=True)
    return (2 * torch.asin((x - start).norm(dim=1) / 2)) ** 2


@pytest.mark.parametrize("filt,eta", [((0.1, 0.1, 0.9), 0.03), ((1.95, 0.95, 0.95), 0.012), ((1.0, 0.0, 0.0), 0.06)])
def test_exact_null_matches_simulation(filt, eta):
    """Large angles (Theta ~ 1, where arccos(exp(-Theta^2 / 2)) is off by several percent): the exact walk
    gives the mean, and the first-order Wishart spread the fluctuations, of normalised Gaussian steps."""
    steps, window, dim, reps = 250, 80, 1024, 250
    angles = eta * (1 + 0.5 * np.linspace(0, 1, steps))          # a rising, DoG-like angle
    mean, rel_var, _ = walk.window_null(filt, lambda x: x, angles, window, dim, dim)
    theta2 = _simulate(filt, steps, angles, window, dim, reps)
    assert theta2.mean().item() == pytest.approx(mean, abs=4 * theta2.std().item() / math.sqrt(reps))
    assert (theta2.std() / theta2.mean()).item() == pytest.approx(math.sqrt(rel_var), rel=0.2)
    kappa, r = walk.lag_correlation(*filt)
    flat = (math.sqrt(np.mean(angles[-window:] ** 2)) * walk.filter_walk(window, kappa, r)) ** 2
    old = math.acos(math.exp(-flat / 2)) ** 2
    if filt[1]:                                                   # momentum: the second-order reference is off
        assert abs(old / mean - 1) > 0.01


def test_map_sensitivity_bounds_the_effect_of_a_map_error():
    """A map error e(rho) with |e| <= eps moves E theta^2 by at most sensitivity x eps (relative)."""
    filt, eps = (1.95, 0.95, 0.95), 1e-4
    angles = np.full(400, 0.015)
    mean, _, sensitivity = walk.window_null(filt, lambda x: x, angles, 100, 4096, 4096)
    for error in (lambda x: eps + 0 * x, lambda x: -eps + 0 * x, lambda x: eps * np.sin(12 * x),
                  lambda x: eps * np.sign(x - 0.5)):
        shifted, _, _ = walk.window_null(filt, lambda x: np.clip(x + error(x), -1, 1), angles, 100, 4096, 4096)
        assert abs(shifted / mean - 1) <= 1.001 * sensitivity * eps
    assert 1 < sensitivity < 10


def test_coherent_normalised_steps_fluctuate_less_than_iid():
    angles = np.full(300, 0.01)
    _, rel_var, _ = walk.window_null((1.95, 0.95, 0.95), lambda x: x, angles, 100, 4096, 4096)
    assert math.sqrt(rel_var) < 0.9 * math.sqrt(2 / 4096)


def test_orthogonal_null_map_is_measured_at_the_matrix_shape():
    """The tabulated higher-chaos part (one shape) is ~1.5% off at 32 x 96; the null measures the map at
    the shape (the executed orthogonalisation on Gaussian pairs) and is reproducible across seeds."""
    muon = transform_named("muon")
    base = muon.correlation_map(32, 96)
    one = sampled_map.sampled_correlation_map(muon.null_map_sampler(), 32, 96, base, error=1e-3, seed=1)
    two = sampled_map.sampled_correlation_map(muon.null_map_sampler(), 32, 96, base, error=1e-3, seed=2)
    grid = np.array(sampled_map.NULL_MAP_GRID)
    tolerance = 4 * math.hypot(one.standard_error, two.standard_error)
    np.testing.assert_allclose(one(grid), two(grid), atol=tolerance)
    assert one.standard_error < 1.2e-3
    assert abs(one(0.9) - base(0.9)) > 0.01
    adam = sampled_map.null_correlation_map(transform_named("adam"), 32, 96)
    assert adam(0.5) == 0.5                                       # stated maps are used as they are


def test_sampled_map_prefix_is_partition_independent_and_views_are_immutable():
    muon = transform_named("muon")
    args = (muon.null_map_sampler(), 8, 8, muon.correlation_map(8, 8))
    at_once, incremental = sampled_map.SampledMap(*args, seed=17), sampled_map.SampledMap(*args, seed=17)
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


@pytest.mark.parametrize("shape", [(8, 8), (5, 5), (6, 6), (7, 5), (9, 3)])
def test_sampled_map_memory_sub_batches_do_not_change_draws(shape):
    muon = transform_named("muon")
    args = (muon.null_map_sampler(), *shape, muon.correlation_map(*shape))
    whole, sliced = sampled_map.SampledMap(*args, seed=19), sampled_map.SampledMap(*args, seed=19)
    whole.batch_size = whole.chunk_size
    sliced.batch_size = 3
    np.testing.assert_array_equal(whole._draw_chunk(4), sliced._draw_chunk(4))


def _noise_run(seed, steps=1200):
    gen = torch.Generator().manual_seed(seed)
    params = [torch.nn.Parameter(torch.randn(32, 32, generator=gen) / 6) for _ in range(4)]
    head = torch.nn.Parameter(torch.randn(48, 32, generator=gen) / 6)
    groups = [{"params": [p], "lr": 1.0, "transform": transform_named("muon"), "sphere": True} for p in params]
    groups.append({"params": [head], "lr": 0.5, "transform": transform_named("adam"), "sphere": True})
    opt = EngineOptimizer(groups, lr_free=True, anytime=True, window=50, check_every=10)
    fired = 0
    for _ in range(steps):
        for p in opt.params:
            p.grad = torch.randn(p.shape, generator=gen)
        opt.step()
        if opt.t0 is not None:                                    # false firing: count it and re-arm
            fired += 1
            opt.t0 = None
    return opt, fired


def test_shipped_detector_is_calibrated_on_pure_noise():
    """The shipped path (Muon and Adam sphere matrices, D = 5632): the statistic averages 1 and spreads as
    derived; the old reference read ~1% low here."""
    stats, sds, fired = [], [], 0
    for seed in range(2):
        opt, f = _noise_run(seed)
        stats += [s for _, s, _ in opt.checks]
        sds += [sd for _, _, sd in opt.checks]
        fired += f
    stats, sd = np.array(stats), float(np.sqrt(np.mean(np.square(sds))))
    # checks 10 steps apart over a 50-step window are correlated: allow for ~5 effective samples per window
    assert abs(stats.mean() - 1) < 3 * sd / math.sqrt(len(stats) / 5)
    assert stats.std() == pytest.approx(sd, rel=0.3)
    assert fired <= 1


@pytest.mark.parametrize("shape", [(8, 8), (5, 5), (7, 5), (9, 3)])
def test_flat_normal_stream_and_sample_values_are_bound_independent(monkeypatch, shape):
    real_randn = torch.randn
    total = 128 * 2 * math.prod(shape)
    seed = 123
    expected = real_randn(total, generator=torch.Generator().manual_seed(seed))
    gen = torch.Generator().manual_seed(seed)
    actual = torch.cat([real_randn(min(64, total - start), generator=gen) for start in range(0, total, 64)])
    assert torch.equal(actual, expected)
    muon = transform_named("muon")
    args = (muon.null_map_sampler(), *shape, muon.correlation_map(*shape))
    reference = sampled_map.SampledMap(*args, seed=19)
    sizes = []

    def recorded_randn(size, **kwargs):
        sizes.append(size)
        return real_randn(size, **kwargs)

    monkeypatch.setattr(sampled_map, "RANDN_SLICE", 64, raising=False)
    monkeypatch.setattr(torch, "randn", recorded_randn)
    bounded = sampled_map.SampledMap(*args, seed=19)
    assert sizes and max(sizes) <= 64
    np.testing.assert_array_equal(reference.values, bounded.values)



def test_cpu_normal_stream_is_identical_at_the_production_slice_boundary():
    count = sampled_map.RANDN_SLICE + 32
    whole = torch.randn(count, generator=torch.Generator().manual_seed(123))
    generator = torch.Generator().manual_seed(123)
    sliced = torch.cat([torch.randn(sampled_map.RANDN_SLICE, generator=generator),
                        torch.randn(32, generator=generator)])
    assert torch.equal(whole, sliced)
