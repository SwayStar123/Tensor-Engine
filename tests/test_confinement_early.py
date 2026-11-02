"""The confinement null's follow-ups (todo P1.11a): Adam's early second moment (`adam_noise`), sign (Lion) steps, the
null's own accuracy floor, the per-shape walk. Each derived value is checked against simulation of the executed
step on pure noise."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tensor_engine import adam_noise, sampled_map, walk
from tensor_engine.calculus import transform_named
from tensor_engine.linear_filter import Filter
from tensor_engine.torch_optim import EngineOptimizer

BETAS = (0.9, 0.99)


@pytest.fixture(autouse=True)
def one_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _adam_steps(count, samples, seed=0):
    """Adam's unit steps (per entry) at steps 0 .. count - 1 for ``samples`` i.i.d. N(0, 1) gradient sequences
    (the executed rule: bias-corrected EMAs)."""
    b1, b2 = BETAS
    gen = torch.Generator().manual_seed(seed)
    g = torch.randn(count, samples, generator=gen, dtype=torch.float64)
    m, v = torch.zeros(samples, dtype=torch.float64), torch.zeros(samples, dtype=torch.float64)
    steps = torch.empty(count, samples, dtype=torch.float64)
    for k in range(count):
        m = b1 * m + (1 - b1) * g[k]
        v = b2 * v + (1 - b2) * g[k] ** 2
        steps[k] = (m / (1 - b1 ** (k + 1))) / (v / (1 - b2 ** (k + 1))).sqrt()
    return steps


def test_perturbative_closed_form_equals_its_sums():
    count = 25
    k, j = np.arange(count)[:, None], np.arange(count)[None, :]
    a = np.where(j <= k, (1 - 0.9) * 0.9 ** (k - j) / (1 - 0.9 ** (k + 1)), 0.0)
    w = np.where(j <= k, (1 - 0.99) * 0.99 ** (k - j) / (1 - 0.99 ** (k + 1)), 0.0)
    norms = np.einsum("ij,ij->i", w, w)
    b = (w * a) @ a.T
    c = (a * w ** 2) @ a.T
    d = (a * w) @ (a * w).T
    sums = (a @ a.T) * (1 + 0.75 * (norms[:, None] + norms[None, :]) + 0.5 * (w @ w.T)) - (b + b.T) + 3 * (c + c.T) + 2 * d
    np.testing.assert_allclose(adam_noise.perturbative(BETAS, np.arange(count)), sums, atol=1e-13)


def test_exact_pairs_match_monte_carlo():
    """E[u_i u_k] per entry from the 2-d integral vs 1.5e6 sampled gradient sequences (4 standard errors); step 0 is
    a sign (|u_0| = 1)."""
    count, samples = 12, 1_500_000
    u = _adam_steps(count, samples)
    a, w = adam_noise._rows(BETAS, count)
    assert adam_noise.exact_pair(a[0, :1], a[0, :1], w[0, :1], w[0, :1]) == pytest.approx(1.0, abs=2e-3)
    for i, k in [(0, 1), (1, 1), (0, 5), (2, 4), (5, 6), (8, 11)]:
        product = u[i] * u[k]
        exact = adam_noise.exact_pair(a[i, :k + 1], a[k, :k + 1], w[i, :k + 1], w[k, :k + 1])
        assert exact == pytest.approx(product.mean().item(), abs=4 * product.std().item() / math.sqrt(samples)), (i, k)


def test_early_gram_matches_monte_carlo_and_the_stationary_rule_does_not():
    """The first 40 steps' correlations: the model within 3e-3 of 2e6 sampled sequences entrywise; the window sum
    from step 0 is 1% below the stationary (filter) rule's, and the model gets it to 5e-4."""
    count, samples = 40, 2_000_000
    u = _adam_steps(count, samples, seed=1)
    second = (u @ u.T / samples).numpy()
    scale = np.sqrt(np.diag(second))
    sampled = second / np.outer(scale, scale)
    model = adam_noise.step_gram(BETAS, 0, count)
    stationary = walk.filter_gram(Filter.ema(0.9), 0, count)
    assert np.abs(model - sampled).max() < 3e-3
    assert model.sum() / sampled.sum() == pytest.approx(1.0, abs=5e-4)
    assert stationary.sum() / sampled.sum() > 1.007


def test_early_gram_blocks_and_the_stationary_limit():
    whole = adam_noise.step_gram(BETAS, 0, 70)
    np.testing.assert_allclose(adam_noise.step_gram(BETAS, 5, 70), whole[5:, 5:], atol=1e-12)
    np.testing.assert_allclose(adam_noise.step_gram(BETAS, 33, 70), whole[33:, 33:], atol=1e-12)
    late = adam_noise.step_gram(BETAS, 3000, 3030)
    np.testing.assert_allclose(late, walk.filter_gram(Filter.ema(0.9), 3000, 3030), atol=3e-4)       # the stationary correction (v's own noise), ~2e-4
    assert adam_noise.remainder(BETAS) < 3e-4
    assert np.all(np.linalg.eigvalsh(whole) > -1e-6)                     # a correlation matrix


def _simulate_adam_sphere(window, dim, reps, eta=0.03, seed=0):
    """theta^2 over the last ``window`` of ``window`` steps (a window from step 0) of Adam's normalised steps on the
    unit sphere, per replicate, pure noise."""
    u = _adam_steps(window, reps * dim, seed).reshape(window, reps, dim)
    x = torch.randn(reps, dim, generator=torch.Generator().manual_seed(seed + 1), dtype=torch.float64)
    x /= x.norm(dim=1, keepdim=True)
    start = x.clone()
    for k in range(window):
        step = u[k] / u[k].norm(dim=1, keepdim=True)
        x = x - eta * step
        x /= x.norm(dim=1, keepdim=True)
    return (2 * torch.asin((x - start).norm(dim=1) / 2)) ** 2


def test_null_from_step_0_follows_adam_with_the_early_model():
    """A window from the init: the exact null with the early model matches the simulated Adam sphere walk; the
    stationary null is ~0.9% too high (it was the -0.36% / -1 sd of the first check, findings 2026-10-03)."""
    window, dim, reps = 40, 1024, 400
    angles = np.full(window, 0.03)
    adam = transform_named("adam")
    filt = adam.momentum_filter(BETAS)
    early = sampled_map.null_correlation_map(adam, 64, 64, BETAS)
    theta2 = _simulate_adam_sphere(window, dim, reps)
    mean, rel_var, _ = walk.window_null(filt, early, angles, window, dim, dim)
    stationary, _, _ = walk.window_null(filt, adam.correlation_map(64, 64), angles, window, dim, dim)
    se = theta2.std().item() / math.sqrt(reps)
    assert theta2.mean().item() == pytest.approx(mean, abs=4 * se)
    assert (theta2.std() / theta2.mean()).item() == pytest.approx(math.sqrt(rel_var), rel=0.2)
    assert theta2.mean().item() < stationary - 4 * se                  # the stationary rule overshoots it


def _simulate_filtered(filt, nonlinear, steps, window, dim, reps, eta, seed=0):
    a, c, r = filt
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(reps, dim, generator=gen, dtype=torch.float64)
    x /= x.norm(dim=1, keepdim=True)
    tail = torch.zeros(reps, dim, dtype=torch.float64)
    for k in range(steps):
        g = torch.randn(reps, dim, generator=gen, dtype=torch.float64)
        u = nonlinear(a * g + tail)
        tail = r * (tail + c * g) if c else tail
        if k == steps - window:
            start = x.clone()
        x = x - eta[k] * u / u.norm(dim=1, keepdim=True)
        x /= x.norm(dim=1, keepdim=True)
    return (2 * torch.asin((x - start).norm(dim=1) / 2)) ** 2


@pytest.mark.parametrize("filt,eta0", [((0.1, 0.1, 0.9), 0.03), ((1.95, 0.95, 0.95), 0.012), ((1.0, 0.0, 0.0), 0.06)])
def test_sign_steps_follow_the_gaussian_spread_model(filt, eta0):
    """Lion's steps are signs (arcsin map), whose fourth moments are not Gaussian: the null's mean is exact (the map
    is) and its Wishart spread is within 5% of the simulated sign walk (D = 512, 2000 replicates), as for Gaussian
    steps (which this model derives). Untested before (todo P1.11a)."""
    steps, window, dim, reps = 160, 60, 512, 2000
    eta = eta0 * (1 + 0.5 * np.linspace(0, 1, steps))
    sign_map = transform_named("lion").correlation_map(64, 64)
    mean, rel_var, _ = walk.window_null(Filter.geometric(*filt), sign_map, eta, window, dim, dim)
    theta2 = _simulate_filtered(filt, torch.sign, steps, window, dim, reps, eta)
    se = theta2.std().item() / math.sqrt(reps)
    assert theta2.mean().item() == pytest.approx(mean, abs=4 * se)
    assert (theta2.std() / theta2.mean()).item() == pytest.approx(math.sqrt(rel_var), rel=0.05)


def test_lion_filter_is_the_executed_one():
    """The steps' filter for Lion (sign of b1 m + (1 - b1) g) is what the null uses; its early steps need no model."""
    lion = transform_named("lion")
    assert lion.null_from_start and lion.early_steps(BETAS) is None
    assert lion.momentum_filter(BETAS) == Filter.geometric(1 - 0.9, 0.9 * (1 - 0.99) / 0.99, 0.99)


def test_transforms_declare_whether_their_null_is_exact_from_the_start():
    names = ("sgd", "adam", "lion", "muon", "shampoo", "soap", "muon_rms", "adam_trust", "sgd_trust",
             "ademamix_adam", "mars_adam")
    exact = {t: transform_named(t).null_from_start for t in names}
    assert exact == dict(sgd=True, adam=True, lion=True, muon=True, shampoo=False, soap=False, muon_rms=True,
                         adam_trust=True, sgd_trust=True, ademamix_adam=False, mars_adam=False)
    assert walk.first_window_start(20, [transform_named("adam"), transform_named("muon")]) == 0
    assert walk.first_window_start(20, [transform_named("adam"), transform_named("soap")]) == 20


def _executed_sphere_walk(transform, shape, window, reps, eta, seed=0):
    """theta^2 over the first ``window`` steps from the init of the executed transform's normalised steps on the unit
    sphere of (rows x cols) matrices, per replicate, pure noise."""
    gen = torch.Generator().manual_seed(seed)
    theta2 = torch.empty(reps, dtype=torch.float64)
    for r in range(reps):
        x = torch.randn(*shape, generator=gen, dtype=torch.float64)
        x /= x.norm()
        start, state = x.clone(), {}
        for t in range(1, window + 1):
            u = transform.execute(torch.randn(*shape, generator=gen, dtype=torch.float64), state, t, BETAS, 1e-8,
                                  weight=x)
            x = x - eta * u / u.norm()
            x /= x.norm()
        theta2[r] = (2 * torch.asin((x - start).norm() / 2)) ** 2
    return theta2


@pytest.mark.parametrize("name", ["muon_rms", "adam_trust", "sgd_trust"])
def test_null_from_step_0_follows_the_executed_wrappers(name):
    """Wrappers declaring ``null_from_start`` (their inner's): the null (with the inner's early model or measured
    map) matches the executed walk from the init. AdEMAMix / MARS declare False: their first window waits one check."""
    transform, shape, window, reps, eta = transform_named(name), (32, 32), 30, 300, 0.03
    dim = shape[0] * shape[1]
    f = sampled_map.null_correlation_map(transform, *shape, BETAS)
    f = f.refine(walk.WALK_MAP_ERROR) if hasattr(f, "refine") else f        # muon_rms: measured at this shape
    mean, rel_var, _ = walk.window_null(transform.momentum_filter(BETAS), f, np.full(window, eta), window, dim, dim)
    theta2 = _executed_sphere_walk(transform, shape, window, reps, eta)
    se = theta2.std().item() / math.sqrt(reps)
    assert theta2.mean().item() == pytest.approx(mean, abs=4 * se)
    assert (theta2.std() / theta2.mean()).item() == pytest.approx(math.sqrt(rel_var), rel=0.2)
    assert walk.first_window_start(20, [transform, transform_named("ademamix_adam")]) == 20
    assert walk.first_window_start(20, [transform, transform_named("mars_adam")]) == 20


def test_confinement_floor_is_the_weighted_sensitivity_times_map_error():
    assert walk.confinement_floor([1.0, 3.0], [4.0, 6.0], [1e-4, 0.0]) == pytest.approx(0.25 * 4e-4)
    assert walk.confinement_floor([2.0], [5.0], [0.0]) == 0.0


def test_sampled_map_reports_its_interpolation_error():
    muon = transform_named("muon")
    measured = sampled_map.sampled_correlation_map(muon.null_map_sampler(), 32, 96, muon.correlation_map(32, 96),
                                                   error=1e-3, seed=3)
    assert 0 <= measured.interpolation_error < 5e-4
    assert sampled_map.map_error(measured) == measured.interpolation_error
    early = sampled_map.null_correlation_map(transform_named("adam"), 32, 32, BETAS)
    assert sampled_map.map_error(early) == adam_noise.remainder(BETAS) > 0
    assert sampled_map.map_error(sampled_map.null_correlation_map(transform_named("lion"), 32, 32, BETAS)) == 0.0


def _noise_optimizer(kinds, seed, window=40, check_every=10, size=24):
    gen = torch.Generator().manual_seed(seed)
    groups = []
    for kind in kinds:
        p = torch.nn.Parameter(torch.randn(size, size, generator=gen) / 5)
        groups.append({"betas": (0.9, 0.99), "params": [p], "lr": 1.0, "transform": transform_named(kind),
                       "sphere": True})
    return EngineOptimizer(groups, lr_free=True, anytime=True, window=window, check_every=check_every), gen


def test_the_shipped_threshold_has_a_floor_and_the_first_window_starts_at_the_init():
    opt, gen = _noise_optimizer(["adam", "lion", "muon", "sgd"], 0)
    assert opt.first_start == 0
    for _ in range(opt.window):
        for p in opt.params:
            p.grad = torch.randn(p.shape, generator=gen)
        opt.step()
    assert opt.checks[0][0] == opt.window                                # a window from step 0
    floor = opt.confinement_floor()
    assert 0 < floor < 2e-3 and floor < opt.checks[0][2]
    soap, _ = _noise_optimizer(["adam", "soap"], 0)
    assert soap.first_start == soap.check_every                          # SOAP's state is not modelled


def test_the_walk_uses_the_per_shape_orthogonalisation_map():
    """DoG's walk for Muon at 32 x 32: the measured per-shape map gives the simulated walk to 0.4%; the shape-independent
    table (one 128 x 128 higher-chaos part) is 0.8% high, and 1% low at 128 x 344 (opposite signs: it is the shape)."""
    from .walk_simulation import noise_walk as simulate

    muon = transform_named("muon")
    group = dict(transform=muon, sphere=True, per="matrix", step="normalized", side="in")
    rho = walk.momentum_filter(muon, (0.9, 0.99)).autocorrelation()
    lags = np.arange(1, 60)

    def table_walk(shape):
        total = 60 + 2 * float(np.sum((60 - lags) * muon.correlation_map(*shape)(rho(lags))))
        return math.sqrt((1 - 1 / (shape[0] * shape[1])) * total)

    square, wide = (32, 32), (128, 344)
    derived = walk.noise_walk(*square, group, (60,))[60]
    simulated = np.mean([simulate(square, group, (60,), steps=1200, seed=s, eta=1e-3)[60] for s in range(5)])
    assert derived == pytest.approx(simulated, rel=0.004)
    assert table_walk(square) / simulated - 1 > 0.006
    assert walk.noise_walk(*wide, group, (60,))[60] / table_walk(wide) - 1 > 0.006
    sampled = walk._per_shape_map(muon, *square)
    assert sampled.standard_error <= walk.WALK_MAP_ERROR * 1.001
    assert walk._per_shape_map(transform_named("adam"), *square)(0.5) == 0.5       # stated maps are used as they are


def _fires(kind, strength, seed=0, steps=300):
    """The step a restoring force (``strength``, towards a fixed target on each sphere matrix) makes the detector fire,
    from a window starting at the init, under noise gradients; None if it never does."""
    opt, gen = _noise_optimizer([kind] * 3, seed, window=30)
    targets = []
    for p in opt.params:
        target = torch.randn(p.shape, generator=gen)
        targets.append(target / target.norm() * p.detach().norm())
    for _ in range(steps):
        for p, target in zip(opt.params, targets):
            p.grad = strength * 24 * (p.detach() - target) + torch.randn(p.shape, generator=gen)
        opt.step()
        if opt.t0 is not None:
            return opt.t0
    return None


@pytest.mark.parametrize("kind", ["adam", "lion"])
def test_a_detector_from_the_init_fires_at_different_steps_and_not_on_noise(kind):
    """The window from step 0 makes the first check at 30; a restoring force of increasing strength fires later or
    earlier (not at the first check), different strengths at different steps, pure noise never."""
    times = [_fires(kind, strength) for strength in (0.3, 1.0, 3.0)]
    assert all(t is not None and t > 30 for t in times), times
    assert len(set(times)) >= 2, times
    assert _fires(kind, 0.0) is None


def test_the_threshold_does_not_tighten_below_the_nulls_accuracy():
    """The shipped threshold includes its null-model accuracy (at 48x48 the sampled map term can be zero).

    Sample counts are selected independently per shape, so comparing how ``floor / sd`` changes between shapes
    would test incidental Monte Carlo allocations rather than the protected property.
    """
    for size in (16, 48):
        opt, gen = _noise_optimizer(["adam", "muon", "lion"], 0, window=30, size=size)
        for _ in range(30):
            for p in opt.params:
                p.grad = torch.randn(p.shape, generator=gen)
            opt.step()
        assert opt.t0 is None
        floor, spread = opt.confinement_floor(), 0.01
        assert floor > 0
        threshold_without_floor = 1 - 3 * spread
        threshold_with_floor = 1 - 3 * math.hypot(spread, floor)
        statistic = (threshold_without_floor + threshold_with_floor) / 2
        opt.confinement_statistic = lambda moved: (statistic, spread)
        opt.confinement_floor = lambda: floor
        for _ in range(30):
            for p in opt.params:
                p.grad = torch.randn(p.shape, generator=gen)
            opt.step()
        assert opt.checks[-1] == (60, statistic, spread)
        assert statistic < threshold_without_floor     # omitting the floor would switch here
        assert statistic > threshold_with_floor and opt.t0 is None


def test_confinement_floor_uses_a_sampled_views_interpolation_error():
    opt, _ = _noise_optimizer(["muon"], 0, window=30, size=16)
    shape = opt.null_models[0][1]
    null = [(2.0, 0.25, 3.0)]
    view = SimpleNamespace(interpolation_error=0.02)
    opt._confinement_views = lambda: ({shape: view}, null)
    assert opt.confinement_floor() == pytest.approx(walk.confinement_floor([4.0], [3.0], [0.02]))
