"""The derived pure-noise walk (`walk.noise_walk`) against its simulation (`tests/walk_simulation.noise_walk`)."""
import math
from itertools import permutations

import numpy as np
import pytest
import torch

from tensor_engine import newton_schulz, walk
from tensor_engine import sampled_map
from tensor_engine.torch_optim import momentum_walk, orthogonalise
from tensor_engine.torch_precond import transform_named

from .walk_simulation import noise_walk as simulate

WINDOWS = (10, 50, 200)


pytestmark = pytest.mark.usefixtures("one_thread")


def group(direction, per="matrix", side="in"):
    return dict(transform=transform_named(direction), sphere=True, per=per, step="normalized", side=side)


@pytest.mark.parametrize("filt", [(0.1, 0.1, 0.9), (1.0, 1.0, 0.9), (1.95, 0.95, 0.95), (0.1, 0.0909, 0.99)])
def test_lag_correlation_is_the_filters_autocorrelation(filt):
    a, c, r = filt
    h = np.array([a] + [c * r ** k for k in range(1, 5000)])
    kappa, ratio = walk.lag_correlation(a, c, r)
    for d in (1, 2, 7, 30):
        assert kappa * ratio ** d == pytest.approx((h[:-d] * h[d:]).sum() / (h * h).sum(), rel=1e-9)


def test_ema_with_a_linear_direction_is_momentum_walk():
    g = group("adam")
    derived = walk.noise_walk(1000, 1000, g, WINDOWS, betas=(0.9, 0.99))
    for w in WINDOWS:
        assert derived[w] == pytest.approx(momentum_walk(w, 0.9), rel=1e-5)


@pytest.mark.parametrize("shape", [(64, 64), (512, 512), (128, 352), (64, 256), (16, 512)])
def test_orthogonal_linear_fraction_matches_simulation(shape):
    """c1 = (E<O(A), A>)^2 / (D E|O(A)|^2), derived by quadrature over Marchenko-Pastur. It depends on
    the aspect ratio and, through the unconverged small singular values, on the size."""
    gen = torch.Generator().manual_seed(0)
    samples = max(2, 200_000 // (shape[0] * shape[1]))
    dot = norm = 0.0
    for _ in range(samples):
        a = torch.randn(*shape, generator=gen)
        o = orthogonalise(a)
        dot += (o * a).sum().item()
        norm += (o * o).sum().item()
    measured = (dot / samples) ** 2 / (a.numel() * norm / samples)
    assert newton_schulz.orthogonal_linear_fraction(*shape) == pytest.approx(measured, abs=0.015)


def test_orthogonal_table_regenerates():
    rhos = [r for r, _ in newton_schulz.ORTHOGONAL_HIGHER if 0 < r < 1]
    regenerated = newton_schulz.orthogonal_map(newton_schulz.ORTHOGONAL_TABLE_SHAPE, rhos, samples=150, seed=1)
    for (rho, _, h), (_, stored) in zip(regenerated, newton_schulz.ORTHOGONAL_HIGHER[1:-1]):
        assert h == pytest.approx(stored, abs=0.01), rho


CASES = [
    ("muon", (64, 64), "matrix", "in"), ("muon", (128, 128), "matrix", "in"), ("muon", (128, 352), "matrix", "in"),
    ("muon", (352, 128), "row", "in"), ("muon", (64, 256), "row", "out"), ("muon", (128, 128), "row", "in"),
    ("adam", (128, 352), "matrix", "in"), ("adam", (64, 64), "row", "in"),
    ("lion", (128, 352), "matrix", "in"), ("lion", (64, 64), "row", "out"),
    ("sgd", (128, 352), "row", "in"), ("sgd", (64, 64), "matrix", "in"),
]


@pytest.mark.parametrize("direction,shape,per,side", CASES)
def test_derived_walk_matches_simulation(direction, shape, per, side):
    g = group(direction, per, side)
    simulated = simulate(shape, g, WINDOWS)
    derived = walk.noise_walk(*shape, g, WINDOWS)
    for w in WINDOWS:
        assert derived[w] == pytest.approx(simulated[w], rel=0.025), w


@pytest.mark.parametrize("direction,shape,per,side", [c for c in CASES if c[0] != "muon"])
def test_derived_walk_without_momentum_matches_simulation(direction, shape, per, side):
    """b1 = 0 (the filter's memoryless case, r = 0): the executed steps are uncorrelated apart from the second moment.
    Muon's momentum is its own setting, not betas."""
    g = group(direction, per, side)
    simulated = simulate(shape, g, WINDOWS, betas=(0.0, 0.99))
    derived = walk.noise_walk(*shape, g, WINDOWS, betas=(0.0, 0.99))
    for w in WINDOWS:
        assert derived[w] == pytest.approx(simulated[w], rel=0.025), w


def test_muon_walk_depends_on_aspect_ratio_and_is_below_the_ema_formula():
    square = walk.noise_walk(128, 128, group("muon"), (200,))[200]
    wide = walk.noise_walk(128, 352, group("muon"), (200,))[200]
    assert 1.2 < momentum_walk(200, 0.95) / square < 1.35 and wide > 1.05 * square


@pytest.mark.slow
def test_sampled_walk_is_bitwise_stable_when_its_cache_grows():
    """A sampled walk is an immutable prefix when later callers request more precision."""
    shapes = ((16, 24), (24, 16), (20, 20))
    sampled_map._NULL_MAPS.clear()
    for shape in shapes:
        transform = transform_named("muon")
        source = sampled_map.null_correlation_map(transform, *shape)
        result = walk.noise_walk(*shape, group("muon"), WINDOWS)
        count = len(source.values)
        source.refine(walk.WALK_MAP_ERROR / 2)
        assert len(source.values) > count
        assert walk.noise_walk(*shape, group("muon"), WINDOWS) == result


@pytest.mark.slow
def test_sampled_walk_is_bitwise_independent_of_shape_call_order():
    """A shape's sampled correlation map is a fixed seeded prefix, not a cache-history-dependent estimate."""
    shapes = ((16, 24), (24, 16), (20, 20))

    def run(order):
        sampled_map._NULL_MAPS.clear()
        results = {}
        for shape in order:
            transform = transform_named("muon")
            source = sampled_map.null_correlation_map(transform, *shape)
            source.refine(walk.WALK_MAP_ERROR / 2)
            results[shape] = walk.noise_walk(*shape, group("muon"), WINDOWS)
            count = len(source.values)
            source.refine(walk.WALK_MAP_ERROR / 4)
            assert len(source.values) > count
            assert walk.noise_walk(*shape, group("muon"), WINDOWS) == results[shape]
        return results

    sampled_map._NULL_MAPS.clear()
    baseline = {shape: walk.noise_walk(*shape, group("muon"), WINDOWS) for shape in shapes}
    for order in permutations(shapes):
        assert run(order) == baseline


def test_sampled_map_chunks_are_independent_of_rng_dtype_and_construction_history(monkeypatch):
    def identity(value):
        return value

    original_dtype = torch.get_default_dtype()
    sampled_map._GAUSSIAN_CHUNKS.clear()
    try:
        torch.set_default_dtype(torch.float32)
        expected = sampled_map.SampledMap(identity, 3, 5, lambda rho: rho).values.copy()

        def unexpected_randn(*args, **kwargs):
            raise AssertionError("Gaussian cache miss")

        monkeypatch.setattr(torch, "randn", unexpected_randn)
        torch.set_default_dtype(torch.float64)
        cached = sampled_map.SampledMap(identity, 3, 5, lambda rho: rho).values.copy()
        np.testing.assert_array_equal(cached, expected)

        monkeypatch.undo()
        torch.randn(17, generator=torch.Generator().manual_seed(0))
        sampled_map._GAUSSIAN_CHUNKS.clear()
        fresh = sampled_map.SampledMap(identity, 3, 5, lambda rho: rho).values.copy()
        np.testing.assert_array_equal(cached, fresh)
    finally:
        torch.set_default_dtype(original_dtype)
        sampled_map._GAUSSIAN_CHUNKS.clear()


def test_sampled_map_reapplies_a_mutated_callable():
    class Power:
        exponent = 1

        def __call__(self, value):
            return value ** self.exponent

    direction = Power()
    sampled_map._GAUSSIAN_CHUNKS.clear()
    try:
        first = sampled_map.SampledMap(direction, 3, 5, lambda rho: rho).values.copy()
        direction.exponent = 3
        changed = sampled_map.SampledMap(direction, 3, 5, lambda rho: rho).values.copy()
        sampled_map._GAUSSIAN_CHUNKS.clear()
        fresh = sampled_map.SampledMap(direction, 3, 5, lambda rho: rho).values.copy()
        assert np.any(changed != first)
        np.testing.assert_array_equal(changed, fresh)
    finally:
        sampled_map._GAUSSIAN_CHUNKS.clear()


def test_raw_steps_are_not_derived():
    with pytest.raises(ValueError):
        walk.noise_walk(64, 64, {**group("adam"), "step": "raw"}, (10,))
    assert math.isfinite(walk.noise_walk(64, 64, group("adam"), (1,))[1])


@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 0.95])
def test_filter_walk_is_the_ema_formula_at_unit_kappa_and_the_double_sum_otherwise(beta):
    for t in (1, 2, 7, 100):
        assert walk.filter_walk(t, 1.0, beta) == pytest.approx(momentum_walk(t, beta), rel=1e-12)
        kappa = 0.6
        double = t + 2 * sum((t - d) * kappa * beta ** d for d in range(1, t))
        assert walk.filter_walk(t, kappa, beta) == pytest.approx(math.sqrt(double), rel=1e-12)
