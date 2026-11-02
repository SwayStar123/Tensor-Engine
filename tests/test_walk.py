"""The derived pure-noise walk (`walk.noise_walk`) against its simulation (`tests/walk_simulation.noise_walk`)."""
import math
from itertools import permutations

import numpy as np
import pytest
import torch

from tensor_engine import newton_schulz, walk
from tensor_engine import sampled_map
from tensor_engine.dual import Dual
from tensor_engine.linear_filter import Filter
from tensor_engine.torch_optim import momentum_walk, orthogonalise
from tensor_engine.torch_precond import transform_named

from .walk_simulation import noise_walk as simulate

WINDOWS = (10, 50, 200)


pytestmark = pytest.mark.usefixtures("one_thread")


def group(direction, per="matrix", side="in"):
    return dict(transform=transform_named(direction), sphere=True, per=per, step="normalized", side=side)


@pytest.mark.parametrize("filt", [(0.1, 0.1, 0.9), (1.0, 1.0, 0.9), (1.95, 0.95, 0.95), (0.1, 0.0909, 0.99)])
def test_geometric_filter_autocorrelation_is_kappa_r_to_the_lag(filt):
    a, c, r = filt
    h = np.array([a] + [c * r ** k for k in range(1, 5000)])
    rho = Filter.geometric(a, c, r).autocorrelation()
    assert rho.taps == (1.0,) and [ratio for _, ratio in rho.tails] == [r]
    for d in (1, 2, 7, 30):
        assert rho(d) == pytest.approx((h[:-d] * h[d:]).sum() / (h * h).sum(), rel=1e-9)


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


# resolved DUAL steps (no bare by-name variant: `dual.Dual`): length-4 columns and rows, whose stated linear map is ~5%
# off, on spheres large enough for the walk model (at 4 x 64 Muon and Adam are off by ~4% too), and a matrix
DUAL_CASES = [(Dual(kind="columns"), (4, 1024)), (Dual(kind="rows"), (1024, 4)), (Dual(kind="spectral"), (64, 64))]


@pytest.mark.parametrize("transform,shape", DUAL_CASES, ids=lambda v: getattr(v, "kind", str(v)))
def test_derived_dual_walk_matches_simulation(transform, shape, monkeypatch):
    """The derived walk matches the simulated one; for the vector kinds only through the map measured from their
    stateless step (`Dual.null_map_sampler`): the stated linear map alone misses it."""
    g = dict(transform=transform, sphere=True, per="matrix", step="normalized", side="in")
    simulated = simulate(shape, g, WINDOWS)
    derived = walk.noise_walk(*shape, g, WINDOWS)
    for w in WINDOWS:
        assert derived[w] == pytest.approx(simulated[w], rel=0.025), w
    if transform.kind != "spectral":
        monkeypatch.setattr(sampled_map, "_NULL_MAPS", {})          # the maps are cached per transform and shape
        monkeypatch.setattr(Dual, "null_map_sampler", lambda self: None)
        stated = walk.noise_walk(*shape, g, WINDOWS)
        assert max(abs(stated[w] / simulated[w] - 1) for w in WINDOWS) > 0.025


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


def sampled_walk_is_bitwise_stable_when_its_cache_grows(shape):
    """A sampled walk is an immutable prefix when later callers request more precision."""
    sampled_map._NULL_MAPS.clear()
    transform = transform_named("muon")
    source = sampled_map.null_correlation_map(transform, *shape)
    result = walk.noise_walk(*shape, group("muon"), WINDOWS)
    count = len(source.values)
    source.refine(walk.WALK_MAP_ERROR / 2)
    assert len(source.values) > count
    assert walk.noise_walk(*shape, group("muon"), WINDOWS) == result


def sampled_map_matches_scalar_grid_reference(shape):
    """Each of five grid columns is the corresponding independent scalar-rho calculation."""
    rows, cols = shape
    direction = transform_named("muon").null_map_sampler()
    source = sampled_map.SampledMap.__new__(sampled_map.SampledMap)
    source.rows, source.cols, source.device, source.seed = rows, cols, "cpu", 23
    source.batched = torch.func.vmap(direction)
    source.grid = np.asarray(sampled_map.NULL_MAP_GRID[:5])
    source.chunk_size = 4
    source.batch_size = 4
    source._chunks = []

    actual = source._draw_chunk(0)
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


@pytest.mark.usefixtures("fresh_samples")             # a test of the draws themselves
def test_sampled_walk_is_bitwise_independent_of_shape_call_order():
    """Seeded chunks are independent of global RNG and construction history."""
    shapes = ((1, 2), (2, 1), (2, 2))

    def run(order):
        results = {}
        for rows, cols in order:
            torch.randn(rows * cols + 1)
            source = sampled_map.SampledMap(lambda value: value, rows, cols, lambda rho: rho)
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


@pytest.mark.usefixtures("fresh_samples")             # a test of the draws themselves
@pytest.mark.parametrize("name", ["muon", "balanced"])
def test_sub_batch_bound_leaves_the_draws_bit_identical(monkeypatch, name):
    """The vmap sub-batch size is a memory bound: the real directions' map values do not depend on it."""
    direction = transform_named(name).null_map_sampler()

    def values(bound):
        monkeypatch.setattr(sampled_map, "SUB_BATCH_ENTRIES", bound)
        return sampled_map.SampledMap(direction, 12, 20, lambda rho: rho, seed=5).values

    small, large = values(2 ** 10), values(2 ** 21)
    assert small.shape == large.shape == (128, len(sampled_map.NULL_MAP_GRID))
    assert np.array_equal(small, large)


def test_raw_steps_are_not_derived():
    with pytest.raises(ValueError):
        walk.noise_walk(64, 64, {**group("adam"), "step": "raw"}, (10,))
    assert math.isfinite(walk.noise_walk(64, 64, group("adam"), (1,))[1])


@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 0.95])
def test_filter_walk_is_the_ema_formula_at_unit_kappa_and_the_double_sum_otherwise(beta):
    for t in (1, 2, 7, 100):
        assert walk.filter_walk(t, Filter((1.0,), ((1.0, beta),))) == pytest.approx(momentum_walk(t, beta), rel=1e-12)
        kappa = 0.6
        double = t + 2 * sum((t - d) * kappa * beta ** d for d in range(1, t))
        assert walk.filter_walk(t, Filter((1.0,), ((kappa, beta),))) == pytest.approx(math.sqrt(double), rel=1e-12)
