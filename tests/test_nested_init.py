"""Nested (coupled-width) init (`experiments.nested_init`): widths share one seed-and-name-keyed master array of iid
draws, so each width's marginal law is the independent draw's."""
import sys

import numpy as np
import pytest
import torch
from scipy.stats import ks_2samp, kstest

from experiments import nested_init
from experiments.nested_init import TILE, _tile_draw, engine_draws, redraw_, nested_normal_, nested_uniform_
from experiments.release import arms
from experiments.release.config import RunConfig
from tensor_engine import ADAM, derive, parameterize
from tensor_engine.frontend import trace
from tests import bands
from tests.test_init_law import Convolutions

SEED = 5
LEVEL = 1e-3        # KS level per parameter; the seeds are fixed, so the outcome is deterministic


@pytest.fixture(scope="module")
def setup():
    traced = trace(Convolutions, lambda m: (torch.randn(2, 3, 8, 8),), (8, 16), {"x": "BCHW"})
    return traced, parameterize(derive(traced.graph), ADAM)


def _init(setup, width, law="gaussian", nested=SEED, manual_seed=0):
    """(model, {name: (kind, std)}) initialised at ``width``, redrawn nested unless ``nested`` is None."""
    traced, rules = setup
    model = Convolutions(width)
    torch.manual_seed(manual_seed)
    scale = {"width": width}
    traced.init_(model, rules, scale, init_law=law)
    entries = traced.init_plan(model, rules, scale, law)
    if nested is not None:
        redraw_(model, engine_draws(entries), nested)
    plan = {name: (kind, value) for name, kind, value in entries}
    return model, plan


def _random(plan, kind):
    return [name for name, (k, _) in plan.items() if k == kind]


@pytest.mark.parametrize("shape", [(), (5,), (TILE + 3,), (2 * TILE, 7), (3, TILE + 1, 2), (4, 3, 3, 2)])
@pytest.mark.parametrize("fill", [nested_normal_, nested_uniform_])
def test_a_tensor_is_the_leading_block_of_a_larger_one_and_key_and_seed_matter(shape, fill):
    wide = fill(torch.empty(tuple(2 * s + 3 for s in shape)), 1.0, SEED, "w")
    narrow = fill(torch.empty(shape), 1.0, SEED, "w")
    assert torch.equal(narrow, wide[tuple(slice(0, s) for s in shape)])
    if narrow.numel() > 1:
        assert not torch.equal(narrow, fill(torch.empty(shape), 1.0, SEED + 1, "w"))
        assert not torch.equal(narrow, fill(torch.empty(shape), 1.0, SEED, "v"))
    half = fill(torch.empty(shape, dtype=torch.bfloat16), 1.0, SEED, "w")
    assert torch.equal(half, fill(torch.empty(tuple(2 * s + 3 for s in shape), dtype=torch.bfloat16), 1.0, SEED, "w")
                       [tuple(slice(0, s) for s in shape)])


def test_a_4d_conv_weight_is_a_leading_block_and_a_draw_costs_its_numel_per_last_dim_tile(monkeypatch):
    small = nested_normal_(torch.empty(8, 6, 3, 3), 1.0, SEED, "w")
    assert torch.equal(small, nested_normal_(torch.empty(16, 12, 3, 3), 1.0, SEED, "w")[:8, :6])
    drawn = []

    class Spy:
        def __init__(self, rng):
            self.rng = rng

        def standard_normal(self, shape):
            drawn.append(int(np.prod(shape)))
            return self.rng.standard_normal(shape)

    real = nested_init._tile_draw
    monkeypatch.setattr(nested_init, "_tile_draw",
                        lambda seed, key, tile, draw: real(seed, key, tile, lambda shape, rng: draw(shape, Spy(rng))))
    nested_normal_(torch.empty(4, 4, 3, 3), 1.0, SEED, "w")
    assert sum(drawn) <= 4 * 4 * 3 * TILE


def test_a_numpy_integer_seed_is_the_python_int_seed():
    assert torch.equal(nested_normal_(torch.empty(5, 7), 1.0, np.int64(SEED), "w"),
                       nested_normal_(torch.empty(5, 7), 1.0, SEED, "w"))


def test_a_float64_draw_is_not_float32_rounded_and_has_the_normal_law():
    w = nested_normal_(torch.empty(300, 300, dtype=torch.float64), 2.0, SEED, "w")
    assert not torch.equal(w, w.float().double())
    flat = w.flatten().numpy()
    assert kstest(flat / 2.0, "norm").pvalue > LEVEL


def test_tile_generators_use_the_full_key_and_tiles_are_independent():
    probe = lambda shape, rng: rng.standard_normal(4)
    assert not (_tile_draw(SEED, "w", (0,), probe) == _tile_draw(SEED + 2 ** 32, "w", (0,), probe)).all()
    big = nested_normal_(torch.empty(4 * TILE, 4 * TILE, dtype=torch.float64), 1.0, SEED, "w")
    other = nested_normal_(torch.empty(4 * TILE, 4 * TILE, dtype=torch.float64), 1.0, SEED + 1, "w")
    tiles = [big[i * TILE:(i + 1) * TILE, j * TILE:(j + 1) * TILE].flatten() for i in range(4) for j in range(4)]
    pairs = [(a, b) for a, b in zip(tiles, tiles[1:])] + [(tiles[0], other[:TILE, :TILE].flatten())]
    pairs.append((big.flatten(), other.flatten()))
    for a, b in pairs:
        low, high = bands.correlation(a.numel(), tests=len(pairs))     # independent tiles: r over n iid pairs, rho = 0
        assert low <= torch.corrcoef(torch.stack([a, b]))[0, 1] <= high


@pytest.mark.parametrize("law", ["gaussian", "uniform"])
def test_every_random_parameter_of_a_narrow_model_is_the_rescaled_leading_block_of_the_wide_one(setup, law):
    narrow, narrow_plan = _init(setup, 32, law)
    wide, wide_plan = _init(setup, 64, law, manual_seed=1)
    other, _ = _init(setup, 32, law, nested=SEED + 1)
    kind = "normal" if law == "gaussian" else "uniform"
    names = _random(narrow_plan, kind)
    assert names
    for name in names:
        small, big = narrow.get_parameter(name), wide.get_parameter(name)
        block = big[tuple(slice(0, s) for s in small.shape)]
        torch.testing.assert_close(small / narrow_plan[name][1], block / wide_plan[name][1], rtol=1e-5, atol=1e-6)
        assert not torch.equal(small, other.get_parameter(name)), name


@pytest.mark.parametrize("law", ["gaussian", "uniform"])
@pytest.mark.parametrize("width", [32, 64])
def test_the_nested_marginal_is_the_independent_draw_at_every_width(setup, law, width):
    nested, plan = _init(setup, width, law)
    default, _ = _init(setup, width, law, nested=None, manual_seed=3)
    kind = "normal" if law == "gaussian" else "uniform"
    names = _random(plan, kind)
    assert names
    tests = 2 * len(names)
    for name in names:
        std, w = plan[name][1], nested.get_parameter(name).detach().double().flatten()
        n = w.numel()
        assert abs(w.mean()) <= bands.gaussian_mean(n, std, tests), name
        # the mean square about the law's known mean 0: exact (chi^2_n / n for a Gaussian)
        low, high = bands.uniform_mean_square(n, tests) if law == "uniform" else bands.variance_ratio(n + 1, tests)
        assert low <= w.pow(2).mean() / std ** 2 <= high, name
        assert ks_2samp(w.numpy(), default.get_parameter(name).detach().double().flatten().numpy()).pvalue > LEVEL, name


def test_the_marginal_test_fires_when_the_std_is_off_by_ten_percent(setup):
    model, plan = _init(setup, 64)
    name = max(_random(plan, "normal"), key=lambda n: model.get_parameter(n).numel())
    wrong = nested_normal_(torch.empty_like(model.get_parameter(name)), 1.1 * plan[name][1], SEED, name)
    default, _ = _init(setup, 64, nested=None, manual_seed=3)
    assert ks_2samp(wrong.flatten().numpy(), default.get_parameter(name).detach().flatten().numpy()).pvalue < LEVEL


def test_orthogonal_with_nested_is_refused_before_any_change(setup):
    traced, rules = setup
    model = Convolutions(32)
    traced.init_(model, rules, {"width": 32}, init_law="orthogonal")
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    with pytest.raises(ValueError, match="no orthogonal draw"):
        engine_draws(traced.init_plan(model, rules, {"width": 32}, "orthogonal"))
    assert all(torch.equal(before[name], p) for name, p in model.named_parameters())


def _arm_config(arm, width):
    return RunConfig(
        name="nested", stage="smoke", arch="llama", arm=arm, width=width, depth=1, experts=0, dims={}, vocab=64, seq=16,
        head_dim=16, qk_norm=True, log2_lr=-8, seed=SEED, batch_seqs=8, tokens=8 * 16 * 2, micro_seqs=8,
        warmup_frac=0.1, final_lr_frac=0.1, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.1,
        clip=None if arm == "engine" else 1.0, sp_init_std=0.02, mup_base_width=64,
        trace_axes={"width": [64, 128], "depth": [1, 2]},
        reference={"width": 64, "depth": 1, "batch_seqs": 8, "tokens": 8 * 16 * 2},
        eval_every=1, eval_tokens=16, final_eval_tokens=16, data_dir="data", compile=False, act_ckpt=False,
        parallel="ddp", ckpt_minutes=0, deterministic=True, engine_hold_betas=False, nodes=1, nested_init=True)


@pytest.mark.parametrize("arm", ["engine", "mup", "sp"])
def test_arms_draw_every_random_parameter_as_a_leading_block_across_widths(arm):
    small, _, _ = arms.build(_arm_config(arm, 64))
    big, _, _ = arms.build(_arm_config(arm, 128))
    default = arms.construct(_arm_config(arm, 64))
    assert any(p.ndim >= 2 for p in small.parameters())
    for (name, p), q in zip(small.named_parameters(), big.parameters()):
        if p.ndim < 2:
            assert torch.equal(p, default.get_parameter(name)), name     # norm gains: constructed, not random
            continue
        assert p.ndim == q.ndim and not torch.equal(p, default.get_parameter(name)), name
        block = q.detach()[tuple(slice(0, s) for s in p.shape)]
        scale = (p.detach().flatten() @ block.flatten()) / block.flatten().pow(2).sum()      # p = scale * block
        torch.testing.assert_close(p.detach(), scale * block, rtol=1e-4, atol=1e-7)


def test_concurrent_fills_are_the_serial_fills():
    """Fills in parallel threads draw exactly their serial values: no thread re-keys another's tile generator."""
    from concurrent.futures import ThreadPoolExecutor
    seeds = range(4)
    serial = [nested_init.nested_normal_(torch.empty(128, 128, dtype=torch.float64), 1.0, s, "w") for s in seeds]
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)     # threads interleave between any two bytecodes
    try:
        for _ in range(3):
            with ThreadPoolExecutor(4) as pool:
                parallel = list(pool.map(lambda s: nested_init.nested_normal_(
                    torch.empty(128, 128, dtype=torch.float64), 1.0, s, "w"), seeds))
            assert all(torch.equal(a, b) for a, b in zip(serial, parallel))
    finally:
        sys.setswitchinterval(interval)
