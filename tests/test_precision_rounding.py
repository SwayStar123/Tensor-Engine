"""Stochastic rounding as a noise source (`precision.rounding`): the exact law against a torch SR on the bf16 / fp16
grids (Monte Carlo, tolerances from the standard error), the bound's factor, the round-to-nearest null, the schedule's
update-noise exponents and the record's exponents on model-zoo graphs."""
import math
from fractions import Fraction

import pytest
import torch

from tensor_engine import ADAM, SGD, Mono, derive
from tensor_engine.calculus import Elementwise, Identity
from tensor_engine.formats import BF16, FP16, Format
from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp
from tensor_engine.precision.rounding import neighbours, rounding_noise, sr_variance
from tensor_engine.sde import StationaryResponse, TrainingScale, Undetermined, schedule

DTYPES = {BF16.name: torch.bfloat16, FP16.name: torch.float16}
SAMPLES = 20000
Z = 5.0     # per-value z bound: P(|z| > 5) ~ 6e-7 per value under the null


def grid(x: torch.Tensor, fmt: Format) -> tuple[torch.Tensor, torch.Tensor]:
    """(a, b - a): the grid magnitude a <= |x| < b and the spacing, in float64 (exact for float32 inputs)."""
    magnitude = x.double().abs()
    _, exponent = torch.frexp(magnitude)
    spacing = torch.ldexp(torch.ones_like(magnitude), exponent - fmt.significand_bits)
    spacing = spacing.clamp(min=float(fmt.min_subnormal))
    return torch.floor(magnitude / spacing) * spacing, spacing


def stochastic_round(x: torch.Tensor, fmt: Format, generator: torch.Generator) -> torch.Tensor:
    """SR of each entry to ``fmt``: the magnitude rounds up with probability (|x| - a) / (b - a)."""
    low, spacing = grid(x, fmt)
    up = torch.rand(x.shape, generator=generator, dtype=torch.float64) < (x.double().abs() - low) / spacing
    return torch.sign(x.double()) * (low + up * spacing)


def sr_variance_torch(x: torch.Tensor, fmt: Format) -> torch.Tensor:
    low, spacing = grid(x, fmt)
    magnitude = x.double().abs()
    return (magnitude - low) * (low + spacing - magnitude)


def _values(fmt: Format, n: int = 400) -> torch.Tensor:
    """float32 values over several binades, including just above powers of two and subnormals of the format."""
    gen = torch.Generator().manual_seed(0)
    signs = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    exponents = torch.randint(-12, 12, (n,), generator=gen).float()
    mantissa = 1 + torch.rand(n, generator=gen)
    mantissa[: n // 8] = 1 + torch.rand(n // 8, generator=gen) * 4 * float(fmt.unit_roundoff)
    values = signs * mantissa * 2.0 ** exponents
    values[-8:] = float(fmt.min_normal) * torch.rand(8, generator=gen)
    return values.float()


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_torch_grid_is_the_format_grid_and_the_exact_variance(fmt):
    x = _values(fmt)
    low, spacing = grid(x, fmt)
    for value, a, step, var in zip(x.tolist(), low.tolist(), spacing.tolist(), sr_variance_torch(x, fmt).tolist()):
        assert neighbours(fmt, Fraction(value)) == (Fraction(a), Fraction(a) + Fraction(step))
        assert sr_variance(fmt, Fraction(value)) == Fraction(var)
    rounded = stochastic_round(x, fmt, torch.Generator().manual_seed(1))
    assert torch.equal(rounded.to(DTYPES[fmt.name]).double(), rounded)


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_sr_is_unbiased_with_the_predicted_variance(fmt):
    x = _values(fmt)
    gen = torch.Generator().manual_seed(2)
    samples = torch.stack([stochastic_round(x, fmt, gen) for _ in range(SAMPLES)])
    var = sr_variance_torch(x, fmt)
    live = var > 0
    mean_z = (samples.mean(0) - x.double())[live] / (var[live] / SAMPLES).sqrt()
    low, spacing = grid(x, fmt)
    theta = ((x.double().abs() - low) / spacing)[live]
    # about the known mean, the variance estimate has variance theta(1 - theta)(1 - 2 theta)^2 ulp^4 / N exactly
    spread = theta * (1 - theta) * (1 - 2 * theta) ** 2 * spacing[live] ** 4
    estimate = (samples - x.double()).square().mean(0)[live]
    resolved = (1 - 2 * theta).abs() > 0.01         # at theta = 1/2 every sample sits ulp/2 away: no spread
    var_z = ((estimate - var[live]) / (spread / SAMPLES).sqrt())[resolved]
    assert torch.allclose(estimate[~resolved], var[live][~resolved], rtol=1e-3, atol=0)
    assert mean_z.abs().max() < Z and var_z.abs().max() < Z
    # calibrated against the null: the z statistics have unit second moment (chi-square mean, 3 SE)
    for z in (mean_z, var_z):
        assert abs(float(z.square().mean()) - 1) < 3 * math.sqrt(2 / len(z))
    assert torch.equal(samples[:, ~live], x.double()[~live].expand(SAMPLES, -1))


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_variance_bound_on_a_stored_step_and_its_factor(fmt):
    u = fmt.unit_roundoff
    gen = torch.Generator().manual_seed(3)
    stored = stochastic_round(_values(fmt)[:-8] * 4, fmt, gen).float()
    for scale in (1e-4, 1e-2, 1.0, 30.0):
        deltas = (torch.randn(stored.shape, generator=gen) * scale * float(u) * stored.abs()).float()
        for w, delta in zip(stored.tolist(), deltas.tolist()):
            x = Fraction(w) + Fraction(delta)
            low, high = neighbours(fmt, x)
            assert u * abs(x) < high - low <= 2 * u * abs(x)
            assert sr_variance(fmt, x) <= min(2 * u * abs(x) * abs(Fraction(delta)), u * u * x * x)
    # the factor: just above a power of two the variance is u^2 x^2 / (1 + u)^2, above the u^2 x^2 / 4 of task 16
    x = 1 + u
    assert sr_variance(fmt, x) == u * u * x * x / (1 + u) ** 2 > u * u * x * x / 4


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_round_to_nearest_null_has_zero_variance_and_drops_small_updates(fmt):
    dtype = DTYPES[fmt.name]
    gen = torch.Generator().manual_seed(4)
    w = (1.25 + torch.rand(2000, generator=gen) * 0.5).to(dtype).float()    # away from powers of two
    _, spacing = grid(w, fmt)
    delta = ((torch.rand(2000, generator=gen) - 0.5) * 0.98 * spacing).float()    # |delta| < ulp / 2
    x = w + delta
    applied = x.double() - w.double()                                          # the update as float32 holds it
    nearest = x.to(dtype).double()
    assert torch.equal(nearest, x.to(dtype).double())                         # deterministic: zero variance
    assert torch.equal(nearest - x.double(), -applied)                        # predicted bias: the update is lost
    sr = torch.stack([stochastic_round(x, fmt, gen) for _ in range(SAMPLES)]).mean(0) - w.double()
    z = (sr - applied) / (sr_variance_torch(x, fmt) / SAMPLES).sqrt()
    assert z.abs().max() < Z and abs(float(z.square().mean()) - 1) < 3 * math.sqrt(2 / len(z))    # SR keeps it


WEAK = TrainingScale.weak_force()
CENTRED = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                        mean_noise_ratio=0.5, stationary_response=StationaryResponse.CENTRED)


@pytest.mark.parametrize("transform, scale", [(Identity(), WEAK), (Elementwise(), WEAK),
                                              (Elementwise(memory_class="fixed"), CENTRED),
                                              (Elementwise(power=1, damped=False, memory_class="fixed"), CENTRED)])
def test_batch_noise_diffusion_is_iso_horizon(transform, scale):
    """Under the matched schedule the accumulated batch-noise diffusion T * noise^2 is batch- and duration-free and
    the per-step update is the horizon h's (slow memory) or sqrt(h)'s (fixed memory)."""
    s = schedule(transform, scale)
    h = Mono.of(batch=1, tokens=-1)
    assert s.steps + s.update_noise * 2 == Mono()
    assert s.update == (h / 2 if transform.memory_class == "fixed" else h)


def test_undetermined_schedule_propagates():
    d = derive(mlp())
    records = rounding_noise(d, ADAM, TrainingScale(), BF16, base={"W_h1": (0.05, 1e-4, 3e-4)})
    record = records["W_h1"]
    assert isinstance(record.exponents, Undetermined) and record.crossings("width", 64) is None
    with pytest.raises(ValueError):
        record.ratio({"width": 1})


@pytest.mark.parametrize("graph", [mlp(), attention_block(), deep_transformer()], ids=["mlp", "attention", "deep"])
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_ratio_exponents_on_model_zoo(graph, optimizer):
    """Slow memory: the small-update ratio u|W||Δ|/σ^2 is W - μ (batch and duration cancel); the large-update one
    u^2|W|^2/σ^2 is 2(W - μ) + D - B."""
    d = derive(graph)
    records = rounding_noise(d, optimizer, WEAK, BF16)
    assert set(records) == {name for name, r in d.params.items() if r.mu is not None}
    for name, record in records.items():
        r = d.params[name]
        weight = d.scales[name].grown if r.sigma is None else r.sigma.max(d.scales[name].grown)
        assert record.exponents == (weight - r.mu, (weight - r.mu) * 2 + Mono.of(tokens=1, batch=-1))
        assert record.crossings("width", 64) is None


def test_mup_hidden_matrix_values_and_crossings():
    record = rounding_noise(derive(mlp()), ADAM, WEAK, BF16, base={"W_h1": (0.05, 1e-4, 3e-4)})["W_h1"]
    assert record.exponents == (Mono.of(width="1/2"), Mono.of(width=1, tokens=1, batch=-1))
    u = 2.0 ** -8
    small, large = 2 * u * 0.05 * 1e-4 / 9e-8, (u * 0.05 / 3e-4) ** 2
    assert record.ratio({"width": 1, "batch": 1, "tokens": 1}) == pytest.approx(min(small, large), rel=1e-12)
    (width,) = record.crossings("width", 64)
    assert width == pytest.approx(64 / small ** 2, rel=1e-12)          # the small-update piece reaches 1 first
    assert record.crossings("tokens", 1e6) == ()                       # it saturates at small < 1 along tokens
    assert record.crossings("width", 64, threshold=large) == (64.0,)
