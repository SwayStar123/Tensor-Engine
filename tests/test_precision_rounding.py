"""Stochastic rounding as a noise source (`precision.rounding`): the shipped torch SR on the bf16 / fp16 grids against
the exact law (Monte Carlo, tolerances from the standard error), the bound's factor, the round-to-nearest null, the
expected variance under the stated laws, the schedule's step-diffusion exponents, the accumulated ratio under an lr
schedule, and the record's exponents on model-zoo graphs."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine.errors import DerivationError, UnsupportedMeasurementError
from tensor_engine import ADAM, SGD, Mono, derive
from tensor_engine.calculus import Chain, Elementwise, Identity, executed_transforms
from tensor_engine.claims import SDE_STEP_DIFFUSION
from tensor_engine.formats import BF16, FP16, Format
from tensor_engine.model_zoo.models import attention_block, deep_transformer, mlp
from tensor_engine.precision.quantity import Open, Quantity
from tensor_engine.precision.rounding import (RoundingNoise, expected_variance, neighbours, rounding_noise,
                                              rounding_variance, sr_variance, stochastic_round)
from tensor_engine.precision.stagnation import StepLaw
from tensor_engine.sde import STEP_DIFFUSION_RESPONSE, StationaryResponse, TrainingScale, Undetermined, schedule
from tensor_engine.torch_optim import EngineOptimizer
from tests import bands

DTYPES = {BF16.name: torch.bfloat16, FP16.name: torch.float16}
SAMPLES = 20000
Z = 5.0     # per-value z bound: P(|z| > 5) ~ 6e-7 per value under the null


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


def _spacing(x: torch.Tensor, fmt: Format) -> torch.Tensor:
    return torch.tensor([float(b - a) for a, b in (neighbours(fmt, Fraction(v)) for v in x.tolist())],
                        dtype=torch.float64)


def _chi_square_ok(z: torch.Tensor) -> bool:
    """Mean of z^2 within 3 SE of 1 (normal approximation, so callers keep >= 20 expected events per value)."""
    return abs(float(z.square().mean()) - 1) < 3 * math.sqrt(2 / len(z))


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_torch_sr_lands_on_the_format_grid_with_the_exact_variance(fmt):
    x = _values(fmt)
    for value, var in zip(x.tolist(), rounding_variance(x, fmt).tolist()):
        assert sr_variance(fmt, Fraction(value)) == Fraction(var)
    rounded = stochastic_round(x, fmt, torch.Generator().manual_seed(1))
    assert torch.equal(rounded.to(DTYPES[fmt.name]).double(), rounded)
    low = torch.tensor([float(neighbours(fmt, Fraction(v))[0]) for v in x.tolist()], dtype=torch.float64)
    assert torch.all((rounded.abs() == low) | (rounded.abs() == low + _spacing(x, fmt)))


@pytest.mark.parametrize("fmt", [BF16, FP16])
def test_sr_is_unbiased_with_the_predicted_variance(fmt):
    x = _values(fmt)
    gen = torch.Generator().manual_seed(2)
    samples = torch.stack([stochastic_round(x, fmt, gen) for _ in range(SAMPLES)])
    var = rounding_variance(x, fmt)
    theta_var = var / _spacing(x, fmt) ** 2                       # theta (1 - theta)
    live = theta_var * SAMPLES >= 20
    mean_z = (samples.mean(0) - x.double())[live] / (var[live] / SAMPLES).sqrt()
    # about the known mean, the variance estimate has variance theta(1 - theta)(1 - 2 theta)^2 ulp^4 / N exactly
    spread = var * (1 - 4 * theta_var) * _spacing(x, fmt) ** 2
    estimate = (samples - x.double()).square().mean(0)
    resolved = live & (1 - 4 * theta_var > 1e-4)          # at theta = 1/2 every sample sits ulp/2 away
    var_z = (estimate - var)[resolved] / (spread[resolved] / SAMPLES).sqrt()
    assert mean_z.abs().max() < Z and var_z.abs().max() < Z
    assert _chi_square_ok(mean_z) and _chi_square_ok(var_z)
    assert torch.equal(samples[:, var == 0], x.double()[var == 0].expand(SAMPLES, -1))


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
def test_round_to_nearest_null_drops_small_updates_and_sr_keeps_them(fmt):
    dtype = DTYPES[fmt.name]
    gen = torch.Generator().manual_seed(4)
    w = (1.25 + torch.rand(2000, generator=gen) * 0.5).to(dtype).float()    # away from powers of two
    delta = ((torch.rand(2000, generator=gen) - 0.5) * 0.98 * _spacing(w, fmt)).float()    # |delta| < ulp / 2
    x = w + delta
    applied = x.double() - w.double()                                          # the update as float32 holds it
    assert torch.equal(x.to(dtype).double() - x.double(), -applied)            # predicted bias: the update is lost
    sr = torch.stack([stochastic_round(x, fmt, gen) for _ in range(SAMPLES)]).mean(0) - w.double()
    var = rounding_variance(x, fmt)
    live = var / _spacing(x, fmt) ** 2 * SAMPLES >= 20
    z = (sr - applied)[live] / (var[live] / SAMPLES).sqrt()
    assert z.abs().max() < Z and _chi_square_ok(z)                             # SR keeps it in expectation


@pytest.mark.parametrize("law, step", [(StepLaw.GAUSSIAN, 1e-6), (StepLaw.GAUSSIAN, 1e-4), (StepLaw.GAUSSIAN, 3e-3),
                                       (StepLaw.CONSTANT, 1e-6), (StepLaw.CONSTANT, 1e-4)])
def test_expected_variance_against_monte_carlo(law, step):
    """Gaussian weights (RMS 0.05) on the bf16 grid, independent steps from ``law``: the small-update (|Δ| << ulp),
    crossover and large-update regimes (the last for the Gaussian law only: `ROUNDING_POSITION`). The tolerance is
    the band of the entry mean."""
    gen = torch.Generator().manual_seed(5)
    n = 400_000
    w = stochastic_round(torch.randn(n, generator=gen) * 0.05, BF16, gen)
    signs = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0).double()
    magnitude = torch.randn(n, generator=gen).double().abs() if law is StepLaw.GAUSSIAN else torch.ones(n).double()
    x = (w + signs * magnitude * step).float()
    var = rounding_variance(x, BF16)
    expected = expected_variance(BF16, 0.05, step, law)
    assert abs(float(var.mean()) - expected) <= bands.mean(var.numpy())
    u = float(BF16.unit_roundoff)
    assert expected <= min(2 * u * 0.05 * step, (u * 0.05) ** 2)


WEAK = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))
CENTRED = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                        mean_noise_ratio=0.5, stationary_response=StationaryResponse.CENTRED,
                        duration_exponent=Fraction(-1, 2))
B, D = Mono.of(batch=1), Mono.of(tokens=1)


@pytest.mark.parametrize("transform, scale, diffusion", [
    # heavy ball: lr = 2B - 3D/2 (absorbing the gain), noise_b = -B/2, lifetime 1/(1 - beta1) = D/B: (B - D)/2
    (Identity(), WEAK, (B - D) / 2),
    # bias-corrected EMA, slow or hybrid: lr = (B - D)/2, response -b + noise_b = 0, lifetime 1
    (Elementwise(), WEAK, (B - D) / 2), (Elementwise(memory_class="hybrid"), WEAK, (B - D) / 2),
    # centred fixed response of degree 0: Gamma = 0, so lr = (B - D)/2
    (Elementwise(memory_class="fixed"), CENTRED, (B - D) / 2),
    (Elementwise(power=1, damped=False, memory_class="fixed"), CENTRED, (B - D) / 2)])
def test_step_diffusion_hand_derived(transform, scale, diffusion):
    """Weak force (A ~ D^-1/2, sigma fixed): a = -D/2, b = noise_b = -B/2, h = B - D."""
    s = schedule(transform, scale)
    assert s.step_diffusion == diffusion and STEP_DIFFUSION_RESPONSE in s.assumes


@pytest.mark.parametrize("transform", [Identity(), Elementwise(), Elementwise(memory_class="hybrid")], ids=str)
def test_accumulated_batch_diffusion_is_iso_horizon(transform):
    """With lr absorbing the filter's gain (heavy ball 1/(1 - beta1)) and the step's noise carried by the same gain,
    the accumulated batch diffusion T diffusion^2 is O(1) in batch and duration."""
    s = schedule(transform, WEAK)
    assert s.steps + s.step_diffusion * 2 == Mono()


def test_slow_sign_step_diffusion_is_undetermined():
    """A degree-0 (sign) update of a slow first moment is not linear in it: no susceptibility is derived."""
    s = schedule(Elementwise(power=1, damped=False, memory_class="slow"), WEAK)
    assert isinstance(s.lr, Mono) and isinstance(s.step_diffusion, Undetermined)
    assert "not linear" in s.step_diffusion.reason and STEP_DIFFUSION_RESPONSE not in s.assumes


def _filters(betas):
    filters = []
    for transform in executed_transforms():
        try:
            filters.append((transform, transform.momentum_filter(betas)))
        except UnsupportedMeasurementError:     # declares no executed filter, so `core.schedule` leaves it undetermined
            continue
    return filters


FILTERS = _filters((0.9, 0.99))


@pytest.mark.parametrize("transform, data", FILTERS, ids=[str(t) for t, _ in FILTERS])
def test_lifetime_weight_from_each_momentum_filter(transform, data):
    """The claim's sum a + c r / (1 - r) per geometric tail, plus the leading taps, equals the filter's summed weights;
    an EMA carries 1, heavy ball 1 / (1 - beta1)."""
    total = sum(data.taps) + sum(SDE_STEP_DIFFUSION.evaluate(a=0.0, c=c, r=r) for c, r in data.tails)
    steps = 10 if data.slowest == 0 else math.ceil(40 / -math.log(data.slowest))      # tails below 1e-17
    assert total == pytest.approx(float(data(np.arange(steps)).sum()), rel=1e-12)
    if len(data.taps) == len(data.tails) == 1:
        (a,), ((c, r),) = data.taps, data.tails
        assert SDE_STEP_DIFFUSION.evaluate(a=a, c=c, r=r) == total
        if math.isclose(a, c) and math.isclose(c, 1 - r):
            assert total == pytest.approx(1, rel=1e-12)
        if math.isclose(a, c) and math.isclose(c, 1):
            assert total == pytest.approx(1 / (1 - r), rel=1e-12)


def _lifetime(transform, betas, eps, inject, steps):
    """Final displacement from one gradient perturbation at step ``inject`` (1-based) over ``lr * perturbation``,
    executed by EngineOptimizer in float64 against the same run without it."""
    gradients = torch.randn(steps, 3, generator=torch.Generator().manual_seed(6), dtype=torch.float64)
    finals = []
    for perturbation in (0.0, 1e-3):
        parameter = torch.nn.Parameter(torch.zeros(3, dtype=torch.float64))
        optimizer = EngineOptimizer([{"optimizer": Chain(transform), "params": [parameter], "lr": 0.01, "transform": transform, "betas": betas,
                                      "eps": eps}])
        for t in range(steps):
            parameter.grad = gradients[t] + (perturbation if t + 1 == inject else 0.0)
            optimizer.step()
        finals.append(parameter.detach().clone())
    return (finals[0] - finals[1]) / (0.01 * 1e-3)


@pytest.mark.parametrize("inject", [1, 100])
def test_executed_lifetime_weights(inject):
    """SGD momentum carries a mid-run step's gradient with weight 1/(1 - beta1); Adam (eps-dominant, so linear in m)
    with weight 1/eps times the bias-corrected EMA's sum_t (1 - beta1) beta1^(t - s) / (1 - beta1^t): 1 mid-run,
    above 1 for the first step (the log-factor excess `sde.STEP_DIFFUSION_RESPONSE` notes)."""
    betas, steps = (0.9, 0.999), 400
    heavy = _lifetime(Identity(), betas, 0.0, inject, steps)
    assert torch.allclose(heavy, torch.full((3,), sum(0.9 ** k for k in range(steps - inject + 1)),
                                            dtype=torch.float64), rtol=1e-6)
    adam = _lifetime(Elementwise(), betas, 1e6, inject, steps) * 1e6
    corrected = sum(0.1 * 0.9 ** (t - inject) / (1 - 0.9 ** t) for t in range(inject, steps + 1))
    assert torch.allclose(adam, torch.full((3,), corrected, dtype=torch.float64), rtol=1e-4)
    if inject == 100:
        assert heavy[0].item() == pytest.approx(SDE_STEP_DIFFUSION.evaluate(a=1.0, c=1.0, r=0.9), rel=1e-6)
        assert corrected == pytest.approx(SDE_STEP_DIFFUSION.evaluate(a=0.1, c=0.1, r=0.9), rel=1e-4)
    else:
        assert corrected > 1.5


def test_undetermined_schedule_keeps_width():
    """An undetermined schedule (A/sigma not stated) leaves batch and tokens open: the width crossing is the determined
    schedule's, and no size along batch or tokens is evaluated."""
    d = derive(mlp())
    base = {"W_h1": (0.05, 1e-4, 3e-4)}
    record = rounding_noise(d, ADAM, TrainingScale(), BF16, base=base)["W_h1"]
    determined = rounding_noise(d, ADAM, WEAK, BF16, base=base)["W_h1"]
    small, large, (opened,) = record.exponents
    assert record.update.open.axes == opened.axes == {"batch", "tokens"}
    assert not (small.axes | large.axes) & opened.axes      # the open factor is left out of the pieces
    assert (small.get("width"), large.get("width")) == tuple(p.get("width") for p in determined.exponents[:2])
    assert determined.exponents[2] == ()
    assert record.crossings("width", 64) == determined.crossings("width", 64) != ()
    assert record.crossings("tokens", 1e6) is None and record.crossings("batch", 32) is None
    wide = {"width": 2, "batch": 1, "tokens": 1}
    assert record.ratio(wide) == determined.ratio(wide)
    with pytest.raises(DerivationError, match="batch, tokens"):
        record.ratio({**wide, "batch": 2})


def test_open_inputs_keep_each_reason():
    """Step and diffusion open for different reasons: one `Open` per reason, each with its own axes."""
    step, diffusion = Undetermined("step RMS: open"), Undetermined("step diffusion: open")
    record = RoundingNoise("W", BF16, Quantity(Mono.of(width=-1)),
                           Quantity(Mono.of(width=-1), open=Open(frozenset({"batch"}), step)),
                           Quantity(Mono.of(width=-2), open=Open(frozenset({"batch", "tokens"}), diffusion)),
                           Mono(), Mono(), ())
    small, large, opens = record.exponents
    assert (small, large) == (Mono.of(width=2), Mono.of(width=2))
    assert opens == (Open(frozenset({"batch"}), step), Open(frozenset({"batch", "tokens"}), diffusion))


def test_open_inputs_merge_one_reason():
    """Step and diffusion open for the same reason along batch and tokens respectively: one `Open` with both axes."""
    why = Undetermined("schedule: open")
    record = RoundingNoise("W", BF16, Quantity(Mono.of(width=-1)),
                           Quantity(Mono.of(width=-1), open=Open(frozenset({"batch"}), why)),
                           Quantity(Mono.of(width=-2), open=Open(frozenset({"tokens"}), why)), Mono(), Mono(), ())
    assert record.exponents[2] == (Open(frozenset({"batch", "tokens"}), why),)


def test_missing_training_entry_is_named():
    with pytest.raises(ValueError, match="W_in: missing batch/duration assumptions"):
        rounding_noise(derive(mlp()), ADAM, {}, BF16)


@pytest.mark.parametrize("graph", [mlp(), attention_block(), deep_transformer()], ids=["mlp", "attention", "deep"])
@pytest.mark.parametrize("optimizer", [ADAM, SGD], ids=["adam", "sgd"])
def test_ratio_exponents_on_model_zoo(graph, optimizer):
    """Small-update ratio u|W||Δ|/σ^2 and large-update u^2|W|^2/σ^2 at constant lr. Adam (bias-corrected EMA) and
    heavy-ball SGD (lr absorbing its gain) both take one step h with lifetime diffusion sqrt(h): W - μ and
    2(W - μ) + D - B."""
    d = derive(graph)
    records = rounding_noise(d, optimizer, WEAK, BF16)
    assert set(records) == {name for name, r in d.params.items() if r.mu is not None}
    for name, record in records.items():
        r = d.params[name]
        weight = d.scales[name].grown if r.sigma is None else r.sigma.max(d.scales[name].grown)
        assert record.exponents == (weight - r.mu, (weight - r.mu) * 2 + D - B, ())
        assert record.crossings("width", 64) is None


BASE = {"width": 1, "batch": 1, "tokens": 1}


@pytest.mark.parametrize("law", [None, *StepLaw])
def test_accumulated_matches_per_step_variance(law):
    """Two unequal steps straddle the bound's crossover; the last sees no later steps."""
    record = RoundingNoise("W", BF16, Quantity(Mono.of(width="-1/2"), 0.05), Quantity(Mono(), 1e-4),
                           Quantity(Mono.of(width=-1), 3e-4), Mono(), Mono(), ())
    ratios = {"width": 4}
    first, last = 0.75, 0.25
    keep = math.exp(-1.6 / 2)
    tail = (1 - keep) * last
    reach = (1 - keep) * first + keep * tail
    total = sum(record.variance(ratios, s, law) for s in (first, last))
    diffusion = record.diffusion.at(ratios)
    expected = total / sum((diffusion * w) ** 2 for w in (tail, reach))
    assert record.accumulated(ratios, lambda t: 1 - t, 1.6, law, points=2) == expected


def test_mup_hidden_matrix_values_and_crossings():
    record = rounding_noise(derive(mlp()), ADAM, WEAK, BF16, base={"W_h1": (0.05, 1e-4, 3e-4)})["W_h1"]
    assert record.exponents == (Mono.of(width="1/2"), Mono.of(width=1, tokens=1, batch=-1), ())
    u = 2.0 ** -8
    small, large = 2 * u * 0.05 * 1e-4 / 9e-8, (u * 0.05 / 3e-4) ** 2
    assert record.ratio(BASE) == pytest.approx(min(small, large), rel=1e-12)
    (width,) = record.crossings("width", 64)
    assert width == pytest.approx(64 / small ** 2, rel=1e-12)          # the small-update piece reaches 1 first
    assert record.crossings("tokens", 1e6) == ()                       # it saturates at small < 1 along tokens
    assert record.crossings("width", 64, threshold=large) == (64.0,)


@pytest.mark.parametrize("weight", [0.05, 1e-4])
def test_accumulated_ratio_under_a_linear_decay_with_short_memory(weight):
    """lr ~ s = 1 - tau and a filter memory much shorter than the run: int min(S s, L) / int s^2, i.e. 3S/2 when
    S <= L, else 3(L - L^2/(2S)); the per-step ratio grows like S/s in the tail."""
    record = rounding_noise(derive(mlp()), ADAM, WEAK, BF16, base={"W_h1": (weight, 1e-6, 3e-6)})["W_h1"]
    assert record.memory == Mono()                                       # slow clock: a fixed fraction of the run
    u = 2.0 ** -8
    small, large = 2 * u * weight * 1e-6 / 9e-12, (u * weight / 3e-6) ** 2
    accumulated = record.accumulated(BASE, lambda tau: 1 - tau, memory=1e9, points=100_000)
    exact = 1.5 * small if small <= large else 3 * (large - large ** 2 / (2 * small))
    assert accumulated == pytest.approx(exact, rel=1e-6)
    tail = [record.variance(BASE, s) / (3e-6 * s) ** 2 * s for s in (1e-6, 1e-8)]
    assert tail[0] == pytest.approx(small, rel=1e-12) and tail[1] == pytest.approx(small, rel=1e-12)


@pytest.mark.parametrize("memory", [1.6, 10.0])
def test_accumulated_ratio_with_the_filter_memory(memory):
    """Constant lr, filter memory c = (1 - beta1) T: a step at tau reaches the weight with 1 - e^(-c (1 - tau)), so
    the accumulated ratio is the per-step one over int (1 - e^(-c (1 - tau)))^2."""
    record = rounding_noise(derive(mlp()), ADAM, WEAK, BF16, base={"W_h1": (0.05, 1e-4, 3e-4)})["W_h1"]
    c = memory
    reach = 1 - 2 * (1 - math.exp(-c)) / c + (1 - math.exp(-2 * c)) / (2 * c)
    assert record.accumulated(BASE, lambda tau: 1.0, memory=c, points=200_000) == pytest.approx(
        record.ratio(BASE) / reach, rel=1e-4)
