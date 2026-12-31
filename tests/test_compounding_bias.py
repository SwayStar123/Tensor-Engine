"""The stored-EMA rounding model against torch's CPU kernels and optimizers, and its derived conditions."""
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from scipy import special, stats

from tensor_engine.torch_optim import DEFAULT_EPS
from tests import bands
from tests.summed_objective import objective_factor, reduce_batch
from tensor_engine import ADAM, SGD, TrainingScale, derive_for, parameterize
from tensor_engine.assumptions import ROW_STEP_HITS
from tensor_engine.calculus import SHAMPOO2, Chain, Elementwise, Orthogonal, Sphere
from tensor_engine.model_zoo.models import mlp
from tensor_engine.update_norms import PostSecondMoment
from tensor_engine.errors import DerivationError
from tensor_engine.compounding import (Base, Execution, Holds, accumulation_path, constant_level, ema_step,
                                       exponents, flush_gradient, flushed_fraction, freezes, onsets, ratchet_path,
                                       residual_deviation, rise_band, rounded_mean, update_bias,
                                       vanishes)
from tensor_engine.exponents import Mono
from tensor_engine.graph import Graph
from tensor_engine.model_zoo.models import gpt
from tensor_engine.sde import Undetermined
from tensor_engine.torch_optim import EngineOptimizer
from experiments.compounding_bias import f32
from experiments.precision_emulation import FORMAT_OF
from tensor_engine.formats import FP32

MATCHED_SCALE = TrainingScale.noise_dominated(duration_exponent=Fraction(-1, 2))    # the matched horizon


LOW = (torch.bfloat16, torch.float16)


def exact(t: torch.Tensor) -> list[Fraction]:
    return [Fraction(v) for v in t.double().tolist()]


@pytest.mark.parametrize("dtype", LOW)
def test_grid_round_is_torch_cast(dtype):
    g = torch.Generator().manual_seed(0)
    tiny = float(FORMAT_OF[dtype].min_subnormal)
    x = torch.cat([torch.randn(3000, generator=g, dtype=torch.float64) * 4,
                   torch.randn(1000, generator=g, dtype=torch.float64) * tiny * 300])
    assert [FORMAT_OF[dtype].round(v) for v in exact(x)] == exact(x.to(dtype))


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("beta", [0.9, 0.999])
def test_ema_step_is_the_kernels_bit_for_bit(dtype, beta):
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(1536, generator=g) * 4).to(dtype)
    y = (torch.randn(1536, generator=g) * 3).to(dtype)
    store, c = FORMAT_OF[dtype], 1 - beta
    cast = Fraction(float(torch.tensor(c, dtype=dtype)))    # add_ casts alpha to the state's dtype
    kernels = {
        "addcmul": (x.clone().mul_(beta).addcmul_(y, y, value=c), f32(c), Execution.TWO_STEP, True),
        "add": (x.clone().mul_(beta).add_(y, alpha=c), cast, Execution.TWO_STEP, False),
        "lerp": (x.clone().lerp_(y, c), f32(c), Execution.LERP, False),
    }
    for name, (out, gain, execution, square) in kernels.items():
        model = [ema_step(xi, yi * yi if square else yi, f32(beta), gain, store, FP32, execution)
                 for xi, yi in zip(exact(x), exact(y))]
        assert model == exact(out), name


def test_add_tail_rounds_the_product_to_storage():
    """The vectorised body is `ema_step`'s two-step; the last (numel mod 32) entries of a bf16 ``add_`` round
    alpha * y to bf16 before the sum (a scalar fallback), so they can land a full spacing away."""
    store, gain = FORMAT_OF[torch.bfloat16], Fraction(float(torch.tensor(0.1, dtype=torch.bfloat16)))
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(1500, generator=g) * 4).to(torch.bfloat16)
    y = (torch.randn(1500, generator=g) * 3).to(torch.bfloat16)
    out = exact(x.clone().add_(y, alpha=0.1))
    body = [store.round(FP32.round(a + FP32.round(gain * b))) for a, b in zip(exact(x), exact(y))]
    tail = [store.round(a + store.round(gain * b)) for a, b in zip(exact(x), exact(y))]
    assert out[:1472] == body[:1472] and out[1472:] == tail[1472:] and body[1472:] != tail[1472:]


def adam_states(opt, p):
    s = opt.state[p]
    return (s["exp_avg"], s["exp_avg_sq"]) if "exp_avg" in s else (s["m"], s["v"])


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("shipped", ["torch", "engine"])
def test_optimizer_states_follow_the_model(dtype, shipped):
    """torch.optim.Adam's for-loop path (m by lerp_, v two-step) and EngineOptimizer (m and v two-step, alpha cast)."""
    betas, store = (0.9, 0.999), FORMAT_OF[dtype]
    gen = torch.Generator().manual_seed(2)
    p = torch.zeros(320, dtype=dtype, requires_grad=True)
    opt = (torch.optim.Adam([p], lr=1e-3, betas=betas, foreach=False) if shipped == "torch"
           else EngineOptimizer([dict(optimizer=ADAM, params=[p], direction="adam", lr=1e-3, betas=betas, eps=DEFAULT_EPS)]))
    m = v = [Fraction(0)] * 320
    m_gain = f32(0.1) if shipped == "torch" else Fraction(float(torch.tensor(0.1, dtype=dtype)))
    m_execution = Execution.LERP if shipped == "torch" else Execution.TWO_STEP
    for _ in range(40):
        grad = (torch.randn(320, generator=gen) * 0.3).to(dtype)
        p.grad = grad.clone()
        opt.step()
        m = [ema_step(a, b, f32(0.9), m_gain, store, FP32, m_execution) for a, b in zip(m, exact(grad))]
        v = [ema_step(a, b * b, f32(0.999), f32(0.001), store, FP32, Execution.TWO_STEP)
             for a, b in zip(v, exact(grad))]
    got_m, got_v = adam_states(opt, p)
    assert exact(got_m.reshape(-1)) == m
    assert exact(got_v.reshape(-1)) == v


def test_freeze_condition_is_exact():
    for dtype in LOW:
        u = FORMAT_OF[dtype].unit_roundoff
        assert freezes(f32(1 - u / 2), u) and not freezes(f32(1 - u), u)
    gen = torch.Generator().manual_seed(3)
    x = (torch.rand(5000, generator=gen) * 8 + 1e-3).to(torch.bfloat16)
    g = (torch.rand(5000, generator=gen) * x.float()).sqrt().to(torch.bfloat16)    # g^2 < x: an exact EMA decreases
    assert freezes(f32(0.999), FORMAT_OF[torch.bfloat16].unit_roundoff)
    assert bool((x.clone().mul_(0.999).addcmul_(g, g, value=0.001) >= x).all())
    assert not freezes(f32(0.999), FORMAT_OF[torch.float16].unit_roundoff)
    x16 = x.to(torch.float16)
    assert bool((x16.clone().mul_(0.999) < x16).any())


def test_small_states_freeze_in_any_format():
    store, limit = FORMAT_OF[torch.float16], float(flush_gradient(1 - f32(0.999), FORMAT_OF[torch.float16].min_subnormal) ** 2)
    assert limit < float(store.min_subnormal / (2 * store.unit_roundoff))      # fp16 at beta2 = 0.999: the frozen range is subnormal
    x = torch.arange(1, 2048, dtype=torch.float64).mul(float(store.min_subnormal)).to(torch.float16)
    out = x.clone().mul_(0.999)
    assert bool((out[x < limit] == x[x < limit]).all()) and bool((out[x > limit * 1.01] < x[x > limit * 1.01]).all())


@pytest.mark.parametrize("execution", [Execution.TWO_STEP, Execution.ONE_STEP])
def test_rise_band_brackets_the_first_rise(execution):
    store, decay, gain = FORMAT_OF[torch.bfloat16], f32(0.999), f32(0.001)
    lo, hi = rise_band(decay, gain, store.unit_roundoff, execution)
    for x in (Fraction(1), Fraction(129, 128), Fraction(3, 2), Fraction(255, 128)):
        ratios = [Fraction(k, 1000) for k in range(1000, 6000)]
        first = next(r for r in ratios if ema_step(x, r * x, decay, gain, store, FP32, execution) > x)
        assert lo < first <= hi + Fraction(1, 1000)
        assert all(ema_step(x, r * x, decay, gain, store, FP32, execution) == x for r in ratios if r <= lo)
    with pytest.raises(DerivationError):
        rise_band(f32(0.99), f32(0.01), store.unit_roundoff, execution)


@pytest.mark.parametrize("foreach", [False, True])
def test_constant_gradient_stalls_v_low_in_torch_adam(foreach):
    store, steps = FORMAT_OF[torch.bfloat16], 3000
    p = torch.zeros(8, dtype=torch.bfloat16, requires_grad=True)
    opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.999), foreach=foreach)
    for _ in range(steps):
        p.grad = torch.ones_like(p)
        opt.step()
    level, stopped = constant_level(1, f32(0.999), f32(0.001), store, FP32, Execution.TWO_STEP, steps)
    assert exact(opt.state[p]["exp_avg_sq"]) == [level] * 8
    assert stopped < steps and f32(0.001) / store.unit_roundoff <= level < 2 * f32(0.001) / store.unit_roundoff
    assert level / (1 - Fraction(0.999) ** steps) < Fraction(3, 5)    # fp32 v / (1 - beta2^t) is 1: biased low


def test_ratchet_path_matches_torch_on_noise():
    """Gaussian gradients of variance 1 into torch Adam's bf16 v; the fp64 EMA of the same gradients is the null."""
    steps, n = 2000, 16384
    gen = torch.Generator().manual_seed(4)
    p = torch.zeros(n, dtype=torch.bfloat16, requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.0, betas=(0.9, 0.999), foreach=False)
    null = torch.zeros(n, dtype=torch.float64)
    for _ in range(steps):
        grad = torch.randn(n, generator=gen).to(torch.bfloat16)
        p.grad = grad
        opt.step()
        null.mul_(0.999).add_(grad.double() ** 2, alpha=0.001)
    measured = float(opt.state[p]["exp_avg_sq"].double().mean() / null.mean())
    predicted = ratchet_path([1.0] * steps, 0.999, 0.001, FORMAT_OF[torch.bfloat16])[-1] / (1 - 0.999 ** steps)
    assert predicted > 1.4
    assert abs(measured / predicted - 1) < 0.02


def test_fp16_flush_and_vanishing_eps_blow_up_torch_adam():
    tiny = FORMAT_OF[torch.float16].min_subnormal
    edge = flush_gradient(f32(0.001), tiny)
    below, above = (torch.tensor([edge * f], dtype=torch.float16) for f in (0.97, 1.03))
    assert vanishes(1e-8, tiny) and not vanishes(1e-7, tiny)
    for g, flushed in ((below, True), (above, False)):
        for eps, finite in ((1e-8, not flushed), (1e-7, True)):
            p = torch.zeros(1, dtype=torch.float16, requires_grad=True)
            opt = torch.optim.Adam([p], lr=1e-3, eps=eps, foreach=False)
            p.grad = g.clone()
            opt.step()
            assert (float(opt.state[p]["exp_avg_sq"]) == 0) == flushed
            assert bool(torch.isfinite(p).all()) == finite
            if flushed and finite:
                assert abs(float(p.detach())) > 1e4 * 1e-3    # the step m / eps is 10^4 lr and more


def test_rounded_mean_is_the_gaussian_sum():
    """Both branches (the sum below sd = spacing / 4, the Fourier form above) against the direct sum over grid points
    k h of k h P(y rounds to k h), down to sd = 1e-10 spacings, and continuous at the switch."""
    cases = ((0.3, 0.01), (0.3, 0.2), (0.7, 0.05), (1.3, 2.0), (-0.8, 0.3), (0.49, 1e-3), (0.3, 1e-10), (0.3, 0.2499),
             (0.3, 0.25), (1000.3, 0.1), (-7.6, 0.6))
    for mean, sd in cases:
        k = np.arange(math.floor(mean - 12 * sd) - 1, math.ceil(mean + 12 * sd) + 2)
        direct = float(k @ (special.ndtr((k + 0.5 - mean) / sd) - special.ndtr((k - 0.5 - mean) / sd)))
        assert rounded_mean(mean, sd, 1.0) == pytest.approx(direct, abs=1e-12)
    for mean in (0.1, 0.3, 0.45, 0.8):
        assert rounded_mean(mean, 0.25 - 1e-13, 1.0) == pytest.approx(rounded_mean(mean, 0.25, 1.0), abs=1e-12)
    assert [rounded_mean(m, 0.0, 1.0) for m in (0.49, 0.51, 1.4, -0.7)] == [0, 1, 1, -1]
    assert [rounded_mean(m, 0.0, 1.0) for m in (0.5, 1.5, 2.5, -0.5)] == [0.5, 1.5, 2.5, -0.5]
    assert [rounded_mean(m, 0.0, 1.0, settled=True) for m in (0.5, 1.5, 2.5, -0.5)] == [0, 2, 2, 0]


@pytest.mark.parametrize("lr", [2.0 ** -12, 2.0 ** -13])
def test_tied_sign_steps_in_torch_bf16(lr):
    """A power-of-two lr sign step is an exact tie (q = 1/2) in one binade: torch's bf16 SGD realises update_bias's
    parity average on the first step and the settled bias (a stall there) on the next; the fp32 run is exact."""
    store, rms, n = FORMAT_OF[torch.bfloat16], 0.05, 1 << 20
    gen = torch.Generator().manual_seed(8)
    w0 = (torch.randn(n, generator=gen) * rms).to(torch.bfloat16)
    sign = torch.where(torch.rand(n, generator=gen) < 0.5, -1.0, 1.0)
    path = [w0.double()]
    p = w0.clone().requires_grad_(True)
    opt = torch.optim.SGD([p], lr=lr, foreach=False)
    for _ in range(2):
        p.grad = sign.to(torch.bfloat16)
        opt.step()
        path.append(p.detach().double())
    for t, settled in ((0, False), (1, True)):
        realised = (path[t] - path[t + 1]) * sign.double() / lr
        se = float(realised.std()) / math.sqrt(n)
        assert abs(float(realised.mean()) - update_bias(lr, rms, store, settled=settled)) < bands.mean(realised.numpy(), 2)
    assert update_bias(lr, rms, store) - update_bias(lr, rms, store, settled=True) > 50 * se


@pytest.mark.parametrize("lr", [0.3125, 1.796875, 1.90625])
def test_quantised_gd_on_a_quadratic_keeps_its_residual(lr):
    """Stored GD on sharpness 1 around optima of both parities in [1, 2) (lr, deviations and torch's vectorised bf16
    update exact before the store's rounding): deviations of at most `residual_deviation` bf16 spacings never shrink,
    larger ones contract into it and stay there; fp32 from the same deviations ends within it at fp32's spacing."""
    h, bound = 2.0 ** -7, residual_deviation(lr / 2)
    k0 = torch.arange(-32, 32, dtype=torch.float64)
    star = (1.5 + h * (torch.arange(64) % 8)).to(torch.bfloat16)
    paths = {}
    for dtype, spacing in ((torch.bfloat16, h), (torch.float32, 2.0 ** -23)):
        p = (star.double() + k0 * h).to(dtype).requires_grad_(True)
        opt = torch.optim.SGD([p], lr=lr, foreach=False)
        paths[dtype] = []
        for _ in range(200):
            p.grad = p.detach() - star.to(dtype)
            opt.step()
            paths[dtype].append((p.detach().double() - star.double()).abs() / spacing)
        assert bool((paths[dtype][-1] <= bound).all()) and bool((paths[dtype][-1] == paths[dtype][-2]).all())
    held = k0.abs() <= bound
    assert bool(held.any()) and all(bool((k[held] == k0.abs()[held]).all()) for k in paths[torch.bfloat16])
    assert bool((paths[torch.bfloat16][0][~held] < k0.abs()[~held]).all())


@pytest.mark.parametrize("lr", [0.3125, 1.796875, 1.90625])
def test_quantised_gd_off_the_grid_ends_within_its_residual(lr):
    """As above with the optimum a quarter spacing off the bf16 grid (deviations k - 1/4, gradients exact in bf16):
    every run ends within `residual_deviation`, which then bounds what is held but, for a margin toward the edge,
    some deviations within it still contract."""
    h, bound = 2.0 ** -7, residual_deviation(lr / 2)
    k = torch.arange(-32, 32, dtype=torch.float64) - 0.25
    star = (1.5 + h * (torch.arange(64) % 8)).double() + h / 4
    p = (star + k * h).to(torch.bfloat16)
    assert torch.equal(p.double(), star + k * h)
    p.requires_grad_(True)
    opt = torch.optim.SGD([p], lr=lr, foreach=False)
    path = []
    for _ in range(200):
        g = p.detach().double() - star
        assert torch.equal(g.to(torch.bfloat16).double(), g)
        p.grad = g.to(torch.bfloat16)
        opt.step()
        path.append((p.detach().double() - star).abs() / h)
    assert bool((path[-1] <= bound).all()) and bool((path[-1] == path[-2]).all())
    held = torch.stack(path).eq(k.abs()).all(0)
    assert bool((k.abs()[held] <= bound).all())
    assert bool(((k.abs() <= bound) & ~held).any()) == (lr > 1)


def test_structured_grad_accumulation_stalls_at_constant_level():
    """Autograd's bf16 .grad accumulation of identical micro-batches is `constant_level` (decay = gain = 1) per entry,
    stalling after [1/u, 2/u) micro-batches; `accumulation_path` stops within a step of it (also for power-of-two
    increments, which tie at the stall)."""
    store, count = FORMAT_OF[torch.bfloat16], 1024
    y = (torch.rand(64, generator=torch.Generator().manual_seed(6)) + 0.01).to(torch.bfloat16)
    y[:4] = 2.0 ** -torch.arange(4.0)
    p = torch.zeros(64, dtype=torch.bfloat16, requires_grad=True)
    for _ in range(count):
        (p * y).sum().backward()
    for yi, stored in zip(exact(y), exact(p.grad)):
        level, stopped = constant_level(yi, 1, 1, store, FP32, Execution.TWO_STEP, count)
        assert stored == level and 1 / store.unit_roundoff <= stopped < 2 / store.unit_roundoff
        path = accumulation_path(float(yi), 0.0, count, FORMAT_OF[torch.bfloat16])
        assert abs(next(t for t in range(1, count) if path[t] == path[t - 1]) - stopped) <= 1


MEAN_FIELD_BUDGET = 0.01  # budget: the mean-field accumulation's own error, underived (measured 2026-11-25)


@pytest.mark.parametrize("sd", [0.3, 1.0])
def test_noisy_grad_accumulation_follows_the_mean_field(sd):
    """Micro-batch increments N(1, sd^2) / M into bf16 .grad: the stored mean falls short of the fp64 sum as
    `accumulation_path` predicts (MEAN_FIELD_SUM, within the entries' sampling band), the dither of sd lifting it above the structured stall."""
    store, count, n = FORMAT_OF[torch.bfloat16], 1024, 20000
    gen = torch.Generator().manual_seed(7)
    p = torch.zeros(n, dtype=torch.bfloat16, requires_grad=True)
    total = torch.zeros(n, dtype=torch.float64)
    for _ in range(count):
        y = ((1 + sd * torch.randn(n, generator=gen)) / count).to(torch.bfloat16)
        (p * y).sum().backward()
        total += y.double()
    predicted = accumulation_path(1 / count, sd / count, count, store)[-1]
    assert predicted < 0.85
    # the fp64 sum of the n independent entries' increments: mean 1, sd sd / sqrt(count) per entry
    assert abs(float(total.mean()) - 1) < bands.gaussian_mean(n, sd / math.sqrt(count), tests=2)
    grad = p.grad.double()
    band = bands.mean(grad / predicted, tests=2)
    assert band < MEAN_FIELD_BUDGET / 2                 # the sampling band resolves the budget: it only tightens the check
    assert abs(float(grad.mean()) / predicted - 1) < MEAN_FIELD_BUDGET
    assert predicted > accumulation_path(1 / count, 0.0, count, store)[-1]


@pytest.fixture(scope="module")
def gpt_adam():
    d = derive_for(gpt(), ADAM)
    return d, exponents(d, ADAM, training=MATCHED_SCALE)


@pytest.fixture(scope="module")
def gpt_sgd():
    return derive_for(gpt(), SGD)


def test_exponents_on_gpt(gpt_adam, gpt_sgd):
    d, trained = gpt_adam
    plain = exponents(d, ADAM)
    n = Mono.of(width=1)
    assert plain["W_q0"].freeze == Mono() and plain["W_q0"].flush == -n
    assert plain["W_q0"].update == Mono.of(width="-1/2")      # lr n^-1 times a unit Adam step over an n^-1/2 init
    assert all(e.accumulate == Mono.of(batch=-1) for e in plain.values())
    assert isinstance(plain["b_q0"].update, Undetermined)      # zero init
    q = trained["W_q0"]
    assert q.freeze == Mono.of(batch=1, tokens=-1)
    assert q.flush == Mono.of(width=-1, tokens="-1/2")       # n^-1 gradient, B^-1/2 minibatch mean, (B/D)^1/2
    assert q.update == Mono.of(width="-1/2", batch="1/2", tokens="-1/2")     # the SDE lr factor (B/D)^1/2
    # eps tracks the gradient, so its margin moves with it; a token table's batch law rests on `ROW_STEP_HITS`, a
    # position table (every row read by every example) on nothing (`sde.row_premises`)
    lookups = {name for name, r in d.params.items() if r.geometry.lookup_only}
    assert lookups == {"wte", "wpe"} and trained["wte"].flush == trained["wpe"].flush == q.flush
    assert ROW_STEP_HITS in trained["wte"].assumes and ROW_STEP_HITS not in trained["wpe"].assumes
    assert all(e.eps == e.flush for e in trained.values())
    sgd = exponents(gpt_sgd, SGD, training=MATCHED_SCALE)["W_q0"]
    assert sgd.freeze is sgd.flush is sgd.eps is None
    assert sgd.update == q.update


@pytest.mark.parametrize("optimizer", [Sphere(Chain(PostSecondMoment(Orthogonal()))), SHAMPOO2], ids=lambda o: o.name)
def test_a_moment_of_other_than_the_gradient_has_no_derived_conditions(optimizer):
    """`Transform.second_moment_statistics`: its v is not the gradient's square on the rule's beta2."""
    d = derive_for(mlp(biases=False), optimizer)
    e = exponents(d, optimizer)["W_h1"]
    r = d.params["W_h1"]
    reason = optimizer.transform_for(r.param, r.geometry).second_moment_statistics(r.geometry)
    assert all(isinstance(x, Undetermined) and reason in x.reason for x in (e.freeze, e.flush, e.eps))


def test_a_factored_moment_s_sums_have_no_one_square_flush_law():
    """Adafactor's executed R and C sum g^2 over a fan (n g^2 on a hidden matrix, as its executor stores them): freezing
    reads 1 - beta2 alone, as Adam's; the flush and eps onsets read one statistic's law, so they are undetermined."""
    optimizer, training = Sphere(Chain(Elementwise(power=2, moment="factored"))), MATCHED_SCALE
    d = derive_for(mlp(biases=False), optimizer)
    e = exponents(d, optimizer, training=training)["W_h1"]
    adam = exponents(derive_for(mlp(biases=False), ADAM), ADAM, training=training)["W_h1"]
    assert isinstance(e.freeze, Mono) and e.freeze == parameterize(d, optimizer, training=training)["W_h1"].one_minus_beta2
    assert isinstance(adam.flush, Mono)
    assert all(isinstance(x, Undetermined) and "several statistics" in x.reason for x in (e.flush, e.eps))


def _first_v(transform, gradient, eps: float, one_minus_beta2: float):
    """The fp16 v state after one executed step on ``gradient``."""
    state = {}
    transform.execute(gradient.to(torch.float16), state, 1, (0.9, 1 - one_minus_beta2), eps)
    return state["v"]


def test_a_damped_statistic_has_no_undamped_flush_fraction():
    """A separately rounded eps term keeps fp16 v nonzero even when the undamped square law predicts all flush."""
    transform = Elementwise(power=2)
    optimizer = Chain(transform)
    d = derive_for(mlp(biases=False), optimizer)
    geometry = d.params["W_h1"].geometry
    (statistic,) = transform.second_moment_statistics(geometry)
    assert statistic.damped and statistic.counts == (1, 1)
    store, gain, rms, eps = FORMAT_OF[torch.float16], 0.5, 2.0 ** -20, 2.0 ** -20
    gradient = torch.full((8, 8), rms, dtype=torch.float16)
    assert torch.equal(_first_v(transform, gradient, eps, gain), torch.full_like(gradient, 2.0 ** -21))
    undamped = Elementwise()
    assert torch.equal(_first_v(undamped, gradient, eps, gain), torch.zeros_like(gradient))
    (plain_statistic,) = undamped.second_moment_statistics(geometry)
    assert not plain_statistic.damped
    assert flushed_fraction(rms, gain, store.min_subnormal, plain_statistic) == 1.0
    assert flushed_fraction(rms, gain, store.min_subnormal) == 1.0
    with pytest.raises(DerivationError, match="damped-statistic"):
        flushed_fraction(rms, gain, store.min_subnormal, statistic)


@pytest.mark.parametrize("level", [0.1, 0.5, 0.9])
def test_eps_inside_v_flushes_only_with_it(level):
    """Adam with eps on g^2 (power 2) executes v <- b2 v + (1 - b2) g^2, then + (1 - b2) eps, each rounded: an entry
    stays zero only where both terms flush. At the derived onsets along width (gradient and eps at their derived
    exponents, eps in g^2's units), deterministic Gaussian quantiles check the advertised event fraction.
    Gain 1/2 makes the flush gradient a power of two: casting g extends its zero band by exactly half an ulp."""
    transform = Elementwise(power=2)
    optimizer = Sphere(Chain(transform))
    d = derive_for(mlp(biases=False), optimizer)
    e, rule = exponents(d, optimizer)["W_h1"], parameterize(d, optimizer)["W_h1"]
    store, decay, width = FORMAT_OF[torch.float16], 0.5, 64.0
    flush = flush_gradient(decay, store.min_subnormal)
    base = Base(update=1e-3, micro_batches=1, one_minus_beta2=decay, gradient_rms=2 * flush, eps=(flush / 16) ** 2)
    found = onsets(e, base, {"width": width}, store, level)
    gradient = float((e.flush - rule.one_minus_beta2 / 2).get("width"))
    count = 65536
    sample = torch.from_numpy(stats.halfnorm.ppf((np.arange(count) + 0.5) / count))

    def zeros(size, g):
        ratio = size / width
        v = _first_v(transform, base.gradient_rms * ratio ** gradient * g, base.eps * ratio ** float(rule.eps.get("width")),
                     decay)
        return (v == 0).double().mean().item()
    eps_at, flush_at = found["eps"]["width"], found["flush"]["width"]
    observed = zeros(flush_at, sample)
    quantile = stats.halfnorm.ppf(level)
    cast_level = stats.halfnorm.cdf(quantile * (1 + float(store.unit_roundoff)))
    # A midpoint quantile grid's CDF differs by at most one cell; the fp16 boundary is derived above.
    assert abs(observed - cast_level) <= 1 / count
    assert abs(observed - level) <= cast_level - level + 1 / count
    eps_power = float(rule.eps.get("width"))
    # Probe within four fp32 roundoffs of the predicted epsilon boundary, including the zero-gain tie.
    delta = 4 * float(FP32.unit_roundoff)
    assert zeros(eps_at, torch.zeros(1)) == 1
    assert zeros(eps_at * (1 - delta) ** (1 / eps_power), torch.zeros(1)) == 1
    assert zeros(eps_at * (1 + delta) ** (1 / eps_power), torch.zeros(1)) == 0


def _fixed_input_mlp(features: int) -> Graph:
    """A ReLU layer on ``features`` fixed dense inputs (its matrix's fan-in) into a readout."""
    g = Graph()
    hidden = g.dim("hidden", width=1, base_size=64)
    h = g.act(g.linear(g.input("x", g.dim("in", base_size=features), encoding="dense"), hidden, "W_in"), "relu", "h0")
    g.loss(g.linear(h, g.dim("out", base_size=8), "W_out"))
    return g


@pytest.mark.parametrize("features, decay", [(1, 0.5), (16, 1e-4), (1024, 0.5)])
def test_a_fixed_block_flush_law_refuses_intermediate_rounding(features, decay):
    """A fixed block rounds squares and their mean before applying the gain, even with just one feature.
    The tiny-gain case's former approximation is refused along with the subnormal counterexample."""
    transform = Elementwise(moment="rows")
    optimizer = Chain(transform)
    d = derive_for(_fixed_input_mlp(features), optimizer)
    e = exponents(d, optimizer)["W_in"]
    store, width, level = FORMAT_OF[torch.float16], 64.0, 0.5
    flush = flush_gradient(decay, store.min_subnormal)
    base = Base(update=1e-3, micro_batches=1, one_minus_beta2=decay, gradient_rms=flush, eps=flush)
    for value in (e.flush, e.eps):
        assert isinstance(value, Undetermined) and "intermediate-rounding" in value.reason
    found = onsets(e, base, {"width": width}, store, level)
    assert all(isinstance(found[key]["width"], Undetermined) for key in ("flush", "eps"))
    assert e.statistic is None
    (statistic,) = transform.second_moment_statistics(d.params["W_in"].geometry)
    with pytest.raises(DerivationError, match="intermediate-rounding"):
        flushed_fraction(base.gradient_rms, decay, store.min_subnormal, statistic)


def test_a_fixed_block_mean_rounds_to_the_zero_gain_tie():
    """At the old 50% chi-square operating point, fp16's rounded mean is one subnormal; gain 1/2 flushes it."""
    features, gain = 1024, 0.5
    transform = Elementwise(moment="rows")
    optimizer = Chain(transform)
    d = derive_for(_fixed_input_mlp(features), optimizer)
    store = FORMAT_OF[torch.float16]
    sigma = flush_gradient(gain, store.min_subnormal) * math.sqrt(features / stats.chi2.ppf(0.5, features))
    sample = torch.randn(1024, features, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    g = (sigma * sample).to(torch.float16)
    mean = (g * g).mean(1, keepdim=True)
    assert (mean == float(store.min_subnormal)).double().mean().item() > 0.99
    assert (_first_v(transform, g, 0.0, gain) == 0).double().mean().item() > 0.99
    e = exponents(d, optimizer)["W_in"]
    base = Base(update=1e-3, micro_batches=1, one_minus_beta2=gain, gradient_rms=sigma, eps=1e-8)
    onset = onsets(e, base, {"width": 64.0}, store, 0.5)["flush"]["width"]
    assert isinstance(onset, Undetermined) and "intermediate-rounding" in onset.reason


def test_onsets_solve_their_conditions(gpt_adam, gpt_sgd):
    e = gpt_adam[1]["W_q0"]
    store = FORMAT_OF[torch.float16]
    base = Base(update=1e-2, micro_batches=4, one_minus_beta2=1e-2, gradient_rms=1e-2, eps=1e-6)
    sizes = {"width": 64.0, "tokens": 1e6, "batch": 32.0}
    out = onsets(e, base, sizes, store, level=0.5)
    flush = flush_gradient(base.one_minus_beta2, store.min_subnormal)
    assert out["freeze"]["width"] is Holds.NEVER and out["freeze"]["tokens"] == pytest.approx(1e6 * 1e-2 / float(store.unit_roundoff / 2))
    assert out["flush"]["batch"] is Holds.NEVER
    n = out["flush"]["width"]
    assert flush_gradient(base.one_minus_beta2, store.min_subnormal) / (base.gradient_rms * 64 / n) == pytest.approx(0.6744897)
    assert out["eps"]["width"] == pytest.approx(64 * base.eps / flush)
    u = float(store.unit_roundoff)
    assert base.update * (out["stall"]["width"] / 64) ** -0.5 == pytest.approx(u)
    assert base.update * (out["quantise"]["tokens"] / 1e6) ** -0.5 == pytest.approx(2 * u)
    assert out["accumulate"]["batch"] == pytest.approx(32 / (u * base.micro_batches))
    assert out["accumulate"]["width"] is Holds.NEVER
    sgd = exponents(gpt_sgd, SGD)["W_q0"]
    assert set(onsets(sgd, Base(update=1e-2, micro_batches=4), sizes, store, 0.5)) == {"stall", "quantise",
                                                                                      "accumulate"}
    with pytest.raises(ValueError):
        onsets(e, Base(update=1e-2, micro_batches=4), sizes, store, 0.5)



def _flushed_step_ratio(transform) -> float:
    """A first fp16 step's entry whose stored second moment flushes to zero, at eps over at 2 eps (2: m / eps)."""
    g = torch.full((4, 6), 1e-4, dtype=torch.float16)
    g[0, 0] = 1.0           # an unflushed entry beside it
    steps = [transform.execute(g.clone(), {}, 1, (0.9, 0.999), eps) for eps in (1e-3, 2e-3)]
    return float(steps[0][1, 1] / steps[1][1, 1])


def test_the_flush_and_eps_onsets_read_m_over_eps_only_where_it_executes():
    """`entry_root_law` admits a transform only where a flushed entry's executed step is m / eps (halving with each
    doubling of eps); Shampoo, refused, damps its Grams (step ~ eps^-1/2 at a flushed gradient) and the onsets leave
    its flush and eps conditions undetermined."""
    from tensor_engine.calculus import SHAMPOO, executed_transforms
    from tensor_engine.compounding import entry_root_law
    admitted = [t for t in executed_transforms() if t.keeps_second_moment and entry_root_law(t) is None]
    assert admitted
    for t in admitted:
        assert _flushed_step_ratio(t) == 2.0, t.name
    assert entry_root_law(SHAMPOO.transform) is not None and _flushed_step_ratio(SHAMPOO.transform) != 2.0
    e = exponents(derive_for(gpt(), SHAMPOO), SHAMPOO)["W_q0"]
    assert e.freeze is not None and isinstance(e.flush, Undetermined) and isinstance(e.eps, Undetermined)
    assert "damps 2 quantities" in str(e.eps)


def test_zero_inputs_take_their_limit_or_are_refused_not_divided_by():
    """A zero gain never moves a state, a zero gradient flushes every entry, a zero structured step stalls (its ratio's
    limit), and the ratios with no limit derived are refused: none divides by zero."""
    store = FORMAT_OF[torch.float16]
    assert flush_gradient(0, store.min_subnormal) == math.inf
    assert flushed_fraction(0.0, Fraction(1, 100), store.min_subnormal) == 1.0
    assert flushed_fraction(0.0, 0, store.min_subnormal) == 1.0
    assert rise_band(1, 0, store.unit_roundoff, Execution.TWO_STEP) == (math.inf, math.inf)
    assert update_bias(0.0, 1.0, store) == 0.0 == update_bias(1e-12, 1.0, store)
    with pytest.raises(DerivationError, match="undetermined ratio 0 / 0"):
        update_bias(0.0, 1.0, store, sd=0.1)
    with pytest.raises(DerivationError, match="zero weight RMS"):
        update_bias(0.1, 0.0, store)


def test_a_condition_on_a_quantity_zero_at_the_base_holds_at_every_size(gpt_adam):
    """Every condition but ``accumulate`` (1 / micro-batches, not zero) reads a zero base value."""
    e = gpt_adam[1]["W_q0"]
    store = FORMAT_OF[torch.float16]
    sizes = {"width": 64.0, "tokens": 1e6, "batch": 32.0}
    out = onsets(e, Base(update=0.0, micro_batches=4, one_minus_beta2=0.0, gradient_rms=0.0, eps=0.0), sizes, store,
                 level=0.5)
    assert all(onset is Holds.ALWAYS for name, axes in out.items() if name != "accumulate" for onset in axes.values()), out


@pytest.mark.parametrize("base, level, message", [
    (Base(update=1e-2, micro_batches=0), 0.5, "0 micro-batches"),
    (Base(update=1e-2, micro_batches=4, one_minus_beta2=1e-2, gradient_rms=1e-2, eps=1e-6), 0.0, "flush level 0.0"),
    (Base(update=1e-2, micro_batches=4, one_minus_beta2=1e-2, gradient_rms=1e-2, eps=1e-6), 1.0, "flush level 1.0"),
], ids=["no-micro-batches", "level-0", "level-1"])
def test_onsets_refuse_the_inputs_that_have_no_value(base, level, message, gpt_adam):
    e = gpt_adam[1]["W_q0"]
    with pytest.raises(DerivationError, match=message):
        onsets(e, base, {"width": 64.0}, FORMAT_OF[torch.float16], level=level)


def test_an_atom_zero_at_the_base_holds_everywhere_and_leaves_the_others_to_set_the_onset():
    from tensor_engine.compounding import _onset
    width = Mono.of(width=1)
    alone = _onset(((width, 0.25, 1.0),), "width", 64.0)        # (exponent, value^2, threshold^2)
    assert _onset(((width, 0.0, 1.0), (width, 0.25, 1.0)), "width", 64.0) == alone == 128.0
    assert _onset(((width, 0.0, 1.0),), "width", 64.0) is Holds.ALWAYS
    # a condition no axis moves is told apart: value^2 below the threshold holds everywhere, above it nowhere
    assert _onset(((Mono(), 0.25, 1.0),), "width", 64.0) is Holds.ALWAYS
    assert _onset(((Mono(), 4.0, 1.0),), "width", 64.0) is Holds.NEVER


def test_a_batch_summed_objective_moves_the_stored_gradient_by_its_loss_factor():
    """A sum is B times the mean (`objective_factor`): the stored gradient, and so the flush onset it sets, carries that
    factor; the step's clocks (`freeze`) do not."""
    found = {}
    for batch in ("mean", "sum"):
        graph = reduce_batch(mlp(biases=False), batch)
        found[batch] = objective_factor(graph), exponents(derive_for(graph, ADAM), ADAM, training=MATCHED_SCALE)["W_h1"]
    shift = found["sum"][0] - found["mean"][0]
    assert shift == Mono.of(batch=1)
    mean, summed = found["mean"][1], found["sum"][1]
    assert summed.flush == mean.flush + shift
    assert summed.freeze == mean.freeze
