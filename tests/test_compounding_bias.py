"""The stored-EMA rounding model against torch's CPU kernels and optimizers, and its derived conditions."""
from fractions import Fraction

import numpy as np
import pytest
import torch

from tensor_engine import ADAM, TrainingScale, derive_for
from tensor_engine.compounding import (Base, Execution, Grid, constant_level, ema_step, exponents, flush_gradient,
                                       freezes, frozen_below, onsets, ratchet_path, rise_band, vanishes)
from tensor_engine.exponents import Mono
from tensor_engine.model_zoo.models import gpt
from tensor_engine.torch_optim import EngineOptimizer


def grid(dtype) -> Grid:
    info = torch.finfo(dtype)
    return Grid(Fraction(info.eps) / 2, Fraction(info.smallest_normal) * Fraction(info.eps))


FP32 = grid(torch.float32)
LOW = (torch.bfloat16, torch.float16)


def exact(t: torch.Tensor) -> list[Fraction]:
    return [Fraction(v) for v in t.double().tolist()]


def f32(x: float) -> Fraction:
    return Fraction(float(np.float32(x)))


@pytest.mark.parametrize("dtype", LOW)
def test_grid_round_is_torch_cast(dtype):
    g = torch.Generator().manual_seed(0)
    tiny = float(grid(dtype).tiny)
    x = torch.cat([torch.randn(3000, generator=g, dtype=torch.float64) * 4,
                   torch.randn(1000, generator=g, dtype=torch.float64) * tiny * 300])
    assert [grid(dtype).round(v) for v in exact(x)] == exact(x.to(dtype))


@pytest.mark.parametrize("dtype", LOW)
@pytest.mark.parametrize("beta", [0.9, 0.999])
def test_ema_step_is_the_kernels_bit_for_bit(dtype, beta):
    g = torch.Generator().manual_seed(1)
    x = (torch.rand(1536, generator=g) * 4).to(dtype)
    y = (torch.randn(1536, generator=g) * 3).to(dtype)
    store, c = grid(dtype), 1 - beta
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
    store, gain = grid(torch.bfloat16), Fraction(float(torch.tensor(0.1, dtype=torch.bfloat16)))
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
    betas, store = (0.9, 0.999), grid(dtype)
    gen = torch.Generator().manual_seed(2)
    p = torch.zeros(320, dtype=dtype, requires_grad=True)
    opt = (torch.optim.Adam([p], lr=1e-3, betas=betas, foreach=False) if shipped == "torch"
           else EngineOptimizer([dict(params=[p], direction="adam", lr=1e-3)], betas=betas))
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
        u = grid(dtype).u
        assert freezes(f32(1 - u / 2), u) and not freezes(f32(1 - u), u)
    gen = torch.Generator().manual_seed(3)
    x = (torch.rand(5000, generator=gen) * 8 + 1e-3).to(torch.bfloat16)
    g = (torch.rand(5000, generator=gen) * x.float()).sqrt().to(torch.bfloat16)    # g^2 < x: an exact EMA decreases
    assert freezes(f32(0.999), grid(torch.bfloat16).u)
    assert bool((x.clone().mul_(0.999).addcmul_(g, g, value=0.001) >= x).all())
    assert not freezes(f32(0.999), grid(torch.float16).u)
    x16 = x.to(torch.float16)
    assert bool((x16.clone().mul_(0.999) < x16).any())


def test_small_states_freeze_in_any_format():
    store, limit = grid(torch.float16), float(frozen_below(f32(0.999), grid(torch.float16).tiny))
    assert limit < float(store.tiny / (2 * store.u))      # fp16 at beta2 = 0.999: the frozen range is subnormal
    x = torch.arange(1, 2048, dtype=torch.float64).mul(float(store.tiny)).to(torch.float16)
    out = x.clone().mul_(0.999)
    assert bool((out[x < limit] == x[x < limit]).all()) and bool((out[x > limit * 1.01] < x[x > limit * 1.01]).all())


@pytest.mark.parametrize("execution", [Execution.TWO_STEP, Execution.ONE_STEP])
def test_rise_band_brackets_the_first_rise(execution):
    store, decay, gain = grid(torch.bfloat16), f32(0.999), f32(0.001)
    lo, hi = rise_band(decay, gain, store.u, execution)
    for x in (Fraction(1), Fraction(129, 128), Fraction(3, 2), Fraction(255, 128)):
        ratios = [Fraction(k, 1000) for k in range(1000, 6000)]
        first = next(r for r in ratios if ema_step(x, r * x, decay, gain, store, FP32, execution) > x)
        assert lo < first <= hi + Fraction(1, 1000)
        assert all(ema_step(x, r * x, decay, gain, store, FP32, execution) == x for r in ratios if r <= lo)
    with pytest.raises(ValueError):
        rise_band(f32(0.99), f32(0.01), store.u, execution)


@pytest.mark.parametrize("foreach", [False, True])
def test_constant_gradient_stalls_v_low_in_torch_adam(foreach):
    store, steps = grid(torch.bfloat16), 3000
    p = torch.zeros(8, dtype=torch.bfloat16, requires_grad=True)
    opt = torch.optim.Adam([p], lr=1e-3, betas=(0.9, 0.999), foreach=foreach)
    for _ in range(steps):
        p.grad = torch.ones_like(p)
        opt.step()
    level, stopped = constant_level(1, f32(0.999), f32(0.001), store, FP32, Execution.TWO_STEP, steps)
    assert exact(opt.state[p]["exp_avg_sq"]) == [level] * 8
    assert stopped < steps and f32(0.001) / store.u <= level < 2 * f32(0.001) / store.u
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
    predicted = ratchet_path([1.0] * steps, 0.999, 0.001, grid(torch.bfloat16))[-1] / (1 - 0.999 ** steps)
    assert predicted > 1.4
    assert abs(measured / predicted - 1) < 0.02


def test_fp16_flush_and_vanishing_eps_blow_up_torch_adam():
    tiny = grid(torch.float16).tiny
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


def test_exponents_on_gpt():
    d = derive_for(gpt(), ADAM)
    plain = exponents(d, ADAM)
    trained = exponents(d, ADAM, training=TrainingScale.weak_force())
    n = Mono.of(width=1)
    assert plain["W_q0"].freeze == Mono() and plain["W_q0"].flush == -n
    q = trained["W_q0"]
    assert q.freeze == Mono.of(batch=1, tokens=-1)
    assert q.flush == Mono.of(width=-1, tokens="-1/2")       # n^-1 gradient, B^-1/2 minibatch mean, (B/D)^1/2
    assert all(e.eps == e.flush for e in trained.values())    # eps tracks the gradient, so its margin moves with it


def test_onsets_solve_their_conditions():
    e = exponents(derive_for(gpt(), ADAM), ADAM, training=TrainingScale.weak_force())["W_q0"]
    store, base = grid(torch.float16), Base(one_minus_beta2=1e-2, gradient_rms=1e-2, eps=1e-6)
    sizes = {"width": 64.0, "tokens": 1e6, "batch": 32.0}
    out = onsets(e, base, sizes, store, level=0.5)
    flush = flush_gradient(base.one_minus_beta2, store.tiny)
    assert out["freeze"]["width"] is None and out["freeze"]["tokens"] == pytest.approx(1e6 * 1e-2 / float(store.u / 2))
    assert out["flush"]["batch"] is None
    n = out["flush"]["width"]
    assert flush_gradient(base.one_minus_beta2, store.tiny) / (base.gradient_rms * 64 / n) == pytest.approx(0.6744897)
    assert out["eps"]["width"] == pytest.approx(64 * base.eps / flush)
