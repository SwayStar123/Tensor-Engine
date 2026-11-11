"""Claim sde_frozen_lifetime: at a frozen gradient law the executed heavy-ball run is affine in each step's gradient
with the lifetime weight L_j = (1 - beta^(K - j)) / (1 - beta), and the engine states `linear step-diffusion response`
as proved only where that reading holds (a linear, undamped readout of a heavy-ball filter, off the joint branch, under
Gaussian innovations with the innovation model stated)."""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import EngineOptimizer, Mono, TrainingScale
from tensor_engine.calculus import Elementwise, Identity
from tensor_engine.claims import SDE_FROZEN_LIFETIME
from tensor_engine.filter_transforms import Corrected
from tensor_engine.sde import INNOVATION_MODEL, STEP_DIFFUSION_RESPONSE, Innovations, StationaryResponse, schedule
from tests.frozen_filter_guard import outside_the_guard

WEAK = TrainingScale.weak_force()
LR = 0.05


def terminal(transform, grads, beta, *, curvature=0.0, lr=LR, eps=None):
    """The parameter after one `EngineOptimizer` step per gradient (plus curvature * theta: a parameter-dependent
    gradient)."""
    p = torch.zeros(grads[0].shape, dtype=torch.float64, requires_grad=True)
    group = dict(params=[p], lr=lr, betas=(beta, 0.99), transform=transform, **({} if eps is None else {"eps": eps}))
    opt = EngineOptimizer([group])
    for g in grads:
        p.grad = g + curvature * p.detach()
        opt.step()
    return p.detach()


def terminal_decayed(grads, beta, decay):
    p = torch.zeros(grads[0].shape, dtype=torch.float64, requires_grad=True)
    opt = EngineOptimizer([dict(params=[p], lr=LR, betas=(beta, 0.99), transform=Identity(), weight_decay=decay)])
    for g in grads:
        p.grad = g
        opt.step()
    return p.detach()


def lifetime(beta, steps, j):
    return (1 - beta ** (steps - j)) / (1 - beta)


def noisy_run(steps, n=64, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(n, dtype=torch.float64, generator=gen) for _ in range(steps)]


@pytest.mark.parametrize("beta", [0.0, 0.5, 0.9, 0.99])
@pytest.mark.parametrize("j", [0, 7, 59, 60])
def test_one_steps_gradient_moves_the_run_by_exactly_lr_times_its_lifetime(beta, j):
    steps, delta = 61, 0.37
    grads = noisy_run(steps)
    bumped = list(grads)
    bumped[j] = grads[j] + delta
    change = terminal(Identity(), bumped, beta) - terminal(Identity(), grads, beta)
    weight = lifetime(beta, steps, j)
    assert torch.allclose(change, torch.full_like(change, -LR * weight * delta), rtol=1e-11, atol=1e-13)
    cap = min(steps - j, 1 / (1 - beta))
    assert (1 - math.exp(-1)) * cap <= weight * (1 + 1e-12) and weight <= cap * (1 + 1e-12)


@pytest.mark.parametrize("steps", [100, 400, 1600])
@pytest.mark.parametrize("j", [0, 30])
def test_decoupled_decay_multiplies_the_lifetime_by_a_factor_bounded_below(steps, j):
    """EngineOptimizer decays theta by (1 - lr wd) before each step: one gradient's displacement is exactly
    lr Sum_i b^i (1 - lr wd)^(K - 1 - j - i), between (1 - lr wd)^K and 1 times lr L_j; at lr wd K = 2 the factor
    stays within [e^-2.1, 1] along the scaling."""
    beta, decay, delta = 0.9, 2.0 / (LR * steps), 0.37
    grads = noisy_run(steps, n=4, seed=4)
    bumped = list(grads)
    bumped[j] = grads[j] + delta
    keep = 1 - LR * decay
    runs = [terminal_decayed(batch, beta, decay) for batch in (bumped, grads)]
    weight = sum(beta ** i * keep ** (steps - 1 - j - i) for i in range(steps - j))
    assert torch.allclose(runs[0] - runs[1], torch.full_like(runs[0], -LR * weight * delta), rtol=1e-10, atol=1e-13)
    assert keep ** steps * lifetime(beta, steps, j) * (1 - 1e-12) <= weight <= lifetime(beta, steps, j) * (1 + 1e-12)
    assert weight / lifetime(beta, steps, j) > math.exp(-2.1)


def test_the_rms_displacement_of_one_steps_batch_noise_is_lr_sigma_lifetime():
    beta, steps, j, sigma = 0.9, 40, 5, 0.8
    gen = torch.Generator().manual_seed(1)
    noise = torch.randn(4096, dtype=torch.float64, generator=gen) * sigma
    base = [torch.zeros(4096, dtype=torch.float64) for _ in range(steps)]
    noisy = list(base)
    noisy[j] = noise
    change = terminal(Identity(), noisy, beta) - terminal(Identity(), base, beta)
    rms = float(change.pow(2).mean().sqrt())
    assert rms == pytest.approx(LR * lifetime(beta, steps, j) * float(noise.pow(2).mean().sqrt()), rel=1e-12)


def test_the_engine_proves_the_family_for_sgd_and_states_the_innovation_model():
    for betas in (None, (0.9, 0.99)):
        used = schedule(Identity(), WEAK, betas=betas)
        family = [a for a in used.assumes if a.name == STEP_DIFFUSION_RESPONSE.name]
        assert [a.proved for a in family] == [(SDE_FROZEN_LIFETIME.name,)]
        assert INNOVATION_MODEL.name in [a.name for a in used.assumes]


def stays_stated(used):
    return [a.proved for a in used.assumes if a.name == STEP_DIFFUSION_RESPONSE.name] == [()]


def test_a_gradient_that_depends_on_the_parameter_damps_the_lifetime_and_the_engine_states_the_frozen_model():
    # quadratic loss: the response of the final parameter to step 0's gradient saturates at about 1 / (lr c) while the
    # frozen weight keeps growing with the horizon; the premise the engine states (`INNOVATION_MODEL`) is what fails
    beta, curvature, delta, lr = 0.5, 0.05, 1.0, 0.5
    ratios = []
    for steps in (10, 100, 1000):
        zero = [torch.zeros(1, dtype=torch.float64)] * steps
        bumped = [zero[0] + delta] + zero[1:]
        change = terminal(Identity(), bumped, beta, curvature=curvature, lr=lr) - terminal(
            Identity(), zero, beta, curvature=curvature, lr=lr)
        ratios.append(lr * lifetime(beta, steps, 0) * delta / abs(float(change)))
    assert ratios[0] > 1 and ratios[0] < ratios[1] < ratios[2]
    used = schedule(Identity(), WEAK)
    stated = {a.name: a for a in used.assumes}
    assert "frozen over the filter's memory" in stated[INNOVATION_MODEL.name].statement and not stays_stated(used)


def test_a_ratio_readout_is_not_affine_in_a_gradient_and_the_engine_still_states_the_family():
    beta, steps, j = 0.9, 30, 4
    grads = noisy_run(steps, n=8, seed=2)

    def change(delta):
        bumped = list(grads)
        bumped[j] = grads[j] + delta
        return terminal(Elementwise(), bumped, beta, eps=1e-8) - terminal(Elementwise(), grads, beta, eps=1e-8)

    assert not torch.allclose(change(20.0), 2 * change(10.0), rtol=1e-3)
    used = schedule(Elementwise(), WEAK, betas=(0.9, 0.999))
    assert stays_stated(used)


def test_a_filter_that_is_not_heavy_ball_has_another_lifetime_and_the_engine_still_states_the_family():
    # MARS's corrected gradient (1 + gain) g_k - gain g_{k-1} filtered by heavy ball: linear and undamped, but the
    # last step's weight is 1 + gain rather than L_{K-1} = 1
    beta, steps = 0.9, 20
    grads = noisy_run(steps, n=4, seed=3)
    bumped = list(grads)
    bumped[-1] = grads[-1] + 1.0
    transform = Corrected(Identity())
    change = terminal(transform, bumped, beta) - terminal(transform, grads, beta)
    assert not torch.allclose(change, torch.full_like(change, -LR * lifetime(beta, steps, steps - 1)), rtol=1e-3)
    assert stays_stated(schedule(transform, WEAK, betas=(beta, 0.99)))


def test_the_joint_branch_and_a_non_gaussian_law_keep_the_family_stated():
    centred = TrainingScale(Mono.of(tokens="-1/2"), axis_ranges=(("batch", 1, 1), ("tokens", 1, 1)),
                            mean_noise_ratio=0.5, stationary_response=StationaryResponse.CENTRED)
    assert stays_stated(schedule(Identity(memory_class="fixed"), centred))
    assert stays_stated(schedule(Identity(), replace(WEAK, innovations=Innovations.SIGN_SYMMETRIC)))


def test_a_step_that_is_not_the_filtered_gradient_alone_keeps_the_family_stated():
    for name, (transform, kwargs) in outside_the_guard().items():
        used = schedule(transform, WEAK, **kwargs)
        assert not any(a.proved for a in used.assumes if a.name == STEP_DIFFUSION_RESPONSE.name), name
