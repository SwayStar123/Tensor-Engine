"""Claim sde_frozen_lifetime: at a frozen gradient law the executed heavy-ball run is affine in each step's gradient
with the lifetime weight L_j = (1 - beta^(K - j)) / (1 - beta), and the engine states `linear step-diffusion response`
as proved only where that reading holds (a linear, undamped readout of a heavy-ball filter, off the joint branch, under
Gaussian innovations with the innovation model stated)."""
import math
from dataclasses import replace

import pytest
import torch

from tensor_engine import Assumptions, EngineOptimizer, Mono, TrainingScale, derive_for
from tensor_engine.calculus import SGD, Assignment, Elementwise, Identity, Manifold, SpectralBall, Stiefel, is_matrix
from tensor_engine.update_norms import Clipped, UnitRMS
from tensor_engine.model_zoo import models as M
from tensor_engine.claims import SDE_FROZEN_LIFETIME
from tensor_engine.filter_transforms import Corrected
from tensor_engine.sde import INNOVATION_MODEL, STEP_DIFFUSION_RESPONSE, Innovations, StationaryResponse, schedule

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
        assert INNOVATION_MODEL in [a.name for a in used.assumes]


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
    assert INNOVATION_MODEL in [a.name for a in used.assumes] and not stays_stated(used)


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


def _outside_the_guard():
    """Linear SGD uses just outside the frozen readout's hypotheses: no torch execution, a gradient-coupled L2, a
    manifold or constraint retraction after the step, a clip of the step (`Clipped` is not linear)."""
    d = derive_for(M.mlp(2), SGD, Assumptions())
    r = d.params["W_h1"]
    uses = {"not executable": (UnitRMS(Identity()), {}), "clipped": (Clipped(inner=Identity()), {}),
            "coupled L2": (Identity(), {"parameter_scale": Mono()})}
    for name, constraint in (("sphere", Manifold(step="raw")),
                             ("stiefel", Stiefel(step="raw")), ("spectral ball", SpectralBall())):
        optimizer = Assignment([(is_matrix, SGD, constraint), (lambda *_: True, SGD, None)], name)
        uses[name] = (optimizer.rule_data_for(r.param, r.geometry), {})
    return uses


def test_a_step_that_is_not_the_filtered_gradient_alone_keeps_the_family_stated():
    for name, (transform, kwargs) in _outside_the_guard().items():
        used = schedule(transform, WEAK, **kwargs)
        assert not any(a.proved for a in used.assumes if a.name == STEP_DIFFUSION_RESPONSE.name), name
