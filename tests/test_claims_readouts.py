"""Area Readouts: the claims in tensor_engine/claims/readouts.py.

(a) `adam_damping`'s executed-op conjuncts (claims/calculus.py) on the shipped `calculus.Elementwise`: scaling the
    gradients by c is dividing eps by c, lr and eps scaled together scale the step, and the fixed-eps update is
    (c / eps) m_hat up to the quadratic remainder;
(b) `aligned_readout_exponent`: the d^(1/2 - a) growth of an aligned update's readout change on seeded Gaussian inputs
    (the claim's Gaussian witness), for a below, at and above 1/2, and the order-one change lost without alignment.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Elementwise

DT = torch.float64


# ----- (a) Adam's eps damping on the executed update -----------------------------------------------------------------

def _moments(grads, betas):
    """Per step: the shipped Elementwise's bias-corrected (m_hat, sqrt v_hat) over the rows of grads."""
    transform, state = Elementwise(), {}
    return [tuple(x.clone() for x in transform.moments(g.clone(), state, betas, 0.0)) for g in grads]


def _update(grads, betas, eps):
    """Execute the shipped elementwise Adam transform over one gradient history."""
    transform, state = Elementwise(), {}
    return torch.stack([transform.execute(g.clone(), state, t, betas, eps) for t, g in enumerate(grads, 1)])


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("c", [1e-3, 0.37, 1.0, 40.0])
def test_scaling_gradients_is_dividing_eps(seed, c):
    gen = torch.Generator().manual_seed(seed)
    grads = torch.randn(12, 7, generator=gen, dtype=DT)
    betas, eps = (0.9, 0.95), 0.2
    scaled = _update(c * grads, betas, eps)
    divided = _update(grads, betas, eps / c)
    assert torch.allclose(scaled, divided, rtol=1e-12, atol=1e-14)
    # lr and eps scaled with the gradient: the raw step eta * update is exactly c times the unscaled one
    eta = 0.3
    assert torch.allclose(eta * c * _update(c * grads, betas, eps * c), c * eta * _update(grads, betas, eps),
                          rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("c", [1e-3, 0.05, 1.0])
def test_fixed_eps_update_is_linear_up_to_the_quadratic_remainder(seed, c):
    gen = torch.Generator().manual_seed(100 + seed)
    grads = torch.randn(10, 6, generator=gen, dtype=DT)
    betas, eps = (0.9, 0.99), 0.5
    for update, (m_hat, root) in zip(_update(c * grads, betas, eps), _moments(grads, betas)):
        bound = (c / eps) ** 2 * m_hat.abs() * root
        assert ((update - c / eps * m_hat).abs() <= bound * (1 + 1e-12) + 1e-15).all()


# ----- (b) the aligned readout --------------------------------------------------------------------------------------

def _readout_change(d, a, v, x):
    return d ** -0.5 * np.sum((d ** -a * v) * x)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("a", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_aligned_change_grows_like_d_to_the_half_minus_a(seed, a):
    ds = [256, 4096, 65536]
    changes = []
    for d in ds:
        x = np.random.default_rng(1000 * seed + d).standard_normal(d)
        changes.append(abs(_readout_change(d, a, x, x)))
    slope = np.polyfit(np.log(ds), np.log(changes), 1)[0]
    # Q_d = mean(x²) has standard deviation sqrt(2 / d); propagating the smallest-width fluctuation
    # through the log-slope gives this six-standard-deviation bound.
    slope_sd = np.sqrt(2 / ds[0]) / np.log(ds[-1] / ds[0])
    assert slope == pytest.approx(0.5 - a, abs=6 * slope_sd)
    if a < 0.5:
        assert changes[0] < changes[1] < changes[2]
    elif a > 0.5:
        assert changes[0] > changes[1] > changes[2]
    else:
        # at a = 1/2 the change is Q_d itself: within six standard deviations sqrt(2 / d) of 1 at the smallest width
        assert max(abs(c - 1) for c in changes) <= 6 * np.sqrt(2 / ds[0])


def test_unaligned_update_is_not_order_one_at_the_aligned_exponent():
    # the alignment is a hypothesis: for v independent of x, Q_d = O(d^-1/2), so a = 1/2 gives change d^-1/2
    ds = [256, 4096, 65536]
    changes = []
    for d in ds:
        rng = np.random.default_rng(2000 + d)
        changes.append(np.sqrt(np.mean([_readout_change(d, 0.5, rng.standard_normal(d), rng.standard_normal(d)) ** 2
                                        for _ in range(64)])))
    slope = np.polyfit(np.log(ds), np.log(changes), 1)[0]
    # 64 draws: an RMS estimate has relative error 1 / sqrt(2 * 64) = 9%, so the slope error is ~0.02; tolerance 0.1
    assert slope == pytest.approx(-0.5, abs=0.1)
