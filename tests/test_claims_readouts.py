"""Area Readouts: the claims in tensor_engine/claims/readouts.py.

(a) names and Lean templates;
(b) `adam_damping_executed` on the shipped `calculus.Elementwise.execute`: scaling the gradients by c is dividing eps
    by c, lr and eps scaled together scale the step, and the fixed-eps error bound;
(c) `aligned_readout_exponent`: the exact readout identity and the d^(1/2 - a) growth of an aligned update's readout
    change on seeded Gaussian inputs, for a below, at and above 1/2;
(d) `readout_transfer`: the causal-run error bound on random Lipschitz stage maps, with the approximate-minimiser
    inequality on random objectives.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from tensor_engine.calculus import Elementwise
from tensor_engine.claims.readouts import (ADAM_DAMPING_EXECUTED, ALIGNED_READOUT_EXPONENT, AREA, CLAIMS,
                                           READOUT_CERTIFICATE_STEPS, READOUT_TRANSFER)

DT = torch.float64


# ----- (a) names and templates ---------------------------------------------------------------------------------------

def test_area_and_claim_names():
    assert AREA == "Readouts"
    assert [c.name for c in CLAIMS] == ["aligned_readout_exponent", "adam_damping_executed", "readout_transfer",
                                         "readout_certificate_steps"]
    assert all(not c.terms and not c.facts for c in CLAIMS)


def test_lean_templates_fill_and_name_the_proved_theorems():
    for claim in CLAIMS:
        assert "{c" not in claim._fill(claim.lean_identity)
        assert f"def {claim.name}_identity : Prop" in claim.lean()
        assert claim.lean().count("(") == claim.lean().count(")")
    assert "Ops.adamUpdate b1 b2 eps" in ADAM_DAMPING_EXECUTED.lean()
    assert "Readouts.BoundedInProb" in ALIGNED_READOUT_EXPONENT.lean()
    assert "Readouts.causalRun" in READOUT_TRANSFER.lean()
    assert "NOT proved" in READOUT_TRANSFER.statement and "NOT proved" in READOUT_CERTIFICATE_STEPS.statement


# ----- (b) Adam's eps damping on the executed update -----------------------------------------------------------------

def _moments_and_update(grads, betas, eps):
    """Per step t (1-based): (m_hat, sqrt v_hat, update) of the shipped Elementwise over the rows of grads."""
    transform, state = Elementwise(), {}
    rows = []
    for t, g in enumerate(grads, 1):
        numerator, divisor = transform.moments(g.clone(), state, betas, eps)
        rows.append((numerator.clone(), divisor - eps, numerator / divisor))
    return rows


def _update(grads, betas, eps):
    return torch.stack([u for _, _, u in _moments_and_update(grads, betas, eps)])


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
    for m_hat, root, update in _moments_and_update(c * grads, betas, eps):
        # |m / (sqrt v + eps) - m / eps| <= |m| sqrt v / eps^2, the claim's bound at c = 1 for the scaled gradients
        assert ((update - m_hat / eps).abs() <= m_hat.abs() * root / eps ** 2 * (1 + 1e-12) + 1e-15).all()
    # the claim's form: unscaled moments (m, v) with eps / c
    for m_hat, root, _ in _moments_and_update(grads, betas, eps / c):
        ratio = m_hat / (root + eps / c)
        bound = c ** 2 / eps ** 2 * m_hat.abs() * root
        assert ((ratio - c / eps * m_hat).abs() <= bound * (1 + 1e-12) + 1e-15).all()


# ----- (c) the aligned readout --------------------------------------------------------------------------------------

def _readout_change(d, a, v, x):
    return d ** -0.5 * np.sum((d ** -a * v) * x)


@pytest.mark.parametrize("d", [1, 7, 256, 4096])
@pytest.mark.parametrize("a", [0.0, 0.3, 0.5, 0.9, 1.5])
def test_readout_identity(d, a):
    rng = np.random.default_rng(d)
    v, x = rng.standard_normal(d), rng.standard_normal(d)
    q = np.sum(v * x) / d
    assert _readout_change(d, a, v, x) == pytest.approx(d ** (0.5 - a) * q, rel=1e-10, abs=1e-12)


@pytest.mark.parametrize("a", [0.0, 0.25, 0.5, 0.75, 1.0])
def test_aligned_change_grows_like_d_to_the_half_minus_a(a):
    # aligned update v = x on standard normal x: Q_d = mean(x^2) -> 1 with standard deviation sqrt(2 / d). The log-slope
    # over d = 256 .. 65536 is 1/2 - a plus (log Q_65536 - log Q_256) / log 256, whose standard deviation is
    # sqrt(2 / 256) / log 256 = 0.016: tolerance 0.1 is six of them and well below the 0.25 spacing of the exponents
    ds = [256, 4096, 65536]
    changes = []
    for d in ds:
        x = np.random.default_rng(1000 + d).standard_normal(d)
        changes.append(abs(_readout_change(d, a, x, x)))
    slope = np.polyfit(np.log(ds), np.log(changes), 1)[0]
    assert slope == pytest.approx(0.5 - a, abs=0.1)
    if a < 0.5:
        assert changes[0] < changes[1] < changes[2]
    elif a > 0.5:
        assert changes[0] > changes[1] > changes[2]
    else:
        assert max(changes) / min(changes) < 1.5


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


# ----- (d) the transfer lemmas ----------------------------------------------------------------------------------------

def _causal_run(stages, size):
    z = np.zeros(size)
    for r, stage in enumerate(stages):
        z = z.copy()
        z[r] = stage(r, z)
    return z


@pytest.mark.parametrize("seed", range(20))
def test_causal_run_error_follows_the_stage_error_recursion(seed):
    rng = np.random.default_rng(seed)
    size = int(rng.integers(1, 8))
    weights = rng.standard_normal((size, size)) * rng.uniform(0.1, 2.0)
    lipschitz = np.array([np.abs(weights[r, :r]).max() if r else 0.0 for r in range(size)])   # tanh is 1-Lipschitz
    alpha = rng.uniform(0.0, 0.3, size)
    phase = rng.uniform(0, 6, size)

    def exact(r, z):
        return float(np.tanh(weights[r, :r] @ z[:r])) if r else float(np.tanh(1.0))

    def stage_lipschitz(r, z, w):
        return abs(exact(r, z) - exact(r, w)) <= lipschitz[r] * np.abs(z[:r] - w[:r]).sum() + 1e-12

    def perturbed(r, z):
        return exact(r, z) + alpha[r] * np.sin(phase[r] + z.sum())          # |perturbation| <= alpha_r everywhere

    probe = rng.standard_normal((2, size))
    assert all(stage_lipschitz(r, probe[0], probe[1]) for r in range(size))
    exact_run = _causal_run([exact] * size, size)
    perturbed_run = _causal_run([perturbed] * size, size)
    bound = sum(alpha[k] * np.prod([1 + lipschitz[j] for j in range(k + 1, size)]) for k in range(size))
    assert np.abs(perturbed_run - exact_run).sum() <= bound + 1e-12


def test_causal_run_bound_is_attained_for_one_stage():
    # R = 1: the executed error is exactly alpha, the claim's bound
    alpha = 0.25
    assert abs(_causal_run([lambda r, z: 1.0 + alpha], 1)[0] - _causal_run([lambda r, z: 1.0], 1)[0]) == alpha


@pytest.mark.parametrize("seed", range(20))
def test_approximate_minimizer_transfer(seed):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(30)
    eps = rng.uniform(0, 0.5)
    md = m + rng.uniform(-eps, eps, 30)
    star = int(np.argmin(m))
    slack = rng.uniform(0, 0.3)
    candidates = np.flatnonzero(md <= md.min() + slack)
    for hd in candidates:
        assert m[hd] - m[star] <= 2 * eps + slack + 1e-12
