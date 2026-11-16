"""tp.expectation: values against closed forms and 25-digit mpmath quadrature, bounds covering the actual error."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.errors import KernelRefused
from tensor_engine.tp.expectation import (damped_derivative_mean, inverse_sqrt_mean, isserlis, sign_gain,
                                          trapezoid)

mp.mp.dps = 25


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


# complex phi and phi' from each activation's definition
COMPLEX = {
    "identity": (lambda z: z, lambda z: np.ones_like(z)),
    "silu": (lambda z: z * _sigmoid(z), lambda z: _sigmoid(z) * (1 + z * (1 - _sigmoid(z)))),
    "sigmoid": (_sigmoid, lambda z: _sigmoid(z) * (1 - _sigmoid(z))),
    "tanh": (np.tanh, lambda z: 1 - np.tanh(z) ** 2),
}


@pytest.mark.parametrize("name", [n for n, a in ACTIVATIONS.items() if a.strip is not None])
def test_strip_bounds_hold(name):
    a, (c0, c1), (d0, d1) = ACTIVATIONS[name].strip
    phi, dphi = COMPLEX[name]
    x = np.linspace(-30, 30, 60001)
    np.testing.assert_allclose(phi(x + 0j).real, ACTIVATIONS[name].numpy(x), rtol=1e-14, atol=1e-14)
    heights = [10.0, 100.0] if math.isinf(a) else [a * (1 - 1e-12), a / 2]
    z = (x[:, None] + 1j * np.array([0.0] + heights + [-h for h in heights])[None, :])
    slack = 1 + 1e-12  # rounding of the complex evaluation
    assert np.all(np.abs(phi(z)) <= (c0 + c1 * np.abs(z)) * slack)
    assert np.all(np.abs(dphi(z)) <= (d0 + d1 * np.abs(z)) * slack)


@pytest.mark.parametrize("name", list(ACTIVATIONS))
def test_plateau_is_declared_iff_the_executed_derivative_vanishes_on_an_interval(name):
    """`Activation.plateau` against torch's derivative on [-7, 7] (step 1e-3): a run of 100 exact zeros (length 0.1)
    iff declared. The interval covers every declared plateau and stops short of float64's saturated tails (gelu_tanh's
    below -7.15), flat in rounding only."""
    x = torch.linspace(-7, 7, 14001, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(resolve(ACTIVATIONS[name].torch)(x).sum(), x)
    run = torch.nn.functional.max_pool1d((dy == 0).double()[None, None], 100, 1).max().item() == 1.0
    assert run == ACTIVATIONS[name].plateau


def test_isserlis():
    rng = np.random.default_rng(0)
    m = rng.normal(size=(3, 4, 4))
    c = m @ np.swapaxes(m, -1, -2)
    want = c[:, 0, 1] * c[:, 2, 3] + c[:, 0, 2] * c[:, 1, 3] + c[:, 0, 3] * c[:, 1, 2]
    np.testing.assert_allclose(isserlis(c), want, rtol=1e-13)
    assert isserlis(np.ones((6, 6))) == 15.0
    assert isserlis(c[:, :3, :3]).tolist() == [0.0, 0.0, 0.0]


def _factor(name):
    act = ACTIVATIONS[name]
    return act.numpy, act.strip[:2]


def _gauss1(f):
    return mp.quad(lambda x: f(x) * mp.npdf(x), [-mp.inf, 0, mp.inf])


def _check(value, error, exact, largest=1e-10):
    assert np.all(np.abs(value - np.asarray(exact, dtype=float)) <= error)
    assert np.all(error <= largest)


def test_trapezoid_rank_one_moments():
    ident = _factor("identity")
    _check(*trapezoid([ident, ident], np.ones((2, 2))), 1.0)
    tanh = _factor("tanh")
    exact = _gauss1(lambda x: mp.tanh(1.5 * x) ** 2)
    _check(*trapezoid([tanh, tanh], 2.25 * np.ones((2, 2))), exact)


def test_trapezoid_one_dimensional_and_rank_zero():
    silu = _factor("silu")
    exact = _gauss1(lambda x: mp.sqrt(2) * x / (1 + mp.exp(-mp.sqrt(2) * x)))
    _check(*trapezoid([silu], np.array([[[2.0]], [[0.0]]])), [exact, 0.0])
    sigmoid = _factor("sigmoid")
    _check(*trapezoid([sigmoid, sigmoid], np.zeros((2, 2))), 0.25)


def _silu_pair(rho):
    q = mp.sqrt(1 - rho ** 2)

    def silu(x):
        return x / (1 + mp.exp(-x))
    # |x|, |y| > 14 carry Gaussian mass below e^-98
    return mp.quad(lambda x, y: silu(x) * silu(rho * x + q * y) * mp.npdf(x) * mp.npdf(y), [-14, 0, 14], [-14, 0, 14])


def test_trapezoid_correlated_silu_and_negative_control():
    exact = float(_silu_pair(mp.mpf("0.7")))
    cov = np.array([[1.0, 0.7], [0.7, 1.0]])
    silu = _factor("silu")
    _check(*trapezoid([silu, silu], cov), exact)
    value, error = trapezoid([silu, silu], cov, tol=1e-3)
    assert 1e-8 < abs(value - exact) <= error


def _damped(v, eps):
    v, eps = mp.mpf(v), mp.mpf(eps)
    return 2 * mp.quad(lambda y: eps / (y + eps) ** 2 * mp.npdf(y, 0, mp.sqrt(v)), [0, eps, mp.sqrt(v), mp.inf])


def test_damped_derivative_mean():
    v = np.array([1.0, 1.0, 0.01, 4.0, 1e-6])
    eps = np.array([1e-8, 0.1, 1.0, 3.0, 1e-8])
    value, error = damped_derivative_mean(v, eps)
    _check(value, error, [_damped(a, b) for a, b in zip(v, eps)], largest=1e-10 * value)
    value, error = damped_derivative_mean(np.array([4.0, 0.0]), np.array([0.0, 0.5]))
    assert value.tolist() == [math.sqrt(2 / math.pi) / 2, 2.0] and error.tolist() == [0.0, 0.0]


def test_damped_negative_control():
    exact = float(_damped(1.0, 0.1))
    value, error = damped_derivative_mean(1.0, 0.1, tol=0.1)
    assert 1e-8 < abs(value - exact) <= error


@pytest.mark.parametrize("k", [2, 3, 5])
def test_isotropic_closed_forms(k):
    eye = np.eye(k)
    _check(*sign_gain(eye, eye, eye), math.sqrt(2) * math.gamma((k + 1) / 2) / math.gamma(k / 2))
    _check(*inverse_sqrt_mean(eye, eye), math.gamma((k - 1) / 2) / (math.sqrt(2) * math.gamma(k / 2)))


def test_sign_gain_singular_b():
    # B = diag(1, 1, 0): E[rho] + E[z_3^2] E[1 / rho] for rho the 2D radius, both sqrt(pi / 2)
    _check(*sign_gain(np.eye(3), np.diag([1.0, 1.0, 0.0]), np.eye(3)), math.sqrt(2 * math.pi))
    # rank 1 with A on its range: E|z_1|
    _check(*sign_gain(np.diag([1.0, 0.0]), np.diag([1.0, 0.0]), np.eye(2)), math.sqrt(2 / math.pi))


def test_non_isotropic_against_polar_quadrature():
    # g = C z: g^T A g = z^T A' z, g^T B g = z_1^2 + 4 z_2^2; in polar z = rho (cos t, sin t), E rho = sqrt(pi / 2)
    a_z = np.array([[1.0, 0.3], [0.3, -0.5]])
    c = np.array([[1.0, 0.4], [-0.2, 0.7]])
    ci = np.linalg.inv(c)
    pi_ = c @ c.T
    a, b = ci.T @ a_z @ ci, ci.T @ np.diag([1.0, 4.0]) @ ci

    def angular(f):
        return mp.sqrt(mp.pi / 2) * mp.quad(f, [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi]) / (2 * mp.pi)

    def d(t):
        return mp.sqrt(mp.cos(t) ** 2 + 4 * mp.sin(t) ** 2)
    gain = angular(lambda t: (a_z[0, 0] * mp.cos(t) ** 2 + 2 * a_z[0, 1] * mp.cos(t) * mp.sin(t)
                              + a_z[1, 1] * mp.sin(t) ** 2) / d(t))
    _check(*sign_gain(np.stack([a, np.eye(2)]), np.stack([b, np.eye(2)]), np.stack([pi_, np.eye(2)])),
           [gain, math.sqrt(math.pi / 2)])
    _check(*inverse_sqrt_mean(b, pi_), angular(lambda t: 1 / d(t)))
    value, error = sign_gain(a, b, pi_, tol=0.5)
    assert 1e-8 < abs(value - float(gain)) <= error


def test_refuses_rank_one():
    with pytest.raises(KernelRefused, match="rank < 2"):
        sign_gain(np.eye(2), np.diag([1.0, 0.0]), np.eye(2))
    with pytest.raises(KernelRefused, match="rank < 2"):
        inverse_sqrt_mean(np.diag([1.0, 0.0]), np.eye(2))
    # Pi's null space is not B's: g lives on span(e_1), so g^T B g has rank 1
    with pytest.raises(KernelRefused, match="rank < 2"):
        inverse_sqrt_mean(np.eye(2), np.diag([1.0, 0.0]))
