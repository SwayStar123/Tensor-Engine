"""tp.expectation: values against closed forms and 25-digit mpmath quadrature, bounds covering the actual error."""
import math

import mpmath as mp
import numpy as np
import pytest
import torch

from tensor_engine.activations import ACTIVATIONS, resolve
from tensor_engine.errors import KernelRefused
from tensor_engine.tp.expectation import (_resolved, _rotation, damped_derivative_mean, inverse_sqrt_mean, isserlis,
                                          sign_gain, trapezoid)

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
def test_a_flat_piece_is_declared_iff_the_executed_derivative_vanishes_on_an_interval(name):
    """`Activation.flat` against torch's derivative on [-7, 7] (step 1e-3): a run of 100 exact zeros (length 0.1)
    iff a flat piece is declared. The interval reaches every declared piece and stops short of float64's saturated
    tails (gelu_tanh's below -7.15), flat in rounding only."""
    x = torch.linspace(-7, 7, 14001, dtype=torch.float64, requires_grad=True)
    (dy,) = torch.autograd.grad(resolve(ACTIVATIONS[name].torch)(x).sum(), x)
    run = torch.nn.functional.max_pool1d((dy == 0).double()[None, None], 100, 1).max().item() == 1.0
    assert run == bool(ACTIVATIONS[name].flat)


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
    _check(*sign_gain(eye, eye, eye, 0.0, 0.0), math.sqrt(2) * math.gamma((k + 1) / 2) / math.gamma(k / 2))
    _check(*inverse_sqrt_mean(eye, eye, 0.0, 0.0), math.gamma((k - 1) / 2) / (math.sqrt(2) * math.gamma(k / 2)))


def test_sign_gain_singular_b():
    # B = diag(1, 1, 0): E[rho] + E[z_3^2] E[1 / rho] for rho the 2D radius, both sqrt(pi / 2)
    # the null eigenvalue may be up to its rounding band (~1e-14): its integral moves by ~ the band's square root
    _check(*sign_gain(np.eye(3), np.diag([1.0, 1.0, 0.0]), np.eye(3), 0.0, 0.0), math.sqrt(2 * math.pi), largest=1e-6)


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
    _check(*sign_gain(np.stack([a, np.eye(2)]), np.stack([b, np.eye(2)]), np.stack([pi_, np.eye(2)]), 0.0, 0.0),
           [gain, math.sqrt(math.pi / 2)])
    _check(*inverse_sqrt_mean(b, pi_, 0.0, 0.0), angular(lambda t: 1 / d(t)))
    value, error = sign_gain(a, b, pi_, 0.0, 0.0, tol=0.5)
    assert 1e-8 < abs(value - float(gain)) <= error


def test_refuses_rank_one():
    with pytest.raises(KernelRefused, match="rank < 2"):
        sign_gain(np.eye(2), np.diag([1.0, 0.0]), np.eye(2), 0.0, 0.0)
    # A on B's range: finite in exact arithmetic, but no band > 0 resolves A's null-space weight as exactly 0
    with pytest.raises(KernelRefused, match="rank < 2"):
        sign_gain(np.diag([1.0, 0.0]), np.diag([1.0, 0.0]), np.eye(2), 0.0, 0.0)
    with pytest.raises(KernelRefused, match="rank < 2"):
        inverse_sqrt_mean(np.diag([1.0, 0.0]), np.eye(2), 0.0, 0.0)
    # Pi's null space is not B's: g lives on span(e_1), so g^T B g has rank 1
    with pytest.raises(KernelRefused, match="rank < 2"):
        inverse_sqrt_mean(np.eye(2), np.diag([1.0, 0.0]), 0.0, 0.0)


@pytest.mark.parametrize("small", [0.0, 1e-15])
def test_refuses_an_eigenvalue_within_its_rounding_band(small):
    """A second eigenvalue at rounding level relative to B's largest may be 0 (rank 1, infinite): refused, not a
    confident finite value."""
    b, a = np.diag([1.0, small, 0.0]), np.diag([0.0, 1.0, 0.0])
    with pytest.raises(KernelRefused, match="within its error band"):
        sign_gain(a, b, np.eye(3), 0.0, 0.0)
    with pytest.raises(KernelRefused, match="within its error band"):
        inverse_sqrt_mean(b, np.eye(3), 0.0, 0.0)


def test_inputs_error_decides_the_rank():
    """B = diag(1, 1e-6, 0) is rank 2 when exact, undecided when its entries are known to 1e-5."""
    b = np.diag([1.0, 1e-6, 0.0])
    assert np.isfinite(inverse_sqrt_mean(b, np.eye(3), 0.0, 0.0)[0])
    with pytest.raises(KernelRefused, match="within its error band"):
        inverse_sqrt_mean(b, np.eye(3), 1e-5, 0.0)
    with pytest.raises(KernelRefused, match="within its error band"):
        inverse_sqrt_mean(b, np.eye(3), 0.0, 1e-5)


def test_a_resolved_rank_two_bound_covers_every_b_within_its_error():
    """B = diag(1, 1/2, 0) on Pi = I_3 with entries known to 1e-6: finite, and its bound covers the value at
    B' = diag(1 - 1e-6, 1/2 + 1e-6, 0) by 25-digit polar quadrature (z_3 independent: E[z_3^2] = 1, E rho = E 1/rho =
    sqrt(pi / 2)); with B taken as exact the bound misses it (the band is what covers it). The null eigenvalue may be up
    to the band (~5e-6), which moves its integral by ~ the band's square root: the bound's size."""
    a = np.diag([0.5, 1.0, 2.0])
    b, moved = np.diag([1.0, 0.5, 0.0]), [1.0 - 1e-6, 0.5 + 1e-6]

    def angular(f):
        return mp.sqrt(mp.pi / 2) * mp.quad(f, [0, mp.pi / 2, mp.pi, 3 * mp.pi / 2, 2 * mp.pi]) / (2 * mp.pi)

    def q(t):
        return mp.sqrt(moved[0] * mp.cos(t) ** 2 + moved[1] * mp.sin(t) ** 2)
    inverse = angular(lambda t: 1 / q(t))
    gain = angular(lambda t: (a[0, 0] * mp.cos(t) ** 2 + a[1, 1] * mp.sin(t) ** 2) / q(t)) + a[2, 2] * inverse
    for f, args, exact in ((sign_gain, (a, b), gain), (inverse_sqrt_mean, (b,), inverse)):
        _check(*f(*args, np.eye(3), np.full((3, 3), 1e-6), 0.0), exact, largest=3e-2)
        value, error = f(*args, np.eye(3), 0.0, 0.0)
        assert abs(value - float(exact)) > error


def test_sign_gain_error_covers_the_eigenbasis_rotation():
    """A couples B = diag(1, 2, 3)'s first two eigenvectors: B's diagonal value is 0, but B with off-diagonal entries
    +-1e-3 (inside its entry error 1e-3) gives -+1.02e-4 by rotating the eigenbasis. The bound covers both; the control,
    the error without its rotation term, does not."""
    a, b = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), np.diag([1.0, 2.0, 3.0])
    off = 1e-3 * (1 - np.eye(3))
    value, error = sign_gain(a, b, np.eye(3), 1e-3, 0.0)
    moved = [sign_gain(a, b + sign * off, np.eye(3), 0.0, 0.0)[0] for sign in (1, -1)]
    assert value == 0.0 and min(abs(m) for m in moved) > 1e-4, moved
    assert max(abs(m - value) for m in moved) <= error
    lam, band, r = _resolved(b, np.eye(3), 1e-3, 0.0, "control")
    rotation = _rotation(r.T @ a @ r, lam, band, r, b, 1e-3, 0.0, 1e-12)
    assert max(abs(m - value) for m in moved) > error - 2 / math.sqrt(math.pi) * rotation


def test_sign_gain_error_covers_a_rotation_within_the_band():
    """A couples B = diag(1, 1, 0, 0)'s two null directions: value 0. B with [[1, 1], [1, 1]] 1e-6 on them (PSD, inside
    its entry error 1e-6) rotates that pair to 45 degrees and splits it, moving the value by ~1e-3: the zero-order bound
    within the band covers it; the control, the error without its rotation term, does not."""
    a = np.zeros((4, 4))
    a[2, 3] = a[3, 2] = 1.0
    b = np.diag([1.0, 1.0, 0.0, 0.0])
    value, error = sign_gain(a, b, np.eye(4), 1e-6, 0.0)
    moved = b.copy()
    moved[2:, 2:] = 1e-6
    shift = abs(sign_gain(a, moved, np.eye(4), 0.0, 0.0)[0] - value)
    assert value == 0.0 and shift > 1e-4 and shift <= error, (shift, error)
    lam, band, r = _resolved(b, np.eye(4), 1e-6, 0.0, "control")
    assert shift > error - 2 / math.sqrt(math.pi) * _rotation(r.T @ a @ r, lam, band, r, b, 1e-6, 0.0, 1e-12)
