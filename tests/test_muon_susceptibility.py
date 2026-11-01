import math

import torch
from mpmath import iv
from torch.func import jvp

from experiments.muon_susceptibility import BASIS, IDENTITY, certificate, critical_points, q_prime, qrange, quadrature
from tensor_engine.newton_schulz import newton_schulz_polynomial, orthogonalise


def test_coarse_certificate_encloses_the_quadrature_with_a_negative_upper_end_at_1e_minus_4():
    lo, hi, _ = certificate("1e-4", nx=2_000, nu=2_000)
    assert lo < quadrature(1e-4) < hi < 0


def test_quintic_range_encloses_and_nearly_attains_the_shipped_polynomials_values():
    iv.prec = 100
    crit = critical_points()
    for a, b in [(0.02, 0.03), (0.3, 0.31), (0.5, 0.62), (0.7, 0.71)]:
        xs = torch.linspace(a, b, 20001, dtype=torch.float64)
        values = newton_schulz_polynomial(xs).numpy()
        lo, hi = qrange(a, b, crit)
        assert lo - 1e-12 <= values.min() and values.max() <= hi + 1e-12      # float evaluation rounds
        assert hi - lo < values.max() - values.min() + 1e-6


def test_certificate_integrand_is_the_shipped_maps_response_along_the_noise_ray():
    g, eps0 = 0.7, 1e-2
    m = BASIS[0].reshape(-1)
    f = lambda v: orthogonalise(v.reshape(2, 2), eps=eps0).reshape(-1)
    response = jvp(f, (g * IDENTITY,), (m,))[1] @ m
    x = g / (math.sqrt(2) * (g + eps0))
    assert abs(response.item() - q_prime(x) / (g + eps0)) < 1e-9 * abs(response.item())
    s = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    (autograd,) = torch.autograd.grad(newton_schulz_polynomial(s), s)
    assert abs(autograd.item() - q_prime(x)) < 1e-9 * abs(q_prime(x))
