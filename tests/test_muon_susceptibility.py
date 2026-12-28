import math

import torch
from torch.func import jvp

from experiments.muon_susceptibility import BASIS, IDENTITY, q_prime
from tensor_engine.newton_schulz import newton_schulz_polynomial, orthogonalise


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
