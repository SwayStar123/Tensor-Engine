"""Section 7: D = P = F = 1, V = 2, kappa = 1, unit variances; rho_0(k) -> r* = A/B (eq. 56-57), against the simulation.

r* by Monte Carlo of eq. (55)-(56): A = E_x[E(C|x)^2] via an inner sample per x, B = E(O^2 + C^2).
"""
import math
import sys
import torch
from sim import run
import torch.nn.functional as F_

torch.set_default_dtype(torch.float64)


def phi(z):
    return torch.sqrt(F_.softplus(z))


def dphi(z):
    return torch.sigmoid(z) / (2 * phi(z))


def rstar(nx=4000, ni=4000, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(nx, 1, generator=gen)
    r, g, u, b = (torch.randn(nx, ni, generator=gen) for _ in range(4))
    sg = torch.sigmoid(g * x)
    psi, dpsi = g * x * sg, sg * (1 + g * x * (1 - sg))
    v = b * u * x * psi
    q = b * u * (psi + g * x * dpsi)
    A = (x * psi).abs() * (u.abs() + b.abs()) + (b * u).abs() * x * x * dpsi.abs()
    O = dphi(r * x) * (x.abs() * torch.sign(v) * A + r * q)
    C = dphi(r * x) * (r * A + x.abs() * torch.sign(v) * q)
    Cm = C.mean(1)
    inner_var = C.var(1) / ni                     # debias E(C|x)^2 by the inner-mean variance
    num = (Cm ** 2 - inner_var).mean()
    den = (O * O + C * C).mean()
    return (num / den).item()


def cfg(k):
    return dict(D=1, V=2, P=1, k=k, N=k, F=1, stream="raw", frozen_E=False,
                sig=dict(E=1.0, r=1.0, **{"in": 1.0}, W=1.0, out=1.0))


if __name__ == "__main__":
    if sys.argv[1] == "rstar":
        print("r* =", [round(rstar(seed=s), 4) for s in range(3)])
    else:
        for k in map(int, sys.argv[2:]):
            m, s = run(cfg(k), 4000)[0.0]
            print(f"k={k} rho_0={m:.4f} +- {s:.4f} rho(k-1)={m * (k - 1):.2f}", flush=True)
